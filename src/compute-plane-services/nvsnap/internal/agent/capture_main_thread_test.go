// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
)

// A process whose main thread exited while a worker serves cannot be
// dumped by CRIU: the direct capture refuses it with that reason before it
// drops the workload's external connections (or freezes anything).
func TestCheckpoint_MainThreadExitedIsRefusedBeforeTheTCPClose(t *testing.T) {
	ownCgroupAsContainer(t)
	pid := startLeaderExitedHelper(t)
	closed := false
	defer func(f func(int, *logrus.Entry) (int, error)) { closeExternalTCP = f }(closeExternalTCP)
	closeExternalTCP = func(int, *logrus.Entry) (int, error) { closed = true; return 0, nil }
	t.Setenv("NVSNAP_DISABLE_CUDA", "1")
	a := &Agent{log: logrus.New(), runtime: pidRuntime{pid: uint32(pid), id: "0123456789abcdef0123"}} //nolint:gosec // a test pid
	_, err := a.Checkpoint(t.Context(), CheckpointRequest{Namespace: "ns", PodName: "p"})
	if err == nil || !strings.Contains(err.Error(), mainThreadExitedText) {
		t.Errorf("checkpoint of a process whose main thread exited: %v, want %q", err, mainThreadExitedText)
	}
	if closed {
		t.Error("the workload's external TCP connections were closed for a capture CRIU refuses")
	}
}

// The group capture's preflight blocks such a member with that reason,
// not with what its other checks could not read (no node bundle). The
// block is of this capture only, never a refusal of the configuration: it
// is a sample of the process's state.
func TestContainerFindings_MainThreadExited(t *testing.T) {
	pid := startLeaderExitedHelper(t)
	a := &Agent{log: logrus.New()}
	fs := a.containerFindings(t.Context(), "/proc", pid, []int{pid}, "ns", "p", "c")
	if len(fs) != 1 || fs[0].Check != mainThreadCheck || fs[0].Severity != preflightBlock || !strings.Contains(fs[0].Detail, mainThreadExitedText) {
		t.Fatalf("findings %+v, want one blocking %q finding", fs, mainThreadCheck)
	}
	if why := configurationRefusal(fs); !why.IsZero() {
		t.Errorf("configuration refusal %q from a main-thread block, want none", why)
	}
}

// Only a leader that exited with threads left is refused: a running
// process and a plain zombie (no thread left, which CRIU dumps) are not.
func TestMainThreadExited_FakeProc(t *testing.T) {
	base := t.TempDir()
	stat := func(pid int, state byte, threads int) int {
		fakeStat(t, filepath.Join(base, strconv.Itoa(pid), "stat"), pid, state, threads, 1)
		return pid
	}
	running, zombie, dead, plain, gone := stat(10, 'S', 4), stat(11, 'Z', 2), stat(12, 'X', 3), stat(13, 'Z', 1), 14
	for _, c := range []struct {
		pids []int
		want int
	}{
		{[]int{running}, 0},
		{[]int{plain}, 0},
		{[]int{gone}, 0},
		{[]int{running, zombie}, zombie},
		{[]int{dead}, dead},
	} {
		if got := mainThreadExited(base, c.pids); got != c.want {
			t.Errorf("mainThreadExited(%v) = %d, want %d", c.pids, got, c.want)
		}
	}
}

// tmpfsUsed sizes a mount point of any type without opening it: a socket
// (a mount point a pod can have, ENXIO to open) is sized.
func TestTmpfsUsed_SocketMountPoint(t *testing.T) {
	dir, err := os.MkdirTemp("", "nvsnap-sock")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	sock := filepath.Join(dir, "s")
	l, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = l.Close() }()
	if _, err := tmpfsUsed(os.Getpid(), sock); err != nil {
		t.Errorf("tmpfsUsed of a socket mount point: %v", err)
	}
}

// Sizing a FIFO mount point has no side effect on the workload: a writer
// blocked on it (waiting for its reader) stays blocked.
func TestTmpfsUsed_FIFOHasNoSideEffect(t *testing.T) {
	fifo := filepath.Join(t.TempDir(), "fifo")
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Fatal(err)
	}
	opened := make(chan error, 1)
	go func() {
		f, err := os.OpenFile(fifo, os.O_WRONLY, 0) // blocks until a reader opens
		if err == nil {
			_ = f.Close()
		}
		opened <- err
	}()
	// Release the writer at the end, whatever happened.
	t.Cleanup(func() {
		if r, err := os.OpenFile(fifo, os.O_RDONLY|syscall.O_NONBLOCK, 0); err == nil {
			<-opened
			_ = r.Close()
		}
	})
	time.Sleep(100 * time.Millisecond)
	if _, err := tmpfsUsed(os.Getpid(), fifo); err != nil {
		t.Errorf("tmpfsUsed of a FIFO mount point: %v", err)
	}
	select {
	case err := <-opened:
		opened <- err
		t.Error("sizing the FIFO opened it: the workload's blocked writer was released")
	case <-time.After(500 * time.Millisecond):
	}
}

// The refusal reads every process of the container, not only its init: a
// workload whose main thread exited may run under a shell or an init.
func TestContainerPIDs_FindsAProcessBesideTheInit(t *testing.T) {
	ownCgroupAsContainer(t)
	pid := startLeaderExitedHelper(t)
	if _, err := processCgroup("/proc", os.Getpid()); err != nil {
		t.Skipf("no cgroup v2 here: %v", err)
	}
	if pids, err := containerPIDs("/proc", os.Getpid()); err != nil || !slices.Contains(pids, pid) {
		t.Errorf("the processes of this test's cgroup %v (%v) lack its child %d", pids, err, pid)
	}
}

// A container whose processes cannot be listed is refused, not checked
// through its init alone.
func TestContainerPIDs_UnreadableIsAnError(t *testing.T) {
	if pids, err := containerPIDs(t.TempDir(), 4242); err == nil {
		t.Errorf("processes %v of a container whose cgroup cannot be read, want an error", pids)
	}
}

// A rootfs capture does not run CRIU: a request for it is redirected, not
// refused, whatever the process's main thread did.
func TestCheckpoint_MainThreadExitedRootfsIsRedirected(t *testing.T) {
	pid := startLeaderExitedHelper(t)
	t.Setenv("NVSNAP_DISABLE_CUDA", "")
	a := &Agent{log: logrus.New(), runtime: pidRuntime{pid: uint32(pid), id: "0123456789abcdef0123"}} //nolint:gosec // a test pid
	_, err := a.Checkpoint(t.Context(), CheckpointRequest{Namespace: "ns", PodName: "p", CapturePath: capturePathRootfs})
	var redirect *BackendRedirectError
	if !errors.As(err, &redirect) {
		t.Errorf("rootfs checkpoint of a process whose main thread exited: %v, want a redirect", err)
	}
}

// A thread of a process in exit_group is first running with the SIGKILL
// exit_group sent it pending, before it is in exit (PF_EXITING): seen so
// on a real exiting process. Such a thread is not serving; one with no
// SIGKILL pending and not in exit is.
func TestMainThreadExited_FakeProcThreadStates(t *testing.T) {
	for _, c := range []struct {
		name           string
		state          byte
		flags          uint64
		sigPnd, shdPnd string
		want           bool
	}{
		{"serving", 'S', 0x400040, "0000000000000000", "0000000000000000", true},
		{"running, SIGKILL pending to it", 'R', 0x400040, "0000000000000100", "0000000000000000", false},
		{"running, SIGKILL pending to its process", 'R', 0x400040, "0000000000000000", "0000000000000100", false},
		{"in exit", 'R', 0x40044c, "0000000000000000", "0000000000000000", false},
		{"zombie", 'Z', 0x400040, "0000000000000000", "0000000000000000", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			base := t.TempDir()
			fakeStat(t, filepath.Join(base, "20", "stat"), 20, 'Z', 2, 1)
			task := filepath.Join(base, "20", "task", "21")
			if err := os.MkdirAll(task, 0o755); err != nil {
				t.Fatal(err)
			}
			stat := fmt.Sprintf("21 (w) %c 1 1 1 0 -1 %d%s 2 0 1\n", c.state, c.flags, strings.Repeat(" 1", 10))
			status := fmt.Sprintf("Name:\tw\nState:\t%c\nSigQ:\t0/1\nSigPnd:\t%s\nShdPnd:\t%s\nSigBlk:\t0000000000000000\n", c.state, c.sigPnd, c.shdPnd)
			if err := os.WriteFile(filepath.Join(task, "stat"), []byte(stat), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(task, "status"), []byte(status), 0o644); err != nil {
				t.Fatal(err)
			}
			if got := mainThreadExited(base, []int{20}) == 20; got != c.want {
				t.Errorf("counted %v, want %v", got, c.want)
			}
		})
	}
}

// ownCgroupAsContainer takes a process's own cgroup as its container's:
// the test's processes run outside any pod cgroup.
func ownCgroupAsContainer(t *testing.T) {
	t.Helper()
	saved := resolveContainerCgroup
	t.Cleanup(func() { resolveContainerCgroup = saved })
	resolveContainerCgroup = func(cg string) (string, error) { return cg, nil }
}
