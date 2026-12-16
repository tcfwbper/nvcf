// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// leaderExitsHelperEnv makes this test binary, run again by
// TestOpenPlaceholderEtc_LeaderExitedWorkerLives, the process under test:
// its main thread exits (the thread-group leader becomes a zombie) while a
// worker thread runs on until its stdin closes.
const leaderExitsHelperEnv = "NVSNAP_TEST_LEADER_EXITS"

func init() {
	if os.Getenv(leaderExitsHelperEnv) != "1" {
		return
	}
	// init runs on the main thread: keep it there, so the exit below is
	// the leader's.
	runtime.LockOSThread()
	started := make(chan struct{})
	go func() {
		// The worker: on another thread (the main one is locked to init).
		close(started)
		_, _ = io.Copy(io.Discard, os.Stdin)
		os.Exit(0)
	}()
	<-started
	// exit(2), not exit_group(2): only the calling thread, the leader,
	// ends. syscall.Syscall hands the P off, so the runtime goes on.
	_, _, _ = syscall.Syscall(syscall.SYS_EXIT, 0, 0, 0)
}

// fakeStat writes base/<pid>/<rel>stat with state, threads (field 20) and
// start time (field 22).
func fakeStat(t *testing.T, path string, pid int, state byte, threads int, start uint64) {
	t.Helper()
	stat := fmt.Sprintf("%d (nvsnap-idle) %c%s %d 0 %d\n", pid, state, strings.Repeat(" 1", 16), threads, start)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(stat), 0o644); err != nil {
		t.Fatal(err)
	}
}

// fakeZombieLeaderProc lays out /proc as Linux shows a process whose
// leader thread has exited while thread tid runs: <pid>/stat is a zombie
// counting 2 threads, <pid>/root does not exist (the leader's fs is gone),
// and <pid>/task/<tid> is the live thread with the process's root. tgid is
// what the thread's status says its thread group is. It returns the hosts
// path under the live thread's root.
func fakeZombieLeaderProc(t *testing.T, base string, pid, tid, tgid int, hosts string, start uint64) string {
	t.Helper()
	fakeStat(t, filepath.Join(base, strconv.Itoa(pid), "stat"), pid, 'Z', 2, start)
	fakeStat(t, filepath.Join(base, strconv.Itoa(pid), "task", strconv.Itoa(pid), "stat"), pid, 'Z', 2, start)
	task := filepath.Join(base, strconv.Itoa(pid), "task", strconv.Itoa(tid))
	fakeStat(t, filepath.Join(task, "stat"), tid, 'S', 2, start+5)
	if err := os.WriteFile(filepath.Join(task, "status"), fmt.Appendf(nil, "Name:\tworker\nTgid:\t%d\nPid:\t%d\n", tgid, tid), 0o644); err != nil {
		t.Fatal(err)
	}
	etc := filepath.Join(task, "root", "etc")
	if err := os.MkdirAll(etc, 0o755); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(etc, "hosts")
	if err := os.WriteFile(p, []byte(hosts), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// A real process whose main thread exited (pthread_exit) while a worker
// thread serves: Linux shows its leader a zombie, and /proc/<pid>/root
// ENOENT. The process runs; its /etc is reached through the live thread,
// and only once every thread has ended is it gone.
func TestOpenPlaceholderEtc_LeaderExitedWorkerLives(t *testing.T) {
	cmd := exec.Command(os.Args[0], "-test.run=^$")
	cmd.Env = append(os.Environ(), leaderExitsHelperEnv+"=1")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() { _ = cmd.Process.Kill(); _ = cmd.Wait() })

	var st procStat
	deadline := time.Now().Add(10 * time.Second)
	for {
		if st, err = readProcStat("/proc", pid); err == nil && st.state == 'Z' && st.threads >= 2 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("the helper's leader did not exit with a thread left: %+v, %v", st, err)
		}
		time.Sleep(10 * time.Millisecond)
	}
	// The kernel's shape of it: the leader's root is gone.
	if _, err := os.Open(fmt.Sprintf("/proc/%d/root", pid)); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("/proc/%d/root of a zombie leader: %v, want ENOENT (the case under test)", pid, err)
	}
	if processEnded("/proc", pid, st.start) {
		t.Fatal("processEnded: a process with a live thread has ended")
	}

	etc, got, err := openPlaceholderEtc("/proc", pid, st.start)
	if err != nil {
		t.Fatalf("a running process whose leader exited: %v (errPlaceholderGone: %v), want its /etc", err, errors.Is(err, errPlaceholderGone))
	}
	if got != st.start {
		t.Errorf("start %d, want %d", got, st.start)
	}
	// The same /etc as the helper's (its root is this test's root).
	gi, err := etc.root.Stat(".")
	_ = etc.Close()
	if err != nil {
		t.Fatal(err)
	}
	wi, err := os.Stat("/etc")
	if err != nil {
		t.Fatal(err)
	}
	if !os.SameFile(gi, wi) {
		t.Error("the /etc opened through the live thread is not the process's /etc")
	}

	// Every thread ends (exit_group): the process is gone, by proof.
	_ = stdin.Close()
	deadline = time.Now().Add(10 * time.Second)
	for {
		if st2, err := readProcStat("/proc", pid); err == nil && st2.threads <= 1 && (st2.state == 'Z' || st2.state == 'X') {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the helper did not end")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if _, _, err := openPlaceholderEtc("/proc", pid, st.start); !errors.Is(err, errPlaceholderGone) {
		t.Errorf("every thread ended: %v, want errPlaceholderGone", err)
	}
	if !processEnded("/proc", pid, st.start) {
		t.Error("processEnded: every thread ended, not ended")
	}
}

// The keeper of a placeholder whose leader exited while a worker serves
// repairs kubelet's rewrite, and every peer resolves from the worker's
// /etc/hosts to the new pod.
func TestHostAliasKeeper_LeaderExitedWorkerLivesKeepsTheNames(t *testing.T) {
	old := hostAliasKeepInterval
	hostAliasKeepInterval = 10 * time.Millisecond
	t.Cleanup(func() { hostAliasKeepInterval = old })
	base := t.TempDir()
	const pid, tid = 5151, 5153
	p := fakeZombieLeaderProc(t, base, pid, tid, pid, kubeletHosts, 777)
	a := hostNamesTestAgent(t, base, pid)
	aliases := []hostAlias{
		{IP: "10.1.0.10", Names: []string{"ldr-0.gang.ns.svc.cluster.local", "ldr-0"}},
		{IP: "10.1.0.11", Names: []string{"wkr-0.gang.ns.svc.cluster.local", "wkr-0"}},
	}
	if err := a.pointRestoredHostNames(base, pid, 777, aliases, quietFabricLog()); err != nil {
		t.Fatalf("restore into a placeholder whose leader exited: %v", err)
	}
	t.Cleanup(func() {
		// Every thread ends; the keeper ends with it.
		fakeStat(t, filepath.Join(base, strconv.Itoa(pid), "stat"), pid, 'Z', 1, 777)
		waitHostsCond(t, func() bool {
			a.hostAliases.mu.Lock()
			defer a.hostAliases.mu.Unlock()
			return len(a.hostAliases.running) == 0
		}, "keeper ended")
	})
	// kubelet rewrites the file (a sidecar restarted).
	if err := os.WriteFile(p, []byte(kubeletHosts), 0o644); err != nil {
		t.Fatal(err)
	}
	waitHostsCond(t, func() bool {
		b, _ := os.ReadFile(p)
		return strings.Contains(string(b), hostsBlockEnd)
	}, "names put back after kubelet's rewrite")
	b, _ := os.ReadFile(p)
	for _, al := range aliases {
		for _, n := range al.Names {
			if got := resolveAll(string(b), n); len(got) != 1 || got[0] != al.IP {
				t.Errorf("%s resolves to %v from the worker, want [%s]", n, got, al.IP)
			}
		}
	}
	if _, err := os.Stat(filepath.Join(a.hostAliasRecordDir(), fmt.Sprintf("%d-777.json", pid))); err != nil {
		t.Errorf("the keeper's record: %v", err)
	}
}

// The fence on the live-thread path: a task directory whose status names
// another thread group is not the placeholder's thread; nothing is written,
// and with no thread of its own opened while the process runs, the error
// is not errPlaceholderGone (the keeper tries again).
func TestEnsureHostAliases_LeaderExitedTaskOfAnotherGroupIsNotUsed(t *testing.T) {
	base := t.TempDir()
	const pid, tid = 5252, 5254
	p := fakeZombieLeaderProc(t, base, pid, tid, 9999, kubeletHosts, 777)
	_, err := ensureHostAliases(base, pid, 777, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}})
	if err == nil || errors.Is(err, errPlaceholderGone) {
		t.Errorf("only a thread of another group: %v, want an error that is not errPlaceholderGone", err)
	}
	if b, _ := os.ReadFile(p); string(b) != kubeletHosts {
		t.Errorf("written through another group's thread:\n%s", b)
	}
}

// The fence on the live-thread path: the pid taken by another process
// (another start time) after the thread's root opened is the placeholder
// gone, and nothing is written.
func TestEnsureHostAliases_LeaderExitedPidTakenAfterTheTaskRootOpened(t *testing.T) {
	base := t.TempDir()
	const pid, tid = 5353, 5355
	p := fakeZombieLeaderProc(t, base, pid, tid, pid, kubeletHosts, 777)
	testHostsHooks.Store(&hostsHooks{pid: pid, taskRootOpened: func() {
		fakeStat(t, filepath.Join(base, strconv.Itoa(pid), "stat"), pid, 'S', 1, 999)
	}})
	t.Cleanup(func() { testHostsHooks.Store(nil) })
	_, err := ensureHostAliases(base, pid, 777, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}})
	if !errors.Is(err, errPlaceholderGone) {
		t.Errorf("pid taken after the thread's root opened: %v, want errPlaceholderGone", err)
	}
	if b, _ := os.ReadFile(p); string(b) != kubeletHosts {
		t.Errorf("written:\n%s", b)
	}
}

// A zombie leader whose threads cannot be listed or opened (one ended
// between the listing and the open) is not proof the process is gone
// while its stat still counts a live thread: the keeper keeps its record
// and writes the names once a thread's root opens. Once the stat shows
// no thread left, the keeping ends.
func TestHostAliasKeeper_LeaderExitedNoThreadOpenedYetIsNotGone(t *testing.T) {
	old := hostAliasKeepInterval
	hostAliasKeepInterval = 10 * time.Millisecond
	t.Cleanup(func() { hostAliasKeepInterval = old })
	base := t.TempDir()
	const pid, tid = 5454, 5456
	p := fakeZombieLeaderProc(t, base, pid, tid, pid, kubeletHosts, 777)
	task := filepath.Join(base, strconv.Itoa(pid), "task", strconv.Itoa(tid))
	hidden := task + "-hidden"
	if err := os.Rename(task, hidden); err != nil {
		t.Fatal(err)
	}
	_, err := ensureHostAliases(base, pid, 777, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}})
	if err == nil || errors.Is(err, errPlaceholderGone) {
		t.Fatalf("no thread opened while the stat counts one: %v, want an error that is not errPlaceholderGone", err)
	}
	a := hostNamesTestAgent(t, base, pid)
	rec := hostAliasRecord{PID: pid, Start: 777, Aliases: []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}}}
	if err := a.writeHostAliasRecord(rec); err != nil {
		t.Fatal(err)
	}
	a.keepHostAliases(base, rec, quietFabricLog())
	recPath := filepath.Join(a.hostAliasRecordDir(), fmt.Sprintf("%d-777.json", pid))
	time.Sleep(10 * hostAliasKeepInterval)
	if _, err := os.Stat(recPath); err != nil {
		t.Fatalf("the keeper dropped a running placeholder: %v", err)
	}
	if err := os.Rename(hidden, task); err != nil {
		t.Fatal(err)
	}
	waitHostsCond(t, func() bool {
		b, _ := os.ReadFile(p)
		return resolveFirst(string(b), "ldr-0") == "10.1.0.10"
	}, "names written once the thread's root opens")
	fakeStat(t, filepath.Join(base, strconv.Itoa(pid), "stat"), pid, 'Z', 1, 777)
	waitHostsCond(t, func() bool { _, err := os.Stat(recPath); return os.IsNotExist(err) }, "keeping ended once no thread is left")
}
