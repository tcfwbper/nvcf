// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/mux"
)

// writeStatPPID writes a /proc/<pid>/stat under procBase for a process
// with parent ppid that started at start.
func writeStatPPID(t *testing.T, procBase string, pid, ppid int, start uint64) {
	t.Helper()
	dir := filepath.Join(procBase, strconv.Itoa(pid))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	stat := fmt.Sprintf("%d (p%d) S %d %d %d 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 0 %d 1000 10 18446744073709551615\n", pid, pid, ppid, pid, pid, start)
	if err := os.WriteFile(filepath.Join(dir, "stat"), []byte(stat), 0o644); err != nil {
		t.Fatal(err)
	}
}

// A failed group rank's restored tree is killed whole: its root and every
// descendant, nothing else; a root whose pid was taken by a later process
// is left alone.
func TestKillRestoredTree(t *testing.T) {
	proc := t.TempDir()
	writeStatPPID(t, proc, 10, 1, 100)  // the placeholder's idle program
	writeStatPPID(t, proc, 20, 10, 200) // the restored root
	writeStatPPID(t, proc, 21, 20, 201) // a GPU rank
	writeStatPPID(t, proc, 22, 21, 202) // its child
	writeStatPPID(t, proc, 23, 20, 203) // the front process
	writeStatPPID(t, proc, 30, 10, 300) // a sidecar's task: not the tree's
	var killed []int
	kill := func(pid int, _ uint64) error { killed = append(killed, pid); return nil }
	n, err := killRestoredTree(proc, 20, 200, kill)
	slices.Sort(killed)
	if err != nil || n != 4 || !slices.Equal(killed, []int{20, 21, 22, 23}) {
		t.Errorf("killed %v (%d, %v), want the tree 20-23", killed, n, err)
	}
	killed = nil
	if n, err := killRestoredTree(proc, 20, 999, kill); err == nil || n != 0 || len(killed) != 0 {
		t.Errorf("a recycled root: killed %v (%d, %v), want none and an error", killed, n, err)
	}
	if n, err := killRestoredTree(proc, 0, 0, kill); err == nil || n != 0 {
		t.Errorf("no root: %d, %v", n, err)
	}
}

// The restored tree's watch reports a root that has gone, and nothing
// before the resume set the root or for a restore without the library.
func TestRestoredTreeWatch(t *testing.T) {
	proc := t.TempDir()
	pid, start := 0, uint64(0)
	if err := restoredTreeWatch(proc, true, &pid, &start)(); err != nil {
		t.Errorf("before the resume: %v", err)
	}
	writeStatPPID(t, proc, 20, 1, 200)
	pid, start = 20, 200
	w := restoredTreeWatch(proc, true, &pid, &start)
	if err := w(); err != nil {
		t.Errorf("a running root: %v", err)
	}
	if err := os.RemoveAll(filepath.Join(proc, "20")); err != nil {
		t.Fatal(err)
	}
	if err := w(); err == nil || !strings.Contains(err.Error(), "exited after resume") {
		t.Errorf("a gone root: %v", err)
	}
	if err := restoredTreeWatch(proc, false, &pid, &start)(); err != nil {
		t.Errorf("without the library: %v", err)
	}
}

// The restore request's group part, as restoreV2 gets it: the budget in
// milliseconds.
func TestRestoreV2GroupOf(t *testing.T) {
	g := restoreV2GroupOf(RestoreRequest{GPUShareFabricSession: "s1", InetAddrMap: "a=b", ServiceAddresses: []string{"10.96.0.10"},
		PlaceholderNamespace: "ns", PlaceholderPodName: "p0", GroupRestoreClockBudgetMS: 174721})
	want := restoreV2Group{Session: "s1", InetAddrMap: "a=b", ServiceAddresses: []string{"10.96.0.10"}, Namespace: "ns", Pod: "p0",
		ClockBudget: 174721 * time.Millisecond}
	if !reflect.DeepEqual(g, want) {
		t.Errorf("group %+v, want %+v", g, want)
	}
}

// A group rank's wait for the unlock watches its restored tree: one that
// exits during the hold fails then, without the unlock, and is not opened.
func TestAwaitOpenRestored_WatchesTheTree(t *testing.T) {
	a, _ := fabricTestAgent(t)
	work, err := openConfinedDir(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = work.Close() }()
	sess, err := a.openRestoreSession(restoreV2Group{Session: "s1", Namespace: "ns", Pod: "p0"}, work, true)
	if err != nil {
		t.Fatal(err)
	}
	defer sess.close()
	proc := t.TempDir()
	pid, start := 20, uint64(200) // no /proc entry: the root is gone
	opened := false
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	err = sess.awaitOpenRestored(ctx, restoredTreeWatch(proc, true, &pid, &start), func() error { opened = true; return nil }, quietFabricLog())
	if err == nil || !strings.Contains(err.Error(), "exited after resume") || ctx.Err() != nil {
		t.Errorf("err %v (ctx %v), want the exit before the deadline", err, ctx.Err())
	}
	if opened {
		t.Error("a gone tree opened")
	}
	// restoreV2's own wait, as its tail runs it.
	ctx2, cancel2 := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel2()
	err = groupAwaitOpen(ctx2, sess, proc, &GPUShareInfo{PIDs: []int{7}}, &pid, &start, quietFabricLog())()
	if err == nil || !strings.Contains(err.Error(), "exited after resume") || ctx2.Err() != nil {
		t.Errorf("restoreV2's wait: err %v (ctx %v), want the exit before the deadline", err, ctx2.Err())
	}
}

// The budget never wraps: a span or estimate past the bound is the bound,
// and an input that is not valid is refused rather than left out of the
// group's largest.
func TestRankClockInput_NoOverflow(t *testing.T) {
	huge := int64(9e11) // ms: wraps time.Duration through *11/10
	if got := (rankClockInput{SpanMS: huge, SpanKnown: true, EstimateMS: 1}).budget(noLearnedSpan); got != restoreClockMax {
		t.Errorf("huge span: %s", got)
	}
	if got := (rankClockInput{EstimateMS: 1000}).budget(huge); got != time.Second {
		t.Errorf("huge learned span under a 1 s estimate: %s", got)
	}
	if got := spanBudget(huge); got != restoreClockMax {
		t.Errorf("spanBudget(huge): %s", got)
	}
	if got := (rankClockInput{EstimateMS: huge}).budget(noLearnedSpan); got != restoreClockMax {
		t.Errorf("huge estimate: %s", got)
	}
	ok := rankClockInput{EstimateMS: 60_000}
	for _, bad := range []rankClockInput{{EstimateMS: -5}, {SpanMS: -1, SpanKnown: true, EstimateMS: 1}, {}} {
		if b, err := groupClockBudget([]rankClockInput{ok, bad}, noLearnedSpan); err == nil {
			t.Errorf("%+v: budget %s, want refused", bad, b)
		}
	}
}

// The driver's read of a rank's input does not wait on an agent that does
// not answer.
func TestFetchRestoreClockInput_Timeout(t *testing.T) {
	old := restoreClockFetchTimeout
	restoreClockFetchTimeout = 200 * time.Millisecond
	defer func() { restoreClockFetchTimeout = old }()
	block := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-block:
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()
	defer close(block)
	done := make(chan error, 1)
	go func() {
		_, err := fetchRestoreClockInput(context.Background(), &http.Client{}, srv.URL, "c0")
		done <- err
	}()
	select {
	case err := <-done:
		if err == nil {
			t.Error("a silent agent answered")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the fetch is still waiting on a silent agent")
	}
}

// The endpoint refuses a checkpoint id that is not one path segment.
func TestRestoreClockInputHandler_BadID(t *testing.T) {
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
	for _, id := range []string{"..", "a/b", ""} {
		req := mux.SetURLVars(httptest.NewRequest(http.MethodGet, "/v1/checkpoints/x/restore-clock", http.NoBody), map[string]string{"id": id})
		rec := httptest.NewRecorder()
		a.restoreClockInputHandler(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Errorf("id %q: %d, want 400", id, rec.Code)
		}
	}
}

// The tree a failed rank kills is the one its GPU resume saw: a root whose
// pid another process holds by then is left alone, as are its children.
func TestRestoredTreeKill_ReusedRootLeftAlone(t *testing.T) {
	proc := t.TempDir()
	writeStatPPID(t, proc, 20, 1, 999) // pid 20 is now a later process
	writeStatPPID(t, proc, 21, 20, 1000)
	root, start := 20, uint64(200) // what the GPU resume recorded
	var killed []int
	tree := restoredTree{procBase: proc, rootPID: &root, rootStart: &start,
		signal: func(pid int, _ uint64) error { killed = append(killed, pid); return nil }}
	if n, err := tree.kill(quietFabricLog()); err == nil || n != 0 || len(killed) != 0 {
		t.Errorf("killed %v (%d, %v), want none", killed, n, err)
	}
	writeStatPPID(t, proc, 20, 1, 200)
	writeStatPPID(t, proc, 21, 20, 201)
	if n, err := tree.kill(quietFabricLog()); err != nil || n != 2 {
		t.Errorf("the recorded tree: killed %v (%d, %v), want 20 and 21", killed, n, err)
	}
}

// pidfdKill signals a process only while it is the one whose start time
// was read: a pid taken by another process since is left alone.
func TestPidfdKill(t *testing.T) {
	cmd := exec.Command("sleep", "60")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cmd.Process.Kill(); _ = cmd.Wait() }()
	pid := cmd.Process.Pid
	start, err := procStartTime("/proc", pid)
	if err != nil {
		t.Fatal(err)
	}
	if err := pidfdKill("/proc", pid, start+1); err == nil {
		t.Error("signalled a process of another start time")
	}
	if st, _ := readProcStat("/proc", pid); st.state == 'Z' || st.state == 'X' {
		t.Fatal("the process with the other start time was killed")
	}
	if err := pidfdKill("/proc", pid, start); err != nil {
		t.Fatalf("pidfdKill: %v", err)
	}
	if werr := cmd.Wait(); werr == nil || !strings.Contains(werr.Error(), "killed") {
		t.Errorf("wait: %v, want killed", werr)
	}
}

// writeFakeProcess writes a /proc/<pid> under procBase: its stat (parent
// ppid, start time start), its status (PPid, NSpid) and its pid namespace
// link (ns).
func writeFakeProcess(t *testing.T, procBase string, pid, ppid int, start uint64, nspid string, ns string) {
	t.Helper()
	writeStatPPID(t, procBase, pid, ppid, start)
	dir := filepath.Join(procBase, strconv.Itoa(pid))
	status := fmt.Sprintf("Name:\tp%d\nPPid:\t%d\nNSpid:\t%s\n", pid, ppid, nspid)
	if err := os.WriteFile(filepath.Join(dir, "status"), []byte(status), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "ns"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(ns, filepath.Join(dir, "ns", "pid")); err != nil {
		t.Fatal(err)
	}
}

// A group rank whose tail fails before its GPU resume recorded the root
// (the instance's addresses or the dumped clock, in prepare) kills the
// tree CRIU restored, found from the placeholder: the nested pid
// namespace's init, or the subtree's root in the placeholder's own.
func TestRestoreTail_PrepareFailsKillsTheTreeCRIURestored(t *testing.T) {
	for _, c := range []struct {
		name    string
		capture pidNSCapture
		write   func(t *testing.T, proc string)
	}{
		{"nested pid namespace", pidNSCapture{}, func(t *testing.T, proc string) {
			writeFakeProcess(t, proc, 10, 1, 100, "10 1", "pid:[100]")     // the placeholder
			writeFakeProcess(t, proc, 20, 10, 200, "20 50 1", "pid:[200]") // the restored init
			writeFakeProcess(t, proc, 21, 20, 201, "21 51 2", "pid:[200]") // its child
			writeFakeProcess(t, proc, 30, 10, 300, "30 52", "pid:[100]")   // the placeholder's other task
		}},
		{"subtree", pidNSCapture{Subtree: true, RootNSPID: 7}, func(t *testing.T, proc string) {
			writeFakeProcess(t, proc, 10, 1, 100, "10 1", "pid:[100]")   // the placeholder
			writeFakeProcess(t, proc, 20, 10, 200, "20 7", "pid:[100]")  // the restored root
			writeFakeProcess(t, proc, 21, 20, 201, "21 8", "pid:[100]")  // its child
			writeFakeProcess(t, proc, 30, 10, 300, "30 52", "pid:[100]") // the placeholder's other task
		}},
	} {
		t.Run(c.name, func(t *testing.T) {
			proc := t.TempDir()
			c.write(t, proc)
			root, start := 0, uint64(0) // the GPU resume never ran
			var killed []int
			tail := newRestoreTail(restoreTail{
				group: true, gpu: true, netUnlock: true,
				prepare: func() error {
					return errors.New("criu-v2: read the dumped clock the restored tasks resume at: crit decode: exit status 1")
				},
			}, restoredTree{procBase: proc, hostPID: 10, capture: c.capture, rootPID: &root, rootStart: &start,
				signal: func(pid int, _ uint64) error { killed = append(killed, pid); return nil }}, quietFabricLog())
			if err := tail.run(); err == nil || !strings.Contains(err.Error(), "dumped clock") {
				t.Errorf("err = %v, want prepare's", err)
			}
			slices.Sort(killed)
			if !slices.Equal(killed, []int{20, 21}) {
				t.Errorf("killed %v, want the restored tree 20 and 21", killed)
			}
		})
	}
}

// PID reuse during the host scan: the scan reads the tree's pid 21 while
// it is the restored rank, then pid 21 is freed and taken by an unrelated
// process, whose child (pid 40) the scan reads next. At the kill, pid 21
// is rejected for its start time; its unrelated child must be left alone
// too, because its ancestry no longer reaches the restored root.
func TestKillRestoredTree_PidReuseMidScanSparesUnrelatedChild(t *testing.T) {
	proc := t.TempDir()
	writeStatPPID(t, proc, 20, 1, 200)  // the restored root
	writeStatPPID(t, proc, 21, 20, 201) // a GPU rank (read by the scan)
	writeStatPPID(t, proc, 22, 20, 202) // the front process
	writeStatPPID(t, proc, 40, 1, 50)   // another workload's process, about to exit
	orig := treeScanStat
	t.Cleanup(func() { treeScanStat = orig })
	treeScanStat = func(procBase string, pid int) (procStat, error) {
		if pid == 40 {
			// Between the scan's reads: the rank exits, an unrelated
			// process takes pid 21, and its child takes pid 40.
			writeStatPPID(t, proc, 21, 7, 901)
			writeStatPPID(t, proc, 40, 21, 902)
		}
		return readProcStat(procBase, pid)
	}
	var killed []int
	// The fake signal checks the start time as pidfdKill does.
	kill := func(pid int, start uint64) error {
		st, err := readProcStat(proc, pid)
		if err != nil {
			return err
		}
		if st.start != start {
			return fmt.Errorf("pid %d started at %d, not %d", pid, st.start, start)
		}
		killed = append(killed, pid)
		return nil
	}
	_, _ = killRestoredTree(proc, 20, 200, kill)
	if slices.Contains(killed, 40) {
		t.Errorf("killed %v: pid 40, the child of the process that took pid 21, is not the tree's", killed)
	}
	if !slices.Contains(killed, 20) || !slices.Contains(killed, 22) {
		t.Errorf("killed %v, want the root 20 and its child 22", killed)
	}
}
