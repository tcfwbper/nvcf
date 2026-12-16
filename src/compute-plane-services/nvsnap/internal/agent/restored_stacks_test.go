// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// The stacks are due only for a running restored pod that is still not
// Ready restoredStacksAfter after its restore.
func TestStacksDue(t *testing.T) {
	now := time.Date(2026, 10, 22, 22, 40, 0, 0, time.UTC)
	pod := func(restoredAgo time.Duration, ready bool, phase corev1.PodPhase) *corev1.Pod {
		p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Annotations: map[string]string{}}, Status: corev1.PodStatus{Phase: phase}}
		if restoredAgo >= 0 {
			p.Annotations[webhook.CRIURestoredAnnotation] = now.Add(-restoredAgo).Format(time.RFC3339)
		}
		st := corev1.ConditionFalse
		if ready {
			st = corev1.ConditionTrue
		}
		p.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodReady, Status: st}}
		return p
	}
	deleting := pod(5*time.Minute, false, corev1.PodRunning)
	deleting.DeletionTimestamp = &metav1.Time{Time: now}
	for name, tc := range map[string]struct {
		pod  *corev1.Pod
		want bool
	}{
		"hung past the wait":    {pod(2*time.Minute, false, corev1.PodRunning), true},
		"still within the wait": {pod(30*time.Second, false, corev1.PodRunning), false},
		"ready":                 {pod(5*time.Minute, true, corev1.PodRunning), false},
		"never restored":        {pod(-1, false, corev1.PodRunning), false},
		"not running":           {pod(5*time.Minute, false, corev1.PodPending), false},
		"being deleted":         {deleting, false},
	} {
		if got := stacksDue(tc.pod, now); got != tc.want {
			t.Errorf("%s: due=%v, want %v", name, got, tc.want)
		}
	}
}

// fakeTasks gives pid a cmdline and one thread with a state, a wait
// channel and a kernel stack.
func fakeTasks(t *testing.T, root string, pid int, cmd string) {
	t.Helper()
	dir := filepath.Join(root, strconv.Itoa(pid))
	td := filepath.Join(dir, "task", strconv.Itoa(pid))
	if err := os.MkdirAll(td, 0o755); err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string]string{
		filepath.Join(dir, "cmdline"): strings.ReplaceAll(cmd, " ", "\x00"),
		filepath.Join(td, "comm"):     "worker\n",
		filepath.Join(td, "status"):   "Name:\tworker\nState:\tS (sleeping)\n",
		filepath.Join(td, "wchan"):    "futex_wait_queue",
		filepath.Join(td, "stack"):    "[<0>] futex_wait_queue+0x60/0x90\n[<0>] do_futex+0x10/0x20\n",
	} {
		if err := os.WriteFile(name, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// Each live process of the tree gets its threads' states, wait channels and
// kernel stacks, then its Python stack or the reason py-spy gave none; a
// pid that exited meanwhile is skipped.
func TestWriteRestoredStacks(t *testing.T) {
	root := t.TempDir()
	fakeTasks(t, root, 100, "python3 -m engine")
	fakeTasks(t, root, 101, "VLLM::Worker_TP0")
	var buf bytes.Buffer
	n := writeRestoredStacks(&buf, root, []int{100, 101, 999}, func(pid int, w io.Writer) error {
		if pid == 101 {
			return errors.New("not a python process")
		}
		_, err := io.WriteString(w, "Thread 7 (idle): \"MainThread\"\n    dequeue (shm_broadcast.py:889)")
		return err
	})
	out := buf.String()
	if n != 2 {
		t.Errorf("covered %d processes, want 2 (999 exited)", n)
	}
	for _, want := range []string{
		"=== pid 100: python3 -m engine",
		"tid 100 worker state=S (sleeping) wchan=futex_wait_queue",
		"futex_wait_queue+0x60/0x90",
		"dequeue (shm_broadcast.py:889)",
		"=== pid 101: VLLM::Worker_TP0",
		"py-spy: not a python process",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("dump lacks %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "pid 999") {
		t.Error("a pid that exited was dumped")
	}
}

// A dump covers at most restoredStacksMax processes.
func TestWriteRestoredStacksBounded(t *testing.T) {
	root := t.TempDir()
	pids := make([]int, 0, restoredStacksMax+5)
	for i := 0; i < restoredStacksMax+5; i++ {
		fakeTasks(t, root, 1000+i, "p")
		pids = append(pids, 1000+i)
	}
	calls := 0
	n := writeRestoredStacks(&bytes.Buffer{}, root, pids, func(int, io.Writer) error { calls++; return nil })
	if n != restoredStacksMax || calls != restoredStacksMax {
		t.Errorf("covered %d processes with %d py-spy runs, want %d", n, calls, restoredStacksMax)
	}
}

// pidNS links pid's ns/pid to namespace id in a fake proc tree.
func pidNS(t *testing.T, root string, pid int, id string) {
	t.Helper()
	dir := filepath.Join(root, strconv.Itoa(pid), "ns")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("pid:["+id+"]", filepath.Join(dir, "pid")); err != nil {
		t.Fatal(err)
	}
}

// The restored processes are the placeholder's descendants and every
// process in its pid namespace: in a pod sharing one pid namespace, the
// restored engine hangs off the pod's pause process, not the placeholder
// (seen with Kimi-K3 on Dynamo, 2026-10-23).
func TestRestoredProcesses(t *testing.T) {
	root := fakeProcTree(t, map[int][2]string{
		50:  {"1", "pause"},
		100: {"40", "nvsnap-idle"},      // the placeholder, the container's pid 1
		101: {"100", "sleep"},           // its child
		102: {"100", "python3"},         // a descendant in a nested pid namespace
		200: {"50", "python3"},          // the restored engine, under pause
		201: {"200", "VLLM::EngineCor"}, // and its child
		300: {"1", "python3"},           // another pod's
	})
	for pid, ns := range map[int]string{50: "A", 100: "A", 101: "A", 102: "C", 200: "A", 201: "A", 300: "B"} {
		pidNS(t, root, pid, ns)
	}
	got := map[int]bool{}
	for _, p := range restoredProcesses(root, 100) {
		got[p] = true
	}
	for _, want := range []int{100, 101, 102, 200, 201} {
		if !got[want] {
			t.Errorf("pid %d missing from %v", want, got)
		}
	}
	if got[300] {
		t.Error("another pod's process was included")
	}
	if !engineRuns(root, []int{100, 101, 200}) {
		t.Error("the engine under pause was not seen running")
	}
	if engineRuns(root, []int{100, 101}) {
		t.Error("the placeholder alone was taken for a running engine")
	}
}

// A restored pod's stacks (py-spy's output, the workload's own words) go
// to the tool log, under the pod's record, never under the served
// checkpoint directory.
func TestSaveRestoredStacks_InTheToolLogOnly(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(toollog.Configure(root, "n0"))
	ckpt := t.TempDir()
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "p", UID: "uid-1"}}
	proc := t.TempDir()
	fakeTasks(t, proc, 7, "python")
	fakeTasks(t, proc, 8, "python")
	ref, n := saveRestoredStacks(context.Background(), pod, proc, []int{7, 8},
		func(_ int, w io.Writer) error {
			_, err := io.WriteString(w, "Thread 7: STACKCANARY in train()\n")
			return err
		})
	if ref.IsZero() || n != 2 || ref.Record() != "uid-1" {
		t.Fatalf("ref %v, %d processes", ref, n)
	}
	if b, err := os.ReadFile(toollog.Path(ref)); err != nil || !strings.Contains(string(b), "STACKCANARY") {
		t.Errorf("the stacks are not in the tool log: %q %v", b, err)
	}
	if canaryUnder(t, ckpt, "STACKCANARY") {
		t.Error("a file under the checkpoint directory holds the stacks")
	}
}

// A dump of restoredStacksMax processes with 1 MiB of py-spy output each
// (128 MiB) is bounded while it is collected, not only once it is
// written: what saving it allocates stays far below the dump's size, and
// the log keeps its head and its end within toollog.MaxBytes.
func TestSaveRestoredStacks_BoundedWhileCollected(t *testing.T) {
	t.Cleanup(toollog.Configure(t.TempDir(), "n0"))
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "p", UID: "uid-2"}}
	proc := t.TempDir()
	pids := make([]int, 0, restoredStacksMax)
	for i := range restoredStacksMax {
		fakeTasks(t, proc, 2000+i, "python")
		pids = append(pids, 2000+i)
	}
	dump := bytes.Repeat([]byte("x"), 1<<20)
	copy(dump, "FIRSTDUMP")
	last := bytes.Repeat([]byte("y"), 1<<20)
	copy(last[len(last)-8:], "LASTDUMP")
	spy := func(pid int, w io.Writer) error {
		if pid == pids[len(pids)-1] {
			_, err := w.Write(last)
			return err
		}
		_, err := w.Write(dump)
		return err
	}
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	ref, n := saveRestoredStacks(context.Background(), pod, proc, pids, spy)
	runtime.ReadMemStats(&after)
	if ref.IsZero() || n != restoredStacksMax {
		t.Fatalf("ref %v, %d processes", ref, n)
	}
	const dumpBytes = restoredStacksMax << 20
	if got := after.TotalAlloc - before.TotalAlloc; got > dumpBytes/4 {
		t.Errorf("saving a %d MiB dump allocated %d MiB: not bounded while collected", dumpBytes>>20, got>>20)
	}
	b, err := os.ReadFile(toollog.Path(ref))
	if err != nil {
		t.Fatal(err)
	}
	if len(b) > toollog.MaxBytes+4096 || !bytes.Contains(b, []byte("FIRSTDUMP")) || !bytes.Contains(b, []byte("LASTDUMP")) {
		t.Errorf("the log is %d bytes (cap %d), head kept %v, end kept %v", len(b), toollog.MaxBytes,
			bytes.Contains(b, []byte("FIRSTDUMP")), bytes.Contains(b, []byte("LASTDUMP")))
	}
}

// One py-spy run whose output alone is past the bound (32 MiB, then
// 64 MiB, against toollog.MaxBytes) is bounded while it is collected too:
// the production runner (pySpyDump, the real py-spy's place taken by a
// script) streams the child's stdout and stderr into the capture, never
// buffering the whole output first. What saving it allocates is the
// capture's growth to its bound and the log's write, whatever the
// output's size, and the log keeps its head and its end.
func TestSaveRestoredStacks_OneLargeDumpBoundedWhileCollected(t *testing.T) {
	for _, outBytes := range []int{32 << 20, 64 << 20} {
		t.Cleanup(toollog.Configure(t.TempDir(), "n0"))
		spy := filepath.Join(t.TempDir(), "py-spy")
		script := "#!/bin/sh\nprintf FIRSTDUMP\nhead -c " + strconv.Itoa(outBytes) + " /dev/zero | tr '\\000' x\nprintf LASTDUMP\necho STDERRLINE >&2\n"
		if err := os.WriteFile(spy, []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}
		was := pySpyPath
		pySpyPath = spy
		t.Cleanup(func() { pySpyPath = was })
		pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "p", UID: "uid-3"}}
		proc := t.TempDir()
		fakeTasks(t, proc, 3000, "python")
		ctx := context.Background()
		var before, after runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&before)
		ref, n := saveRestoredStacks(ctx, pod, proc, []int{3000}, func(pid int, w io.Writer) error { return pySpyDump(ctx, pid, w) })
		runtime.ReadMemStats(&after)
		if ref.IsZero() || n != 1 {
			t.Fatalf("%d MiB: ref %v, %d processes", outBytes>>20, ref, n)
		}
		if got := after.TotalAlloc - before.TotalAlloc; got > 4*toollog.MaxBytes {
			t.Errorf("saving one %d MiB py-spy output allocated %d MiB (bound %d MiB): not bounded while collected",
				outBytes>>20, got>>20, 4*toollog.MaxBytes>>20)
		}
		b, err := os.ReadFile(toollog.Path(ref))
		if err != nil {
			t.Fatal(err)
		}
		if len(b) > toollog.MaxBytes+4096 || !bytes.Contains(b, []byte("FIRSTDUMP")) || !bytes.Contains(b, []byte("LASTDUMP")) ||
			!bytes.Contains(b, []byte("STDERRLINE")) {
			t.Errorf("%d MiB: the log is %d bytes (cap %d), head kept %v, end kept %v, stderr kept %v", outBytes>>20, len(b), toollog.MaxBytes,
				bytes.Contains(b, []byte("FIRSTDUMP")), bytes.Contains(b, []byte("LASTDUMP")), bytes.Contains(b, []byte("STDERRLINE")))
		}
	}
}

// A py-spy that leaves a child holding its stdout (the pipe outlives
// py-spy) does not hold the dump past its deadline: once py-spy is killed,
// the wait for its output is cut short (cmd.WaitDelay).
func TestPySpyDump_PipeHeldByAChildDoesNotHoldTheDump(t *testing.T) {
	spy := filepath.Join(t.TempDir(), "py-spy")
	// The child keeps stdout and stderr open for 20 s; py-spy itself
	// waits forever, until it is killed.
	if err := os.WriteFile(spy, []byte("#!/bin/sh\necho started\nsleep 20 &\nexec sleep 3600\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	was := pySpyPath
	pySpyPath = spy
	t.Cleanup(func() { pySpyPath = was })
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	c := toollog.NewCapture(0)
	start := time.Now()
	done := make(chan error, 1)
	go func() { done <- pySpyDump(ctx, 1, c.Err()) }()
	select {
	case err := <-done:
		if took := time.Since(start); took > 12*time.Second || err == nil {
			t.Errorf("pySpyDump returned %v after %v, want an error within the deadline and WaitDelay", err, took)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("pySpyDump still waits for a pipe a child holds, 15 s after a 1 s deadline")
	}
	if !c.Contains([]byte("started")) {
		t.Error("the output before the kill was not kept")
	}
}
