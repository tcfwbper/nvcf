// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/gorilla/mux"
)

func writeSized(t *testing.T, path string, size int64) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(size); err != nil {
		t.Fatal(err)
	}
	_ = f.Close()
}

// Before its first restore, a checkpoint's budget is its CRIU estimate, its
// GPU memory at the reload rate, and the reload's fixed part; after, its
// last whole restore's work with a tenth more; never past the bound.
func TestRestoreSpanBudget(t *testing.T) {
	dir := t.TempDir()
	writeSized(t, filepath.Join(dir, "pages-1.img"), 3<<30)              // 1 s of CRIU at 3 GiB/s
	writeSized(t, filepath.Join(dir, "gpushare", "chunks", "a"), 32<<30) // 2 s of reload at 16 GiB/s
	if got, want := restoreSpanBudget(dir), time.Second+restoreClockSlack+2*time.Second+restoreGPUSlack; got != want {
		t.Errorf("estimate = %s, want %s", got, want)
	}
	if err := recordRestoreSpan(dir, 100*time.Second); err != nil {
		t.Fatal(err)
	}
	if got, want := restoreSpanBudget(dir), 110*time.Second+restoreClockSlack; got != want {
		t.Errorf("recorded = %s, want %s", got, want)
	}
	if err := recordRestoreSpan(dir, time.Hour); err != nil {
		t.Fatal(err)
	}
	if got := restoreSpanBudget(dir); got != restoreClockMax {
		t.Errorf("budget = %s, want the bound %s", got, restoreClockMax)
	}
}

// CRIU's arguments: none without the budget; CRIU's own restore, waited out
// by CRIU; or the whole restore, with every task left stopped.
func TestRestoreClockArgs(t *testing.T) {
	dir := t.TempDir()
	if err := recordRestoreSpan(dir, 80*time.Second); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, restoreClockFile), []byte("4000\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if args, _ := restoreClockArgs(dir, false, true, restoreSpanBudget(dir)); args != nil {
		t.Errorf("without --timens-budget: %v", args)
	}
	args, b := restoreClockArgs(dir, true, false, restoreSpanBudget(dir))
	if b != 5*time.Second+restoreClockSlack || strings.Join(args, " ") != "--timens-budget "+strconv.FormatInt(b.Milliseconds(), 10) {
		t.Errorf("CRIU only: %v %s", args, b)
	}
	args, b = restoreClockArgs(dir, true, true, restoreSpanBudget(dir))
	want := "--timens-budget " + strconv.FormatInt(b.Milliseconds(), 10) + " --leave-stopped --timens-no-wait"
	if b != 88*time.Second+restoreClockSlack || strings.Join(args, " ") != want {
		t.Errorf("through the GPU reload: %v %s, want %q", args, b, want)
	}
}

func TestParseTimensMonotonic(t *testing.T) {
	ns, err := parseTimensMonotonic([]byte(`{"magic":"TIMENS","entries":[{"monotonic":{"tv_sec":1234,"tv_nsec":5},"boottime":{"tv_sec":2000,"tv_nsec":0}}]}`))
	if err != nil || ns != 1234*int64(time.Second)+5 {
		t.Errorf("ns = %d, %v", ns, err)
	}
	for _, bad := range []string{`{"entries":[]}`, `{"entries":[{"boottime":{"tv_sec":1}}]}`,
		`{"entries":[{"monotonic":{"tv_sec":1,"tv_nsec":1000000000}}]}`, `not json`} {
		if _, err := parseTimensMonotonic([]byte(bad)); err == nil {
			t.Errorf("%s: accepted", bad)
		}
	}
}

func TestParseTimensResumePIDs(t *testing.T) {
	if got, err := parseTimensResumePIDs([]byte("1\n609\n7\n")); err != nil || len(got) != 3 || got[1] != 609 {
		t.Errorf("pids = %v, %v", got, err)
	}
	for _, bad := range []string{"1\nx\n", "0\n", "-3\n"} {
		if _, err := parseTimensResumePIDs([]byte(bad)); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
}

// stoppedChild starts a process and stops it, as CRIU leaves a restored
// task.
func stoppedChild(t *testing.T) int {
	t.Helper()
	cmd := exec.CommandContext(t.Context(), "sleep", "60")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill(); _ = cmd.Wait() })
	if err := syscall.Kill(cmd.Process.Pid, syscall.SIGSTOP); err != nil {
		t.Fatal(err)
	}
	waitState(t, cmd.Process.Pid, "T")
	return cmd.Process.Pid
}

func taskState(pid int) string {
	b, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if err != nil {
		return ""
	}
	s := string(b)
	return strings.Fields(s[strings.LastIndexByte(s, ')')+2:])[0]
}

func waitState(t *testing.T, pid int, want string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for taskState(pid) != want {
		if time.Now().After(deadline) {
			t.Fatalf("pid %d in state %q, want %q", pid, taskState(pid), want)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// The listed tasks are resumed, the ones to skip (the GPU processes) are
// left to their resume, and a listed task that is not there fails it.
func TestContinueRestoredTasks(t *testing.T) {
	resume, gpu := stoppedChild(t), stoppedChild(t)
	n, err := continueRestoredTasks("/proc", os.Getpid(), os.Getpid(), []int{resume, gpu}, []int{gpu})
	if err != nil || n != 1 {
		t.Fatalf("resumed %d, %v", n, err)
	}
	waitState(t, resume, "S")
	if s := taskState(gpu); s != "T" {
		t.Errorf("the GPU process was resumed: state %q", s)
	}
	if _, err := continueRestoredTasks("/proc", os.Getpid(), os.Getpid(), []int{1 << 22}, nil); err == nil {
		t.Error("a missing task did not fail the resume")
	}
}

func TestClockThroughGPUSupported(t *testing.T) {
	criu := "--timens-budget MS ...\n  --timens-no-wait ..."
	tool := "--hold-gate: ...\n--clock-at NS: ..."
	if !clockThroughGPUSupported(criu, tool) {
		t.Error("both support it")
	}
	if clockThroughGPUSupported("--timens-budget MS", tool) {
		t.Error("CRIU without --timens-no-wait")
	}
	if clockThroughGPUSupported(criu, "--hold-gate: ...") {
		t.Error("a tool without --clock-at")
	}
}

// The wait a resume reports is its largest "behind"; a pid past the dump
// waited for nothing.
func TestClockWaited(t *testing.T) {
	out := "pid=693 clock 16.250s behind the dump\npid=694 clock 0.001s behind the dump\n" +
		"pid=695 clock 2.000s past the dump\nresumed thawed all pids\n"
	if got := clockWaited(out); got != 16250*time.Millisecond {
		t.Errorf("waited %s, want 16.25s", got)
	}
	if got := clockWaited("pid=7 clock 3.000s past the dump\n"); got != 0 {
		t.Errorf("an overrun waited %s", got)
	}
	if got := clockWaited("resumed\n"); got != 0 {
		t.Errorf("a resume without --clock-at waited %s", got)
	}
}

// Every pid's remap reply is read for its numbers, and nothing else.
func TestRemapReplies(t *testing.T) {
	out := "fabric map: 283 handle(s) in /f/out.694; waiting for /f/in\n" +
		"pid=694 remap /f/in: ok remapped 333 mapping(s), 77 host buffer(s) in 3.10s: host register 2.40s (614400 MiB; prefault 31.2s, waited 0.0s)\n" +
		"pid=695 remap /f/in: ok remapped 333 mapping(s)\n" +
		"pid=694 clock 1.000s behind the dump\nresumed\n"
	got := remapReplies(out)
	if len(got) != 2 || got[0] != (remapReply{"694", "333", "77", "3.10"}) || got[1] != (remapReply{pid: "695", mappings: "333"}) {
		t.Errorf("remap replies %q", got)
	}
	if remapReplies("resumed\n") != nil {
		t.Error("a resume without remap has replies")
	}
}

func TestGPUShareResumeArgsClockAt(t *testing.T) {
	got := strings.Join(gpushareResumeArgs("", "", true, 0, 1234, []int{7}), " ")
	if got != "--hold-gate --clock-at 1234 resume 7" {
		t.Errorf("args %q", got)
	}
}

// CRIU ran in the placeholder's pid namespace and wrote the pids it saw
// there; a tree restored in a nested namespace has other pids in its own.
// The tasks are found by their pid where CRIU ran, the GPU processes left
// out by their pid in their own namespace.
func TestRestoredTasksToResume_NestedNamespace(t *testing.T) {
	base := fakeProc(t, map[int]procEntry{
		5000: {ns: "pid:[111]", nspid: "5000 1"},          // the placeholder (CRIU ran here)
		6001: {ns: "pid:[222]", nspid: "6001 100052 1"},   // restored init
		6002: {ns: "pid:[222]", nspid: "6002 100053 447"}, // a GPU process
		6003: {ns: "pid:[222]", nspid: "6003 100054 448"}, // another task
		7001: {ns: "pid:[333]", nspid: "7001 100052 1"},   // another pod's tree
	})
	got, err := restoredTasksToResume(base, 6001, 5000, []int{100052, 100053, 100054}, []int{447})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[6001] != 100052 || got[6003] != 100054 {
		t.Fatalf("tasks to resume %v, want 6001 and 6003", got)
	}
	// A tree restored in the placeholder's own namespace (a subtree): the
	// same pids on both sides.
	shared := fakeProc(t, map[int]procEntry{
		5000: {ns: "pid:[111]", nspid: "5000 1"},
		5064: {ns: "pid:[111]", nspid: "5064 64"},
		5065: {ns: "pid:[111]", nspid: "5065 65"},
	})
	if got, err := restoredTasksToResume(shared, 5064, 5000, []int{64, 65}, []int{65}); err != nil || len(got) != 1 || got[5064] != 64 {
		t.Fatalf("subtree tasks %v, %v", got, err)
	}
	if _, err := restoredTasksToResume(base, 6001, 5000, []int{100099}, nil); err == nil {
		t.Fatal("a missing task did not fail")
	}
}

// A rank's own budget: its node's last restore of its checkpoint; else
// the learned span, never past the checkpoint's estimate; else the
// estimate; never past the bound.
func TestRankClockInputBudget(t *testing.T) {
	dir := t.TempDir()
	writeSized(t, filepath.Join(dir, "pages-1.img"), 3<<30)
	writeSized(t, filepath.Join(dir, "gpushare", "chunks", "a"), 32<<30)
	estimate := time.Second + restoreClockSlack + 2*time.Second + restoreGPUSlack
	in := restoreClockInputOf(dir)
	if in.SpanKnown || in.EstimateMS != estimate.Milliseconds() {
		t.Fatalf("no restore yet: %+v, want the estimate %s", in, estimate)
	}
	if got := in.budget(noLearnedSpan); got != estimate {
		t.Errorf("no span: %s, want the estimate %s", got, estimate)
	}
	// A learned span, another checkpoint's, only shortens the wait.
	if got := in.budget(100_000); got != estimate {
		t.Errorf("learned span past the estimate: %s, want the estimate %s", got, estimate)
	}
	if got, want := in.budget(10_000), 11*time.Second+restoreClockSlack; got != want {
		t.Errorf("learned span under the estimate: %s, want %s", got, want)
	}
	if err := recordRestoreSpan(dir, 40*time.Second); err != nil {
		t.Fatal(err)
	}
	in = restoreClockInputOf(dir)
	if !in.SpanKnown || in.SpanMS != 40_000 {
		t.Fatalf("after a restore: %+v", in)
	}
	if got, want := in.budget(10_000), 44*time.Second+restoreClockSlack; got != want {
		t.Errorf("own span: %s, want %s (a learned span does not replace it)", got, want)
	}
	if got := (rankClockInput{SpanMS: int64(10 * time.Hour / time.Millisecond), SpanKnown: true, EstimateMS: 1}).budget(noLearnedSpan); got != restoreClockMax {
		t.Errorf("span past the bound: %s", got)
	}
	if got := (rankClockInput{EstimateMS: int64(10 * time.Hour / time.Millisecond)}).budget(noLearnedSpan); got != restoreClockMax {
		t.Errorf("estimate past the bound: %s", got)
	}
}

// glmDisaggRanks are the GPU ranks of an SGLang GLM disaggregated
// instance restored on nodes new to their checkpoints: a decode (CRIU 44
// GB, GPU 629 GB, estimate 115 s) and the prefill (CRIU 755 GB, GPU 479 GB,
// estimate 327 s).
func glmDisaggRanks(t *testing.T) (decode, prefill string) {
	decode, prefill = t.TempDir(), t.TempDir()
	writeSized(t, filepath.Join(decode, "pages-1.img"), 44e9)
	writeSized(t, filepath.Join(decode, "gpushare", "chunks", "a"), 629e9)
	writeSized(t, filepath.Join(prefill, "pages-1.img"), 755e9)
	writeSized(t, filepath.Join(prefill, "gpushare", "chunks", "a"), 479e9)
	return decode, prefill
}

// Every GPU rank of a group restore takes one budget, the largest of the
// ranks' own. With the learned span 154292 ms bounded by each rank's own
// estimate, the decodes of an SGLang GLM disaggregated instance got 1m55s
// and its prefill 2m55s: the decodes resumed a minute before the prefill,
// held with their network locked past the engines' 60 s etcd lease, and
// exited before the unlock. With no learned span, each rank's own estimate
// split them the same way.
func TestGroupClockBudget_OneBudgetForRanksOfDifferentSizes(t *testing.T) {
	decode, prefill := glmDisaggRanks(t)
	dec, pre := restoreClockInputOf(decode), restoreClockInputOf(prefill)
	if got := dec.budget(noLearnedSpan).Round(time.Second); got != 115*time.Second {
		t.Fatalf("decode estimate %s, want the logged 1m55s", got)
	}
	if got := pre.budget(noLearnedSpan).Round(time.Second); got != 327*time.Second {
		t.Fatalf("prefill estimate %s, want the logged 5m27s", got)
	}
	ranks := []rankClockInput{dec, dec, dec, dec, pre}
	for _, c := range []struct {
		name    string
		learned int64
		want    time.Duration
	}{
		// The learned span's budget, 2m55s, under the prefill's estimate.
		{"learned span", 154292, spanBudget(154292)},
		// The prefill's estimate.
		{"no learned span", noLearnedSpan, pre.budget(noLearnedSpan)},
	} {
		got, err := groupClockBudget(ranks, c.learned)
		if err != nil || got != c.want {
			t.Errorf("%s: group budget %s, want %s", c.name, got, c.want)
		}
		for k, in := range ranks {
			if own := in.budget(c.learned); own > got {
				t.Errorf("%s: rank %d's own budget %s is past the group's %s", c.name, k, own, got)
			}
		}
	}
	// A rank with its own span longer than the learned one, or the
	// estimates, sets the budget; the bound caps it.
	known := rankClockInput{SpanMS: 400_000, SpanKnown: true, EstimateMS: 60_000}
	if got, _ := groupClockBudget([]rankClockInput{dec, known, pre}, 154292); got != spanBudget(400_000) {
		t.Errorf("a rank's own long span: %s, want %s", got, spanBudget(400_000))
	}
	if got, _ := groupClockBudget([]rankClockInput{{SpanMS: int64(time.Hour / time.Millisecond), SpanKnown: true, EstimateMS: 1}}, noLearnedSpan); got != restoreClockMax {
		t.Errorf("past the bound: %s", got)
	}
	if got, err := groupClockBudget(nil, noLearnedSpan); got != 0 || err != nil {
		t.Errorf("no rank: %s", got)
	}
}

// A GPU rank of a group restore takes the driver's budget as given,
// whatever its own node knows, and refuses to restore without one; a
// restore on its own takes its node's.
func TestRankClockBudget(t *testing.T) {
	a := &Agent{}
	decode, prefill := glmDisaggRanks(t)
	log := quietFabricLog()
	for _, dir := range []string{decode, prefill} {
		got, err := a.rankClockBudget(t.Context(), dir, &CheckpointMetadata{}, restoreV2Group{Session: "s", ClockBudget: 174721 * time.Millisecond}, true, log)
		if err != nil || got != 174721*time.Millisecond {
			t.Errorf("%s: %s %v, want the group's 2m54.721s", dir, got, err)
		}
		if _, err := a.rankClockBudget(t.Context(), dir, &CheckpointMetadata{}, restoreV2Group{Session: "s"}, true, log); !errors.Is(err, errNoGroupClockBudget) {
			t.Errorf("%s: a group rank without the group's budget: %v, want refused", dir, err)
		}
		got, err = a.rankClockBudget(t.Context(), dir, &CheckpointMetadata{}, restoreV2Group{}, true, log)
		if err != nil || got != restoreSpanBudget(dir) {
			t.Errorf("%s: on its own: %s %v, want its own %s", dir, got, err, restoreSpanBudget(dir))
		}
	}
	if got, _ := a.rankClockBudget(t.Context(), decode, nil, restoreV2Group{Session: "s", ClockBudget: time.Hour}, true, log); got != restoreClockMax {
		t.Errorf("a group budget past the bound: %s", got)
	}
}

// The node's answer to the driver: its span and estimate of a checkpoint
// it holds; not found for one it does not (a bad id:
// TestRestoreClockInputHandler_BadID); and the driver refuses an answer it
// cannot budget with.
func TestRestoreClockInputEndpoint(t *testing.T) {
	root := t.TempDir()
	a := &Agent{config: Config{CheckpointDir: root}}
	writeSized(t, filepath.Join(root, "c0", "pages-1.img"), 3<<30)
	if err := recordRestoreSpan(filepath.Join(root, "c0"), 40*time.Second); err != nil {
		t.Fatal(err)
	}
	r := mux.NewRouter()
	r.HandleFunc("/v1/checkpoints/{id}/restore-clock", a.restoreClockInputHandler).Methods("GET")
	r.HandleFunc("/bad/v1/checkpoints/{id}/restore-clock", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"spanMs":0,"spanKnown":false,"estimateMs":0}`))
	})
	srv := httptest.NewServer(r)
	defer srv.Close()
	in, err := fetchRestoreClockInput(t.Context(), srv.Client(), srv.URL, "c0")
	if err != nil || in != restoreClockInputOf(filepath.Join(root, "c0")) || !in.SpanKnown || in.SpanMS != 40_000 {
		t.Errorf("c0: %+v %v", in, err)
	}
	if _, err := fetchRestoreClockInput(t.Context(), srv.Client(), srv.URL, "missing"); err == nil || !strings.Contains(err.Error(), "404") {
		t.Errorf("missing checkpoint: %v", err)
	}
	if _, err := fetchRestoreClockInput(t.Context(), srv.Client(), srv.URL+"/bad", "c0"); err == nil {
		t.Errorf("an input without an estimate accepted")
	}
}
