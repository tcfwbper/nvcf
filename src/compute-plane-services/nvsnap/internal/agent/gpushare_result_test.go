// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"os/exec"
	"strconv"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/sirupsen/logrus"
)

// runFakeTool runs a stand-in for nvsnap-gpu-suspend suspend through
// runTool: it prints stderr and exits with code.
func runFakeTool(t *testing.T, stderr string, code int) (string, error) {
	t.Helper()
	return runFakeToolArgs(t, []string{"suspend", "7"}, stderr, code)
}

// runFakeToolArgs is runFakeTool for a run of the tool with args.
func runFakeToolArgs(t *testing.T, args []string, stderr string, code int) (string, error) {
	t.Helper()
	cmd := exec.CommandContext(t.Context(), "sh", "-c", `printf '%s' "$1" >&2; exit "$2"`, //nolint:gosec // a fixed script of this test
		"tool", stderr, strconv.Itoa(code))
	return runTool(t.Context(), cmd, args)
}

// resultLine is a v1 result line with the given fields.
func resultLine(outcome, source, class string) string {
	return `nvsnap-result v1 {"verb":"suspend","outcome":"` + outcome + `","source":"` + source + `","class":"` + class + `"}` + "\n"
}

// suspendLeftSource is what the agent concludes from a suspend's run: did
// it succeed, and must the source be replaced.
func suspendLeftSource(t *testing.T, stderr string, code int) (ok, replace bool, err error) {
	t.Helper()
	_, err = runFakeTool(t, stderr, code)
	if err == nil {
		return true, false, nil
	}
	err = suspendFailure(err)
	return false, errors.Is(err, errSourceLeftSuspended), err
}

// Agent N with tool N: each outcome of the line decides what the agent
// does with the source, whatever the text says.
func TestToolResult_Outcomes(t *testing.T) {
	cases := []struct {
		name        string
		line        string
		code        int
		ok, replace bool
		text        string
	}{
		{"ok", resultLine("ok", "suspended", "none"), 0, true, false, "suspended; holder pid=9\n"},
		{"refused", resultLine("refused", "resumed", "memory"), 10, false, false, "refused: the checkpoint would copy ...\n"},
		{"failed, source resumed", resultLine("failed", "resumed", "lock"), 20, false, false, "suspend failed; rolled back, the workload runs as before\n"},
		{"failed, source suspended", resultLine("failed", "suspended", "rollback"), 30, false, true, "the workload may be stuck\n"},
		{"failed, source unknown", resultLine("failed", "unknown", "holder"), 30, false, true, "holder timed out\n"},
		{"failed, source locked", resultLine("failed", "locked", "lock"), 30, false, true, "\n"},
		{"refused, source exited", resultLine("refused", "exited", "cuda"), 10, false, true, "cannot read /proc/7/maps\n"},
		{"refused, source already suspended", resultLine("refused", "suspended", "already-suspended"), 10, false, true, "pid=7 already suspended\n"},
		// The line wins over the text an older agent reads.
		{"line resumed, text says the rollback failed", resultLine("failed", "resumed", "lock"), 20, false, false, suspendRollbackFailed + "\n"},
	}
	for _, c := range cases {
		ok, replace, err := suspendLeftSource(t, c.text+c.line, c.code)
		if ok != c.ok || replace != c.replace {
			t.Errorf("%s: ok=%v replace=%v (%v), want ok=%v replace=%v", c.name, ok, replace, err, c.ok, c.replace)
		}
	}
}

// Agent N with tool N−1 (no line): today's text decides, and exit 1 is
// a failure.
func TestToolResult_TextFallback(t *testing.T) {
	cases := []struct {
		name        string
		stderr      string
		code        int
		ok, replace bool
	}{
		{"ok", "", 0, true, false},
		{"rolled back", "suspend failed; rolled back, the workload runs as before\n", 1, false, false},
		{"rollback failed", suspendRollbackFailed + ": the workload may be stuck\n", 1, false, true},
	}
	for _, c := range cases {
		ok, replace, err := suspendLeftSource(t, c.stderr, c.code)
		if ok != c.ok || replace != c.replace {
			t.Errorf("%s: ok=%v replace=%v (%v), want ok=%v replace=%v", c.name, ok, replace, err, c.ok, c.replace)
		}
	}
}

// Agent N with tool N+1: fields added to v1, and a class it does not
// know, are read as v1.
func TestToolResult_NewerTool(t *testing.T) {
	newer := func(outcome, source string) string {
		return `nvsnap-result v1 {"verb":"suspend","outcome":"` + outcome + `","source":"` + source +
			`","class":"a-class-added-later","detail":{"pids":[7]}}` + "\n"
	}
	if ok, _, err := suspendLeftSource(t, newer("ok", "suspended"), 0); !ok {
		t.Errorf("ok from a newer tool: %v", err)
	}
	if ok, replace, err := suspendLeftSource(t, suspendRollbackFailed+"\n"+newer("failed", "resumed"), 20); ok || replace {
		t.Errorf("failed, resumed from a newer tool: ok=%v replace=%v (%v)", ok, replace, err)
	}
	if ok, replace, err := suspendLeftSource(t, newer("failed", "suspended"), 30); ok || !replace {
		t.Errorf("failed, suspended from a newer tool: ok=%v replace=%v (%v)", ok, replace, err)
	}
}

// A line the agent cannot read, or one that disagrees with the exit
// status, leaves the source's state unknown: never a success, and the
// source is replaced rather than resumed.
func TestToolResult_Malformed(t *testing.T) {
	cases := []struct {
		name   string
		stderr string
		code   int
	}{
		{"not JSON", "nvsnap-result v1 {outcome: ok}\n", 0},
		{"truncated", `nvsnap-result v1 {"verb":"suspend","outcome":"ok"` + "\n", 0},
		{"no version", `nvsnap-result {"verb":"suspend","outcome":"ok","source":"suspended","class":"none"}` + "\n", 0},
		{"a version this agent does not know", `nvsnap-result v2 {"verb":"suspend","outcome":"ok","source":"suspended","class":"none"}` + "\n", 0},
		{"unknown outcome", resultLine("maybe", "suspended", "none"), 0},
		{"unknown source", resultLine("ok", "somewhere", "none"), 0},
		{"no source", `nvsnap-result v1 {"verb":"suspend","outcome":"ok","class":"none"}` + "\n", 0},
		{"no class, failed with source resumed", `nvsnap-result v1 {"verb":"suspend","outcome":"failed","source":"resumed","exit":20}` + "\n", 20},
		{"ok with a failing exit status", resultLine("ok", "suspended", "none"), 1},
		{"failed with exit status 0", resultLine("failed", "resumed", "lock"), 0},
		{"source suspended with the resumed status", resultLine("failed", "suspended", "rollback"), 20},
		{"malformed, with the rolled-back text", "suspend failed; rolled back, the workload runs as before\nnvsnap-result v1 garbage\n", 1},
		{"empty", "nvsnap-result \n", 1},
	}
	for _, c := range cases {
		ok, replace, err := suspendLeftSource(t, c.stderr, c.code)
		if ok || !replace {
			t.Errorf("%s: ok=%v replace=%v (%v), want a failure that replaces the source", c.name, ok, replace, err)
		}
	}
}

// An exit status only the result line's tool uses (10, 20, 30) with no
// line is not a tool that predates the line: the line was lost, so the
// source's state is unknown, whatever the text says.
func TestToolResult_LineStatusWithoutALine(t *testing.T) {
	for _, code := range []int{10, 20, 30} {
		for _, text := range []string{"", "suspend failed; rolled back, the workload runs as before\n"} {
			ok, replace, err := suspendLeftSource(t, text, code)
			if ok || !replace {
				t.Errorf("exit %d, text %q: ok=%v replace=%v (%v), want a failure that replaces the source", code, text, ok, replace, err)
			}
		}
	}
}

// verbLine is a v1 result line of verb.
func verbLine(verb, outcome, source string) string {
	return `nvsnap-result v1 {"verb":"` + verb + `","outcome":"` + outcome + `","source":"` + source + `","class":"none"}` + "\n"
}

// A success reports its verb's end state: a suspend that says it left the
// source running, or a resume that says it left it suspended, is a line the
// agent cannot trust.
func TestToolResult_OKSourceFollowsTheVerb(t *testing.T) {
	bad := []string{
		verbLine("suspend", "ok", "resumed"),
		verbLine("suspend", "ok", "locked"),
		verbLine("stop", "ok", "resumed"),
		verbLine("full-save", "ok", "resumed"),
		verbLine("checkpoint", "ok", "resumed"),
		verbLine("lock", "ok", "resumed"),
		verbLine("restore", "ok", "suspended"),
		verbLine("resume", "ok", "suspended"),
		verbLine("unlock", "ok", "locked"),
		verbLine("full-restore", "ok", "unknown"),
		verbLine("mx-resume", "ok", "exited"),
		// Review of #3985 (P3): every verb the agent runs is checked.
		verbLine("open", "ok", "suspended"),
		verbLine("mx-pause", "ok", "suspended"),
		verbLine("nixl-pause", "ok", "locked"),
		verbLine("nixl-resume", "ok", "suspended"),
		verbLine("gpus", "ok", "unknown"),
		verbLine("cache-prefetch", "ok", "suspended"),
		verbLine("cache-gc", "ok", "locked"),
		verbLine("checkpoint", "ok", "locked"),
	}
	for _, line := range bad {
		if _, st, why := checkToolResult(line, nil); st != resultMalformed {
			t.Errorf("%q: state %v (%s), want malformed", line, st, why)
		}
	}
	good := []string{
		verbLine("suspend", "ok", "suspended"),
		verbLine("stop", "ok", "suspended"),
		verbLine("lock", "ok", "locked"),
		verbLine("restore", "ok", "locked"),
		verbLine("resume", "ok", "resumed"),
		verbLine("unlock", "ok", "resumed"),
		// state reports what it saw.
		verbLine("state", "ok", "suspended"),
		verbLine("state", "ok", "locked"),
		// A verb this agent does not know (a newer tool's) is not checked.
		verbLine("a-verb-added-later", "ok", "suspended"),
	}
	for _, line := range good {
		if _, st, why := checkToolResult(line, nil); st != resultValid {
			t.Errorf("%q: state %v (%s), want valid", line, st, why)
		}
	}
	// A failure may leave any source: the check is on successes only.
	if _, st, why := checkToolResult(verbLine("suspend", "failed", "resumed"), exitErr(t, 20)); st != resultValid {
		t.Errorf("suspend failed/resumed: state %v (%s), want valid", st, why)
	}
	// And the agent never reads a suspend's ok/resumed as a success.
	if ok, replace, err := suspendLeftSource(t, verbLine("suspend", "ok", "resumed"), 0); ok || !replace {
		t.Errorf("suspend ok/resumed: ok=%v replace=%v (%v), want a failure that replaces the source", ok, replace, err)
	}
}

// Review of #3985 (P3): the line must be the run's own verb. A line of
// another verb (a wrapper's, a copied log's) says nothing about this run.
func TestToolResult_LineOfAnotherVerbIsNotTrusted(t *testing.T) {
	for _, c := range []struct {
		args  []string
		line  string
		code  int
		trust bool
	}{
		{[]string{"resume", "7"}, verbLine("suspend", "ok", "suspended"), 0, false},
		{[]string{"--timeout-ms", "5", "--hold-gate", "resume", "7"}, verbLine("open", "ok", "resumed"), 0, false},
		{[]string{"--timeout-ms", "5", "--hold-gate", "resume", "7"}, verbLine("resume", "ok", "resumed"), 0, true},
		{[]string{"stop", "7"}, verbLine("resume", "failed", "resumed"), 20, false},
		{[]string{"stop", "7"}, verbLine("stop", "failed", "suspended"), 30, true},
		// An unknown option ends the options: the tool's verb is then "".
		{[]string{"--frob", "x", "resume", "7"}, verbLine("", "refused", "resumed"), 10, true},
		{[]string{"--frob", "x", "resume", "7"}, verbLine("resume", "refused", "suspended"), 10, false},
		// state is a verb the agent knows, though no success source is fixed for it.
		{[]string{"state", "7"}, verbLine("state", "ok", "suspended"), 0, true},
		{[]string{"state", "7"}, verbLine("resume", "ok", "resumed"), 0, false},
	} {
		_, err := runFakeToolArgs(t, c.args, c.line, c.code)
		var te *toolError
		trusted := err == nil || errors.As(err, &te) && te.resultState == resultValid
		if trusted != c.trust {
			t.Errorf("args %v, line %q: trusted=%v (%v), want %v", c.args, c.line, trusted, err, c.trust)
		}
	}
}

// exitErr is the error of a run that exited with code.
func exitErr(t *testing.T, code int) error {
	t.Helper()
	err := exec.CommandContext(t.Context(), "sh", "-c", "exit "+strconv.Itoa(code)).Run() //nolint:gosec // a fixed script of this test
	if err == nil {
		t.Fatalf("exit %d: no error", code)
	}
	return err
}

// The last result line is the tool's: an earlier one (e.g. a log the tool
// copied) does not count.
func TestToolResult_LastLineCounts(t *testing.T) {
	stderr := resultLine("ok", "suspended", "none") + "more output\n" + resultLine("failed", "suspended", "rollback")
	if ok, replace, err := suspendLeftSource(t, stderr, 30); ok || !replace {
		t.Errorf("ok=%v replace=%v (%v), want the last line's failed/suspended", ok, replace, err)
	}
}

// The result line is not a failure line of its own in the error's summary.
func TestToolFailures_SkipsTheResultLine(t *testing.T) {
	out := "suspend failed; rolled back, the workload runs as before\n" + resultLine("failed", "resumed", "lock")
	if got := toolErrorOf(t.Context(), suspendArgs, exitError(t), out).Error(); strings.Contains(got, "nvsnap-result") {
		t.Errorf("error = %q, lists the result line", got)
	}
}

// gpushareSuspend itself reads the result line: a suspend whose tool says
// it left the source suspended is reported for replacement, one that says
// the source runs is not, whatever the text says.
func TestGPUShareSuspendReadsTheResultLine(t *testing.T) {
	log := logrus.NewEntry(logrus.New())
	for _, c := range []struct {
		name    string
		stderr  string
		code    int
		replace bool
	}{
		{"source suspended", "the workload may be stuck\n" + resultLine("failed", "suspended", "rollback"), 30, true},
		{"source resumed, text says the rollback failed", suspendRollbackFailed + "\n" + resultLine("failed", "resumed", "lock"), 20, false},
		{"malformed line", "nvsnap-result v1 {\n", 1, true},
	} {
		_, toolErr := runFakeTool(t, c.stderr, c.code)
		stubTool(t, func(_ context.Context, args []string) (string, error) {
			if args[0] == "gpus" {
				return "GPU-1\n", nil
			}
			return "", toolErr
		})
		_, suspended, err := gpushareSuspend(t.Context(), 1, []int{7}, "", 0, log)
		if suspended || err == nil || sourceMustBeReplaced(err) != c.replace {
			t.Errorf("%s: suspended=%v replace=%v (%v), want replace=%v", c.name, suspended, sourceMustBeReplaced(err), err, c.replace)
		}
	}
}

// A pipe failure after Start can hide a successful suspend. Inject the
// error through a copy goroutine so Wait reports it without a 10 s sleep.
func TestToolResult_FailedWait(t *testing.T) {
	for _, line := range []string{"", `nvsnap-result v1 {"verb":"suspend","outcome":"failed","source":"resumed","class":"lock"}`} {
		cmd := exec.CommandContext(t.Context(), "sh", "-c", `printf '%s' "$1" >&2; exit 0`, "tool", line) //nolint:gosec // fixed script and test inputs
		cmd.Stdin = iotest.ErrReader(exec.ErrWaitDelay)
		_, err := runTool(t.Context(), cmd, []string{"suspend", "7"})
		if !errors.Is(err, exec.ErrWaitDelay) || cmd.ProcessState == nil || !cmd.ProcessState.Success() {
			t.Fatalf("want a pipe error after exit 0, got %v (%v)", err, cmd.ProcessState)
		}
		if !sourceMustBeReplaced(suspendFailure(err)) {
			t.Errorf("unverified source spared after a wait failure with stderr %q", line)
		}
	}
	cmd := exec.CommandContext(t.Context(), "./missing")
	cmd.Dir = t.TempDir()
	_, err := runTool(t.Context(), cmd, []string{"suspend", "7"})
	if err == nil || cmd.Process != nil || sourceMustBeReplaced(suspendFailure(err)) {
		t.Fatalf("a tool that never started cannot suspend the source, got %v", err)
	}
}
