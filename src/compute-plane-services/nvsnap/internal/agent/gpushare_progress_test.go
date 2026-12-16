// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"testing/iotest"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

func withNoProgress(t *testing.T, d time.Duration) {
	t.Helper()
	orig := gpushareNoProgress
	t.Cleanup(func() { gpushareNoProgress = orig })
	gpushareNoProgress = d
}

// A run that prints and then goes silent is stopped as stalled, well before
// its deadline, with its whole process group (what it forked too).
func TestRunToolStopsASilentRun(t *testing.T) {
	withNoProgress(t, 400*time.Millisecond)
	pidFile := filepath.Join(t.TempDir(), "child")
	// The pid file is the shell's $1, not part of the command text.
	cmd := exec.CommandContext(context.Background(), "sh", "-c", `echo started; sleep 60 & echo $! > "$1"; wait`, "sh", pidFile) //nolint:gosec // test: the pid file path from t.TempDir is the shell's $1
	start := time.Now()
	out, err := runTool(t.Context(), cmd, []string{"resume", "1"})
	took := time.Since(start)
	if !errors.Is(err, errToolStalled) || report.CodeOf(err, codeInternal) != codeToolStalled {
		t.Fatalf("err = %v, want a stall", err)
	}
	if took > 5*time.Second {
		t.Fatalf("stopped after %s, want about the 400ms limit", took)
	}
	if !strings.Contains(out, "started") {
		t.Errorf("output %q lost", out)
	}
	b, rerr := os.ReadFile(pidFile)
	if rerr != nil {
		t.Fatal(rerr)
	}
	pid, _ := strconv.Atoi(strings.TrimSpace(string(b)))
	if !stoppedWithin(pid, 2*time.Second) {
		_ = syscall.Kill(pid, syscall.SIGKILL)
		t.Fatalf("the run's child %d survived: the group was not killed", pid)
	}
}

// stoppedWithin reports whether pid ends within d: gone, or a zombie its
// new parent has not reaped yet (a container's pid 1 may never reap it).
func stoppedWithin(pid int, d time.Duration) bool {
	deadline := time.Now().Add(d)
	for {
		b, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
		if err != nil {
			return true // gone
		}
		// The state follows the parenthesised command name.
		if i := strings.LastIndexByte(string(b), ')'); i >= 0 && i+2 < len(b) && b[i+2] == 'Z' {
			return true
		}
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// A run that keeps printing runs past the limit to its end.
func TestRunToolLetsAProgressingRunFinish(t *testing.T) {
	withNoProgress(t, 400*time.Millisecond)
	cmd := exec.CommandContext(context.Background(), "sh", "-c", "for i in 1 2 3 4 5 6 7 8 9 10; do echo step $i; sleep 0.15; done")
	out, err := runTool(t.Context(), cmd, []string{"resume", "1"})
	if err != nil {
		t.Fatalf("a run printing every 150ms was stopped: %v", err)
	}
	if !strings.Contains(out, "step 10") {
		t.Fatalf("output %q, want all ten steps", out)
	}
}

// Output on stderr counts as progress too, and a run's own failure is
// reported as before, with its code; the output is in the tool log.
func TestRunToolStderrIsProgressAndFailuresPassThrough(t *testing.T) {
	withNoProgress(t, 400*time.Millisecond)
	cmd := exec.CommandContext(context.Background(), "sh", "-c", "for i in 1 2 3 4 5 6; do echo tick >&2; sleep 0.15; done; echo 'pid=7 restore=CUDA_ERROR_INVALID_VALUE' >&2; exit 3")
	_, err := runTool(t.Context(), cmd, []string{"resume", "7"})
	if err == nil || errors.Is(err, errToolStalled) {
		t.Fatalf("err = %v, want the run's own failure, not a stall", err)
	}
	var te *toolError
	if !errors.As(err, &te) || te.Exit != 3 || strings.Contains(err.Error(), "CUDA_ERROR_INVALID_VALUE") {
		t.Fatalf("err = %v, want exit 3 and not the tool's text", err)
	}
}

// A wrapper can exit before its last child closes the output pipes.
// The stall is diagnostic. The tool's status still decides whether the
// source can be left alone.
func TestRunToolStallKeepsSuspendResult(t *testing.T) {
	withNoProgress(t, 400*time.Millisecond)
	for _, tc := range []struct {
		name    string
		line    string
		code    int
		replace bool
	}{
		{"missing", "", 30, true},
		{"unknown", `nvsnap-result v1 {"verb":"suspend","outcome":"failed","source":"unknown","class":"holder"}`, 30, true},
		{"resumed", `nvsnap-result v1 {"verb":"suspend","outcome":"failed","source":"resumed","class":"lock"}`, 20, false},
		{"refused while suspended", `nvsnap-result v1 {"verb":"suspend","outcome":"refused","source":"suspended","class":"already-suspended"}`, 10, true},
		{"malformed success", "nvsnap-result v1 {", 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cmd := exec.CommandContext(t.Context(), "sh", "-c", `printf '%s\n' "$1" >&2; sleep 5 & exit "$2"`, //nolint:gosec // fixed script and test inputs
				"tool", tc.line, strconv.Itoa(tc.code))
			_, err := runTool(t.Context(), cmd, []string{"suspend", "7"})
			if !errors.Is(err, errToolStalled) || cmd.ProcessState == nil || cmd.ProcessState.ExitCode() != tc.code {
				t.Fatalf("want a stalled wait with exit %d, got %v (%v)", tc.code, err, cmd.ProcessState)
			}
			if got := sourceMustBeReplaced(suspendFailure(err)); got != tc.replace {
				t.Errorf("replace = %t, want %t after stalled wait", got, tc.replace)
			}
		})
	}
}

// A status on stdout is never the final stderr verdict. An incomplete
// last line must not masquerade as one either.
func TestRunToolSuspendStatusBoundary(t *testing.T) {
	const resumed = `nvsnap-result v1 {"verb":"suspend","outcome":"failed","source":"resumed","class":"lock"}`
	const other = `nvsnap-result v1 {"verb":"resume","outcome":"failed","source":"resumed","class":"lock"}`
	for _, tc := range []struct {
		name           string
		stdout, stderr string
		code           int
		replace        bool
	}{
		{"stdout only", resumed, "", 20, true},
		{"wrong verb", "", other, 20, true},
		{"wrong exit", "", resumed, 30, true},
		{"lost refusal", "", "", 10, true},
		{"truncated line", "", strings.Repeat(" ", 64<<10) + resumed, 20, true},
		{"intact final line", "", strings.Repeat("x", 64<<10) + "\n" + resumed, 20, false},
		{"old tool", "", "rolled back\n", 1, false},
		{"old rollback failed", "", suspendRollbackFailed, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cmd := exec.CommandContext(t.Context(), "sh", "-c", `printf '%s' "$1"; printf '%s' "$2" >&2; exit "$3"`, //nolint:gosec // fixed script and test inputs
				"tool", tc.stdout, tc.stderr, strconv.Itoa(tc.code))
			out, err := runTool(t.Context(), cmd, []string{"suspend", "7"})
			var ee *exec.ExitError
			if out != tc.stdout || !errors.As(err, &ee) || ee.ExitCode() != tc.code {
				t.Fatalf("unexpected tool run with exit %d, got %v", tc.code, err)
			}
			if got := sourceMustBeReplaced(suspendFailure(err)); got != tc.replace {
				t.Errorf("replace = %t, want %t", got, tc.replace)
			}
		})
	}
}

// A pipe failure after Start can hide a successful suspend. Inject the
// error through a copy goroutine so Wait reports it without a 10 s sleep.
func TestRunToolSuspendWaitError(t *testing.T) {
	for _, line := range []string{"", `nvsnap-result v1 {"verb":"suspend","outcome":"failed","source":"resumed","class":"lock"}`} {
		cmd := exec.CommandContext(t.Context(), "sh", "-c", `printf '%s' "$1" >&2; exit 0`, "tool", line) //nolint:gosec // fixed script and test inputs
		cmd.Stdin = iotest.ErrReader(exec.ErrWaitDelay)
		_, err := runTool(t.Context(), cmd, []string{"suspend", "7"})
		if !errors.Is(err, exec.ErrWaitDelay) || cmd.ProcessState == nil || !cmd.ProcessState.Success() {
			t.Fatalf("want a pipe error after exit 0, got %v (%v)", err, cmd.ProcessState)
		}
		var te *toolError
		if !errors.As(err, &te) || te.Exit != 0 || te.Code.String() != "TOOL_RESULT_UNKNOWN" {
			t.Errorf("want a failed wait after exit 0, got %v", err)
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
