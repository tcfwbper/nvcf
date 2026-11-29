// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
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
	out, err := runTool(cmd, []string{"resume", "1"})
	took := time.Since(start)
	if err == nil || !strings.Contains(err.Error(), "printed nothing for 400ms: stalled") {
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
	out, err := runTool(cmd, []string{"resume", "1"})
	if err != nil {
		t.Fatalf("a run printing every 150ms was stopped: %v", err)
	}
	if !strings.Contains(out, "step 10") {
		t.Fatalf("output %q, want all ten steps", out)
	}
}

// Output on stderr counts as progress too, and a run's own failure is
// reported as before, with its output.
func TestRunToolStderrIsProgressAndFailuresPassThrough(t *testing.T) {
	withNoProgress(t, 400*time.Millisecond)
	cmd := exec.CommandContext(context.Background(), "sh", "-c", "for i in 1 2 3 4 5 6; do echo tick >&2; sleep 0.15; done; echo 'pid=7 restore=CUDA_ERROR_INVALID_VALUE' >&2; exit 3")
	_, err := runTool(cmd, []string{"resume", "7"})
	if err == nil || strings.Contains(err.Error(), "stalled") {
		t.Fatalf("err = %v, want the run's own failure, not a stall", err)
	}
	if !strings.Contains(err.Error(), "CUDA_ERROR_INVALID_VALUE") {
		t.Fatalf("err = %v, want the tool's explanation", err)
	}
}
