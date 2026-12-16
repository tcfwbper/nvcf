// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// exitError is a real *exec.ExitError (status 1).
func exitError(t *testing.T) error {
	t.Helper()
	err := exec.CommandContext(t.Context(), "sh", "-c", "exit 1").Run()
	var ee *exec.ExitError
	if !errors.As(err, &ee) {
		t.Fatalf("no exit error: %v", err)
	}
	return err
}

// quiesceNeverDrained is the shape of a 2-node rank's suspend that timed
// out on its quiesce: every 250 ms the first pid quiesced, the second was
// busy, and all were resumed (as recorded on a production cluster).
func quiesceNeverDrained(attempts int) string {
	var b strings.Builder
	for i := 0; i < attempts; i++ {
		b.WriteString("pid=1150 quiesce: ok quiesced\npid=1152 quiesce: err busy (GPU work did not drain)\n")
		for _, p := range []string{"1150", "1152", "1154", "1156"} {
			b.WriteString("pid=" + p + " resume: ok resumed (0 multicast bind(s), 0 multicast mapping(s))\n")
		}
	}
	return b.String()
}

var suspendArgs = []string{"--timeout-ms", "120000", "--store", "/nvsnap-gpushare", "--ckpt-dir", "/nvsnap-gpushare",
	"--fabric-map", "/nvsnap-gpushare/.fabric-s1", "suspend", "1", "934", "1150", "1152", "1154", "1156"}

// toolErrorOf is the toolError of a run of the GPU tool with args that
// ended with err, having printed out (on stderr), as runTool makes it:
// the output goes to the tool log of ctx's record.
func toolErrorOf(ctx context.Context, args []string, err error, out string) *toolError {
	c := toollog.NewCapture(toolOutputMax)
	_, _ = c.Err().Write([]byte(out))
	return toolFailed(ctx, gpushareToolName, toolVerb(args), err, c)
}

// toolLogCtx configures the tool log under a temp dir for the test and
// returns a context of record rec.
func toolLogCtx(t *testing.T, rec string) (context.Context, string) {
	t.Helper()
	dir := t.TempDir()
	t.Cleanup(toollog.Configure(dir, "n0"))
	return toollog.WithRecord(t.Context(), rec), dir
}

// TestToolError_CodeNotOutput: a failed run's error is its Code, its exit
// and where the output is; the output itself is only in the tool log. The
// busy pid's line is the Code a group record keeps, where the command line
// and the last lines (all "resume: ok") used to fill it.
func TestToolError_CodeNotOutput(t *testing.T) {
	ctx, _ := toolLogCtx(t, "ckpt-1")
	out := quiesceNeverDrained(480)
	err := toolErrorOf(ctx, suspendArgs, exitError(t), out)
	msg := err.Error()
	if !strings.HasPrefix(msg, "nvsnap-gpu-suspend suspend failed: GPUSHARE_BUSY exit=1 log=n0/ckpt-1/suspend.") {
		t.Fatalf("error %q, want the tool, the step, the code, the exit and the log", msg)
	}
	if strings.Contains(msg, "pid=") || strings.Contains(msg, "--store") {
		t.Errorf("the error quotes the output or the command: %q", msg)
	}
	if report.CodeOf(err, codeInternal) != sig("GPUSHARE_BUSY") {
		t.Errorf("code %v", report.CodeOf(err, codeInternal))
	}
	f := memberFailure(report.NamespacedName("ns", "rank-0"), report.FailureOf(fmt.Errorf("checkpoint failed: %w", err), codeCheckpointFailed))
	if !strings.Contains(f.String(), "GPUSHARE_BUSY") || strings.Contains(f.String(), "pid=") {
		t.Errorf("a group record of the member's error: %q", f)
	}
	b, rerr := os.ReadFile(toollog.Path(err.LogRef))
	if rerr != nil || string(b) != out {
		t.Errorf("the tool log holds %d of %d bytes: %v", len(b), len(out), rerr)
	}
	var ee *exec.ExitError
	if !errors.As(err, &ee) {
		t.Error("the exit error is not reachable through the tool error")
	}
}

func TestToolVerb(t *testing.T) {
	for want, args := range map[string][]string{
		"suspend": suspendArgs,
		"resume":  {"--hold-gate", "--clock-at", "7", "--gpu-map", "/g", "resume", "1", "2"},
		"gpus":    {"gpus"},
		"":        {"--timeout-ms", "5"},
	} {
		if got := toolVerb(args); got != want {
			t.Errorf("toolVerb(%v) = %q, want %q", args, got, want)
		}
	}
}

// TestSuspendFailure_ToolError: a toolError still tells a rollback that
// failed (left suspended) from one that worked.
func TestSuspendFailure_ToolError(t *testing.T) {
	ok := toolErrorOf(t.Context(), suspendArgs, exitError(t), quiesceNeverDrained(2))
	if errors.Is(suspendFailure(ok), errSourceLeftSuspended) {
		t.Error("a suspend that rolled back reads as left suspended")
	}
	bad := toolErrorOf(t.Context(), suspendArgs, exitError(t), "rolling back 4 pid(s) to RUNNING\n"+suspendRollbackFailed+"\n")
	if !errors.Is(suspendFailure(bad), errSourceLeftSuspended) {
		t.Error("a suspend whose rollback failed does not read as left suspended")
	}
}

// TestToolError_FDIdentityRefusalIsNamed: the GPU tool's refusal when kcmp
// is denied (a seccomp profile) reaches the capture's error, a group
// record's cut of it, and the capture metric as its own reason.
func TestToolError_FDIdentityRefusalIsNamed(t *testing.T) {
	out := "pid=1150 quiesce: err fd-identity-unavailable (kcmp denied: Operation not permitted; a seccomp profile " +
		"without it?): NCCL's RDMA files and exported memory fds cannot be told from other files at the same numbers\n" +
		"pid=1150 resume: ok resumed (0 multicast bind(s), 0 multicast mapping(s))\n"
	err := toolErrorOf(t.Context(), suspendArgs, exitError(t), out)
	full := "500 Internal Server Error: checkpoint failed: CRIU dump failed (criu-v2): gpushare suspend: " + err.Error()
	if got := metrics.Reason(full); got != "fd_identity" {
		t.Errorf("reason %q, want fd_identity: %q", got, full)
	}
	if !strings.Contains(memberFailure(report.NamespacedName("ns", "rank-0"), report.FailureOf(err, codeCheckpointFailed)).String(), "GPUSHARE_FD_IDENTITY") {
		t.Error("a group record's cut of the member's error loses the named refusal")
	}
}

// Exercise the path from the tool's stderr to the cluster-visible member failure.
func TestToolError_QuiesceClassSurvivesPublication(t *testing.T) {
	ctx, _ := toolLogCtx(t, "capture-1")
	raw := "pid=1 quiesce: err UCX cannot be released: /private/capture-detail calls ucp_worker_flush_nb, which this library does not handle\npid=1 resume: ok resumed\n"
	for _, step := range []string{"suspend", "resume"} {
		err := toolErrorOf(ctx, []string{step, "1"}, exitError(t), raw)
		f := report.FailureOf(fmt.Errorf("checkpoint failed: %w", err), codeCheckpointFailed)
		if (f.Code == codeQuiesceUCX) != (step == "suspend") || len(f.Refs) == 0 {
			t.Errorf("%s published failure %+v", step, f)
		}
		if text := f.Safe().String(); strings.Contains(text, "capture-detail") || strings.Contains(text, "pid=") {
			t.Errorf("raw tool output in member failure %q", text)
		}
	}
}
