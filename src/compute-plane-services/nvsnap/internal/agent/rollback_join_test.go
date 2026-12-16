// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// toolProgress is n bytes of the GPU tool's progress lines, ending in a
// newline.
func toolProgress(n int) []byte {
	b := bytes.Repeat([]byte("pid=1150 quiesce: ok quiesced\n"), n/30+1)[:n]
	b[n-1] = '\n'
	return b
}

// splitRun is the toolError of a suspend whose output puts line k bytes
// before the capture's 4 MiB boundary; past, the output is longer than
// MaxBytes and its middle, where the line is cut, dropped.
func splitRun(t *testing.T, ctx context.Context, line string, k int, past bool) *toolError {
	t.Helper()
	half := toollog.MaxBytes / 2
	c := toollog.NewCapture(toolOutputMax)
	_, _ = c.Err().Write(toolProgress(half - k))
	if past {
		_, _ = c.Err().Write([]byte(line[:k]))
		_, _ = c.Err().Write(toolProgress(toollog.MaxBytes)) // dropped
		_, _ = c.Err().Write([]byte(line[k:] + "\n"))
		_, _ = c.Err().Write(toolProgress(half))
	} else {
		_, _ = c.Err().Write([]byte(line + "\n"))
		_, _ = c.Err().Write(toolProgress(1000))
	}
	return toolFailed(ctx, gpushareToolName, "suspend", exitError(t), c)
}

// The suspend's rollback warning, and each line that decides the source
// must be replaced, is read at every byte offset across the capture's
// 4 MiB boundary. When the middle was dropped where the warning could be,
// the failed suspend is taken as one whose rollback failed: the source is
// replaced, never left stuck.
func TestSuspendFailure_MarkerAtEveryOffsetAcrossTheBoundary(t *testing.T) {
	ctx, _ := toolLogCtx(t, "ck-split")
	rollback := suspendRollbackFailed + ": pid 1452 stays suspended"
	for k := 1; k < len(rollback); k++ {
		for _, past := range []bool{false, true} {
			te := splitRun(t, ctx, rollback, k, past)
			if !rollbackFailed(te) || !sourceMustBeReplaced(suspendFailure(te)) {
				t.Errorf("offset %d, middle dropped %v: rollback failed %v, replaced %v", k, past, rollbackFailed(te), sourceMustBeReplaced(suspendFailure(te)))
			}
		}
	}
	// The lines that say the tool lost the workload, read whole across
	// the boundary.
	for _, line := range []string{"pid=1452 hold: err no reply", "pid=1452 resume: err Connection reset by peer"} {
		for k := 1; k < len(line); k++ {
			if te := splitRun(t, ctx, line, k, false); !toolLostWorkload(te) {
				t.Errorf("%q at offset %d: the lost workload was missed", line, k)
			}
		}
	}
	// Controls: a failed suspend that printed no warning, whole, rolled
	// back; the same past MaxBytes cannot be told apart, so it is replaced.
	c := toollog.NewCapture(toolOutputMax)
	_, _ = c.Err().Write(toolProgress(5000))
	if te := toolFailed(ctx, gpushareToolName, "suspend", exitError(t), c); rollbackFailed(te) || sourceMustBeReplaced(suspendFailure(te)) {
		t.Error("a whole output with no warning was taken as a failed rollback")
	}
	c = toollog.NewCapture(toolOutputMax)
	_, _ = c.Err().Write(toolProgress(toollog.MaxBytes + 5000))
	if te := toolFailed(ctx, gpushareToolName, "suspend", exitError(t), c); !rollbackFailed(te) {
		t.Error("an output whose middle was dropped was taken as a rollback that held")
	}
}
