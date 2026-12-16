// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The calls canary_test.go makes, through the agent's own functions.

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

func canaryToolLog(t *testing.T, a *Agent) {
	a.config.NodeName = "n0"
	t.Cleanup(ConfigureToolLog(a.config))
}

func canaryRunTool(ctx context.Context, script string, args []string) (string, error) {
	return runTool(ctx, exec.CommandContext(ctx, "sh", "-c", script), args)
}

func canaryServerHandler(h http.Handler) http.Handler { return h }

func canaryMembersFailed(what, session string, total int, name string, err error) error {
	_ = what
	return membersFailed(report.Msg("group restore"), session, total,
		[]memberFailed{{report.NamespacedName(filepath.Split(name)), report.FailureOf(err, codeRestoreFailed)}})
}

// pidns_capture.go's dump failure.
func canaryDumpFailure(ctx context.Context, dir, script string) error {
	if err := runDump(ctx, time.Minute, nil, "sh", "-c", script); err != nil {
		return criuDumpFailed(ctx, err, dir)
	}
	return nil
}

// restore_v2.go's CRIU restore failure.
func canaryRestoreFailure(ctx context.Context, dir, script string) error {
	if err := runCaptured(ctx, "criu", "restore", exec.CommandContext(ctx, "sh", "-c", script)); err != nil {
		b, rerr := os.ReadFile(filepath.Join(dir, "restore.log")) //nolint:gosec // the test's own temp dir
		if rerr != nil {
			return errors.Join(err, rerr)
		}
		return criuRestoreFailed(ctx, err, bytes.NewReader(b))
	}
	return nil
}

func canaryDataFSEvent(ctx context.Context, a *Agent, v DataFSVerdict) error {
	return RecordDataFSBlockedEvent(ctx, a.kubeClient, "n0", v)
}

func canaryDataFSHandler(_ *Agent, v DataFSVerdict) http.Handler { return dataFSBlockedHandler(v) }

func canaryWriteFailure(w http.ResponseWriter, err error) {
	writeFailure(w, http.StatusInternalServerError, report.FailureOf(err, codeInternal))
}
