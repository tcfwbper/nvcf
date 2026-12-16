// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"

	"context"
	"testing"

	"github.com/sirupsen/logrus"
)

// A group restore whose every member refuses as already running a GPU
// process fails (refusedIsFailure), as a namespace restore does: a GPU
// sidecar in a shared pid namespace is no proof the engine runs.
func TestRestoreGroup_EveryMemberRefusedIsAFailure(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	var got *GroupRestoreRequest
	restoreInstance = func(_ *Agent, _ context.Context, req GroupRestoreRequest, _ *logrus.Entry) (*GroupRestoreResult, error) {
		got = &req
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	if got == nil {
		t.Fatal("the restore never ran")
	}
	ms := []GroupRestoreMemberResult{{Pod: "kimi-0", Failure: report.FailureOf(errNotPlaceholder, codeRestoreFailed)}, {Pod: "kimi-1", Failure: report.FailureOf(errNotPlaceholder, codeRestoreFailed)}}
	if refusalCountsAsRestored(*got, ms) {
		t.Errorf("a group restore (restoreGroup's request) whose every member refused as a non-placeholder counts as restored")
	}
	// The production outcome of that request with every member refused:
	// a failure, and restoreGroup then publishes no mark.
	_, err := f.c.a.groupRestoreOutcome(context.Background(), *got, &GroupRestoreResult{Members: ms}, logrus.NewEntry(logrus.New()))
	if err == nil {
		t.Fatal("groupRestoreOutcome: every member refused is a success for restoreGroup's request")
	}
	if _, err := f.c.a.groupRestoreOutcome(context.Background(), GroupRestoreRequest{KeepFailedPods: true}, &GroupRestoreResult{Members: ms}, logrus.NewEntry(logrus.New())); err != nil {
		t.Errorf("without refusedIsFailure, every member refused counts as restored; got %v", err)
	}
	g := newPublishFixture(t, nil, nil)
	restoreInstance = func(a *Agent, ctx context.Context, req GroupRestoreRequest, log *logrus.Entry) (*GroupRestoreResult, error) {
		return a.groupRestoreOutcome(ctx, req, &GroupRestoreResult{Members: ms}, log)
	}
	g.run(t)
	if len(g.marks) != 0 || len(g.routesLeft(t)) != 0 {
		t.Errorf("marks=%v routes=%v: a restore whose every member refused published", g.marks, g.routesLeft(t))
	}
}
