// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"strings"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// A restored mark that fails after the routes are published ends the
// attempt with every rank's route withdrawn, the leader's too: its
// delete may fail, and its route must not outlive the attempt.
func TestRestoreGroup_AFailedMarkWithdrawsTheLeadersRoute(t *testing.T) {
	setDeleteRetry(t, time.Millisecond, time.Millisecond, 20*time.Millisecond)
	f := newPublishFixture(t, nil, nil)
	f.kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if p := act.(k8stesting.PatchAction); len(f.marks) == 1 && p.GetName() == "kimi-1" && strings.Contains(string(p.GetPatch()), webhook.CRIURestoredAnnotation) && act.GetSubresource() == "" {
			return true, nil, errWriteRefused()
		}
		return false, nil, nil
	})
	f.kc.PrependReactor("delete", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.DeleteAction).GetName() == f.leader.Name {
			return true, nil, errWriteRefused()
		}
		return false, nil, nil
	})
	f.run(t)
	if len(f.creates) < 2 || len(f.marks) != 1 {
		t.Fatalf("creates=%v marks=%v: the fixture needs every route published and the second mark refused (the first counted)", f.creates, f.marks)
	}
	for _, r := range f.routesLeft(t) {
		if strings.HasPrefix(r, f.leader.Name) {
			t.Errorf("routes=%v: the leader's route outlived the attempt that failed its marks", f.routesLeft(t))
		}
	}
}
