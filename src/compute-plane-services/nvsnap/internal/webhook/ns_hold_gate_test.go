// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"testing"
)

// HoldGate keeps holds only: with the drivers not all known, a namespace
// with a complete capture is still restored (a restore is checked on its
// own node), and one without starts cold, unheld. Before, the incomplete
// view returned ahead of the record read, so a single unreported agent
// stopped every restore in the cluster (review of #4276, round 2).
func TestHoldGateKeepsRestores(t *testing.T) {
	const why = "agents nvsnap-agent-new have not reported their node's driver"
	b := newNSBed(t)
	b.labels["sr-b"] = nsFnLabels
	rec := recordOf(t, nsShapes[0], "sr-src", b.scale)
	b.records[rec.Key] = rec
	b.m.NamespaceCapture.HoldGate = func(context.Context) string { return why }
	p := nsShapes[0].pods("sr-b", "2")[0]
	if nsa := b.m.nsCaptureAdmission(context.Background(), p); nsa.placeholder == nil {
		t.Fatal("with the drivers not all known, a namespace with a complete capture was not restored")
	}

	fresh := newNSBed(t)
	fresh.labels["sr-a"] = nsFnLabels
	fresh.m.NamespaceCapture.HoldGate = func(context.Context) string { return why }
	q := nsShapes[0].pods("sr-a", "1")[0]
	fresh.m.NamespaceCapture.HoldGate = nil
	if nsa := fresh.m.nsCaptureAdmission(context.Background(), q); !hasReadinessGate(nsa.patches) {
		t.Fatal("control: with every driver known, the first pod of a namespace was not held")
	}
	fresh.m.NamespaceCapture.HoldGate = func(context.Context) string { return why }
	nsa := fresh.m.nsCaptureAdmission(context.Background(), q)
	if nsa.placeholder != nil || !nsa.cold {
		t.Fatalf("no capture: placeholder %v cold %v", nsa.placeholder != nil, nsa.cold)
	}
	if hasReadinessGate(nsa.patches) {
		t.Fatalf("held under an incomplete driver view: %+v", nsa.patches)
	}
	if len(nsa.patches) == 0 {
		t.Fatal("the pod lost its fingerprint stamp")
	}
}

func hasReadinessGate(ops []PatchOp) bool {
	for _, op := range ops {
		if op.Path == "/spec/readinessGates" || op.Path == "/spec/readinessGates/-" {
			return true
		}
	}
	return false
}
