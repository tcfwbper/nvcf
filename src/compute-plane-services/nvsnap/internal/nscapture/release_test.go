// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"testing"

	corev1 "k8s.io/api/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"
)

// gateAll gives every pod of the bed the capture readiness gate, unset:
// admission gates the edge, and every member while the edge is unknown.
func gateAll(b *captureBed) {
	for i := range b.eng.pods {
		b.eng.pods[i].Spec.ReadinessGates = append(b.eng.pods[i].Spec.ReadinessGates, corev1.PodReadinessGate{ConditionType: capturehold.Condition})
	}
}

// Every outcome that ends an attempt with the members still running
// (not applicable, skipped, refused, failed before the stop) releases
// every pod admission gated: none is left unready until its hold runs
// out. A capture that stopped the members (captured, or failed after the
// stop) deletes them instead, and releases none.
func TestCaptureEveryEndingOutcomeReleasesTheEdgeGate(t *testing.T) {
	for _, tc := range []struct {
		name    string
		set     func(b *captureBed)
		outcome string
		release bool
	}{
		{"not applicable (no GPU member)", func(b *captureBed) {
			for i := range b.eng.pods {
				for j := range b.eng.pods[i].Spec.Containers {
					c := &b.eng.pods[i].Spec.Containers[j]
					delete(c.Resources.Limits, GPUResource)
					delete(c.Resources.Requests, GPUResource)
				}
			}
		}, CaptureNotApplicable, true},
		{"skipped (the record blocks)", func(b *captureBed) { b.eng.blocks = "a capture exists" }, CaptureSkipped, true},
		{"refused (edge traffic)", func(b *captureBed) {
			b.eng.inbound[b.eng.pods[0].Name] = [][]Conn{nil, {{Local: "10.0.0.2:8000", Remote: "10.9.9.9:5555", Inbound: true, BytesReceived: 10}}}
		}, CaptureRefused, true},
		{"refused (no controller)", func(b *captureBed) { b.eng.pods[2].OwnerReferences = nil }, CaptureRefused, true},
		{"failed before the stop", func(b *captureBed) { b.eng.ckErr = errors.New("vote: member 1 refused") }, CaptureFailed, true},
		{"failed after the stop", func(b *captureBed) {
			b.eng.ckErr, b.eng.ckStopped = errors.New("dump of member 2 failed"), true
		}, CaptureFailed, false},
		{"captured", func(*captureBed) {}, CaptureCaptured, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newCaptureBed(t, shapes[0], "sr-a")
			gateAll(b)
			tc.set(b)
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != tc.outcome {
				t.Fatalf("outcome %+v, want %s", res, tc.outcome)
			}
			for i := range b.eng.pods {
				p := &b.eng.pods[i]
				if held := capturehold.Held(p); held == tc.release {
					t.Errorf("pod %s held=%v after %s", p.Name, held, tc.outcome)
				}
			}
		})
	}
}

// markCapturing marks pod i of the bed as being captured, as another
// node's attempt does (MarkCapturing).
func markCapturing(b *captureBed, i int) {
	b.eng.setHold([]*corev1.Pod{&b.eng.pods[i]}, corev1.ConditionFalse, capturehold.CapturingReason, "")
}

// Another node is capturing the namespace (it read it differently): an
// attempt here that ends with the members running releases nothing a
// capture is dumping. Not applicable releases none of the namespace;
// a refusal releases no pod marked as being captured.
func TestCaptureDecisionNeverReleasesAPodBeingCaptured(t *testing.T) {
	for _, tc := range []struct {
		name    string
		set     func(b *captureBed)
		outcome string
	}{
		{"not applicable", func(b *captureBed) {
			for i := range b.eng.pods {
				for j := range b.eng.pods[i].Spec.Containers {
					delete(b.eng.pods[i].Spec.Containers[j].Resources.Limits, GPUResource)
					delete(b.eng.pods[i].Spec.Containers[j].Resources.Requests, GPUResource)
				}
			}
		}, CaptureNotApplicable},
		{"refused", func(b *captureBed) { b.eng.pods[2].OwnerReferences = nil }, CaptureRefused},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newCaptureBed(t, shapes[0], "sr-a")
			gateAll(b)
			markCapturing(b, 0)
			tc.set(b)
			if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != tc.outcome {
				t.Fatalf("outcome %+v, want %s", res, tc.outcome)
			}
			if !capturing(&b.eng.pods[0]) {
				t.Fatalf("pod %s, being captured, was released: %v", b.eng.pods[0].Name, b.eng.pods[0].Status.Conditions)
			}
			if tc.outcome == CaptureNotApplicable {
				for i := range b.eng.pods {
					if !capturehold.Held(&b.eng.pods[i]) {
						t.Errorf("pod %s released while the namespace is being captured", b.eng.pods[i].Name)
					}
				}
			}
		})
	}
}
