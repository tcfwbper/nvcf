// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// A refusal that clears on its own keeps the namespace held: the capture
// happens once, at first warm, and is not given up for a moment's cause.
// shapes[0] is warm for WarmFor at t0+6m.

// transientBound is the default bound on that wait.
const transientBound = 30 * time.Minute

func assertDeferred(t *testing.T, b *captureBed, res CaptureResult, reason string) {
	t.Helper()
	if res.Outcome != "deferred" || res.Refusal == nil || res.Refusal.Reason != reason || res.Refusal.Class() != Transient {
		t.Fatalf("want deferred (%s), got %+v", reason, res)
	}
	if len(b.eng.released) != 0 || len(b.eng.releasedWorkers) != 0 {
		t.Fatalf("deferred, yet released: edge %v workers %v", b.eng.released, b.eng.releasedWorkers)
	}
	if len(b.eng.checkpoints) != 0 || len(b.eng.refusals) != 0 {
		t.Fatalf("checkpoints %v refusals %v", b.eng.checkpoints, b.eng.refusals)
	}
	if want := b.now.Add(transientBound); res.RetryAt.After(want) || res.RetryAt.IsZero() {
		t.Fatalf("RetryAt %s: the bound", res.RetryAt)
	}
}

// An agent rollout in progress, then over: the capture proceeds.
func TestCaptureWaitsOutAnAgentRollout(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(7 * time.Minute)
	b.eng.preflight = &Refusal{Reason: "agents-unsettled", Detail: "agents run two revisions (5d5b, 7878): a rollout is in progress"}
	assertDeferred(t, b, b.cap.Attempt(context.Background(), "sr-a"), "agents-unsettled")

	b.now = t0.Add(20 * time.Minute)
	b.eng.preflight = nil
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured || len(b.eng.checkpoints) != 1 {
		t.Fatalf("the rollout ended: want captured, got %+v", res)
	}
}

// A rollout that never ends: held until the bound, then released cold.
func TestCaptureReleasesAtTheBoundWhenTheRolloutNeverEnds(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.preflight = &Refusal{Reason: "agents-unsettled", Detail: "agents run two revisions (5d5b, 7878): a rollout is in progress"}
	for _, at := range []time.Duration{7 * time.Minute, 20 * time.Minute, 35 * time.Minute} {
		b.now = t0.Add(at)
		assertDeferred(t, b, b.cap.Attempt(context.Background(), "sr-a"), "agents-unsettled")
	}
	b.now = t0.Add(6*time.Minute + transientBound)
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != "agents-unsettled" {
		t.Fatalf("at the bound: want refused, got %+v", res)
	}
	if len(b.eng.released) != 1 || len(b.eng.releasedWorkers) != 1 || len(b.eng.checkpoints) != 0 || len(b.eng.refusals) != 0 {
		t.Fatalf("released edge %v workers %v checkpoints %v refusals %v", b.eng.released, b.eng.releasedWorkers, b.eng.checkpoints, b.eng.refusals)
	}
}

// A structural refusal is final at once, as before: released, recorded.
func TestCaptureStructuralRefusalReleasesAtOnce(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(7 * time.Minute)
	b.eng.preflight = refuse(ReasonTransport, "process 7 holds RDMA devices")
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Class() != Structural {
		t.Fatalf("%+v", res)
	}
	if len(b.eng.released) != 1 || len(b.eng.releasedWorkers) != 1 || len(b.eng.refusals) != 1 || len(b.eng.checkpoints) != 0 {
		t.Fatalf("released edge %v workers %v refusals %v", b.eng.released, b.eng.releasedWorkers, b.eng.refusals)
	}
}

// A transient refusal that does not clear on its own (the preflight found
// something only a new pod set changes) is final at once too.
func TestCaptureOtherTransientRefusalReleasesAtOnce(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(7 * time.Minute)
	b.eng.preflight = refuse(ReasonPreflight, "pod worker-0 does not run under gpushare")
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureRefused || len(b.eng.released) != 1 || len(b.eng.refusals) != 0 {
		t.Fatalf("%+v released %v", res, b.eng.released)
	}
}

// edgeBed is the Grove shape with its frontend as the edge, and decode
// pod 1 not started yet.
func edgeBed(t *testing.T) *captureBed {
	t.Helper()
	b := newCaptureBed(t, shapes[1], "sr-a")
	b.cap.Config.EdgeServiceSelector = "nvsnap-test/edge=true"
	b.eng.svcs = []corev1.Service{{ObjectMeta: metav1.ObjectMeta{Name: "frontend", Labels: map[string]string{"nvsnap-test/edge": "true"}},
		Spec: corev1.ServiceSpec{Selector: map[string]string{"app": "frontend"}, ClusterIP: "172.20.0.10"}}}
	for i := range b.eng.pods {
		if b.eng.pods[i].Labels["app"] == "decode" && b.eng.pods[i].Labels["grove.io/podclique-pod-index"] == "1" {
			b.eng.pods[i].Status = corev1.PodStatus{Phase: corev1.PodPending}
		}
	}
	return b
}

// A member still coming up while the edge is held keeps the namespace
// waiting until the bound, then it is released cold.
func TestCaptureMemberComingUpWaitsUntilTheBound(t *testing.T) {
	b := edgeBed(t)
	edgeReady := t0.Add(4 * time.Minute)
	for _, at := range []time.Duration{10 * time.Minute, 29 * time.Minute} {
		b.now = edgeReady.Add(at)
		assertDeferred(t, b, b.cap.Attempt(context.Background(), "sr-a"), ReasonEdgeDepends)
	}
	b.now = edgeReady.Add(transientBound)
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonEdgeDepends || len(b.eng.released) != 1 {
		t.Fatalf("at the bound: want refused and released, got %+v released %v", res, b.eng.released)
	}
}

// The member that was coming up starts: the capture proceeds.
func TestCaptureMemberComingUpThenStarted(t *testing.T) {
	b := edgeBed(t)
	b.now = t0.Add(14 * time.Minute)
	assertDeferred(t, b, b.cap.Attempt(context.Background(), "sr-a"), ReasonEdgeDepends)
	up := shapes[1].pods("sr-a", "1")
	for i := range b.eng.pods {
		if b.eng.pods[i].Status.Phase == corev1.PodPending {
			b.eng.pods[i].Status = up[i].Status
			warmSince(t0.Add(15*time.Minute), true)(&b.eng.pods[i])
		}
	}
	b.now = t0.Add(17 * time.Minute)
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured {
		t.Fatalf("want captured, got %+v", res)
	}
}

func TestTransientWaitDefault(t *testing.T) {
	if got := DefaultConfig().TransientWait; got != transientBound {
		t.Fatalf("default %s", got)
	}
	c := DefaultConfig()
	c.TransientWait = -time.Second
	if c.Validate() == nil {
		t.Fatal("a negative wait is invalid")
	}
	for _, r := range []string{ReasonTransport, ReasonNoController, ReasonNoScale, ReasonEdgeNotHeld, ReasonPreflight, ReasonCaptureFailed, ReasonNotWarm} {
		if Waits(r) {
			t.Fatalf("%s is final at once", r)
		}
	}
}

// Another capture writing the record: waited out; when it ends with a
// usable record, this namespace is skipped (released) at once.
func TestCaptureWaitsOutABusyRecord(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(7 * time.Minute)
	b.eng.blocks, b.eng.busy = "the record is capturing", true
	assertDeferred(t, b, b.cap.Attempt(context.Background(), "sr-a"), ReasonRecordBusy)
	b.eng.blocks, b.eng.busy = "the record is verifying", false
	b.now = t0.Add(12 * time.Minute)
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureSkipped || len(b.eng.released) != 1 {
		t.Fatalf("%+v released %v", res, b.eng.released)
	}

	// Lost the claim to another capture: waited out too; the edge's
	// capturing mark is removed.
	b = newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(7 * time.Minute)
	b.eng.notClaimed = true
	assertDeferred(t, b, b.cap.Attempt(context.Background(), "sr-a"), ReasonRecordBusy)
	if b.eng.marks != 1 || b.eng.unmarks != 1 {
		t.Fatalf("marks %d unmarks %d", b.eng.marks, b.eng.unmarks)
	}
}

// The edge is marked as being captured before the claim, so a capture
// that starts after a wait does not outlive the edge's hold; an edge
// already serving in the edge fallback is traffic: refused, not captured.
func TestCaptureMarksTheEdgeBeforeTheCheckpoint(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(7 * time.Minute)
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured || b.eng.marks != 1 || b.eng.unmarks != 0 {
		t.Fatalf("%+v marks %d unmarks %d", res, b.eng.marks, b.eng.unmarks)
	}
	b = newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(7 * time.Minute)
	b.eng.serving = "worker-0"
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonEdgeNotHeld || len(b.eng.checkpoints) != 0 || len(b.eng.released) != 1 {
		t.Fatalf("%+v", res)
	}
}

// A member restarted mid-attempt is deferred (member-changed); the next
// attempt finds it never warm again and releases at once rather than hold
// the namespace to the bound.
func TestCaptureRestartedMemberReleasesAtOnce(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(7 * time.Minute)
	b.eng.onRead = func(n int, pods []corev1.Pod) {
		if n == 2 {
			pods[1].Status.ContainerStatuses[0].RestartCount = 1
		}
	}
	assertDeferred(t, b, b.cap.Attempt(context.Background(), "sr-a"), ReasonMemberChanged)
	b.eng.onRead = nil
	b.eng.pods[1].Status.ContainerStatuses[0].RestartCount = 1
	b.now = t0.Add(8 * time.Minute)
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm || len(b.eng.released) != 1 || len(b.eng.releasedWorkers) != 1 {
		t.Fatalf("%+v released %v", res, b.eng.released)
	}
}
