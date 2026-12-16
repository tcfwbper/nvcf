// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"
)

// A member that is broken on its own (a CPU-only side pod crash-looping on
// its own configuration) is left out of the capture; it never blocks the
// rest of the namespace.

// crashLooping makes the pod's first container crash-loop: Running, the
// container restarted restarts times and waiting in CrashLoopBackOff,
// nothing ready.
func crashLooping(restarts int32) podOpt {
	return func(p *corev1.Pod) {
		no := false
		p.Status.Phase = corev1.PodRunning
		p.Status.PodIP = "10.0.99." + string(rune('0'+restarts))
		p.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: p.Spec.Containers[0].Name, Started: &no, Ready: false, RestartCount: restarts,
			State: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "CrashLoopBackOff",
				Message: "back-off 1m20s restarting failed container"}},
			LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error"}}}}
		p.Status.Conditions = []corev1.PodCondition{
			{Type: corev1.ContainersReady, Status: corev1.ConditionFalse, LastTransitionTime: metav1.NewTime(t0)},
			{Type: corev1.PodReady, Status: corev1.ConditionFalse, LastTransitionTime: metav1.NewTime(t0)},
		}
	}
}

// alloy is a CPU-only telemetry collector of a Deployment, its own
// configuration broken: it crash-loops.
func alloy(ns, suffix string, opts ...podOpt) *corev1.Pod {
	base := []podOpt{ownedBy("apps/v1", "ReplicaSet", "grafana-alloy-6c9d"), label("pod-template-hash", "6c9d"),
		label("app", "grafana-alloy"), image("registry.example/grafana/alloy:1.5"), stamped(), crashLooping(4)}
	return newPod(ns, "grafana-alloy-6c9d-"+suffix, append(base, opts...)...)
}

// groveWithAlloy is the Grove shape with a crash-looping collector.
var groveWithAlloy = shape{name: "Grove+alloy", members: 5, pods: func(ns, salt string) []corev1.Pod {
	return append(shapes[1].pods(ns, salt), *alloy(ns, "xk2p9"+salt))
}}

// alloyBed is groveWithAlloy with its frontend as the edge.
func alloyBed(t *testing.T, sh shape) *captureBed {
	t.Helper()
	b := newCaptureBed(t, sh, "sr-a")
	b.cap.Config.EdgeServiceSelector = "nvsnap-test/edge=true"
	b.eng.svcs = []corev1.Service{{ObjectMeta: metav1.ObjectMeta{Name: "frontend", Labels: map[string]string{"nvsnap-test/edge": "true"}},
		Spec: corev1.ServiceSpec{Selector: map[string]string{"app": "frontend"}, ClusterIP: "172.20.0.10"}}}
	return b
}

func podNamed(b *captureBed, prefix string) *corev1.Pod {
	for i := range b.eng.pods {
		if strings.HasPrefix(b.eng.pods[i].Name, prefix) {
			return &b.eng.pods[i]
		}
	}
	return nil
}

// The disaggregated pattern: a crash-looping CPU-only collector, no edge,
// its whole controller broken. The rest is captured; the collector is left
// out, recorded with why, never dumped and never deleted.
func TestCaptureLeavesOutACrashLoopingCPUMember(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureCaptured || res.Members != 4 {
		t.Fatalf("want captured with 4 members, got %+v", res)
	}
	if len(res.LeftOut) != 1 || !strings.Contains(res.LeftOut[0], "grafana-alloy-6c9d-xk2p91 is not Ready (CrashLoopBackOff, 4 restarts): left out; it starts fresh") {
		t.Fatalf("left out %q", res.LeftOut)
	}
	rec := b.eng.records[res.Key]
	if len(rec.Slots) != 4 || len(rec.LeftOut) != 1 || rec.LeftOut[0].Controller != "apps/ReplicaSet/grafana-alloy" ||
		!strings.Contains(rec.LeftOut[0].Why, "CrashLoopBackOff, 4 restarts") {
		t.Fatalf("record slots %v left out %+v", DescribeSlots(rec.Slots), rec.LeftOut)
	}
	if _, ok := rec.Controllers["apps/ReplicaSet/grafana-alloy"]; ok {
		t.Fatalf("the left-out controller is one of the capture's: %v", rec.Controllers)
	}
	for _, n := range b.eng.checkpoints[0] {
		if strings.HasPrefix(n, "grafana-alloy") {
			t.Fatalf("left-out member dumped: %v", b.eng.checkpoints)
		}
	}
	for _, n := range b.eng.deleted {
		if strings.HasPrefix(n, "grafana-alloy") {
			t.Fatalf("left-out member deleted: %v", b.eng.deleted)
		}
	}
	if len(b.eng.deleted) != 4 || podNamed(b, "grafana-alloy") == nil {
		t.Fatalf("deleted %v", b.eng.deleted)
	}
	// Its address is not a member's: the captured members' connections
	// to it are closed before the dump.
	for _, a := range b.eng.keepPeers[0] {
		if strings.HasPrefix(a, "10.0.99.") {
			t.Fatalf("left-out member's address kept: %v", b.eng.keepPeers[0])
		}
	}
	// The record says so, and reads back the same.
	d := map[string]string{}
	rec.Encode(d)
	back, ok, err := DecodeRecord(rec.Key, d)
	if !ok || err != nil || len(back.LeftOut) != 1 || back.LeftOut[0] != rec.LeftOut[0] {
		t.Fatalf("decoded %+v %v %v", back.LeftOut, ok, err)
	}
}

// A GPU member that restarted is never left out: the instance is not warm.
func TestCaptureCrashLoopingGPUMemberIsRefused(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	crashLooping(2)(podNamed(b, "dsv-0-decode-q2w8"))
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm || !strings.Contains(res.Detail, "dsv-0-decode-q2w8") {
		t.Fatalf("want refused not-warm on the decode pod, got %+v", res)
	}
	if len(b.eng.checkpoints) != 0 || len(b.eng.deleted) != 0 {
		t.Fatalf("checkpoints %v deleted %v", b.eng.checkpoints, b.eng.deleted)
	}
}

// An edge pod that is not Ready is never left out, even a CPU-only one:
// crash-looping, it is refused; not Ready without a restart, the capture
// waits, as before.
func TestCaptureEdgeNotReadyIsNotLeftOut(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	crashLooping(3)(podNamed(b, "dsv-0-frontend"))
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm || !strings.Contains(res.Detail, "dsv-0-frontend") {
		t.Fatalf("crash-looping edge: want refused not-warm, got %+v", res)
	}
	if len(b.eng.checkpoints) != 0 || len(b.eng.deleted) != 0 {
		t.Fatalf("checkpoints %v deleted %v", b.eng.checkpoints, b.eng.deleted)
	}

	b = alloyBed(t, groveWithAlloy)
	fe := podNamed(b, "dsv-0-frontend")
	fe.Status.ContainerStatuses[0].Ready = false
	fe.Status.Conditions[0].Status = corev1.ConditionFalse
	res = b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureWait || len(b.eng.checkpoints) != 0 || strings.Contains(strings.Join(res.LeftOut, ";"), "frontend") {
		t.Fatalf("edge not Ready: want wait, the edge not left out, got %+v", res)
	}
}

// A CPU member that restarted but is Ready again is not crash-looping: the
// instance restarted under the capture, refused as before.
func TestCaptureRestartedReadyCPUMemberIsRefused(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	a := podNamed(b, "grafana-alloy")
	warmSince(t0.Add(4*time.Minute), true)(a)
	a.Status.ContainerStatuses[0].RestartCount = 4
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm || !strings.Contains(res.Detail, "grafana-alloy") {
		t.Fatalf("want refused not-warm, got %+v", res)
	}
}

// A CPU member that is not Ready but never restarted may still be coming
// up (or wait on the held edge): it is not left out, and is decided as
// before (edge-dependency once the edge has been held past its wait).
func TestCaptureNotReadyUnrestartedCPUMemberIsNotLeftOut(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	a := podNamed(b, "grafana-alloy")
	a.Status.ContainerStatuses[0].RestartCount = 0
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome == CaptureCaptured || len(res.LeftOut) != 0 || len(b.eng.checkpoints) != 0 ||
		res.Refusal == nil || res.Refusal.Reason != ReasonEdgeDepends {
		t.Fatalf("want edge-dependency, nothing left out, got %+v", res)
	}
}

// One crash-looping pod of a controller whose other pods serve is not left
// out: its controller's count and the restore's slots would disagree. The
// instance is refused as before.
func TestCaptureCrashLoopingPodOfAServingControllerIsRefused(t *testing.T) {
	sh := shape{name: "Grove+alloy x2", pods: func(ns, salt string) []corev1.Pod {
		return append(shapes[1].pods(ns, salt), *alloy(ns, "xk2p9"+salt), *alloy(ns, "m3n4b"+salt, warmSince(t0.Add(4*time.Minute), true)))
	}}
	b := alloyBed(t, sh)
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm || len(res.LeftOut) != 0 {
		t.Fatalf("want refused not-warm, got %+v", res)
	}
}

// The restore of a capture with a member left out: placeholders cover only
// the captured members, the left-out pod's controller makes it cold (the
// session is not ended for it), and the restore goes on.
func TestRestoreWithALeftOutMember(t *testing.T) {
	ctx := context.Background()
	b := alloyBed(t, groveWithAlloy)
	res := b.cap.Attempt(ctx, "sr-a")
	if res.Outcome != CaptureCaptured {
		t.Fatalf("capture %+v", res)
	}
	rec := b.eng.records[res.Key]
	rec.State, rec.SourceNamespace = StateComplete, ""

	// A new deploy: the collector's controller makes its pod first.
	var live []corev1.Pod
	coldPods := 0
	for _, p := range groveWithAlloy.pods("sr-b", "2") {
		sub := submitted(p, "sr-b")
		a, err := b.sessions.Admit(ctx, sub, rec, live)
		if err != nil {
			t.Fatal(err)
		}
		if strings.HasPrefix(p.Name, "grafana-alloy") {
			if a.Restore || !strings.Contains(a.Reason, "left out of the capture") {
				t.Fatalf("left-out pod admitted %+v", a)
			}
			coldPods++
			live = append(live, *sub)
			continue
		}
		if !a.Restore {
			t.Fatalf("member %s cold: %s", p.Name, a.Reason)
		}
		live = append(live, admittedIn(sub, rec.Key, a, p.Name))
	}
	if coldPods != 1 {
		t.Fatalf("cold pods %d", coldPods)
	}
	if s, _ := b.sessions.Get(ctx, "sr-b"); s == nil || s.State != SessionPending {
		t.Fatalf("session %+v", s)
	}
	ph, waiting, err := Placeholders(live, rec, func(*corev1.Pod) bool { return true })
	if err != nil || waiting != "" || len(ph) != 4 {
		t.Fatalf("placeholders %d waiting %q err %v", len(ph), waiting, err)
	}
	eng, _ := driveRestore(t, b.sessions, "sr-b", rec, live)
	if len(eng.restored) != 1 || len(eng.restored[0]) != 4 || len(eng.deleted) != 0 {
		t.Fatalf("restored %v deleted %v", eng.restored, eng.deleted)
	}
	for _, n := range eng.restored[0] {
		if strings.HasPrefix(n, "grafana-alloy") {
			t.Fatalf("left-out pod restored: %v", eng.restored)
		}
	}
}

// A left-out member admitted with the capture readiness gate (held as if
// at the edge) is released: nothing holds a pod outside the capture.
func TestCaptureReleasesALeftOutMembersGate(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	a := podNamed(b, "grafana-alloy")
	a.Spec.ReadinessGates = []corev1.PodReadinessGate{{ConditionType: capturehold.Condition}}
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureCaptured {
		t.Fatalf("%+v", res)
	}
	if len(b.eng.released) != 1 || !strings.Contains(b.eng.released[0], "grafana-alloy") || capturehold.Held(podNamed(b, "grafana-alloy")) {
		t.Fatalf("released %v", b.eng.released)
	}
}

// conns repeats one established connection for n samples.
func conns(n int, c Conn) [][]Conn {
	out := make([][]Conn, n)
	for i := range out {
		out[i] = []Conn{c}
	}
	return out
}

// A CPU member that restarted once and whose container runs again, only
// its readiness probe failing, is not crash-looping (no CrashLoopBackOff):
// it may be a dependency coming back. Not left out; refused as before.
func TestCaptureRestartedOnceReadinessFailingIsNotLeftOut(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	a := podNamed(b, "grafana-alloy")
	yes := true
	a.Status.ContainerStatuses[0].RestartCount = 1
	a.Status.ContainerStatuses[0].Started = &yes
	a.Status.ContainerStatuses[0].State = corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(t0.Add(50 * time.Minute))}}
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm || len(res.LeftOut) != 0 || len(b.eng.checkpoints) != 0 {
		t.Fatalf("want refused not-warm, nothing left out, got %+v", res)
	}
}

// A crash-looping CPU pod a captured member holds a connection to (by its
// pod IP, or by a Service that selects it) is a dependency: never left
// out. The instance is refused.
func TestCaptureCrashLoopingPodAMemberReachesIsRefused(t *testing.T) {
	for _, tc := range []struct{ name, remote string }{
		{"pod IP", "10.0.99.4:4317"},
		{"Service", "172.20.0.44:4317"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := alloyBed(t, groveWithAlloy)
			b.eng.svcs = append(b.eng.svcs, corev1.Service{ObjectMeta: metav1.ObjectMeta{Name: "alloy"},
				Spec: corev1.ServiceSpec{Selector: map[string]string{"app": "grafana-alloy"}, ClusterIP: "172.20.0.44"}})
			dec := podNamed(b, "dsv-0-decode-q2w8")
			b.eng.inbound[dec.Name] = conns(10, Conn{Local: dec.Status.PodIP + ":51234", Remote: tc.remote})
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm || len(res.LeftOut) != 0 ||
				!strings.Contains(res.Detail, dec.Name) || len(b.eng.checkpoints) != 0 {
				t.Fatalf("want refused not-warm naming %s, got %+v", dec.Name, res)
			}
		})
	}
}

// Whether a member reaches the pod cannot be read (a 404 or 500 from a
// member's agent while it restarts, not only a refused dial): the pod is
// not left out blind, and the attempt waits, within the transient bound.
// Readable again, the pod is left out; still unreadable past the bound,
// the capture is refused.
func TestCaptureCrashLoopingPodUnreadableConnsWaits(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	b.now = t0.Add(10 * time.Minute)
	b.eng.inboundErr = errTest
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureDeferred || len(res.LeftOut) != 0 || len(b.eng.checkpoints) != 0 || len(b.eng.released) != 0 {
		t.Fatalf("want deferred, got %+v released %v", res, b.eng.released)
	}
	b.eng.inboundErr = nil
	b.now = t0.Add(12 * time.Minute)
	if res = b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured || len(res.LeftOut) != 1 {
		t.Fatalf("readable again: want captured with it left out, got %+v", res)
	}

	b = alloyBed(t, groveWithAlloy)
	b.eng.inboundErr = errTest // b.now is past the bound
	res = b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm || len(b.eng.checkpoints) != 0 {
		t.Fatalf("past the bound: want refused not-warm, got %+v", res)
	}
}

// A crash-looping container spends part of each cycle Running. An attempt
// that reads it then waits (it may be between two back-offs); one that
// reads it in CrashLoopBackOff leaves it out. Still so past the transient
// bound, the capture is refused as before.
func TestCaptureCrashLoopCaughtRunningWaitsThenLeftOut(t *testing.T) {
	running := func(p *corev1.Pod) {
		yes := true
		p.Status.ContainerStatuses[0].Started = &yes
		p.Status.ContainerStatuses[0].State = corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(t0.Add(9 * time.Minute))}}
	}
	b := alloyBed(t, groveWithAlloy)
	b.now = t0.Add(10 * time.Minute)
	running(podNamed(b, "grafana-alloy"))
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureDeferred || len(res.LeftOut) != 0 || len(b.eng.checkpoints) != 0 || len(b.eng.released) != 0 {
		t.Fatalf("caught Running: want deferred, got %+v released %v", res, b.eng.released)
	}
	crashLooping(4)(podNamed(b, "grafana-alloy"))
	b.now = t0.Add(11 * time.Minute)
	if res = b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured || len(res.LeftOut) != 1 {
		t.Fatalf("in back-off: want captured with it left out, got %+v", res)
	}

	b = alloyBed(t, groveWithAlloy) // b.now is past the bound
	running(podNamed(b, "grafana-alloy"))
	if res = b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm {
		t.Fatalf("past the bound: want refused not-warm, got %+v", res)
	}
}

// A pod with a container that runs, never restarted, beside a
// crash-looping one (an etcd with a crashing metrics sidecar) is live: it
// is not left out, and not waited for. Refused at once.
func TestCaptureCrashLoopingSidecarOfARunningPodIsNotLeftOut(t *testing.T) {
	withEtcd := func(p *corev1.Pod) {
		yes := true
		p.Spec.Containers = append(p.Spec.Containers, corev1.Container{Name: "etcd", Image: "registry.example/etcd:3.5"})
		p.Status.ContainerStatuses = append(p.Status.ContainerStatuses, corev1.ContainerStatus{Name: "etcd", Started: &yes, Ready: true,
			State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(t0)}}})
	}
	sh := shape{name: "Grove+etcd with a crashing sidecar", pods: func(ns, salt string) []corev1.Pod {
		return append(shapes[1].pods(ns, salt), *alloy(ns, "xk2p9"+salt, withEtcd, stamped()))
	}}
	b := alloyBed(t, sh)
	b.now = t0.Add(10 * time.Minute)
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm || len(res.LeftOut) != 0 || len(b.eng.checkpoints) != 0 {
		t.Fatalf("want refused not-warm at once, got %+v", res)
	}
}

// A left-out pod changed during the attempt: replaced (a new UID), being
// deleted, or Ready again. The plan is not the namespace any more:
// member-changed.
func TestCaptureLeftOutPodChangedDuringTheAttempt(t *testing.T) {
	for name, change := range map[string]func(p *corev1.Pod){
		"replaced": func(p *corev1.Pod) { p.UID = "new-uid"; p.Name = "grafana-alloy-6c9d-zz9q1" },
		"being deleted": func(p *corev1.Pod) {
			now := metav1.NewTime(t0.Add(time.Hour))
			p.DeletionTimestamp = &now
		},
		"Ready again": func(p *corev1.Pod) {
			warmSince(t0.Add(59*time.Minute), true)(p)
			p.Status.ContainerStatuses[0].RestartCount = 4
		},
	} {
		t.Run(name, func(t *testing.T) {
			b := alloyBed(t, groveWithAlloy)
			b.eng.onRead = func(n int, pods []corev1.Pod) {
				if n < 2 {
					return
				}
				for i := range pods {
					if strings.HasPrefix(pods[i].Name, "grafana-alloy") {
						change(&pods[i])
					}
				}
			}
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Refusal == nil || res.Refusal.Reason != ReasonMemberChanged || len(b.eng.checkpoints) != 0 {
				t.Fatalf("want member-changed, got %+v", res)
			}
		})
	}
}

// A member that comes to reach the left-out pod during the attempt (the
// second look) refuses it too.
func TestCaptureLeftOutPodReachedLaterIsMemberChanged(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	dec := podNamed(b, "dsv-0-decode-q2w8")
	b.eng.inbound[dec.Name] = append([][]Conn{nil}, conns(10, Conn{Local: dec.Status.PodIP + ":51234", Remote: "10.0.99.4:4317"})...)
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Refusal == nil || res.Refusal.Reason != ReasonMemberChanged || len(b.eng.checkpoints) != 0 {
		t.Fatalf("want member-changed, got %+v", res)
	}
}

// A record with no member left out reads back with none.
func TestRecordWithoutLeftOutDecodes(t *testing.T) {
	d := map[string]string{}
	Record{Key: "k", State: StateComplete, Scope: "s", Slots: []Slot{{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: "f", Index: "0"}},
		Checkpoints: []string{"ck"}, Controllers: map[string]int{"apps/StatefulSet/w": 1}}.Encode(d)
	r, ok, err := DecodeRecord("k", d)
	if !ok || err != nil || len(r.LeftOut) != 0 || len(r.Slots) != 1 {
		t.Fatalf("%+v %v %v", r, ok, err)
	}
	if _, left := r.LeftOutController("apps/StatefulSet/w"); left {
		t.Fatal("a captured controller reads as left out")
	}
}

// A pod that may hold a GPU some other way than nvidia.com/gpu (a DRA
// resource claim, or another GPU extended resource) is never left out.
func TestCaptureDRAOrOtherGPUPodIsNeverLeftOut(t *testing.T) {
	for name, opt := range map[string]podOpt{
		"pod resource claim": func(p *corev1.Pod) {
			p.Spec.ResourceClaims = []corev1.PodResourceClaim{{Name: "gpus"}}
			p.Spec.Containers[0].Resources.Claims = []corev1.ResourceClaim{{Name: "gpus"}}
		},
		"other gpu resource": func(p *corev1.Pod) {
			p.Spec.Containers[0].Resources.Limits = corev1.ResourceList{"example.com/gpu-h100": *resourceOne()}
		},
	} {
		t.Run(name, func(t *testing.T) {
			sh := shape{name: name, pods: func(ns, salt string) []corev1.Pod {
				return append(shapes[1].pods(ns, salt), *alloy(ns, "xk2p9"+salt, opt, stamped()))
			}}
			b := alloyBed(t, sh)
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome == CaptureCaptured || len(res.LeftOut) != 0 {
				t.Fatalf("want not left out, got %+v", res)
			}
		})
	}
}

var errTest = errors.New("test: cannot read the connections")

func resourceOne() *resource.Quantity { return resource.NewQuantity(1, resource.DecimalSI) }

// probelessRestart is the status of a crash-looping container with no
// probes, read in the second it restarted: Kubernetes marks it Ready as
// soon as it runs. Its last run started and exited at at (exit 1).
func probelessRestart(at time.Time, restarts int32) podOpt {
	return func(p *corev1.Pod) {
		yes := true
		p.Status.Phase = corev1.PodRunning
		p.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: p.Spec.Containers[0].Name, Started: &yes, Ready: true, RestartCount: restarts,
			State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(at)}},
			LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error",
				StartedAt: metav1.NewTime(at), FinishedAt: metav1.NewTime(at)}}}}
		p.Status.Conditions = []corev1.PodCondition{
			{Type: corev1.ContainersReady, Status: corev1.ConditionTrue, LastTransitionTime: metav1.NewTime(at)},
			{Type: corev1.PodReady, Status: corev1.ConditionTrue, LastTransitionTime: metav1.NewTime(at)},
		}
	}
}

// The status a probeless crash-looper shows in the second it restarts:
// Running and Ready, 8 restarts. Ready for less than WarmFor since its
// restart, it settles (waited on); a later read in back-off leaves it out.
func TestCaptureProbelessCrashLoopReadReadySettlesThenLeftOut(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	b.now = t0.Add(10 * time.Minute)
	probelessRestart(b.now, 8)(podNamed(b, "grafana-alloy"))
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureDeferred || res.Refusal.Reason != ReasonMemberSettling || len(b.eng.checkpoints) != 0 || len(b.eng.released) != 0 {
		t.Fatalf("read Ready at its restart: want deferred (settling), got %+v released %v", res, b.eng.released)
	}
	crashLooping(8)(podNamed(b, "grafana-alloy"))
	b.now = t0.Add(11 * time.Minute)
	if res = b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured || len(res.LeftOut) != 1 {
		t.Fatalf("in back-off: want captured with it left out, got %+v", res)
	}
}

// A restarted CPU member Ready for longer than WarmFor since its restart
// has recovered: refused at once, as before, within the transient bound.
func TestCaptureRestartedCPUMemberStablyReadyIsRefused(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	b.now = t0.Add(10 * time.Minute)
	probelessRestart(b.now.Add(-2*time.Minute), 8)(podNamed(b, "grafana-alloy"))
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm {
		t.Fatalf("want refused not-warm, got %+v", res)
	}
}

// A GPU member restarted and Ready a moment ago is not settling: refused.
func TestCaptureRestartedGPUMemberReadyBrieflyIsRefused(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	b.now = t0.Add(10 * time.Minute)
	dec := podNamed(b, "dsv-0-decode-q2w8")
	warmSince(b.now.Add(-5*time.Second), true)(dec)
	dec.Status.ContainerStatuses[0].RestartCount = 2
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNotWarm || !strings.Contains(res.Detail, dec.Name) {
		t.Fatalf("want refused not-warm on %s, got %+v", dec.Name, res)
	}
}

// The re-check before the claim reads a left-out probeless crash-looper in
// the second it restarted (Running, Ready): still crash-looping, captured.
func TestCaptureLeftOutProbelessRestartAtRecheckIsUnchanged(t *testing.T) {
	b := alloyBed(t, groveWithAlloy)
	b.now = t0.Add(10 * time.Minute)
	b.eng.onRead = func(n int, pods []corev1.Pod) {
		for i := range pods {
			if n >= 2 && strings.HasPrefix(pods[i].Name, "grafana-alloy") {
				probelessRestart(b.now, 5)(&pods[i])
			}
		}
	}
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured || len(res.LeftOut) != 1 {
		t.Fatalf("want captured with it left out, got %+v", res)
	}
}
