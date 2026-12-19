// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"strconv"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// End to end through admission, the same path for every shape: the
// controllers' pods are admitted (stamped, the edge held), run warm, and
// are captured by nscapture.Capturer; their replacements are admitted by
// Mutate as placeholders and restored by nscapture.RestoreDriver; then a
// later deploy in a new namespace restores from the verified capture.

var e2eT0 = time.Date(2026, 12, 6, 10, 0, 0, 0, time.UTC)

// e2eEngine is nscapture.CaptureEngine over an nsBed.
type e2eEngine struct {
	b        *nsBed
	deleted  int
	released int
}

// WorkerState: every worker reports itself held since e2eT0.
func (e *e2eEngine) WorkerState(context.Context, *corev1.Pod, string) (nscapture.WorkerState, bool, error) {
	return nscapture.WorkerState{Held: true, Since: e2eT0}, true, nil
}
func (e *e2eEngine) ReleaseWorkers(_ context.Context, ns string) error {
	e.b.mu.Lock()
	defer e.b.mu.Unlock()
	e.released++
	for i := range e.b.live[ns] {
		delete(e.b.live[ns][i].Annotations, nscapture.HoldAnnotation)
	}
	return nil
}

func (e *e2eEngine) Read(_ context.Context, ns string) (map[string]string, []corev1.Pod, []corev1.Service, error) {
	e.b.mu.Lock()
	defer e.b.mu.Unlock()
	return e.b.labels[ns], append([]corev1.Pod(nil), e.b.live[ns]...), e.b.svcs[ns], nil
}
func (e *e2eEngine) RecordBlocks(context.Context, string, string) (string, bool, error) {
	return "", false, nil
}
func (e *e2eEngine) MarkCapturing(context.Context, []*corev1.Pod) (string, error)  { return "", nil }
func (e *e2eEngine) UnmarkCapturing(context.Context, []*corev1.Pod)                {}
func (e *e2eEngine) Preflight(context.Context, *nscapture.Plan) *nscapture.Refusal { return nil }
func (e *e2eEngine) InboundConns(context.Context, *corev1.Pod) ([]nscapture.Conn, error) {
	return nil, nil
}
func (e *e2eEngine) ClaimRecord(context.Context, string, *nscapture.Plan) (bool, string, error) {
	return true, "s1", nil
}
func (e *e2eEngine) Checkpoint(_ context.Context, plan *nscapture.Plan) ([]nscapture.MemberResult, bool, error) {
	out := make([]nscapture.MemberResult, len(plan.Members))
	for i, m := range plan.Members {
		out[i] = nscapture.MemberResult{CheckpointID: "ck-" + m.Pod.Name, Container: "main"}
	}
	return out, false, nil
}
func (e *e2eEngine) CommitRecord(_ context.Context, key, _ string, rec nscapture.Record, _ *nscapture.Refusal) (bool, error) {
	e.b.mu.Lock()
	defer e.b.mu.Unlock()
	e.b.records[key] = rec
	return true, nil
}
func (e *e2eEngine) EndCapture(context.Context, string, string, string) {}
func (e *e2eEngine) RecordRefusal(context.Context, string, string, *nscapture.Refusal) error {
	return nil
}
func (e *e2eEngine) ServiceAddrs(context.Context, *nscapture.Plan) string { return "" }
func (e *e2eEngine) ResetSession(ctx context.Context, ns, key, claim string) error {
	return e.b.m.NamespaceCapture.Sessions.Reset(ctx, ns, key, claim)
}
func (e *e2eEngine) DeleteMembers(ctx context.Context, d nscapture.Deletion, pods []*corev1.Pod) {
	if len(pods) > 0 {
		_ = e.b.m.NamespaceCapture.Sessions.MembersDeleted(ctx, pods[0].Namespace, d)
	}
	e.b.mu.Lock()
	defer e.b.mu.Unlock()
	e.deleted += len(pods)
	gone := map[string]bool{}
	for _, p := range pods {
		gone[p.Namespace+"/"+p.Name] = true
	}
	for ns, live := range e.b.live {
		var keep []corev1.Pod
		for _, p := range live {
			if !gone[ns+"/"+p.Name] {
				keep = append(keep, p)
			}
		}
		e.b.live[ns] = keep
	}
}
func (e *e2eEngine) ReleaseEdge(context.Context, []*corev1.Pod, string, string) {}
func (e *e2eEngine) Sticky(key string) string                                   { return key }

// e2eRestorer restores every placeholder it is given.
type e2eRestorer struct{ restored [][]string }

func (r *e2eRestorer) Running(*corev1.Pod) bool { return true }
func (r *e2eRestorer) Restore(_ context.Context, rec nscapture.Record, ph []*corev1.Pod) error {
	var ids []string
	for _, p := range ph {
		ids = append(ids, p.Annotations[CRIURestoreAnnotation])
	}
	r.restored = append(r.restored, ids)
	return nil
}
func (r *e2eRestorer) Delete(context.Context, *corev1.Pod) error { return nil }
func (r *e2eRestorer) RecordRestored(context.Context, nscapture.Record, []*corev1.Pod, func(context.Context) (bool, error)) error {
	return nil
}
func (r *e2eRestorer) RecordServed(context.Context, nscapture.Record, []*corev1.Pod, time.Duration, func(context.Context) (bool, error)) error {
	return nil
}

func (r *e2eRestorer) Unregister(context.Context, []*corev1.Pod, func(context.Context) (bool, error)) error {
	return nil
}
func (r *e2eRestorer) Complete(context.Context, nscapture.Record, []*corev1.Pod, time.Time, func(context.Context) (bool, error)) error {
	return nil
}

// runWarm makes ns's admitted pods run on node-a, ready since e2eT0 (the
// edge still held: not Ready), but for a held worker container: NotReady
// while held, so its pod is not ContainersReady.
func (b *nsBed) runWarm(ns string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	yes := true
	for i := range b.live[ns] {
		p := &b.live[ns][i]
		p.Spec.NodeName = "node-a"
		p.Status.Phase = corev1.PodRunning
		p.Status.PodIP = "10.0.0." + strconv.Itoa(i+1)
		worker, _ := b.m.NamespaceCapture.Config.Exclude.WorkerContainer(p)
		_, held := p.Annotations[nscapture.HoldAnnotation]
		ready := corev1.ConditionTrue
		p.Status.ContainerStatuses = nil
		for _, c := range p.Spec.Containers {
			r := !(held && c.Name == worker)
			if !r {
				ready = corev1.ConditionFalse
			}
			p.Status.ContainerStatuses = append(p.Status.ContainerStatuses, corev1.ContainerStatus{Name: c.Name, Started: &yes, Ready: r,
				State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(e2eT0)}}})
		}
		p.Status.Conditions = []corev1.PodCondition{{Type: corev1.ContainersReady, Status: ready, LastTransitionTime: metav1.NewTime(e2eT0)}}
	}
}

func (b *nsBed) restore(t *testing.T, ns string, rec nscapture.Record) [][]string {
	t.Helper()
	r := &e2eRestorer{}
	d := &nscapture.RestoreDriver{Sessions: b.m.NamespaceCapture.Sessions, Engine: r, Poll: time.Millisecond,
		Pods: func(_ context.Context, ns string) ([]corev1.Pod, error) {
			b.mu.Lock()
			defer b.mu.Unlock()
			return append([]corev1.Pod(nil), b.live[ns]...), nil
		}}
	out, detail, err := d.Drive(context.Background(), ns, rec)
	if err != nil || out != nscapture.OutcomeRestored {
		t.Fatalf("restore in %s: %s %s %v", ns, out, detail, err)
	}
	return r.restored
}

func TestNSCaptureEndToEndThroughAdmission(t *testing.T) {
	for _, sh := range nsShapes {
		t.Run(sh.name, func(t *testing.T) {
			ctx := context.Background()
			b := newNSBed(t)
			b.labels["sr-a"], b.labels["sr-b"] = nsFnLabels, nsFnLabels
			// Deploy: admitted cold, stamped and held.
			for _, p := range sh.pods("sr-a", "1") {
				if got := b.admit(t, p); got.Annotations[nscapture.FingerprintAnnotation] == "" || !held(got) {
					t.Fatalf("first deploy: %v %v", got.Annotations, got.Spec.ReadinessGates)
				}
			}
			b.runWarm("sr-a")
			cfg := b.m.NamespaceCapture.Config
			plan, err := cfg.Plan("sr-a", nsFnLabels, b.live["sr-a"], nil)
			if err != nil {
				t.Fatalf("plan of the admitted pods: %v", err)
			}
			for _, m := range plan.Members {
				b.scale[metav1.GetControllerOf(m.Pod).Name] = int32(plan.Controllers[m.Slot.ControllerKey()])
			}
			eng := &e2eEngine{b: b}
			capt := &nscapture.Capturer{Config: cfg, Engine: eng, Scale: b.scale, Node: "node-a",
				Now: func() time.Time { return e2eT0.Add(time.Hour) }, Sleep: func(context.Context, time.Duration) error { return nil }}
			res := capt.Attempt(ctx, "sr-a")
			if res.Outcome != nscapture.CaptureCaptured || eng.deleted != len(plan.Members) {
				t.Fatalf("capture %+v deleted %d", res, eng.deleted)
			}
			rec := b.records[res.Key]
			// The controllers replace the deleted members: placeholders,
			// restored as one group from the capture.
			for _, p := range sh.pods("sr-a", "1") {
				if got := b.admit(t, p); got.Annotations[nscapture.SessionAnnotation] != rec.Key || held(got) {
					t.Fatalf("replacement: %v %v", got.Annotations, got.Spec.ReadinessGates)
				}
			}
			if r := b.restore(t, "sr-a", rec); len(r) != 1 || len(r[0]) != len(plan.Members) {
				t.Fatalf("restored %v", r)
			}
			// Verified: a later deploy in a new namespace, with new names
			// and template hashes, restores from it as well.
			rec.State, rec.SourceNamespace = nscapture.StateComplete, ""
			b.records[rec.Key] = rec
			// Remove the old deployment before admission and restore.
			delete(b.labels, "sr-a")
			delete(b.live, "sr-a")
			clear(b.scale)
			// The new deploy's controllers exist, with as many pods as it
			// creates: the restore reads their /scale again.
			for _, p := range sh.pods("sr-b", "2") {
				b.scale[metav1.GetControllerOf(p).Name] = 0
			}
			for _, p := range sh.pods("sr-b", "2") {
				b.scale[metav1.GetControllerOf(p).Name]++
			}
			ids := map[string]bool{}
			for _, p := range sh.pods("sr-b", "2") {
				got := b.admit(t, p)
				if got.Annotations[nscapture.SessionAnnotation] != rec.Key {
					t.Fatalf("new namespace: %v", got.Annotations)
				}
				ids[got.Annotations[CRIURestoreAnnotation]] = true
			}
			if len(ids) != len(rec.Checkpoints) {
				t.Fatalf("checkpoints restored %v, want each of %v once", ids, rec.Checkpoints)
			}
			if r := b.restore(t, "sr-b", rec); len(r) != 1 || len(r[0]) != len(plan.Members) {
				t.Fatalf("new namespace restored %v", r)
			}
		})
	}
}

// End to end with the worker hold: a container function's GPU pods carry
// the worker sidecar and the namespace a Helm-style utils pod; every worker
// is held from admission, reports itself held, and the capture runs in
// worker mode. The decision clears the hold, and no replacement, restored
// pod or later deploy's pod carries one: a restored worker pulls at once.
func TestNSWorkerHoldEndToEnd(t *testing.T) {
	for _, sh := range nsShapes {
		t.Run(sh.name, func(t *testing.T) {
			ctx := context.Background()
			b := newNSBed(t)
			b.m.NamespaceCapture.Now = func() time.Time { return e2eT0.Add(time.Hour) }
			b.labels["sr-a"], b.labels["sr-b"] = nsFnLabels, nsFnLabels
			workers := 0
			for _, p := range append(sh.pods("sr-a", "1"), utilsPod("sr-a")) {
				got := b.admit(t, gpuWorker(p))
				if _, ok := nscapture.HoldDeadline(got); ok {
					workers++
				}
			}
			if workers == 0 {
				t.Fatal("no worker held at admission")
			}
			b.runWarm("sr-a")
			cfg := b.m.NamespaceCapture.Config
			plan, err := cfg.Plan("sr-a", nsFnLabels, b.live["sr-a"], nil)
			if err != nil {
				t.Fatal(err)
			}
			for _, m := range plan.Members {
				b.scale[metav1.GetControllerOf(m.Pod).Name] = int32(plan.Controllers[m.Slot.ControllerKey()])
			}
			eng := &e2eEngine{b: b}
			capt := &nscapture.Capturer{Config: cfg, Engine: eng, Scale: b.scale, Node: "node-a",
				Now: func() time.Time { return e2eT0.Add(time.Hour) }, Sleep: func(context.Context, time.Duration) error { return nil }}
			res := capt.Attempt(ctx, "sr-a")
			if res.Outcome != nscapture.CaptureCaptured || res.HoldMode != nscapture.HoldModeWorker || eng.released != 1 {
				t.Fatalf("capture %+v released %d", res, eng.released)
			}
			rec := b.records[res.Key]
			if rec.HoldMode != nscapture.HoldModeWorker {
				t.Fatalf("record hold mode %q", rec.HoldMode)
			}
			for _, p := range b.live["sr-a"] {
				if _, ok := p.Annotations[nscapture.HoldAnnotation]; ok {
					t.Fatalf("%s still held after the decision", p.Name)
				}
			}
			for _, p := range sh.pods("sr-a", "1") {
				got := b.admit(t, gpuWorker(p))
				if got.Annotations[nscapture.SessionAnnotation] != rec.Key {
					t.Fatalf("replacement not a placeholder: %v", got.Annotations)
				}
				if _, ok := got.Annotations[nscapture.HoldAnnotation]; ok {
					t.Fatalf("placeholder %s carries a hold", got.Name)
				}
			}
			if r := b.restore(t, "sr-a", rec); len(r) != 1 || len(r[0]) != len(plan.Members) {
				t.Fatalf("restored %v", r)
			}
			for _, p := range b.live["sr-a"] {
				if _, ok := p.Annotations[nscapture.HoldAnnotation]; ok {
					t.Fatalf("restored pod %s carries a hold", p.Name)
				}
			}
			rec.State, rec.SourceNamespace = nscapture.StateComplete, ""
			b.records[rec.Key] = rec
			for _, p := range append(sh.pods("sr-b", "2"), utilsPod("sr-b")) {
				if got := b.admit(t, gpuWorker(p)); got.Annotations[nscapture.HoldAnnotation] != "" {
					t.Fatalf("later deploy: %s held", got.Name)
				}
			}
		})
	}
}
