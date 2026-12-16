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
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	discoveryfake "k8s.io/client-go/discovery/fake"
	dynfake "k8s.io/client-go/dynamic/fake"
	k8stesting "k8s.io/client-go/testing"
)

// An ordered start is read from the controllers (their spec), never from
// when pods were created; a capture that will not be restored is decided
// before anything stops, and no capture deletes members it will not
// restore.

// ctrlObj is a controller of the namespace as the API server serves it:
// its UID is "<Kind>/<name>", as ownedBy gives pods; spec is its spec,
// with replicas (its /scale) set.
func ctrlObj(apiVersion, kind, name string, replicas int64, spec map[string]any, owners ...metav1.OwnerReference) *unstructured.Unstructured {
	if spec == nil {
		spec = map[string]any{}
	}
	spec["replicas"] = replicas
	u := &unstructured.Unstructured{Object: map[string]any{"apiVersion": apiVersion, "kind": kind,
		"metadata": map[string]any{"name": name, "namespace": "sr-a", "uid": kind + "/" + name}, "spec": spec}}
	if len(owners) > 0 {
		u.SetOwnerReferences(owners)
	}
	return u
}

func ownerRef(apiVersion, kind, name string) metav1.OwnerReference {
	yes := true
	return metav1.OwnerReference{APIVersion: apiVersion, Kind: kind, Name: name, UID: types.UID(kind + "/" + name), Controller: &yes}
}

// dynScale is the production DynamicScale over a fake API server that
// serves objs: lists of every configured kind, and each one's /scale.
func dynScale(objs ...*unstructured.Unstructured) DynamicScale {
	gvrs := map[string]schema.GroupVersionResource{
		"StatefulSet":           {Group: "apps", Version: "v1", Resource: "statefulsets"},
		"ReplicaSet":            {Group: "apps", Version: "v1", Resource: "replicasets"},
		"Deployment":            {Group: "apps", Version: "v1", Resource: "deployments"},
		"PodClique":             {Group: "grove.io", Version: "v1alpha1", Resource: "podcliques"},
		"PodCliqueScalingGroup": {Group: "grove.io", Version: "v1alpha1", Resource: "podcliquescalinggroups"},
		"LeaderWorkerSet":       {Group: "leaderworkerset.x-k8s.io", Version: "v1", Resource: "leaderworkersets"},
	}
	lists := map[schema.GroupVersionResource]string{}
	for k, g := range gvrs {
		lists[g] = k + "List"
	}
	replicas := map[string]int64{}
	var ro []runtime.Object
	for _, o := range objs {
		n, _, _ := unstructured.NestedInt64(o.Object, "spec", "replicas")
		replicas[gvrs[o.GetKind()].Resource+"/"+o.GetName()] = n
		ro = append(ro, o)
	}
	dyn := dynfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(), lists, ro...)
	dyn.PrependReactor("get", "*", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != "scale" {
			return false, nil, nil
		}
		g := a.(k8stesting.GetAction)
		return true, &unstructured.Unstructured{Object: map[string]any{"apiVersion": "autoscaling/v1", "kind": "Scale",
			"spec": map[string]any{"replicas": replicas[g.GetResource().Resource+"/"+g.GetName()]}}}, nil
	})
	disc := &discoveryfake.FakeDiscovery{Fake: &k8stesting.Fake{}}
	disc.Resources = []*metav1.APIResourceList{{GroupVersion: "apps/v1"}, {GroupVersion: "grove.io/v1alpha1"}, {GroupVersion: "leaderworkerset.x-k8s.io/v1"}}
	return DynamicScale{Client: dyn, Discovery: disc}
}

// podDeletes are the pod deletes the bed's API server was asked for.
func podDeletes(b *captureBed) []string {
	var out []string
	for _, a := range b.kc.Actions() {
		if a.GetVerb() == "delete" && a.GetResource().Resource == "pods" {
			out = append(out, a.(k8stesting.DeleteAction).GetName())
		}
	}
	return out
}

// untouched fails unless the attempt left the instance as it runs: no
// freeze or dump, no member deleted (on the API server too), the edge
// released into service.
func untouched(t *testing.T, b *captureBed) {
	t.Helper()
	if len(b.eng.checkpoints) != 0 || b.eng.marks != 0 {
		t.Errorf("the instance was frozen: checkpoints %v marks %d", b.eng.checkpoints, b.eng.marks)
	}
	if len(b.eng.deleted) != 0 || len(podDeletes(b)) != 0 {
		t.Errorf("members deleted: %v, API deletes %v", b.eng.deleted, podDeletes(b))
	}
	if len(b.eng.released) == 0 {
		t.Error("the edge was not released")
	}
}

// replace gives pod p a new UID and name suffix, created at and warm
// since warm: its controller replaced it.
func replace(p *corev1.Pod, at, warm time.Time) {
	p.UID += "-r"
	p.Name += "r"
	created(at)(p)
	warmSince(warm, true)(p)
}

// A test cluster (2026-12-08), DeepSeek disaggregated on Grove: an operator deleted
// the decode pods an hour after the prefill became Ready (a node with
// NVLink down); Grove recreated them. Replacement is no ordered start:
// the capture goes on and is offered for restore.
func TestCaptureReplacedMembersAreNoOrderedStart(t *testing.T) {
	t.Run("Grove decode replaced", func(t *testing.T) {
		b := newCaptureBed(t, shapes[1], "sr-a")
		late := t0.Add(time.Hour) // the prefill was Ready at t0+4m
		for i := range b.eng.pods {
			if strings.Contains(b.eng.pods[i].Name, "decode") {
				replace(&b.eng.pods[i], late, late.Add(15*time.Minute))
			}
		}
		b.cap.Scale = dynScale(
			ctrlObj("grove.io/v1alpha1", "PodClique", "dsv-0-frontend", 1, nil),
			ctrlObj("grove.io/v1alpha1", "PodClique", "dsv-0-prefill", 1, nil),
			ctrlObj("grove.io/v1alpha1", "PodClique", "dsv-0-decode", 2, nil))
		b.now = late.Add(time.Hour)
		res := b.cap.Attempt(context.Background(), "sr-a")
		rec := b.eng.records[res.Key]
		if res.Outcome != CaptureCaptured || strings.Contains(res.Detail, "ordered-start") || rec.State != StateVerifying || len(b.eng.failures) != 0 {
			t.Fatalf("%+v record state %q failures %v", res, rec.State, b.eng.failures)
		}
	})
	t.Run("Parallel StatefulSet pod replaced", func(t *testing.T) {
		b := newCaptureBed(t, shapes[0], "sr-a")
		late := t0.Add(time.Hour) // worker-0 was Ready at t0+5m
		replace(&b.eng.pods[1], late, late.Add(10*time.Minute))
		b.cap.Scale = dynScale(
			ctrlObj("apps/v1", "StatefulSet", "worker", 2, map[string]any{"podManagementPolicy": "Parallel"}),
			ctrlObj("apps/v1", "StatefulSet", "etcd", 1, nil))
		b.now = late.Add(time.Hour)
		res := b.cap.Attempt(context.Background(), "sr-a")
		if rec := b.eng.records[res.Key]; res.Outcome != CaptureCaptured || rec.State != StateVerifying || len(b.eng.failures) != 0 {
			t.Fatalf("%+v record state %q failures %v", res, rec.State, b.eng.failures)
		}
	})
}

// A controller that creates a pod only once another is Ready is an
// ordered start, whenever its pods were created: refused before anything
// stops, recorded for the configuration, the instance left serving.
func TestCaptureOrderedStartRefusedBeforeTheFreeze(t *testing.T) {
	sts := func(t *testing.T, workerCreated time.Time) *captureBed {
		b := newCaptureBed(t, shapes[0], "sr-a")
		created(workerCreated)(&b.eng.pods[1])
		warmSince(workerCreated.Add(5*time.Minute), true)(&b.eng.pods[1])
		b.cap.Scale = dynScale(
			ctrlObj("apps/v1", "StatefulSet", "worker", 2, nil), // OrderedReady, the default
			ctrlObj("apps/v1", "StatefulSet", "etcd", 1, nil))
		b.now = workerCreated.Add(time.Hour)
		return b
	}
	lws := func(t *testing.T, startup string) *captureBed {
		b := newCaptureBed(t, shapes[3], "sr-a")
		// The worker after the leader became Ready (t0+7m).
		created(t0.Add(8 * time.Minute))(&b.eng.pods[1])
		warmSince(t0.Add(10*time.Minute), true)(&b.eng.pods[1])
		b.cap.Scale = dynScale(
			ctrlObj("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet", "lws", 1,
				map[string]any{"startupPolicy": startup, "leaderWorkerTemplate": map[string]any{"size": int64(2)}}),
			ctrlObj("apps/v1", "StatefulSet", "lws", 1, map[string]any{"podManagementPolicy": "Parallel"},
				ownerRef("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet", "lws")),
			ctrlObj("apps/v1", "StatefulSet", "lws-0", 1, map[string]any{"podManagementPolicy": "Parallel"},
				ownerRef("v1", "Pod", "lws-0")),
			ctrlObj("apps/v1", "StatefulSet", "etcd", 1, nil))
		b.now = t0.Add(2 * time.Hour)
		return b
	}
	for name, bed := range map[string]func(t *testing.T) *captureBed{
		// worker-1 created once worker-0 was Ready (t0+5m).
		"OrderedReady StatefulSet": func(t *testing.T) *captureBed { return sts(t, t0.Add(6*time.Minute)) },
		// Pods created together: the controller still waits at restore.
		"OrderedReady StatefulSet, pods created together": func(t *testing.T) *captureBed { return sts(t, t0) },
		"LeaderWorkerSet LeaderReady":                     func(t *testing.T) *captureBed { return lws(t, "LeaderReady") },
		// Decided before the warm wait: the edge is not held for it.
		"OrderedReady StatefulSet, not warm yet": func(t *testing.T) *captureBed {
			b := sts(t, t0)
			b.now = t0.Add(5*time.Minute + 10*time.Second)
			return b
		},
	} {
		t.Run(name, func(t *testing.T) {
			b := bed(t)
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureRefused || res.Refusal == nil || res.Refusal.Reason != ReasonOrderedStart {
				t.Fatalf("%+v", res)
			}
			untouched(t, b)
			if len(b.eng.refusals) != 1 || b.eng.refusals[0].Reason != ReasonOrderedStart || len(b.eng.records) != 0 {
				t.Fatalf("refusals %v records %v", b.eng.refusals, b.eng.records)
			}
		})
	}
	// Negative: a LeaderWorkerSet that creates its workers with the
	// leader is captured.
	b := lws(t, "LeaderCreated")
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured || b.eng.records[res.Key].State != StateVerifying {
		t.Fatalf("LeaderCreated: %+v", res)
	}
}

// A capture found not to be restored only once its members were dumped
// does not delete them: the edge is released, and their controllers do
// not replace them. A record it leaves verifying with no session (the
// session could not open, or the commit failed after its write landed)
// is ended restore-failed, so it blocks no later capture; one it never
// wrote, or another capture's, is left alone.
//
// "not restorable by its own namespace" drives the Record.Restorable
// guard: the agent's Checkpoint refuses an empty checkpoint ID before
// this point, so no production path reaches it today. The guard keeps a
// future reason Restorable gains from deleting members for a record
// nothing restores.
func TestCaptureNotRestoredAfterTheDumpDeletesNoMember(t *testing.T) {
	for _, tc := range []struct {
		name  string
		set   func(e *fakeEngine)
		state string // the record's state after the attempt; "" for none
	}{
		{"the record cannot be written", func(e *fakeEngine) { e.commitErr = errors.New("conflict") }, ""},
		{"the commit failed after its write landed", func(e *fakeEngine) { e.commitErr, e.commitLanded = errors.New("timeout"), true }, StateRestoreFailed},
		{"another capture took the record", func(e *fakeEngine) { e.notWritten = true }, ""},
		{"the restore session cannot open", func(e *fakeEngine) { e.resetErr = errors.New("boom") }, StateRestoreFailed},
		{"not restorable by its own namespace", func(e *fakeEngine) { e.noCheckpoint = map[string]bool{"worker-1": true} }, StateFailed},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newCaptureBed(t, shapes[0], "sr-a")
			tc.set(b.eng)
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureFailed || len(b.eng.checkpoints) != 1 {
				t.Fatalf("%+v", res)
			}
			if len(b.eng.deleted) != 0 || len(podDeletes(b)) != 0 {
				t.Fatalf("members deleted: %v, API deletes %v", b.eng.deleted, podDeletes(b))
			}
			if b.eng.unmarks == 0 || len(b.eng.released) == 0 {
				t.Fatalf("the edge was not released: unmarks %d released %v", b.eng.unmarks, b.eng.released)
			}
			if rec, ok := b.eng.records[res.Key]; rec.State != tc.state || ok != (tc.state != "") {
				t.Fatalf("record state %q (present %v), want %q", rec.State, ok, tc.state)
			}
		})
	}
}
