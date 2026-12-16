// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// rev4187 review R3 (TestReview4187b_LoneUndoABA). Two lone restores of
// the same capture (two replicas scaling up on two nodes, non-Kubernetes
// discovery), both undone, interleaved: X names its pod on the group
// record, Y names its pod over X's, X's commit fails, then Y's. Each undo
// takes back its own write, keyed by its token: the record names the
// committed restore's pod again, not X's disposed one.
func TestRestorePublish_TwoUndoneLoneRestoresLeaveTheCommittedPods(t *testing.T) {
	old := markRestoredRetry
	t.Cleanup(func() { markRestoredRetry = old })
	markRestoredRetry.first, markRestoredRetry.most, markRestoredRetry.total = 5*time.Millisecond, 5*time.Millisecond, 20*time.Second
	oldG := groupRecordRetry
	t.Cleanup(func() { groupRecordRetry = oldG })
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Millisecond, time.Millisecond, 2*time.Second
	noServiceAccount(t)
	ctx := context.Background()
	id := "abc__20261008-101010"
	src := &Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.5")))}
	data, err := src.recordRegistrations(ctx, []*corev1.Pod{containerModeRank("a", "w-old", "u-old", "10.0.0.5")})
	if err != nil {
		t.Fatal(err)
	}
	data["state"], data["size"], data["checkpoint.0"] = "complete", "1", id
	data[groupRestoredPodsKey] = "u-committed/main" // an earlier committed restore
	mk := func(name, uid, ip string) *corev1.Pod {
		p := containerModeRank("sr-1", name, uid, ip)
		p.Annotations = map[string]string{webhook.CRIURestoreAnnotation: id, webhook.CRIURestoreContainerAnnotation: "main", webhook.CRIUGroupAnnotation: "k1"}
		p.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
		p.Status.Phase = corev1.PodRunning
		return p
	}
	kc := k8sfake.NewSimpleClientset(mk("fn-x", "ux", "10.0.1.5"), mk("fn-y", "uy", "10.0.1.6"),
		&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"}, Data: data})
	uidDeleteKube(kc)
	dyn := fakeDyn()
	var xAtMark, yWrote, xDone atomic.Bool
	forbidden := apierrors.NewForbidden(schema.GroupResource{Resource: "pods"}, "x", nil)
	unavailable := apierrors.NewServiceUnavailable("flap")
	kc.PrependReactor("patch", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		pa := a.(k8stesting.PatchAction)
		if pa.GetSubresource() != "" {
			return false, nil, nil
		}
		switch pa.GetName() {
		case "fn-x":
			xAtMark.Store(true)
			if !yWrote.Load() {
				return true, nil, unavailable
			}
			return true, nil, forbidden
		case "fn-y":
			yWrote.Store(true)
			if !xDone.Load() {
				return true, nil, unavailable
			}
			return true, nil, forbidden
		}
		return false, nil, nil
	})
	prev := restoreForRequest
	t.Cleanup(func() { restoreForRequest = prev })
	restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) { return &RestoreResult{}, nil }
	ax := &Agent{kubeClient: kc, dynClient: dyn, config: Config{CheckpointDir: t.TempDir(), NodeName: "n1"}}
	ay := &Agent{kubeClient: kc, dynClient: dyn, config: Config{CheckpointDir: t.TempDir(), NodeName: "n2"}}
	lx, ly := loggedTo(ax), loggedTo(ay)
	t.Cleanup(func() {
		if t.Failed() {
			t.Logf("X log:\n%s\nY log:\n%s", lx.String(), ly.String())
		}
	})
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		ax.criuRestorer().restore(ctx, "sr-1", "fn-x", "ux", id, "main", "k1", false)
		xDone.Store(true)
	}()
	for !xAtMark.Load() {
		time.Sleep(time.Millisecond)
	}
	go func() {
		defer wg.Done()
		ay.criuRestorer().restore(ctx, "sr-1", "fn-y", "uy", id, "main", "k1", false)
	}()
	wg.Wait()
	d := recordData(kc, criuGroupConfigMapName("k1"))
	podsGVR := corev1.SchemeGroupVersion.WithResource("pods")
	_, ex := kc.Tracker().Get(podsGVR, "sr-1", "fn-x")
	_, ey := kc.Tracker().Get(podsGVR, "sr-1", "fn-y")
	if ex == nil || ey == nil {
		t.Fatalf("both restores were to be undone, their pods deleted: fn-x gone=%v fn-y gone=%v", ex != nil, ey != nil)
	}
	if d[groupRestoredPodsKey] != "u-committed/main" || d[groupRestoredPodsByKey] != "" {
		t.Errorf("both restores undone, yet the group record names %q by %q (was u-committed/main, committed)", d[groupRestoredPodsKey], d[groupRestoredPodsByKey])
	}
}

// Provisional writes of restoredPods taken back or committed in every
// order of two writers end on the value the last committed write left:
// each undo takes back its own write (by token), never by the value it
// sees.
func TestProvisionalRestoredPodsInEveryOrder(t *testing.T) {
	const id = "c0"
	now := time.Now()
	type op struct {
		w    string
		undo bool
	}
	cases := []struct {
		ops  []op
		want string
	}{
		{[]op{{"x", true}, {"y", true}}, "c"},
		{[]op{{"y", true}, {"x", true}}, "c"},
		{[]op{{"x", false}, {"y", true}}, "x"},
		{[]op{{"y", true}, {"x", false}}, "x"},
		{[]op{{"x", true}, {"y", false}}, "y"},
		{[]op{{"y", false}, {"x", true}}, "y"},
		{[]op{{"x", false}, {"y", false}}, "y"},
		{[]op{{"y", false}, {"x", false}}, "y"},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprint(tc.ops), func(t *testing.T) {
			d := map[string]string{"checkpoint.0": id, groupRestoredPodsKey: "c"}
			if !provisionalRestoredPods(d, id, "x", "x", now) || !provisionalRestoredPods(d, id, "y", "y", now) {
				t.Fatal("not written")
			}
			for _, o := range tc.ops {
				if o.undo {
					undoProvisionalRestoredPods(d, o.w)
				} else {
					commitProvisionalRestoredPods(d, o.w)
				}
			}
			if d[groupRestoredPodsKey] != tc.want || d[groupRestoredPodsByKey] != "" {
				t.Errorf("restoredPods=%q by %q, want %q committed (%v)", d[groupRestoredPodsKey], d[groupRestoredPodsByKey], tc.want, d)
			}
			for k := range d {
				if len(k) > len(groupRestoredPodsPrevPrefix) && k[:len(groupRestoredPodsPrevPrefix)] == groupRestoredPodsPrevPrefix {
					t.Errorf("left %s", k)
				}
			}
		})
	}
	// A committed restore's write since (a group restore's bookkeeping)
	// stays through both undos.
	d := map[string]string{"checkpoint.0": id, groupRestoredPodsKey: "c"}
	provisionalRestoredPods(d, id, "x", "x", now)
	provisionalRestoredPods(d, id, "y", "y", now)
	recordRestoredPods(d, id, "g")
	undoProvisionalRestoredPods(d, "x")
	undoProvisionalRestoredPods(d, "y")
	if d[groupRestoredPodsKey] != "g" || d[groupRestoredPodsByKey] != "" {
		t.Errorf("a committed write was taken back: %v", d)
	}
	// A replaced value left behind by an agent that stopped is dropped
	// once past provisionalPrevTTL.
	d = map[string]string{"checkpoint.0": id}
	provisionalRestoredPods(d, id, "x", "x", now.Add(-provisionalPrevTTL-time.Minute))
	provisionalRestoredPods(d, id, "y", "y", now)
	if _, ok := d[groupRestoredPodsPrevPrefix+"x"]; ok {
		t.Errorf("a stale replaced value was kept: %v", d)
	}
}

func TestProvisionalRestoredPodsExpiry(t *testing.T) {
	const id = "ck"
	now := time.Now()
	for _, older := range []bool{false, true} {
		t.Run(fmt.Sprintf("older_expires=%v", older), func(t *testing.T) {
			d := map[string]string{"checkpoint.0": id, groupRestoredPodsKey: "committed"}
			provisionalRestoredPods(d, id, "abandoned", "x", now)
			if older {
				// A live write already replaced the abandoned one. Its
				// own undo must inherit the committed predecessor.
				provisionalRestoredPods(d, id, "live", "l", now.Add(time.Hour))
			}
			provisionalRestoredPods(d, id, "new", "y", now.Add(provisionalPrevTTL+time.Second))
			if commitProvisionalRestoredPods(d, "x") {
				t.Fatal("a late commit revived an expired writer")
			}
			undoProvisionalRestoredPods(d, "y")
			if older {
				if d[groupRestoredPodsKey] != "live" || d[groupRestoredPodsByKey] != "l" {
					t.Fatalf("a live writer was lost: %v", d)
				}
				undoProvisionalRestoredPods(d, "l")
			}
			if d[groupRestoredPodsKey] != "committed" || d[groupRestoredPodsByKey] != "" {
				t.Fatalf("undo restored an abandoned pod: %v", d)
			}
		})
	}
	// More than one agent may have stopped without completing its undo.
	d := map[string]string{"checkpoint.0": id}
	for i := range 50 {
		w := fmt.Sprint(i)
		provisionalRestoredPods(d, id, w, w, now)
		now = now.Add(provisionalPrevTTL + time.Second)
		if len(d) != 4 {
			t.Fatalf("writer %d retained expired history: %v", i, d)
		}
	}
	undoProvisionalRestoredPods(d, "49")
	if len(d) != 1 {
		t.Fatalf("an undone chain with no committed pod left a pod behind: %v", d)
	}
}
