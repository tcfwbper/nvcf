// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"testing/synctest"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// The required fault sweep of the external review of dcc8af711, over the
// claim sweep's writes (considerRestoringClaim: the settling compare-
// and-swap on each record, the claim release, the delete of a rank and of
// its route). A marked rank whose attempt committed, or did not, meets
// each fault at its N-th write, every kind (restore_publish_sweep_test.go
// faultKinds); then the API answers again and the sweep runs once more.
// Judged on the final state: a committed rank is never deleted, keeps its
// route, and ends with its claim released; a rank of an attempt that did
// not commit ends deleted with its route.
func TestRecoveryFaultSweep(t *testing.T) {
	type world struct {
		c    *criuAutoRestorer
		w    *writeFaults
		uid  string
		name string
	}
	setup := func(t *testing.T, committed bool, at int, kind faultKind) world {
		t.Helper()
		shortPublishRetries(t)
		setDeleteRetry(t, time.Millisecond, time.Millisecond, 20*time.Millisecond)
		c, kc, leader := groupFixture(t)
		dyn := fakeDyn(workerCR("fn", "kimi-0", "kimi-0", string(leader.UID), true, workerSpec("10.0.0.5")))
		c.a.dynClient = dyn
		token := newAttemptHead(leader)
		p := markedWithClaim(t, kc, leader, token)
		p.Spec.Containers = kubeRank(p.Namespace, p.Name, string(p.UID), "10.0.0.5", "kubernetes").Spec.Containers
		if !kubeDiscoveryRank(p) {
			t.Fatal("the sweep must exercise Kubernetes discovery")
		}
		if _, err := kc.CoreV1().Pods(p.Namespace).Update(t.Context(), p, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		d := map[string]string{groupAttemptKey(leader): token}
		if committed {
			d = map[string]string{committedKey(token): commitEntry(time.Now(), token)}
		}
		setRecord(t, kc, d)
		w := newWriteFaults(kc, dyn, at, kind)
		w.arm()
		return world{c: c, w: w, uid: string(leader.UID), name: leader.Name}
	}
	sweep := func(t *testing.T, wd world) {
		t.Helper()
		kc := wd.w.kc
		p, err := kc.CoreV1().Pods("fn").Get(context.Background(), wd.name, metav1.GetOptions{})
		if err != nil {
			return
		}
		sweepAsAnotherAgent(t, wd.c, kc, p)
	}
	judge := func(t *testing.T, wd world, committed bool) {
		t.Helper()
		kc, dyn := wd.w.kc, wd.w.dyn
		hit, _, gone := wd.w.result()
		if gone["pods/fn/"+wd.name] {
			return // the fault itself deleted the pod
		}
		there, marked, deleting := podState(kc, "fn", wd.name, types.UID(wd.uid))
		_, rerr := dyn.Resource(dynamoWorkerMetadata).Namespace("fn").Get(context.Background(), wd.name, metav1.GetOptions{})
		if committed {
			if !there || deleting || !marked {
				t.Errorf("a committed rank: there=%v marked=%v deleting=%v (fault at %v)", there, marked, deleting, hit)
				return
			}
			if rerr != nil {
				t.Errorf("a committed rank lost its route: %v (fault at %v)", rerr, hit)
			}
			if phase, _ := podClaim(trackedPod(t, kc, wd.name)); phase != "" {
				t.Errorf("a committed rank kept its claim %q once the API answered (fault at %v)", phase, hit)
			}
			return
		}
		if !apierrors.IsNotFound(rerr) {
			t.Errorf("uncommitted rank left a route: %v (fault at %v)", rerr, hit)
		}
		if there && !deleting {
			t.Errorf("a rank of an attempt that did not commit is left running (fault at %v)", hit)
		}
	}
	for _, committed := range []bool{true, false} {
		base := setup(t, committed, 0, faultError)
		sweep(t, base)
		judge(t, base, committed)
		writes := base.w.writes()
		t.Logf("committed=%v: %d writes: %v", committed, len(writes), writes)
		for _, kind := range faultKinds {
			if kind == faultTakeover {
				continue // no attempt runs to take over in a sweep
			}
			for n := 1; n <= len(writes); n++ {
				t.Run(fmt.Sprintf("committed=%v/%s/%02d", committed, kind, n), func(t *testing.T) {
					wd := setup(t, committed, n, kind)
					sweep(t, wd)
					wd.w.mu.Lock()
					wd.w.off = true
					wd.w.mu.Unlock()
					sweep(t, wd)
					judge(t, wd, committed)
				})
			}
		}
	}
}

// A persistent failure of every write the claim sweep makes, over 50
// events: each event's calls are bounded (the retry budgets), the same
// on every event, and the committed rank is never deleted.
func TestRecoveryFaultSweep_APersistentFailureStaysBounded(t *testing.T) {
	// Wall time spent off CPU used to shorten just one retry window.
	synctest.Test(t, persistentClaimSweepFailure)
}

func persistentClaimSweepFailure(t *testing.T) {
	for _, committed := range []bool{true, false} {
		shortPublishRetries(t)
		setDeleteRetry(t, time.Millisecond, time.Millisecond, 20*time.Millisecond)
		c, kc, leader := groupFixture(t)
		token := newAttemptHead(leader)
		markedWithClaim(t, kc, leader, token)
		d := map[string]string{groupAttemptKey(leader): token}
		if committed {
			d = map[string]string{committedKey(token): commitEntry(time.Now(), token)}
		}
		setRecord(t, kc, d)
		kc.PrependReactor("*", "*", func(a k8stesting.Action) (bool, runtime.Object, error) {
			switch a.GetVerb() {
			case "update", "patch", "delete", "create":
				return true, nil, apierrors.NewInternalError(errors.New("injected: down"))
			}
			return false, nil, nil
		})
		saved := claimLeaseTTL
		claimLeaseTTL = time.Millisecond
		other := &criuAutoRestorer{a: c.a}
		var counts []int
		for i := 0; i < 50; i++ {
			other.claimSweptAt.Range(func(k, _ any) bool { other.claimSweptAt.Delete(k); return true })
			p, err := kc.CoreV1().Pods("fn").Get(context.Background(), leader.Name, metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			before := len(kc.Actions())
			other.considerRestoringClaim(context.Background(), p)
			counts = append(counts, len(kc.Actions())-before)
			time.Sleep(2 * time.Millisecond)
		}
		claimLeaseTTL = saved
		lo, hi := counts[1], counts[1]
		for _, n := range counts[1:] {
			lo, hi = min(lo, n), max(hi, n)
		}
		// Retries within a budget vary with timing; the bound is flat.
		if hi > 2*lo+10 || hi > 200 {
			t.Errorf("committed=%v: calls per event over 50 events range %d..%d: %v", committed, lo, hi, counts)
		}
		if there, _, deleting := podState(kc, "fn", leader.Name, leader.UID); !there || deleting {
			t.Errorf("committed=%v: the rank is gone after 50 failed events", committed)
		}
		t.Logf("committed=%v: calls per event %d..%d", committed, lo, hi)
	}
}

// The capture takeover's writes (takeGroupRecord), each fault kind at its
// N-th write: whether the new record landed or not, the commit of a rank
// that still holds its claim is on the record, and the sweep releases
// that rank rather than delete it.
func TestTakeoverFaultSweep(t *testing.T) {
	run := func(t *testing.T, at int, kind faultKind) (*writeFaults, bool) {
		t.Helper()
		shortPublishRetries(t)
		setDeleteRetry(t, time.Millisecond, time.Millisecond, 20*time.Millisecond)
		c, kc, leader := groupFixture(t)
		c.a.dynClient = fakeDyn()
		token := newAttemptHead(leader)
		p := markedWithClaim(t, kc, leader, token)
		verified := time.Now().Add(-31 * time.Minute).UTC().Format(time.RFC3339)
		setRecord(t, kc, map[string]string{"state": "complete", "captures": "1", "verifiedAt": verified, committedKey(token): commitEntry(time.Now(), token)})
		w := newWriteFaults(kc, c.a.dynClient.(*dynamicfake.FakeDynamicClient), at, kind)
		w.arm()
		_, _ = c.claimGroupRecord(context.Background(), "k1", 0, leader, 2, func(map[string]string) bool { return true })
		w.mu.Lock()
		w.off = true
		w.mu.Unlock()
		if _, _, gone := w.result(); gone["configmaps/nvsnap-system/"+criuGroupConfigMapName("k1")] {
			return w, true // the fault itself deleted the record
		}
		if _, ok := recordData(kc, criuGroupConfigMapName("k1"))[committedKey(token)]; !ok {
			t.Errorf("the record lost the commit of a claimed rank (fault at %v)", w.hit)
		}
		sweepAsAnotherAgent(t, c, kc, p)
		there, marked, deleting := podState(kc, "fn", leader.Name, leader.UID)
		return w, there && marked && !deleting
	}
	base, ok := run(t, 0, faultError)
	if !ok {
		t.Fatal("the unfaulted takeover lost the committed leader")
	}
	writes := base.writes()
	t.Logf("%d writes: %v", len(writes), writes)
	for _, kind := range faultKinds {
		if kind == faultTakeover {
			continue
		}
		for n := 1; n <= len(writes); n++ {
			t.Run(fmt.Sprintf("%s/%02d", kind, n), func(t *testing.T) {
				if w, ok := run(t, n, kind); !ok {
					t.Errorf("the committed leader was deleted (fault at %v)", w.hit)
				}
			})
		}
	}
}

// Both marked and unmarked ranks can have routes. A failed withdrawal
// must leave a claim to retry, with no change to another pod's route.
func TestRestorePublish_UncommittedRoutePrecedesTheRank(t *testing.T) {
	for _, marked := range []bool{false, true} {
		t.Run(fmt.Sprintf("marked=%v", marked), func(t *testing.T) {
			c, kc, leader := groupFixture(t)
			token := newAttemptHead(leader)
			p := markedWithClaim(t, kc, leader, token)
			if !marked {
				delete(p.Annotations, webhook.CRIURestoredAnnotation)
			}
			p.Spec.Containers = kubeRank(p.Namespace, p.Name, string(p.UID), "10.0.0.5", "kubernetes").Spec.Containers
			if _, err := kc.CoreV1().Pods(p.Namespace).Update(t.Context(), p, metav1.UpdateOptions{}); err != nil {
				t.Fatal(err)
			}
			setRecord(t, kc, map[string]string{groupAttemptKey(leader): token})
			dyn := fakeDyn(workerCR("fn", p.Name, p.Name, string(p.UID), true, workerSpec("10.0.0.5")), workerCR("fn", "other", "other", "other-uid", true, workerSpec("10.0.0.6")))
			c.a.dynClient = dyn
			var failed, recovered bool
			dyn.PrependReactor("delete", "*", func(k8stesting.Action) (bool, runtime.Object, error) {
				if recovered {
					return false, nil, nil
				}
				failed = true
				return true, nil, apierrors.NewServiceUnavailable("unavailable")
			})
			sweepAsAnotherAgent(t, c, kc, p)
			if there, _, deleting := podState(kc, "fn", p.Name, p.UID); !failed || !there || deleting {
				t.Fatal("lost the rank before its route could be withdrawn")
			}
			recovered = true
			sweepAsAnotherAgent(t, c, kc, p)
			if there, _, deleting := podState(kc, "fn", p.Name, p.UID); (there && !deleting) || len(routesOwnedBy(t, dyn, "fn", p.UID)) != 0 || len(routesOwnedBy(t, dyn, "fn", "other-uid")) != 1 {
				t.Fatal("failed to remove only the uncommitted rank and its route")
			}
		})
	}
}

// A registration can appear in between a sweep's pod read and its
// route list. Neither a newly cold workload nor an unreadable API is
// evidence that it is safe to remove the route.
func TestRestorePublish_UncommittedRouteRecheck(t *testing.T) {
	for _, fault := range []string{"missing API", "one missing list", "unavailable", "unauthorized", "starts cold", "changed route"} {
		t.Run(fault, func(t *testing.T) {
			c, kc, leader := groupFixture(t)
			token := newAttemptHead(leader)
			p := markedWithClaim(t, kc, leader, token)
			delete(p.Annotations, webhook.CRIURestoredAnnotation)
			p.Spec.Containers = kubeRank(p.Namespace, p.Name, string(p.UID), "10.0.0.5", "kubernetes").Spec.Containers
			if _, err := kc.CoreV1().Pods(p.Namespace).Update(t.Context(), p, metav1.UpdateOptions{}); err != nil {
				t.Fatal(err)
			}
			setRecord(t, kc, map[string]string{groupAttemptKey(leader): token})
			route := workerCR(p.Namespace, p.Name, p.Name, string(p.UID), true, workerSpec("10.0.0.5"))
			route.SetUID("route")
			route.SetResourceVersion("21")
			dyn := fakeDyn(route)
			if fault == "missing API" {
				dyn = fakeDyn()
			}
			c.a.dynClient = dyn
			lists := 0
			recovered := false
			dyn.PrependReactor("list", "*", func(k8stesting.Action) (bool, runtime.Object, error) {
				if recovered {
					return false, nil, nil
				}
				lists++
				switch fault {
				case "missing API", "one missing list":
					if fault == "missing API" || lists == 1 {
						return true, nil, apierrors.NewNotFound(dynamoWorkerMetadata.GroupResource(), "")
					}
				case "unavailable":
					return true, nil, apierrors.NewServiceUnavailable("unavailable")
				case "unauthorized":
					return true, nil, apierrors.NewUnauthorized("denied")
				case "starts cold":
					cur := trackedPod(t, kc, p.Name)
					cur.Annotations[webhook.ColdStartedAnnotation] = "started"
					if err := kc.Tracker().Update(podsGVR, cur, p.Namespace); err != nil {
						t.Fatal(err)
					}
				}
				return false, nil, nil
			})
			deletes := 0
			dyn.PrependReactor("delete", "*", func(act k8stesting.Action) (bool, runtime.Object, error) {
				deletes++
				if fault == "changed route" && !recovered {
					pre := act.(k8stesting.DeleteAction).GetDeleteOptions().Preconditions
					if pre == nil || pre.UID == nil || *pre.UID != route.GetUID() || pre.ResourceVersion == nil || *pre.ResourceVersion != route.GetResourceVersion() {
						t.Fatal("route delete without the listed UID and version")
					}
					return true, nil, apierrors.NewConflict(dynamoWorkerMetadata.GroupResource(), p.Name, errors.New("new route"))
				}
				return false, nil, nil
			})
			sweepAsAnotherAgent(t, c, kc, p)
			recovered = true
			there, _, deleting := podState(kc, p.Namespace, p.Name, p.UID)
			routes := routesOwnedBy(t, dyn, p.Namespace, p.UID)
			if lists == 0 {
				t.Fatal("did not exercise route cleanup")
			}
			switch fault {
			case "missing API", "one missing list":
				if there && !deleting || len(routes) != 0 || lists < 2 {
					t.Fatalf("rank present=%v deleting=%v routes=%v lists=%d", there, deleting, routes, lists)
				}
			case "starts cold":
				if !there || deleting || len(routes) != 1 || deletes != 0 {
					t.Fatal("deleted a newly cold workload or its registration")
				}
			default:
				if !there || deleting || len(routes) != 1 || fault == "changed route" && deletes == 0 {
					t.Fatal("rank or route lost while withdrawal was unconfirmed")
				}
				sweepAsAnotherAgent(t, c, kc, p)
				if there, _, deleting := podState(kc, p.Namespace, p.Name, p.UID); there && !deleting || len(routesOwnedBy(t, dyn, p.Namespace, p.UID)) != 0 {
					t.Fatal("did not recover after the route API answered")
				}
			}
		})
	}
}
