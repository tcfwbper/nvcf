// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Pass-17 review: a group restore's end acts only on the pods it chose,
// by the UIDs it chose them under, never on a fresh list of the instance
// (finding 1); and a restore is declared restored only if it is still
// the instance's attempt after its last write, a superseded one
// withdrawing its routes and deleting the ranks it marked, by UID
// (finding 2).

import (
	"context"
	"errors"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	"k8s.io/client-go/kubernetes"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	typedcorev1 "k8s.io/client-go/kubernetes/typed/core/v1"
	k8stesting "k8s.io/client-go/testing"
	k8sevents "k8s.io/client-go/tools/record"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// replaceInTracker replaces the named pods of namespace fn with same-named
// pods of UID "b-"+name, as a rollout does, through the tracker (safe
// inside the clients' reactors). restored marks the replacements restored
// and gives each a route of its own, as their own restore would.
func replaceInTracker(t *testing.T, kc *k8sfake.Clientset, dyn *dynamicfake.FakeDynamicClient, restored bool, names ...string) {
	t.Helper()
	gvr := corev1.SchemeGroupVersion.WithResource("pods")
	for i, n := range names {
		o, err := kc.Tracker().Get(gvr, "fn", n)
		if err != nil {
			t.Fatal(err)
		}
		b := o.(*corev1.Pod).DeepCopy()
		if err := kc.Tracker().Delete(gvr, "fn", n); err != nil {
			t.Fatal(err)
		}
		b.UID, b.ResourceVersion = types.UID("b-"+n), ""
		delete(b.Annotations, webhook.CRIURestoredAnnotation)
		delete(b.Annotations, restoreClaimAnnotation) // a new pod, from the template
		if restored {
			b.Annotations[webhook.CRIURestoredAnnotation] = "by-the-newer-restore"
		}
		if err := kc.Tracker().Add(b); err != nil {
			t.Fatal(err)
		}
		if restored {
			if err := dyn.Tracker().Create(dynamoWorkerMetadata, workerCR("fn", "route-b-"+n, n, string(b.UID), true, workerSpecID(b.Status.PodIP, int64(3000+i))), "fn"); err != nil {
				t.Fatal(err)
			}
		}
	}
}

// recordNewerAttempt writes, straight to the record, the attempt entry of
// a newer restore driven by driver that restored ranks.
func recordNewerAttempt(t *testing.T, kc *k8sfake.Clientset, leader *corev1.Pod, driver types.UID, ranks ...types.UID) {
	t.Helper()
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	o, err := kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
	if err != nil {
		t.Fatal(err)
	}
	cm := o.(*corev1.ConfigMap).DeepCopy()
	rs := make([]string, len(ranks))
	for i, r := range ranks {
		rs[i] = string(r)
	}
	cm.Data[groupAttemptKey(leader)] = "fn/" + string(driver) + "@" + time.Now().UTC().Format(time.RFC3339) + ";" + strings.Join(rs, ",")
	if err := kc.Tracker().Update(gvr, cm, "nvsnap-system"); err != nil {
		t.Fatal(err)
	}
}

// assertReplacementsSurvive checks that each named pod is its
// replacement ("b-"+name), and, when routed, that its route is there.
func assertReplacementsSurvive(t *testing.T, kc *k8sfake.Clientset, dyn *dynamicfake.FakeDynamicClient, routed bool, names ...string) {
	t.Helper()
	ctx := context.Background()
	for _, n := range names {
		p, err := kc.CoreV1().Pods("fn").Get(ctx, n, metav1.GetOptions{})
		if err != nil || p.UID != types.UID("b-"+n) {
			t.Errorf("%s: replacement deleted by the older restore's end (%v)", n, err)
			continue
		}
		if !routed {
			continue
		}
		if _, err := dyn.Resource(dynamoWorkerMetadata).Namespace("fn").Get(ctx, "route-b-"+n, metav1.GetOptions{}); err != nil {
			t.Errorf("%s: the replacement's route was removed by the older restore's end (%v)", n, err)
		}
		if p.Annotations[webhook.CRIURestoredAnnotation] != "by-the-newer-restore" {
			t.Errorf("%s: the replacement's restored mark was changed to %q", n, p.Annotations[webhook.CRIURestoredAnnotation])
		}
	}
}

// Finding 1, the reviewer's scenario: while the restore's watch entry
// write is in flight, every rank is replaced, and a newer restore
// restores, routes and marks the replacements. The write fails. The older
// restore's end touches none of them: not by a fresh list, not by UID.
func TestPass17_FailedWatchWriteSparesReplacedRanks(t *testing.T) {
	for _, unreadable := range []bool{false, true} {
		t.Run(map[bool]string{false: "newer attempt recorded", true: "record unreadable at the end"}[unreadable], func(t *testing.T) {
			c, kc, leader, dyn := kubeGroupRestoreFixture(t)
			uidDeleteKube(kc)
			saved := restoreInstance
			t.Cleanup(func() { restoreInstance = saved })
			restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
				return &GroupRestoreResult{}, nil
			}
			replaced := false
			broken := false
			kc.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
				if !strings.HasPrefix(act.(k8stesting.CreateAction).GetObject().(metav1.Object).GetName(), restoredWatchPrefix) {
					return false, nil, nil
				}
				if !replaced {
					replaced = true
					replaceInTracker(t, kc, dyn, true, "kimi-0", "kimi-1")
					if unreadable {
						broken = true
					} else {
						recordNewerAttempt(t, kc, leader, "b-kimi-0", "b-kimi-0", "b-kimi-1")
					}
				}
				return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
			})
			kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
				if broken && act.(k8stesting.GetAction).GetName() == criuGroupConfigMapName("k1") {
					return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
				}
				return false, nil, nil
			})
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			c.restoreGroup(ctx, leader, "k1", 2)
			if !replaced {
				t.Fatal("the watch entry was never written")
			}
			assertReplacementsSurvive(t, kc, dyn, true, "kimi-0", "kimi-1")
		})
	}
}

// Finding 1, the same class on the other ends of a restore that chose its
// ranks: the follower is replaced while the restore runs, and the restore
// fails (ran and failed, or an address collision). The end deletes only
// the pods the restore chose, by their UIDs: never the replacement.
func TestPass17_RestoreEndSparesARankReplacedDuringIt(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
	}{
		{"restore ran and failed", &groupRestoreFailure{err: errors.New("restore: boom")}},
		{"restore did not run", errors.New("a pod has no IP")},
		{"address collision", &addressCollision{Pods: []string{"fn/kimi-1"}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				c, kc, leader, dyn := kubeGroupRestoreFixture(t)
				casConfigMaps(kc) // lease cleanup can race the retry for the same record
				c.a.events = k8sevents.NewFakeRecorder(16)
				uidDeleteKube(kc)
				calls := 0
				retried := make(chan struct{})
				saved := restoreInstance
				t.Cleanup(func() { restoreInstance = saved })
				restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
					// A collision on the follower immediately starts a fresh
					// attempt. Only the original attempt races the rollout.
					calls++
					if calls == 2 {
						close(retried)
					}
					if calls > 1 {
						return &GroupRestoreResult{}, nil
					}
					replaceInTracker(t, kc, dyn, false, "kimi-1")
					return nil, tc.err
				}
				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
				defer cancel()
				c.restoreGroup(ctx, leader, "k1", 2)
				if tc.name == "address collision" {
					// Wait alone can return during the conflict retry's backoff.
					select {
					case <-retried:
					case <-ctx.Done():
						t.Fatal("address collision was not retried")
					}
				}
				synctest.Wait()
				assertReplacementsSurvive(t, kc, dyn, false, "kimi-1")
				if tc.name == "address collision" && calls != 2 {
					t.Errorf("got %d attempts, want the original and its retry", calls)
				}
			})
		})
	}
}

// Finding 2: a newer restore takes the instance over during the last
// rank's restored mark. The older restore is not declared restored: its
// routes are withdrawn, and the ranks it marked are deleted by the UIDs it
// marked them under. None is left running a restored engine unmarked,
// where a newer restore would take it for a placeholder and restore into
// it again. The newer attempt keeps the instance, and its leader stays.
func TestPass17_SupersededDuringTheFinalMarkDeletesItsMarkedRanks(t *testing.T) {
	var f *publishFixture
	var b *corev1.Pod
	f = newPublishFixture(t, nil, func(n int) {
		if n == 2 {
			b = f.supersede(t, false)
		}
	})
	uidDeleteKube(f.kc)
	before := groupData(t, f.kc)[groupRestoredPodsKey]
	f.run(t)
	if len(f.marks) != 2 || f.marks[0] != "kimi-0" || f.marks[1] != "kimi-1" {
		t.Fatalf("marks=%v: want the takeover during the follower's mark", f.marks)
	}
	if r := f.routesLeft(t); len(r) != 0 {
		t.Errorf("routes=%v: a superseded restore left its routes published", r)
	}
	for _, n := range []string{"kimi-0", "kimi-1"} {
		if p, err := f.kc.CoreV1().Pods("fn").Get(context.Background(), n, metav1.GetOptions{}); err == nil && p.DeletionTimestamp == nil && f.deletes[n] == 0 {
			t.Errorf("%s: a rank the superseded restore marked restored was left running with no route", n)
		}
		p, err := f.kc.CoreV1().Pods("fn").Get(context.Background(), n, metav1.GetOptions{})
		if err == nil {
			if _, _, ready := criuRestoreTarget(p); ready {
				t.Errorf("%s: a pod running the superseded restore's engine is a restore target again", n)
			}
		}
	}
	if f.deletes["kimi-0b"] != 0 {
		t.Errorf("deletes=%v: the newer restore's leader was deleted", f.deletes)
	}
	if d := groupData(t, f.kc)[groupRestoredPodsKey]; d != before {
		t.Errorf("restoredPods=%q: a superseded restore was recorded restored", d)
	}
	if _, driver, _ := parseAttempt(groupData(t, f.kc)[groupAttemptKey(f.leader)]); b == nil || driver != b.UID {
		t.Errorf("attempt driver=%s: the newer attempt lost the instance", driver)
	}
}

// Finding 2, the fence on that delete: a rank replaced after the older
// restore marked it (the newer restore restored, routed and marked the
// replacement) is not deleted: the delete is bound to the UID the older
// restore marked, and only its own routes are withdrawn.
func TestPass17_SupersededDeleteSparesARankReplacedSince(t *testing.T) {
	var f *publishFixture
	superseded := false
	f = newPublishFixture(t, nil, func(n int) {
		if n == 2 {
			f.supersede(t, false)
			superseded = true
		}
	})
	uidDeleteKube(f.kc)
	dyn := f.c.a.dynClient.(*dynamicfake.FakeDynamicClient)
	gvr := corev1.SchemeGroupVersion.WithResource("pods")
	replaced := false
	// The older restore's check after its last mark reads the record: by
	// then the follower it marked has been replaced.
	f.kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if !superseded || replaced || act.(k8stesting.GetAction).GetName() != criuGroupConfigMapName("k1") || len(f.marks) < 2 {
			return false, nil, nil
		}
		o, err := f.kc.Tracker().Get(gvr, "fn", "kimi-1")
		if err != nil || o.(*corev1.Pod).Annotations[webhook.CRIURestoredAnnotation] == "" {
			return false, nil, nil // the older mark has not landed yet
		}
		replaced = true
		replaceInTracker(t, f.kc, dyn, true, "kimi-1")
		return false, nil, nil
	})
	f.run(t)
	if !replaced {
		t.Fatal("the follower was never replaced after its mark")
	}
	assertReplacementsSurvive(t, f.kc, dyn, true, "kimi-1")
	if p, err := f.kc.CoreV1().Pods("fn").Get(context.Background(), "kimi-0", metav1.GetOptions{}); err == nil && p.DeletionTimestamp == nil && f.deletes["kimi-0"] == 0 {
		t.Error("the leader the superseded restore marked was left running with no route")
	}
}

// Finding 1, the same class before the restore runs: the follower is
// replaced while the registrations are written, and the write fails. The
// restore's end deletes only the pods it chose, by their UIDs.
func TestPass17_RegistrationFailureSparesARankReplacedDuringIt(t *testing.T) {
	c, kc, leader, dyn := kubeGroupRestoreFixture(t)
	uidDeleteKube(kc)
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	ran := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran = true
		return &GroupRestoreResult{}, nil
	}
	replaced := false
	kc.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.GetNamespace() != "fn" {
			return false, nil, nil
		}
		if !replaced {
			replaced = true
			replaceInTracker(t, kc, dyn, false, "kimi-1")
		}
		return true, nil, apierrors.NewForbidden(corev1.Resource("configmaps"), "claim", errors.New("denied"))
	})
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	c.restoreGroup(ctx, leader, "k1", 2)
	if !replaced || ran {
		t.Fatalf("replaced=%v ran=%v: want the registration write to fail before the restore", replaced, ran)
	}
	assertReplacementsSurvive(t, kc, dyn, false, "kimi-1")
	// The leader it still owns is ended: the exit did clean up.
	if p, err := kc.CoreV1().Pods("fn").Get(context.Background(), "kimi-0", metav1.GetOptions{}); err == nil && p.UID == leader.UID && p.DeletionTimestamp == nil {
		t.Error("the registration failure left the leader it still owns running")
	}
}

// Finding 1, the same class on the exits between choosing the ranks and
// the restore: the driver check, the shared-companions check and the
// companion claim. The follower is replaced while each runs, and each
// refuses: the restore's end deletes only the pods it chose.
func TestPass17_ExitsBeforeTheRestoreSpareARankReplacedDuringThem(t *testing.T) {
	for _, exit := range []string{"driver mismatch", "shared companions", "companion claimed"} {
		t.Run(exit, func(t *testing.T) {
			c, kc, leader, dyn := kubeGroupRestoreFixture(t)
			uidDeleteKube(kc)
			saved, savedShared, savedClaim, savedDriver := restoreInstance, restoreSharedReason, claimInstanceCompanions, groupDriverCheck
			t.Cleanup(func() {
				restoreInstance, restoreSharedReason, claimInstanceCompanions, groupDriverCheck = saved, savedShared, savedClaim, savedDriver
			})
			ran := false
			restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
				ran = true
				return &GroupRestoreResult{}, nil
			}
			replaced := false
			replace := func() {
				if !replaced {
					replaced = true
					replaceInTracker(t, kc, dyn, false, "kimi-1")
				}
			}
			switch exit {
			case "driver mismatch":
				groupDriverCheck = func(*criuAutoRestorer, context.Context, string, []*corev1.Pod) string {
					replace()
					return "rank kimi-0 is on node node-kimi-0, which runs driver 580; the capture was taken under 570"
				}
			case "shared companions":
				calls := 0
				restoreSharedReason = func(*criuAutoRestorer, context.Context, *corev1.Pod, string) (string, error) {
					if calls++; calls == 1 {
						return "", nil // before the ranks are chosen
					}
					replace()
					return "the namespace runs several instances that share companions", nil
				}
			case "companion claimed":
				claimInstanceCompanions = func(context.Context, kubernetes.Interface, []*corev1.Pod, *corev1.Pod) error {
					replace()
					return errCompanionClaimed{pod: "etcd-0", by: "another-leader"}
				}
			}
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			c.restoreGroup(ctx, leader, "k1", 2)
			if !replaced || ran {
				t.Fatalf("replaced=%v ran=%v: want the %s exit before the restore", replaced, ran, exit)
			}
			assertReplacementsSurvive(t, kc, dyn, false, "kimi-1")
		})
	}
}

// Delay the answer to a claim create that found the previous attempt's
// claim. The previous attempt can delete it before the retry reads it.
type collisionKube struct {
	kubernetes.Interface
	released <-chan struct{}
}

func (k collisionKube) CoreV1() typedcorev1.CoreV1Interface {
	return collisionCore{k.Interface.CoreV1(), k.released}
}

type collisionCore struct {
	typedcorev1.CoreV1Interface
	released <-chan struct{}
}

func (c collisionCore) ConfigMaps(ns string) typedcorev1.ConfigMapInterface {
	return collisionClaims{c.CoreV1Interface.ConfigMaps(ns), c.released}
}

type collisionClaims struct {
	typedcorev1.ConfigMapInterface
	released <-chan struct{}
}

func (c collisionClaims) Create(ctx context.Context, cm *corev1.ConfigMap, opts metav1.CreateOptions) (*corev1.ConfigMap, error) {
	got, err := c.ConfigMapInterface.Create(ctx, cm, opts)
	if strings.HasPrefix(cm.Name, instanceClaimPrefix) && apierrors.IsAlreadyExists(err) {
		select {
		case <-c.released:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	return got, err
}

func TestAddressCollisionReleasesInstanceClaimsBeforeRetry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c, kc, leader, dyn := kubeGroupRestoreFixture(t)
		enforceConfigMapVersions(kc)
		uidDeleteKube(kc)
		c.a.events = k8sevents.NewFakeRecorder(16)
		released := make(chan struct{})
		c.a.kubeClient = collisionKube{kc, released}
		saved, hook := restoreInstance, claimReleaseReadHook
		t.Cleanup(func() { restoreInstance, claimReleaseReadHook = saved, hook })
		// Let a concurrent retry try to take over the leader's claim
		// before the first attempt sends its delete.
		releases := 0
		claimReleaseReadHook = func() {
			releases++
			synctest.Wait()
		}
		calls := 0
		restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
			calls++
			if calls == 1 {
				replaceInTracker(t, kc, dyn, false, "kimi-1")
				return nil, &addressCollision{Pods: []string{"fn/kimi-1"}}
			}
			return &GroupRestoreResult{}, nil
		}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		c.restoreGroup(ctx, leader, "k1", 2)
		close(released)
		<-ctx.Done()
		synctest.Wait()
		if calls != 2 {
			t.Fatalf("got %d restore calls, want the collision and its retry; pods left %v", calls, remainingPods(t, kc))
		}
		if releases != 2 {
			t.Fatalf("released %d instance claims, want one for each original rank", releases)
		}
		assertReplacementsSurvive(t, kc, dyn, false, "kimi-1")
		for _, p := range namedPods(t, kc, "fn", "kimi-0", "kimi-1") {
			if p.Annotations[webhook.CRIURestoredAnnotation] == "" {
				t.Errorf("retry did not mark %s restored", p.Name)
			}
		}
	})
}
