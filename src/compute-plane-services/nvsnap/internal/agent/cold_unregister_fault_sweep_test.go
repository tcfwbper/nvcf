// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The required fault sweep (external review pass 22) over the API calls
// this pass added: the removal of a cold session's restored pod's
// registration before its delete (considerPlaceholder), and the session
// read that gates a namespace capture's verification (considerVerify).
// Each run is judged by the final state of the fake API: no registration
// left once the pod is deleted, no capture verified from a session that
// did not complete, nothing reported done that did not land.

import (
	"context"
	"fmt"
	"testing"
	"testing/synctest"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// coldBed is a restored pod w-0 of ns's own session, cold, with its
// registration; its agent is not the driver.
func coldBed(t *testing.T) (*nsCapture, *fake.Clientset, *corev1.Pod) {
	t.Helper()
	ctx := context.Background()
	const ns, key = "sr-own", "ns2-own"
	kc := fake.NewSimpleClientset()
	a := newTestAgent(t, t.TempDir())
	a.kubeClient = kc
	a.dynClient = fakeDyn(workerCR(ns, "w-0", "w-0", "u-w-0", true, workerSpec("10.0.1.4")))
	a.config.NodeName = "elsewhere"
	n := a.namespaceCapture()
	if _, err := n.sessions.Begin(ctx, ns, key); err != nil {
		t.Fatal(err)
	}
	sess, _ := n.sessions.Get(ctx, ns)
	if _, err := n.sessions.FlipCold(ctx, ns, "the restore session expired"); err != nil {
		t.Fatal(err)
	}
	ph := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "w-0", Namespace: ns, UID: "u-w-0",
		Annotations: map[string]string{nscapture.SessionAnnotation: key, nscapture.SlotAnnotation: "0",
			nscapture.SessionIDAnnotation: nscapture.SessionID(sess), webhook.CRIURestoredAnnotation: "ck-0"}},
		Spec: corev1.PodSpec{NodeName: "node-1"}}
	if _, err := kc.CoreV1().Pods(ns).Create(ctx, ph, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	return n, kc, ph
}

func TestColdUnregisterFaultSweep(t *testing.T) {
	t.Run("marked", func(t *testing.T) { coldUnregisterFaults(t, true) })
	t.Run("unmarked", func(t *testing.T) { coldUnregisterFaults(t, false) })
}

func coldUnregisterFaults(t *testing.T, marked bool) {
	setDeleteRetry(t, time.Millisecond, time.Millisecond, 3*time.Millisecond)
	gvr := schema.GroupVersionResource{Group: dynamoWorkerMetadata.Group, Version: dynamoWorkerMetadata.Version, Resource: dynamoWorkerMetadata.Resource}
	for _, kind := range []faultKind{faultError, faultLanded401, faultLanded409, faultLandedRead500, faultLandedNotFound} {
		t.Run(string(kind), func(t *testing.T) {
			ctx := context.Background()
			n, kc, ph := coldBed(t)
			if !marked {
				delete(ph.Annotations, webhook.CRIURestoredAnnotation)
				if _, err := kc.CoreV1().Pods(ph.Namespace).Update(ctx, ph, metav1.UpdateOptions{}); err != nil {
					t.Fatal(err)
				}
			}
			// A registration of another pod with the same name is outside this undo.
			routes := n.a.dynClient.Resource(dynamoWorkerMetadata).Namespace(ph.Namespace)
			other := workerCR(ph.Namespace, "other", ph.Name, "other-owner", true, workerSpec("10.0.1.5"))
			if _, err := routes.Create(ctx, other, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			dyn := n.a.dynClient.(interface {
				PrependReactor(string, string, k8stesting.ReactionFunc)
				Tracker() k8stesting.ObjectTracker
			})
			down := true
			landed, after := false, 0
			dyn.PrependReactor("*", "dynamoworkermetadatas", func(act k8stesting.Action) (bool, runtime.Object, error) {
				if !down {
					return false, nil, nil
				}
				switch {
				case kind == faultError && act.GetVerb() == "delete":
					return true, nil, apierrors.NewServiceUnavailable("down")
				case kind == faultLandedRead500 && act.GetVerb() == "list" && landed:
					return true, nil, apierrors.NewInternalError(fmt.Errorf("read failed"))
				case act.GetVerb() == "delete" && !landed:
					landed = true
					_ = dyn.Tracker().Delete(gvr, act.GetNamespace(), act.(k8stesting.DeleteAction).GetName())
					if kind == faultLandedRead500 {
						return true, nil, nil
					}
					return true, nil, apierrors.NewServiceUnavailable("reply lost")
				case landed:
					after++
					switch kind {
					case faultLanded401:
						return true, nil, apierrors.NewUnauthorized("token expired")
					case faultLanded409:
						return true, nil, apierrors.NewConflict(gvr.GroupResource(), "w-0", fmt.Errorf("conflict"))
					case faultLandedNotFound:
						return true, nil, apierrors.NewNotFound(gvr.GroupResource(), "w-0")
					}
				}
				return false, nil, nil
			})
			kc.PrependReactor("delete", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
				if down {
					return true, nil, apierrors.NewServiceUnavailable("down")
				}
				return false, nil, nil
			})
			n.considerPlaceholder(ctx, ph) // the fault
			n.considerPlaceholder(ctx, ph) // the next sweep, still faulted
			// Judged from the store, past the faults.
			_, gerr := dyn.Tracker().Get(gvr, ph.Namespace, "w-0")
			if kind == faultError && gerr != nil {
				t.Fatalf("a removal that never landed reads as removed: %v", gerr)
			}
			if kind != faultError && !apierrors.IsNotFound(gerr) {
				t.Fatalf("a removal that landed was undone: %v", gerr)
			}
			if _, err := kc.CoreV1().Pods(ph.Namespace).Get(ctx, ph.Name, metav1.GetOptions{}); err != nil {
				t.Fatalf("the pod should still be present during the outage: %v", err)
			}
			down = false
			n.considerPlaceholder(ctx, ph) // the API is back
			if _, err := routes.Get(ctx, other.GetName(), metav1.GetOptions{}); err != nil {
				t.Fatalf("another owner's registration was removed: %v", err)
			}
			_, gerr = n.a.dynClient.Resource(dynamoWorkerMetadata).Namespace(ph.Namespace).Get(ctx, "w-0", metav1.GetOptions{})
			_, perr := kc.CoreV1().Pods(ph.Namespace).Get(ctx, "w-0", metav1.GetOptions{})
			if !apierrors.IsNotFound(gerr) || !apierrors.IsNotFound(perr) {
				t.Fatalf("final state: registration %v, pod %v; want both gone", gerr, perr)
			}
			t.Logf("%s: final registration gone, pod gone; calls after the landed write %d", kind, after)
		})
	}
}

// A persistent failure of every write over 50 sweeps: each sweep makes
// the same bounded number of calls, and nothing is reported removed.
func TestColdUnregisterFaultSweep_APersistentFailureStaysBounded(t *testing.T) {
	// Execute the retry timers on a virtual clock. Scheduler delay on
	// the host must not change the number of attempts in a sweep.
	synctest.Test(t, persistentColdUnregisterFailure)
}

func persistentColdUnregisterFailure(t *testing.T) {
	setDeleteRetry(t, time.Millisecond, time.Millisecond, 3*time.Millisecond)
	ctx := context.Background()
	n, kc, ph := coldBed(t)
	dyn := n.a.dynClient.(interface {
		PrependReactor(string, string, k8stesting.ReactionFunc)
	})
	calls := 0
	dyn.PrependReactor("*", "dynamoworkermetadatas", func(act k8stesting.Action) (bool, runtime.Object, error) {
		calls++
		if act.GetVerb() == "delete" {
			return true, nil, apierrors.NewServiceUnavailable("down")
		}
		return false, nil, nil
	})
	kc.PrependReactor("delete", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		calls++
		return true, nil, apierrors.NewServiceUnavailable("down")
	})
	var per []int
	for i := 0; i < 50; i++ {
		before := calls
		n.considerPlaceholder(ctx, ph)
		per = append(per, calls-before)
	}
	for _, c := range per {
		// Registration list and delete, then one pod delete at each
		// of 0, 1, 2 and 3 ms (the deadline is inclusive).
		if c != 6 {
			t.Fatalf("calls per sweep %v: want flat and bounded", per)
		}
	}
	if _, err := n.a.dynClient.Resource(dynamoWorkerMetadata).Namespace(ph.Namespace).Get(ctx, "w-0", metav1.GetOptions{}); err != nil {
		t.Fatalf("a removal that never landed reads as removed: %v", err)
	}
	t.Logf("50 sweeps, %d calls each", per[0])
}

// The session read that gates verification: a 500 on it never verifies
// the capture; once it answers, a completed session does.
func TestVerifySessionReadFaultSweep(t *testing.T) {
	ctx := context.Background()
	const ns = "a"
	key := nscapture.RecordKeyPrefix + "sweep"
	kc := fake.NewSimpleClientset()
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.CheckpointDir = t.TempDir()
	sess := restoredSession(t, a.namespaceCapture(), ns, key, true)
	r := restoredPod("a0", time.Now().Add(-8*time.Minute), time.Now().Add(-7*time.Minute))
	r.Namespace, r.UID = ns, "u-a0"
	r.Annotations[nscapture.SessionAnnotation] = key
	r.Annotations[nscapture.SessionIDAnnotation] = nscapture.SessionID(sess)
	r.Status.Phase = corev1.PodRunning
	if _, err := kc.CoreV1().Pods(ns).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	rec := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: a.criuFailedNamespace()},
		Data: map[string]string{"state": criuGroupStateVerifying, groupRestoredPodsKey: "u-a0/main", "sourceNamespace": ns}}
	if _, err := kc.CoreV1().ConfigMaps(rec.Namespace).Create(ctx, rec, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	down := true
	kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if down && act.(k8stesting.GetAction).GetName() == nscapture.SessionName(ns) {
			return true, nil, apierrors.NewInternalError(fmt.Errorf("read failed"))
		}
		return false, nil, nil
	})
	state := func() string {
		got, _ := kc.CoreV1().ConfigMaps(rec.Namespace).Get(ctx, rec.Name, metav1.GetOptions{})
		return got.Data["state"]
	}
	for i := 0; i < 50; i++ {
		a.criuRestorer().considerVerify(ctx, &r, restoredRef{container: "main", group: key, instance: "u-a0/main"})
	}
	if s := state(); s != criuGroupStateVerifying {
		t.Fatalf("verified with its session unreadable: %s", s)
	}
	down = false
	a.criuRestorer().considerVerify(ctx, &r, restoredRef{container: "main", group: key, instance: "u-a0/main"})
	if s := state(); s != criuGroupStateComplete {
		t.Fatalf("not verified once its completed session reads: %s", s)
	}
}
