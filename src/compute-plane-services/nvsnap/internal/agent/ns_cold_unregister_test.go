// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// A restored pod whose own session ended cold has its registrations
// removed before it is deleted: a delete that fails leaves the pod, and a
// registration left with it would keep traffic routed to a worker of a
// cohort that is no longer a restore. One of a session that is not cold
// keeps its registration. External review pass 22, P1-3.
func TestConsiderPlaceholder_AColdSessionsRestoredPodIsUnregisteredBeforeItsDelete(t *testing.T) {
	for _, cold := range []bool{true, false} {
		t.Run(map[bool]string{true: "cold", false: "pending"}[cold], func(t *testing.T) {
			ctx := context.Background()
			const ns, key = "sr-own", "ns2-own"
			setDeleteRetry(t, time.Millisecond, time.Millisecond, 5*time.Millisecond)
			kc := fake.NewSimpleClientset()
			a := newTestAgent(t, t.TempDir())
			a.kubeClient = kc
			a.dynClient = fakeDyn(workerCR(ns, "w-0", "w-0", "u-w-0", true, workerSpec("10.0.1.4")))
			a.config.NodeName = "elsewhere" // not driven here
			n := a.namespaceCapture()
			if _, err := n.sessions.Begin(ctx, ns, key); err != nil {
				t.Fatal(err)
			}
			sess, _ := n.sessions.Get(ctx, ns)
			if cold {
				if _, err := n.sessions.FlipCold(ctx, ns, "the restore session expired"); err != nil {
					t.Fatal(err)
				}
			}
			ph := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "w-0", Namespace: ns, UID: "u-w-0",
				Annotations: map[string]string{nscapture.SessionAnnotation: key, nscapture.SlotAnnotation: "0",
					nscapture.SessionIDAnnotation: nscapture.SessionID(sess), webhook.CRIURestoredAnnotation: "ck-0"}},
				Spec: corev1.PodSpec{NodeName: "node-1"}}
			if _, err := kc.CoreV1().Pods(ns).Create(ctx, ph, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			deletes := 0
			kc.PrependReactor("delete", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
				deletes++
				return true, nil, apierrors.NewServiceUnavailable("the API server refused")
			})
			n.considerPlaceholder(ctx, ph)
			_, err := a.dynClient.Resource(dynamoWorkerMetadata).Namespace(ns).Get(ctx, "w-0", metav1.GetOptions{})
			if cold && (deletes == 0 || !apierrors.IsNotFound(err)) {
				t.Fatalf("%d pod deletes; the registration of the cold session's restored pod (err %v), want removed", deletes, err)
			}
			if !cold && (deletes != 0 || err != nil) {
				t.Fatalf("%d pod deletes; the registration of a pending session's pod: %v, want kept", deletes, err)
			}
		})
	}
}
