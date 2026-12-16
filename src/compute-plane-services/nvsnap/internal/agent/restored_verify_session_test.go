// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// A namespace restore's pods serving verify its capture, or clear its
// failed restores, only once their own session is completed: pods Ready
// for restoredServedFor in a session whose completion never landed are
// not a served restore (the session expires cold and its pods are
// deleted). External review pass 22, P2.
func TestNamespaceRestoreServesOnlyOnceItsSessionIsCompleted(t *testing.T) {
	const ns = "a"
	key := nscapture.RecordKeyPrefix + "unfinished"
	for _, tc := range []struct {
		name      string
		state     string // the record's
		completed bool   // the session's
		want      func(d map[string]string) bool
	}{
		{"verifying, session not completed", criuGroupStateVerifying, false, func(d map[string]string) bool { return d["state"] == criuGroupStateVerifying }},
		{"verifying, session completed", criuGroupStateVerifying, true, func(d map[string]string) bool { return d["state"] == criuGroupStateComplete }},
		{"failed restores, session not completed", criuGroupStateComplete, false, func(d map[string]string) bool { return d[groupRestoreFailuresKey] == "1" }},
		{"failed restores, session completed", criuGroupStateComplete, true, func(d map[string]string) bool { return d[groupRestoreFailuresKey] == "" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			kc := fake.NewSimpleClientset()
			a := &Agent{kubeClient: kc, log: quietLog()}
			a.config.CheckpointDir = t.TempDir()
			n := a.namespaceCapture()
			sess := restoredSession(t, n, ns, key, tc.completed)
			r := restoredPod("a0", time.Now().Add(-8*time.Minute), time.Now().Add(-7*time.Minute))
			r.Namespace, r.UID = ns, "u-a0"
			r.Annotations[nscapture.SessionAnnotation] = key
			r.Annotations[nscapture.SessionIDAnnotation] = nscapture.SessionID(sess)
			r.Status.Phase = corev1.PodRunning
			data := map[string]string{"state": tc.state, groupRestoredPodsKey: "u-a0/main", "sourceNamespace": ns}
			if tc.state == criuGroupStateComplete {
				data[groupRestoreFailuresKey] = "1"
			}
			rec := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: a.criuFailedNamespace()}, Data: data}
			for _, o := range []any{&r, rec} {
				var err error
				switch o := o.(type) {
				case *corev1.Pod:
					_, err = kc.CoreV1().Pods(ns).Create(ctx, o, metav1.CreateOptions{})
				case *corev1.ConfigMap:
					_, err = kc.CoreV1().ConfigMaps(o.Namespace).Create(ctx, o, metav1.CreateOptions{})
				}
				if err != nil {
					t.Fatal(err)
				}
			}
			a.criuRestorer().considerVerify(ctx, &r, restoredRef{container: "main", group: key, instance: "u-a0/main"})
			got, err := kc.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, rec.Name, metav1.GetOptions{})
			if err != nil || !tc.want(got.Data) {
				t.Fatalf("record %v (%v)", got.Data, err)
			}
		})
	}
}

// restoredSession opens ns's session for key and moves it to restored by
// a driver, completed or not.
func restoredSession(t *testing.T, n *nsCapture, ns, key string, completed bool) *nscapture.Session {
	t.Helper()
	ctx := context.Background()
	if _, err := n.sessions.Begin(ctx, ns, key); err != nil {
		t.Fatal(err)
	}
	sess, _ := n.sessions.Get(ctx, ns)
	if moved, err := n.sessions.BeginRestore(ctx, ns, sess, "driver"); !moved || err != nil {
		t.Fatalf("begin %v %v", moved, err)
	}
	mine := *sess
	mine.State, mine.Restorer = nscapture.SessionRestoring, "driver"
	if moved, err := n.sessions.EndRestore(ctx, ns, &mine, nscapture.SessionRestored, ""); !moved || err != nil {
		t.Fatalf("end %v %v", moved, err)
	}
	if completed {
		done, _ := n.sessions.Get(ctx, ns)
		if moved, err := n.sessions.MarkCompleted(ctx, ns, done); !moved || err != nil {
			t.Fatalf("complete %v %v", moved, err)
		}
	}
	out, _ := n.sessions.Get(ctx, ns)
	return out
}
