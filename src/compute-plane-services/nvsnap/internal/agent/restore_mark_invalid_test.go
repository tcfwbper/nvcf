// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/validation/field"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// An Invalid restored-mark patch is a replacement only when the pod's UID
// changed (or it is gone). Invalid for another reason (the annotations
// past their size limit) is a failed mark: returned, so the caller
// disposes of the placeholder rather than call it restored.
func TestMarkRestored_InvalidIsAReplacementOnlyWhenTheUIDChanged(t *testing.T) {
	defer func(r struct{ first, most, total time.Duration }) { markRestoredRetry = r }(markRestoredRetry)
	markRestoredRetry.first, markRestoredRetry.most, markRestoredRetry.total = time.Millisecond, time.Millisecond, 10*time.Millisecond
	invalid := apierrors.NewInvalid(schema.GroupKind{Kind: "Pod"}, "w-0",
		field.ErrorList{field.TooLong(field.NewPath("metadata", "annotations"), "", 256*1024)})
	for _, tc := range []struct {
		name     string
		replaced bool
		deleted  bool
		wantNot  bool // errRankNotMarked
	}{
		{"same pod, annotations too long", false, false, false},
		{"replaced at the patch", true, false, true},
		{"deleted at the patch", false, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "w-0", UID: "u-0"}}
			kc := k8sfake.NewSimpleClientset(pod)
			kc.PrependReactor("patch", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
				if tc.deleted {
					_ = kc.Tracker().Delete(corev1.SchemeGroupVersion.WithResource("pods"), "fn", "w-0")
				}
				if tc.replaced {
					gvr := corev1.SchemeGroupVersion.WithResource("pods")
					_ = kc.Tracker().Delete(gvr, "fn", "w-0")
					_ = kc.Tracker().Add(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "w-0", UID: "u-1"}})
				}
				return true, nil, invalid
			})
			a := &Agent{kubeClient: kc, log: quietLog()}
			err := a.markRestoredConfirmed(ctx, "fn", "w-0", "u-0", time.Now(), quietEntry())
			if err == nil || errors.Is(err, errRankNotMarked) != tc.wantNot {
				t.Fatalf("markRestoredConfirmed = %v; want an error, errRankNotMarked %v", err, tc.wantNot)
			}
			if tc.deleted {
				return
			}
			if merr := a.markRestored(ctx, "fn", "w-0", "u-0", time.Now(), quietEntry()); (merr == nil) != tc.wantNot {
				t.Errorf("markRestored = %v; a failed mark of the same pod must be returned", merr)
			}
		})
	}
}
