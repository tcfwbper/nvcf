// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A rank replaced (or deleted) between the restore and its restored mark
// is not marked (errRankNotMarked), and the restore is not declared
// restored: it ends through endGroup, never recorded with the gone pod's
// UID.

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

func TestRestoreAttempt_RankReplacedBeforeItsMarkIsNotDeclaredRestored(t *testing.T) {
	for _, gone := range []bool{false, true} {
		t.Run(map[bool]string{false: "replaced", true: "deleted"}[gone], func(t *testing.T) {
			var f *publishFixture
			replaced := false
			f = newPublishFixture(t, nil, func(n int) {
				if n == 2 && !replaced {
					replaced = true
					if gone {
						if err := f.kc.Tracker().Delete(corev1.SchemeGroupVersion.WithResource("pods"), "fn", "kimi-1"); err != nil {
							t.Fatal(err)
						}
						return
					}
					replaceInTracker(t, f.kc, f.c.a.dynClient.(*dynamicfake.FakeDynamicClient), false, "kimi-1")
				}
			})
			uidPatchKube(f.kc)
			uidDeleteKube(f.kc)
			before := groupData(t, f.kc)[groupRestoredPodsKey]
			f.run(t)
			if !replaced {
				t.Fatal("never replaced")
			}
			if after := groupData(t, f.kc)[groupRestoredPodsKey]; after != before {
				t.Errorf("restoredPods=%q: declared restored though kimi-1 was not marked", after)
			}
			if p, err := f.kc.CoreV1().Pods("fn").Get(context.Background(), "kimi-1", metav1.GetOptions{}); err == nil && p.UID == "b-kimi-1" && p.Annotations[webhook.CRIURestoredAnnotation] != "" {
				t.Error("the replacement was marked restored")
			}
			if p, err := f.kc.CoreV1().Pods("fn").Get(context.Background(), "kimi-0", metav1.GetOptions{}); err == nil && p.DeletionTimestamp == nil && f.deletes["kimi-0"] == 0 {
				t.Error("the marked leader of a restore that did not finish was left running")
			}
		})
	}
}

// uidPatchKube refuses a pod patch whose body names another uid than the
// pod's (Conflict), as the API server does. It runs behind the reactors a
// test added before it, just ahead of the tracker's own.
func uidPatchKube(kc *k8sfake.Clientset) {
	kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		p := act.(k8stesting.PatchAction)
		var body struct {
			Metadata struct {
				UID string `json:"uid"`
			} `json:"metadata"`
		}
		if json.Unmarshal(p.GetPatch(), &body) != nil || body.Metadata.UID == "" {
			return false, nil, nil
		}
		o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("pods"), p.GetNamespace(), p.GetName())
		if err != nil {
			return false, nil, nil
		}
		if string(o.(*corev1.Pod).UID) != body.Metadata.UID {
			return true, nil, apierrors.NewConflict(corev1.Resource("pods"), p.GetName(), errors.New("Precondition failed: UID"))
		}
		return false, nil, nil
	})
	chain := kc.ReactionChain
	last := len(chain) - 1
	kc.ReactionChain = append(append(append([]k8stesting.Reactor{}, chain[1:last]...), chain[0]), chain[last])
}
