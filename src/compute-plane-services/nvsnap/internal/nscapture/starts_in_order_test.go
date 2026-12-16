// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
)

// StartsInOrder reads the controller's spec: a StatefulSet of several
// pods not Parallel, a LeaderWorkerSet LeaderReady with workers. Nothing
// else, and a controller none of whose pods is a member, does not count.
func TestStartsInOrder(t *testing.T) {
	for _, tc := range []struct {
		name, gk string
		obj      *unstructured.Unstructured
		ordered  bool
	}{
		{"StatefulSet default policy", "apps/StatefulSet", ctrlObj("apps/v1", "StatefulSet", "w", 2, nil), true},
		{"StatefulSet OrderedReady", "apps/StatefulSet", ctrlObj("apps/v1", "StatefulSet", "w", 3, map[string]any{"podManagementPolicy": "OrderedReady"}), true},
		{"StatefulSet Parallel", "apps/StatefulSet", ctrlObj("apps/v1", "StatefulSet", "w", 3, map[string]any{"podManagementPolicy": "Parallel"}), false},
		{"StatefulSet of one pod", "apps/StatefulSet", ctrlObj("apps/v1", "StatefulSet", "etcd", 1, nil), false},
		{"LWS LeaderReady", "leaderworkerset.x-k8s.io/LeaderWorkerSet", ctrlObj("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet", "l", 1,
			map[string]any{"startupPolicy": "LeaderReady", "leaderWorkerTemplate": map[string]any{"size": int64(4)}}), true},
		{"LWS LeaderReady, size unset", "leaderworkerset.x-k8s.io/LeaderWorkerSet", ctrlObj("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet", "l", 1,
			map[string]any{"startupPolicy": "LeaderReady"}), true},
		{"LWS LeaderReady, leader only", "leaderworkerset.x-k8s.io/LeaderWorkerSet", ctrlObj("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet", "l", 1,
			map[string]any{"startupPolicy": "LeaderReady", "leaderWorkerTemplate": map[string]any{"size": int64(1)}}), false},
		{"LWS LeaderCreated", "leaderworkerset.x-k8s.io/LeaderWorkerSet", ctrlObj("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet", "l", 1,
			map[string]any{"startupPolicy": "LeaderCreated", "leaderWorkerTemplate": map[string]any{"size": int64(4)}}), false},
		{"Grove PodClique", "grove.io/PodClique", ctrlObj("grove.io/v1alpha1", "PodClique", "c", 4, map[string]any{"startsAfter": []any{"prefill"}}), false},
		{"Deployment", "apps/Deployment", ctrlObj("apps/v1", "Deployment", "d", 4, nil), false},
	} {
		n, _, _ := unstructured.NestedInt64(tc.obj.Object, "spec", "replicas")
		if got := StartsInOrder(tc.gk, tc.obj.Object, int32(n)); (got != "") != tc.ordered {
			t.Errorf("%s: %q", tc.name, got)
		}
	}
	member := newPod("ns", "w-0", ownedBy("apps/v1", "StatefulSet", "w"))
	ordered := Controller{Kind: "StatefulSet", Name: "w", UID: "StatefulSet/w", Replicas: 2, InOrder: "in order"}
	if why := orderedStart([]Controller{ordered}, []*corev1.Pod{member}); why != "in order" {
		t.Errorf("a member's controller: %q", why)
	}
	other := newPod("ns", "d-0", ownedBy("apps/v1", "ReplicaSet", "d"))
	if why := orderedStart([]Controller{ordered}, []*corev1.Pod{other}); why != "" {
		t.Errorf("a controller of no member (its pods left out): %q", why)
	}
	// Through the controllers it runs its pods by: a LeaderWorkerSet over
	// its leaders' StatefulSet.
	lws := Controller{Kind: "LeaderWorkerSet", Name: "l", UID: "LeaderWorkerSet/l", Replicas: 1, InOrder: "leader ready"}
	leaders := Controller{Kind: "StatefulSet", Name: "l", UID: "StatefulSet/l", Replicas: 1, Owners: []metav1.OwnerReference{ownerRef("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet", "l")}}
	leader := newPod("ns", "l-0", ownedBy("apps/v1", "StatefulSet", "l"))
	if why := orderedStart([]Controller{leaders, lws}, []*corev1.Pod{leader}); why != "leader ready" {
		t.Errorf("through its leaders' StatefulSet: %q", why)
	}
}
