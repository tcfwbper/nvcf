// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// A record recaptured at the same key while the restore waited for the
// previous holder (awaitHolderGone) is not claimed: the restore read the
// old capture's lease and keys, which the new record does not hold. An
// unchanged record is claimed as before.
func TestClaimIdentityOf_BoundToTheCaptureRead(t *testing.T) {
	ctx := context.Background()
	p := idWorker("worker-0", "10.0.0.10")
	p.Annotations[webhook.CRIURestoreAnnotation] = "ck"
	slots := []*corev1.Pod{p}
	read := &capturedIdentity{Lease: 101}

	for _, tc := range []struct {
		name   string
		mutate func(map[string]string)
		want   string
	}{
		{"unchanged", func(map[string]string) {}, ""},
		{"recaptured: another lease", func(d map[string]string) { d[identityLeaseKey] = "202" }, identityRefusedError},
		{"recaptured: another checkpoint", func(d map[string]string) { d["checkpoint.0"] = "ck2" }, identityRefusedError},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rec := etcdSlot(t, 0, 101, nil)
			tc.mutate(rec.Data)
			kc := fake.NewSimpleClientset(rec, p)
			c := idAgent(t, kc, true).criuRestorer()
			err := c.claimIdentityOf(ctx, "cfg", p, sameIdentityCapture(read, slots))
			if got := identityDecision(err); got != tc.want {
				t.Fatalf("claim: %v (%q), want %q", err, got, tc.want)
			}
			cm, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, rec.Name, metav1.GetOptions{})
			holder := cm.Data[identityHolderKey]
			if tc.want == "" && holder != holderOf(p) {
				t.Errorf("unchanged record: holder %q, want the pod", holder)
			}
			if tc.want != "" && holder != "" {
				t.Errorf("recaptured record claimed: holder %q", holder)
			}
		})
	}
}

// A restored leader adopts the lease of a holder only when the holder is
// itself or a rank of its own restore: two instances restored from one
// capture share its group key, and the leader of one must not keep the
// lease of the other's rank.
func TestSameRestore(t *testing.T) {
	ctrl := true
	rank := func(name, uid, owner string) *corev1.Pod {
		p := idWorker(name, "10.0.0.10")
		p.UID = types.UID(uid)
		p.OwnerReferences = []metav1.OwnerReference{{Kind: "StatefulSet", Name: owner, UID: types.UID(owner), Controller: &ctrl}}
		p.Annotations[webhook.CRIUGroupAnnotation] = "cfg"
		return p
	}
	leaderA := rank("a-0", "ua0", "inst-a")
	if !sameRestore(leaderA, leaderA) {
		t.Error("the pod itself")
	}
	if !sameRestore(leaderA, rank("a-1", "ua1", "inst-a")) {
		t.Error("a rank of its own instance")
	}
	if sameRestore(leaderA, rank("b-1", "ub1", "inst-b")) {
		t.Error("a rank of another instance restored from the same capture was adopted")
	}
	other := rank("a-1", "ua1", "inst-a")
	other.Annotations[webhook.CRIUGroupAnnotation] = "cfg-s1"
	if sameRestore(leaderA, other) {
		t.Error("a pod of another record was adopted")
	}
}

// A placeholder recreated under the same name while the restore set up its
// identity (for the old pod's UID and address) is not restored into: the
// lease keeper would register the old pod's address.
func TestAwaitTargetPods_RefusesAReplacedPlaceholder(t *testing.T) {
	p := idWorker("worker-0", "10.0.0.10")
	a := &Agent{kubeClient: fake.NewSimpleClientset(p)}
	m := GroupRestoreMember{PlaceholderNamespace: p.Namespace, PlaceholderPodName: p.Name, PlaceholderUID: string(p.UID)}
	if ips, _, err := a.awaitTargetPods(context.Background(), []GroupRestoreMember{m}, time.Second); err != nil || ips[0] != "10.0.0.10" {
		t.Fatalf("same pod: %v %v", ips, err)
	}
	m.PlaceholderUID = "an-older-uid"
	if _, _, err := a.awaitTargetPods(context.Background(), []GroupRestoreMember{m}, time.Second); err == nil || !strings.Contains(err.Error(), "replaced") {
		t.Errorf("replaced pod: %v, want a refusal", err)
	}
	m.PlaceholderUID = ""
	if _, _, err := a.awaitTargetPods(context.Background(), []GroupRestoreMember{m}, time.Second); err != nil {
		t.Errorf("no UID given (an older driver): %v", err)
	}
}

// With the identity restore on, a worker and its frontend keep the same
// Dynamo namespace even when only the worker could be captured alone: a
// frontend on the node's network, or without GPUs, is not an identity
// candidate, but it must not be moved to the fixed namespace while its
// worker keeps its own (it would never route to the worker).
func TestKeepsDynamoNamespace_WorkerAndFrontendAgree(t *testing.T) {
	a := &Agent{config: Config{IdentityRestore: true}}
	worker := idWorker("worker-0", "10.0.0.10")
	frontend := idWorker("frontend-0", "10.0.0.11")
	frontend.Spec.HostNetwork = true
	frontend.Spec.Containers[0].Resources = corev1.ResourceRequirements{}
	if a.keepsDynamoIdentity(frontend) {
		t.Fatal("setup: the host-network frontend is an identity candidate")
	}
	if !a.keepsDynamoNamespace(worker) || !a.keepsDynamoNamespace(frontend) {
		t.Errorf("worker %v, frontend %v: want both to keep their namespace",
			a.keepsDynamoNamespace(worker), a.keepsDynamoNamespace(frontend))
	}
	if (&Agent{}).keepsDynamoNamespace(worker) {
		t.Error("identity restore off: the namespace is kept")
	}
	kube := idWorker("kube-0", "10.0.0.12")
	kube.Spec.Containers[0].Env = append(kube.Spec.Containers[0].Env, corev1.EnvVar{Name: "DYN_DISCOVERY_BACKEND", Value: "kubernetes"})
	if a.keepsDynamoNamespace(kube) {
		t.Error("a Kubernetes-discovery component keeps its namespace here (it is left to the shared namespace)")
	}
}
