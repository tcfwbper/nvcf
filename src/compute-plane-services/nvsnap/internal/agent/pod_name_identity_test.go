// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"testing"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8sfake "k8s.io/client-go/kubernetes/fake"
)

// External review of b7e292534 (P2-a): a pod with a custom hostname
// (spec.hostname) has two names, its own (metadata.name, which Dynamo's
// recipe publishes as stable_routing_id) and its hostname. A restore
// moves each to the restored pod's: the name to its name, the hostname's
// names to its hostname's, in its own namespace and into another.
func TestRegistrationSchema_ACustomHostnameKeepsThePodNameMoving(t *testing.T) {
	for _, ns := range []string{"a", "b"} {
		spec := workerSpec("10.0.0.1")
		runtimeConfig(spec)["stable_routing_id"] = "worker-old"
		runtimeData(spec)["dynamo.sglang.gateway_engine"] = "logical-worker:4242"
		old := kubeRank("a", "worker-old", "u-old", "10.0.0.1", "kubernetes")
		old.Spec.Hostname = "logical-worker"
		record, err := (&Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "worker-old", "worker-old", "u-old", true, spec))}).
			recordRegistrations(context.Background(), []*corev1.Pod{old})
		if err != nil {
			t.Fatal(err)
		}
		ph := kubeRank(ns, "worker-new", "u-new", "10.0.0.9", "kubernetes")
		ph.Spec.Hostname = "logical-worker"
		kc := k8sfake.NewSimpleClientset()
		if _, err := kc.CoreV1().Pods(ns).Create(context.Background(), ph, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		dst := &Agent{dynClient: fakeDyn(), kubeClient: kc, log: logrus.New()}
		later, err := dst.writeRegistrations(context.Background(), "attempt-1", record, []*corev1.Pod{ph})
		if err != nil {
			t.Fatalf("into %s: %v", ns, err)
		}
		if len(later) != 1 {
			t.Fatalf("into %s: %d registrations", ns, len(later))
		}
		rc := runtimeConfig(later[0].spec)
		rd := runtimeData(later[0].spec)
		if rc["stable_routing_id"] != "worker-new" {
			t.Errorf("into %s: stable_routing_id = %v, want the restored pod's name worker-new", ns, rc["stable_routing_id"])
		}
		if rd["dynamo.sglang.gateway_engine"] != "logical-worker:4242" {
			t.Errorf("into %s: gateway engine = %v, want the restored pod's hostname", ns, rd["dynamo.sglang.gateway_engine"])
		}
	}
	// By identity: each name moves as itself, the hostname's to the
	// restored hostname, and a group member's name to its restored pod's.
	from := podIdentity{IPs: []string{"10.0.0.1"}, Name: "worker-old", Hostname: "logical-worker", Namespace: "a"}
	to := podIdentity{IPs: []string{"10.0.0.9"}, Name: "worker-new", Hostname: "logical-new", Namespace: "b"}
	peerFrom := podIdentity{IPs: []string{"10.0.0.2"}, Name: "peer-old", Hostname: "peer-old", Namespace: "a"}
	peerTo := podIdentity{IPs: []string{"10.0.0.8"}, Name: "peer-new", Hostname: "peer-new", Namespace: "b"}
	g := groupMoves([]podIdentity{from, peerFrom}, []podIdentity{to, peerTo})
	for n, want := range map[string]string{"worker-old": "worker-new", "logical-worker": "logical-new", "peer-old": "peer-new", "replica-7": ""} {
		got, own, err := moveOwnName(n, g[0], to)
		if err != nil || (want == "") == own || got != want {
			t.Errorf("moveOwnName(%s) = %q, own=%v, %v; want %q", n, got, own, err, want)
		}
	}
	// A capture's member and a registration naming the same addresses
	// and hostname but another pod are not one member: the name is part
	// of the identity the group map moves.
	renamed := from
	renamed.Name = "worker-other"
	if sameMember(from, renamed) {
		t.Error("two pods of one address and hostname but other names are one member")
	}
}
