// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// Agents send the shared agent token to every peer the catalog lists, so
// the catalog lists only URLs of the agent on the registered node.
func TestPeerAddCheckpoint_AcceptsOnlyTheAgentOnTheNode(t *testing.T) {
	agentPod := func(ns, name, node, ip string) *corev1.Pod {
		return &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: name, Labels: map[string]string{"app": "nvsnap-agent"}},
			Spec:       corev1.PodSpec{NodeName: node},
			Status:     corev1.PodStatus{PodIP: ip, PodIPs: []corev1.PodIP{{IP: ip}}},
		}
	}
	for _, tc := range []struct {
		name, node, url string
		want            int
	}{
		{"node address", "node-A", "http://10.0.0.1:8081", http.StatusNoContent},
		{"agent pod on the node", "node-B", "http://10.1.0.7:8081", http.StatusNoContent},
		{"outside host", "node-A", "http://203.0.113.9:8081", http.StatusForbidden},
		{"hostname", "node-A", "http://other.example:8081", http.StatusForbidden},
		{"another node's address", "node-B", "http://10.0.0.1:8081", http.StatusForbidden},
		{"other port on the node", "node-A", "http://10.0.0.1:9999", http.StatusForbidden},
		{"agent-labelled pod in a tenant namespace", "node-B", "http://10.1.0.8:8081", http.StatusForbidden},
		{"credentials in the URL", "node-A", "http://u:p@10.0.0.1:8081", http.StatusForbidden},
		{"path", "node-A", "http://10.0.0.1:8081/redirect", http.StatusForbidden},
		{"unknown node", "node-Z", "http://10.0.0.1:8081", http.StatusForbidden},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := newTestServerWithCatalog(t)
			s.config.AgentNamespace = "nvsnap-system"
			addReadyAgent(t, s, "node-A", "10.0.0.1")
			addReadyAgent(t, s, "node-B", "10.1.0.7")
			kube := s.kubeClient.CoreV1()
			ctx := t.Context()
			if _, err := kube.Nodes().Create(ctx, &corev1.Node{
				ObjectMeta: metav1.ObjectMeta{Name: "node-B"},
				Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{
					{Type: corev1.NodeInternalIP, Address: "10.0.0.2"},
				}},
			}, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			for _, p := range []*corev1.Pod{

				agentPod("tenant", "fake-agent", "node-B", "10.1.0.8"),
			} {
				if _, err := kube.Pods(p.Namespace).Create(ctx, p, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
			}
			seedCheckpointForServer(t, s, "ckpt-p")

			body, _ := json.Marshal(peerRegisterRequest{NodeName: tc.node, AgentURL: tc.url})
			rr := httptest.NewRecorder()
			s.router.ServeHTTP(rr, httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v1/checkpoints/ckpt-p/peer-add", bytes.NewReader(body)))
			if rr.Code != tc.want {
				t.Fatalf("peer-add %s for %s: status %d, want %d (%s)", tc.url, tc.node, rr.Code, tc.want, rr.Body.String())
			}
			peers, err := s.catalog.GetCheckpointSources("ckpt-p")
			if err != nil {
				t.Fatal(err)
			}
			if listed := len(peers) > 0; listed != (tc.want == http.StatusNoContent) {
				t.Fatalf("catalog peers = %+v after status %d", peers, rr.Code)
			}
		})
	}
}

func addReadyAgent(t *testing.T, s *Server, node, ip string) {
	t.Helper()
	ns := s.agentNamespace()
	ctx := t.Context()
	ds := &appsv1.DaemonSet{ObjectMeta: metav1.ObjectMeta{Name: "nvsnap-agent", Namespace: ns, UID: "agent-controller"}}
	if _, err := s.kubeClient.AppsV1().DaemonSets(ns).Create(ctx, ds, metav1.CreateOptions{}); err != nil && !apierrors.IsAlreadyExists(err) {
		t.Fatal(err)
	}
	p := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "agent-" + node, Namespace: ns, Labels: map[string]string{"app": "nvsnap-agent"},
			OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(ds, appsv1.SchemeGroupVersion.WithKind("DaemonSet"))}},
		Spec:   corev1.PodSpec{NodeName: node},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: ip, Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}},
	}
	if _, err := s.kubeClient.CoreV1().Pods(ns).Create(ctx, p, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
}

func TestAgentRegistrationRequiresLiveAgentOnPodNetwork(t *testing.T) {
	s := newTestServerWithCatalog(t)
	s.config.AgentNamespace = "nvsnap-system"
	addReadyAgent(t, s, "node-A", "2001:db8::7")
	if why := s.peerURLMismatch(t.Context(), "node-A", "http://[2001:db8::7]:8081"); why != "" {
		t.Fatal(why)
	}
	if why := s.peerURLMismatch(t.Context(), "node-A", "http://10.0.0.1:8081"); why == "" {
		t.Fatal("accepted the bare node address")
	}
	pods := s.kubeClient.CoreV1().Pods(s.agentNamespace())
	p, err := pods.Get(t.Context(), "agent-node-A", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"unready", "stale owner", "wrong controller", "terminating", "other node"} {
		cp := p.DeepCopy()
		switch bad {
		case "unready":
			cp.Status.Conditions = nil
		case "stale owner":
			cp.OwnerReferences[0].UID = "old"
		case "wrong controller":
			cp.OwnerReferences[0].Kind = "ReplicaSet"
		case "terminating":
			now := metav1.Now()
			cp.DeletionTimestamp = &now
		case "other node":
			cp.Spec.NodeName = "node-B"
		}
		if _, err := pods.Update(t.Context(), cp, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		if why := s.peerURLMismatch(t.Context(), "node-A", "http://[2001:db8::7]:8081"); why == "" {
			t.Errorf("accepted %s", bad)
		}
	}
}

func TestBatchAgentDiscoveryDoesNotUseBareNode(t *testing.T) {
	s := newTestServerWithCatalog(t)
	s.config.AgentToken = "synthetic"
	if urls, err := s.agentBaseURLs(t.Context()); err == nil || len(urls) != 0 {
		t.Fatalf("without DaemonSet got %v %v", urls, err)
	}
	addReadyAgent(t, s, "node-A", "192.0.2.37")
	addReadyAgent(t, s, "node-B", "2001:db8::7")
	urls, err := s.agentBaseURLs(t.Context())
	if err != nil || len(urls) != 2 || urls["node-A"] != "http://192.0.2.37:8081" || urls["node-B"] != "http://[2001:db8::7]:8081" {
		t.Fatalf("unexpected routes %v %v", urls, err)
	}
	pods := s.kubeClient.CoreV1().Pods(s.agentNamespace())
	p, err := pods.Get(t.Context(), "agent-node-B", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	p.Spec.NodeName = "node-A"
	if _, err := pods.Update(t.Context(), p, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if url, err := s.agentBaseURL(t.Context(), "node-A"); err == nil {
		t.Fatalf("ambiguous rollout chose %q", url)
	}
}
