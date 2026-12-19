// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// External review of dcc8af711 (P2, published registrations keep old
// service addresses): a namespace restore into another namespace leads
// the captured namespace's Services to the new namespace's (10.96.0.10 ->
// 10.96.1.10, crossNamespaceServices), but the registration it published
// for the restored worker still named the captured Mooncake master's
// cluster address. A service leaf holding a captured Service's cluster
// address names its counterpart's; a DNS name moves as before; in place,
// a stable address stays unchanged.
func TestNamespaceRestore_ARegistrationNamesTheCounterpartServicesAddress(t *testing.T) {
	ctx := context.Background()
	spec := workerSpec("10.0.0.1")
	runtimeData(spec)["sglang_hicache_mooncake"] = map[string]any{"backend": "mooncake", "kv_events_endpoint": "tcp://10.96.0.10:5557"}
	src := &Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, spec))}
	regs, err := src.registrationsOf(ctx, kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes"), nil)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(regs)
	rec := nscapture.Record{Key: "ns2-x", State: nscapture.StateComplete, Namespace: "a", ServicesRecorded: true,
		Services:      []string{"mooncake=10.96.0.10"},
		Slots:         []nscapture.Slot{{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"}},
		Checkpoints:   []string{"ck-w"},
		GPU:           []bool{true},
		Registrations: []string{string(b)}}
	for ns, want := range map[string]string{"b": "tcp://10.96.1.10:5557", "a": "tcp://10.96.0.10:5557"} {
		ip := "10.96.1.10"
		if ns == "a" {
			ip = "10.96.0.10"
		}
		svc := &corev1.Service{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "mooncake"}, Spec: corev1.ServiceSpec{ClusterIP: ip, ClusterIPs: []string{ip}}}
		dst := &Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset(svc)}
		later, err := dst.writeNamespaceRegistrations(ctx, rec, []*corev1.Pod{kubeRank(ns, "w-new", "u-new", "10.0.0.2", "kubernetes")})
		if err != nil {
			t.Fatalf("into %s: %v", ns, err)
		}
		if len(later) != 1 {
			t.Fatalf("into %s: %d registrations", ns, len(later))
		}
		got := runtimeData(later[0].spec)["sglang_hicache_mooncake"].(map[string]any)["kv_events_endpoint"]
		if got != want {
			t.Errorf("into %s: the published Mooncake endpoint %v, want %s", ns, got, want)
		}
	}
}

// Complete can run on a different driver long after beforeRestore. A
// vanished Service or family must not turn a mapped address back into
// the source VIP in the worker registration.
func TestNamespaceRestore_RechecksServiceWhenPublishing(t *testing.T) {
	for _, tc := range []struct {
		name, ns, host, replacement, want string
	}{
		{"gone", "b", "10.96.0.10", "", ""},
		{"family gone", "b", "10.96.0.10", "2001:db8::1", ""},
		{"in-place change", "a", "10.96.0.10", "10.96.1.11", "10.96.1.11"},
		{"in-place loss", "a", "10.96.0.10", "", ""},
		{"recreated", "b", "10.96.0.10", "10.96.1.11", "10.96.1.11"},
		{"service named svc", "b", "svc.a.svc.cluster.local", "10.96.1.10", "svc.b.svc.cluster.local"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			b := newCrossBed(t)
			spec := workerSpec("10.0.0.1")
			runtimeData(spec)["sglang_hicache_mooncake"] = map[string]any{"backend": "mooncake", "kv_events_endpoint": "tcp://" + tc.host + ":5557"}
			p := kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes")
			src := &Agent{dynClient: fakeDyn(workerCR("a", p.Name, p.Name, string(p.UID), true, spec)), kubeClient: b.kc}
			services := b.kc.CoreV1().Services(tc.ns)
			create := func(ip string) {
				t.Helper()
				svc := &corev1.Service{ObjectMeta: metav1.ObjectMeta{Name: "svc", Namespace: tc.ns}, Spec: corev1.ServiceSpec{ClusterIP: ip}}
				if _, err := services.Create(ctx, svc, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
			}
			ip, move := "10.96.1.10", "10.96.0.10=10.96.1.10"
			if tc.ns == "a" {
				ip, move = "10.96.0.10", ""
			}
			create(ip)
			reg, err := src.registrationsOf(ctx, p, nil)
			if err != nil {
				t.Fatal(err)
			}
			data, err := json.Marshal(reg)
			if err != nil {
				t.Fatal(err)
			}
			rec := b.rec
			rec.Registrations[2] = string(data)
			rec.Services = []string{"svc=10.96.0.10"}
			view, ph, _ := b.groupBed(t, rec, tc.ns, "10.1.0.6")
			e := &nsRestoreEngine{n: &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}, log: quietEntry()}
			if moves, _, moveErr := e.beforeRestore(ctx, view, ph); moveErr != nil || moves != move {
				t.Fatalf("beforeRestore moves %q: %v", moves, moveErr)
			}
			if deleteErr := services.Delete(ctx, "svc", metav1.DeleteOptions{}); deleteErr != nil {
				t.Fatal(deleteErr)
			}
			if tc.replacement != "" {
				create(tc.replacement)
			}
			if tc.ns == "a" {
				other := &corev1.Service{ObjectMeta: metav1.ObjectMeta{Name: "other", Namespace: tc.ns}, Spec: corev1.ServiceSpec{ClusterIP: ip}}
				if _, createErr := services.Create(ctx, other, metav1.CreateOptions{}); createErr != nil {
					t.Fatal(createErr)
				}
			}
			err = e.Complete(ctx, view, ph, time.Now(), func(context.Context) (bool, error) { return true, nil })
			list, lerr := b.a.dynClient.Resource(dynamoWorkerMetadata).Namespace(tc.ns).List(ctx, metav1.ListOptions{})
			if lerr != nil {
				t.Fatal(lerr)
			}
			if tc.want == "" {
				if err == nil || len(list.Items) != 0 {
					t.Fatalf("Complete: %v, %d registrations without a counterpart", err, len(list.Items))
				}
				return
			}
			if err != nil || len(list.Items) != 1 {
				t.Fatalf("Complete: %v, %d registrations", err, len(list.Items))
			}
			got := runtimeData(list.Items[0].Object["spec"].(map[string]any))["sglang_hicache_mooncake"].(map[string]any)["kv_events_endpoint"]
			if want := "tcp://" + tc.want + ":5557"; got != want {
				t.Errorf("published %s, want %s", got, want)
			}
		})
	}
}

// A transient create failure can move the retry into a different Service
// lifetime. The precomputed endpoint must still be current on every attempt.
func TestNamespaceRestore_RechecksServiceOnRegistrationRetry(t *testing.T) {
	old := registrationRetry
	registrationRetry.first, registrationRetry.most = time.Millisecond, time.Millisecond
	t.Cleanup(func() { registrationRetry = old })
	ctx := t.Context()
	spec := workerSpec("10.0.0.1")
	runtimeData(spec)["sglang_hicache_mooncake"] = map[string]any{"backend": "mooncake", "kv_events_endpoint": "tcp://10.96.0.10:5557"}
	src := &Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "old", "old", "source", true, spec))}
	regs, err := src.registrationsOf(ctx, kubeRank("a", "old", "source", "10.0.0.1", "kubernetes"), nil)
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(regs)
	if err != nil {
		t.Fatal(err)
	}
	rec := nscapture.Record{Key: "ns2-x", Namespace: "a", Services: []string{"svc=10.96.0.10"}, GPU: []bool{true}, Registrations: []string{string(data)}}
	for _, tc := range []struct {
		name, ns, ip string
		change       bool
	}{
		{"in place", "a", "10.96.0.10", true},
		{"cross namespace", "b", "10.96.1.10", true},
		{"unchanged", "b", "10.96.1.10", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := &corev1.Service{ObjectMeta: metav1.ObjectMeta{Name: "svc", Namespace: tc.ns}, Spec: corev1.ServiceSpec{ClusterIP: tc.ip}}
			kube, dyn := k8sfake.NewSimpleClientset(svc), fakeDyn()
			dst := &Agent{kubeClient: kube, dynClient: dyn}
			p := kubeRank(tc.ns, "new", "dest", "10.0.0.2", "kubernetes")
			pending, prepErr := dst.writeNamespaceRegistrations(ctx, rec, []*corev1.Pod{p})
			if prepErr != nil || len(pending) != 1 {
				t.Fatalf("prepare registrations: %v, count %d", prepErr, len(pending))
			}
			calls := 0
			dyn.PrependReactor("create", "dynamoworkermetadatas", func(k8stesting.Action) (bool, runtime.Object, error) {
				calls++
				if calls != 1 {
					return false, nil, nil
				}
				if tc.change {
					services := kube.CoreV1().Services(tc.ns)
					if delErr := services.Delete(ctx, svc.Name, metav1.DeleteOptions{}); delErr != nil {
						t.Fatal(delErr)
					}
					svc.Spec.ClusterIP = "10.96.2.11"
					if _, createErr := services.Create(ctx, svc, metav1.CreateOptions{}); createErr != nil {
						t.Fatal(createErr)
					}
				}
				return true, nil, errors.New("temporary create failure")
			})
			writeErr := dst.writeRestoredRegistrationsWhile(ctx, pending, func() error { return nil })
			list, listErr := dyn.Resource(dynamoWorkerMetadata).Namespace(tc.ns).List(ctx, metav1.ListOptions{})
			if listErr != nil {
				t.Fatal(listErr)
			}
			if tc.change {
				if writeErr == nil || calls != 1 || len(list.Items) != 0 {
					t.Fatalf("stale endpoint retried %d creates, %d registrations, error %v", calls, len(list.Items), writeErr)
				}
			} else if writeErr != nil || calls != 2 || len(list.Items) != 1 {
				t.Fatalf("stable endpoint retry failed: %d creates, %d registrations, error %v", calls, len(list.Items), writeErr)
			}
		})
	}
}
