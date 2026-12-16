// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// CodeRabbit on dcc8af711 (DsWdQ): a GPU worker's registration that
// names, in a service leaf, the pod address of a pod of its namespace
// outside the restored group (a CPU broker companion in xpub_endpoints)
// was copied into the restored registration: the restored worker
// advertised the captured companion, in place an address that is gone,
// across namespaces the source namespace's pod. No restore publishes a
// captured pod's address it does not move: it refuses
// (REGISTRATION_CAPTURED_POD_ADDRESS), and the pod starts cold. A
// literal address that was no pod's of the namespace (a broker outside
// it) is copied as before. Every capture path records the namespace's
// pod addresses: a lone pod's, a group's and a namespace capture's.
func TestWriteRegistrations_RefusesACapturedPodsAddressItDoesNotMove(t *testing.T) {
	ctx := context.Background()
	const companion = "10.9.9.9"
	withXpub := func(ep string) map[string]any {
		spec := workerSpec("10.0.0.5")
		cfg := spec["data"].(map[string]any)["event_channels"].(map[string]any)["kv"].(map[string]any)["transport"].(map[string]any)["config"].(map[string]any)
		cfg["xpub_endpoints"] = []any{ep}
		return spec
	}
	broker := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "a", Name: "broker"},
		Status: corev1.PodStatus{PodIP: companion, PodIPs: []corev1.PodIP{{IP: companion}}}}
	captures := map[string]func(t *testing.T, ep string) map[string]string{
		"a group": func(t *testing.T, ep string) map[string]string {
			src := &Agent{kubeClient: k8sfake.NewSimpleClientset(broker.DeepCopy()), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, withXpub(ep)))}
			d, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "w-old", "u-old", "10.0.0.5", "kubernetes")})
			if err != nil {
				t.Fatal(err)
			}
			return d
		},
		"a lone pod": func(t *testing.T, ep string) map[string]string {
			src := &Agent{kubeClient: k8sfake.NewSimpleClientset(broker.DeepCopy()), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, withXpub(ep)))}
			r, err := src.registrationsOf(ctx, kubeRank("a", "w-old", "u-old", "10.0.0.5", "kubernetes"), nil)
			if err != nil {
				t.Fatal(err)
			}
			b, err := json.Marshal(r)
			if err != nil {
				t.Fatal(err)
			}
			return map[string]string{fmt.Sprintf(kubeRegistrationKey, 0): string(b)}
		},
		"a namespace": func(t *testing.T, ep string) map[string]string {
			src := &Agent{kubeClient: k8sfake.NewSimpleClientset(broker.DeepCopy()), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, withXpub(ep)))}
			plan := &nscapture.Plan{Namespace: "a", Members: []nscapture.Member{{Pod: kubeRank("a", "w-old", "u-old", "10.0.0.5", "kubernetes"), GPU: true}, {Pod: broker.DeepCopy()}}}
			regs, r := src.memberRegistrations(ctx, plan)
			if r != nil {
				t.Fatal(r.Detail)
			}
			return map[string]string{fmt.Sprintf(kubeRegistrationKey, 0): regs[0]}
		},
	}
	restore := func(record map[string]string, ns string) (map[string]any, error) {
		dst := &Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
		later, err := dst.writeRegistrations(ctx, "attempt-1", record, []*corev1.Pod{kubeRank(ns, "w-new", "u-new", "10.0.1.5", "kubernetes")})
		if err != nil {
			return nil, err
		}
		if len(later) != 1 {
			return nil, fmt.Errorf("%d registrations", len(later))
		}
		return later[0].spec, nil
	}
	xpubOf := func(spec map[string]any) any {
		return spec["data"].(map[string]any)["event_channels"].(map[string]any)["kv"].(map[string]any)["transport"].(map[string]any)["config"].(map[string]any)["xpub_endpoints"]
	}
	for name, capture := range captures {
		for _, ns := range []string{"a", "b"} {
			for _, ep := range []string{"tcp://" + companion + ":5555", "tcp://10-9-9-9.a.pod:5555", "tcp://10-9-9-9.A.Pod.cluster.local.:5555", "10-9-9-9.a.pod.cluster.local"} {
				if _, err := restore(capture(t, ep), ns); !errors.Is(err, errRegistrationCapturedPod) {
					t.Errorf("%s into %s: companion %s allowed: %v", name, ns, ep, err)
				}
			}
			for _, ep := range []string{"tcp://10.200.0.1:5555", "10-9-9-9.other.pod.cluster.local", "10-9-9-8.a.pod", "10-0-0-5.a.pod.cluster.local"} {
				spec, err := restore(capture(t, ep), ns)
				if err != nil {
					t.Errorf("%s into %s: %s refused: %v", name, ns, ep, err)
					continue
				}
				want := ep
				if ep == "10-0-0-5.a.pod.cluster.local" {
					want = "10-0-1-5." + ns + ".pod.cluster.local"
				}
				if got := fmt.Sprint(xpubOf(spec)); got != "["+want+"]" {
					t.Errorf("%s into %s: xpub_endpoints %s, want %s", name, ns, got, want)
				}
			}
		}
	}
}

// A capture whose namespace's pods cannot be listed fails: its restore
// could not tell a captured pod's address from another.
func TestRecordRegistrations_FailsWhenTheNamespacesPodsCannotBeListed(t *testing.T) {
	ctx := context.Background()
	kc := k8sfake.NewSimpleClientset()
	kc.PrependReactor("list", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewServiceUnavailable("down")
	})
	src := &Agent{kubeClient: kc, dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.5")))}
	if _, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "w-old", "u-old", "10.0.0.5", "kubernetes")}); err == nil {
		t.Error("a capture recorded no pod addresses of its namespace and succeeded")
	}
}

// A captured pod's IPv6 address refuses in every form a registration
// writes it: bracketed with a port, bracketed alone, and bare. The
// endpoint parser hands moveHost the address without its brackets.
func TestMoveRegistration_RefusesACapturedPodsIPv6AddressInEveryForm(t *testing.T) {
	for _, ep := range []string{"tcp://[fd00::5]:5555", "[fd00::5]", "fd00::5", "tcp://fd00--5.a.pod.cluster.local:5555", "FD00--5.a.pod."} {
		spec := workerSpec("10.0.0.5")
		spec["data"].(map[string]any)["event_channels"].(map[string]any)["kv"].(map[string]any)["transport"].(map[string]any)["config"].(map[string]any)["xpub_endpoints"] = []any{ep}
		raw, err := json.Marshal(spec)
		if err != nil {
			t.Fatal(err)
		}
		from := podIdentity{IPs: []string{"10.0.0.5"}, Hostname: "w", Namespace: "a", CapturedIPs: []string{"10.0.0.5", "fd00::5"}}
		to := podIdentity{IPs: []string{"10.0.1.5"}, Hostname: "w", Namespace: "b"}
		if _, err := moveRegistration(raw, from, to); err == nil || !strings.Contains(err.Error(), "REGISTRATION_CAPTURED_POD_ADDRESS") {
			t.Errorf("%s: %v; want REGISTRATION_CAPTURED_POD_ADDRESS", ep, err)
		}
	}
}
