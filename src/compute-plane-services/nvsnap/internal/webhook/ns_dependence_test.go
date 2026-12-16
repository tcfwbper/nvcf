// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"errors"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// realAdmitted is the real pod name of namespace ns as it runs once
// admitted with the shared Dynamo namespace (the agent's default
// webhook.dynamoNamespace): what a capture of it dumps.
func realAdmitted(t *testing.T, name, ns string) *corev1.Pod {
	t.Helper()
	p := realPod(t, name, ns)
	p.Namespace = ns
	if p.Name == "" {
		p.Name = name // made from a generateName: named for the test
	}
	m := &Mutator{DynamoNamespace: "nvcf-nvsnap", Kube: fake.NewSimpleClientset()}
	adm := m.asAdmitted(withSharedNamespaceDecision(context.Background(), p), p)
	if adm.Annotations == nil {
		adm.Annotations = map[string]string{}
	}
	adm.Annotations[nscapture.FingerprintAnnotation] = nscapture.Fingerprint(&p.Spec, p.Namespace)
	return adm
}

// realRefs are the ConfigMaps the real pods reference, as their
// namespace held them: the collector's configuration names the namespace
// (its scrape targets' FQDNs), the frontend's router policy and readiness
// configuration do not, and the optional NATS ConfigMap does not exist.
// Secrets are not read.
func realRefs(ns string) nscapture.Refs {
	return func(kind, name string) (nscapture.Ref, error) {
		if kind != "ConfigMap" {
			return nscapture.Ref{}, errors.New("secrets are not read")
		}
		switch name {
		case "grafana-alloy-config":
			return nscapture.Ref{Data: map[string]string{"config.alloy": `"__address__" = "dynamo-frontend-0.dynamo-frontend-headless.` + ns + `.svc.cluster.local:8000"`}, Found: true}, nil
		case "mini-service-frontend-router-policy":
			return nscapture.Ref{Data: map[string]string{"policy.yaml": "mode: round-robin"}, Found: true}, nil
		case "mini-service-worker-readiness":
			return nscapture.Ref{Data: map[string]string{"config.json": `{"port": 8000}`, "frontend-readiness.py": "import json"}, Found: true}, nil
		}
		return nscapture.Ref{}, nil
	}
}

// MAJOR 1: every real pod mounts the service-account volume, whose
// projected namespace file is the API client's default namespace. It is
// not a dependence: the real prefill's restored container has none.
func TestRealPodsServiceAccountVolumeIsNotADependence(t *testing.T) {
	for _, n := range []string{"prefill", "decode-leader", "frontend"} {
		p := realAdmitted(t, n, "sr-a")
		sa := false
		for _, v := range p.Spec.Volumes {
			sa = sa || strings.HasPrefix(v.Name, "kube-api-access-")
		}
		if !sa {
			t.Fatalf("%s: the fixture lacks the service-account volume", n)
		}
	}
	if d := nscapture.NamespaceDependence(realAdmitted(t, "prefill", "sr-a"), "sr-a", "main", realRefs("sr-a")); d.Why != "" {
		t.Fatalf("prefill main: %+v", d)
	}
}

// A1: the real frontend, admitted with the shared Dynamo namespace, runs
// Kubernetes discovery in its restored container "main", whose namespace
// it read at startup from POD_NAMESPACE (downward API): it depends on its
// namespace.
func TestRealFrontendDependsOnItsNamespace(t *testing.T) {
	fe := realAdmitted(t, "frontend", "sr-a")
	d := nscapture.NamespaceDependence(fe, "sr-a", "main", realRefs("sr-a"))
	if d.Why == "" || !strings.Contains(d.Why, "POD_NAMESPACE") {
		t.Fatal("the restored frontend's main does not depend on its namespace")
	}
	// Its readiness sidecar carries only the neutral headless service.
	if d := nscapture.NamespaceDependence(fe, "sr-a", "frontend-readiness-http", realRefs("sr-a")); d.Why != "" {
		t.Fatalf("readiness sidecar: %+v", d)
	}
}

// A2/A5: v1 judges GROVE_HEADLESS_SERVICE with nscapture.RestoreNeutral. A
// scaling-group size read from a reference cannot be told to be one pod,
// so the headless service is not exempt and the pod names its namespace:
// v1 fails closed where it took such a pod as one pod before.
func TestV1ReferencedGroupSizeNamesTheNamespace(t *testing.T) {
	// The real prefill, as a worker that registers from its own process
	// (a Dynamo namespace in its GPU container): a Kubernetes discovery
	// component.
	p := realPod(t, "prefill", "sr-a")
	p.Namespace = "sr-a"
	var main *corev1.Container
	for i := range p.Spec.Containers {
		if p.Spec.Containers[i].Name == "main" {
			main = &p.Spec.Containers[i]
		}
	}
	main.Env = append(main.Env, corev1.EnvVar{Name: dynNamespaceEnv, Value: "nvcf-nvsnap"})
	if !kubeDiscoveryExempt(p, main, "GROVE_HEADLESS_SERVICE") || NamesOwnInstance(p) != "" {
		t.Fatalf("precondition: one pod, exempt; names %q", NamesOwnInstance(p))
	}
	main.Env = append(main.Env, corev1.EnvVar{Name: nscapture.GroveScalingGroupSizeEnv,
		ValueFrom: &corev1.EnvVarSource{ConfigMapKeyRef: &corev1.ConfigMapKeySelector{Key: "n"}}})
	if kubeDiscoveryExempt(p, main, "GROVE_HEADLESS_SERVICE") {
		t.Fatal("a referenced group size is exempt")
	}
	if got := NamesOwnInstance(p); got != "GROVE_HEADLESS_SERVICE" {
		t.Fatalf("NamesOwnInstance %q", got)
	}
}

// The DeepSeek pods of one function namespace, as captured, and what a
// restore into a new namespace does with each member: the decision is
// the capture's (nscapture.DecideNamespace), the slots the restore's
// (Record.For).
func TestRealPodsDecidedPerMemberForAnotherNamespace(t *testing.T) {
	cfg := nscapture.DefaultConfig()
	// hostNames: pod name -> the host names its capture recorded.
	var hostNames map[string][]string
	capture := func(t *testing.T, names []string, set func(map[string]*corev1.Pod), regs map[string]string) nscapture.Record {
		t.Helper()
		byName := map[string]*corev1.Pod{}
		var pods []corev1.Pod
		for _, n := range names {
			byName[n] = realAdmitted(t, n, "sr-a")
		}
		if set != nil {
			set(byName)
		}
		for _, n := range names {
			pods = append(pods, *byName[n])
		}
		var members []nscapture.Member
		var results []nscapture.MemberResult
		rec := nscapture.Record{Key: "ns2-real", State: nscapture.StateComplete, Scope: "s", ServicesRecorded: true, Controllers: map[string]int{}}
		for _, p := range cfg.Members(pods).Members {
			s, err := cfg.SlotOf(p)
			if err != nil {
				t.Fatal(err)
			}
			members = append(members, nscapture.Member{Pod: p, Slot: s, GPU: nscapture.IsGPUPod(p)})
			// The container the agent dumps: the GPU container, or the
			// server of a pod without GPUs.
			ctr := "main"
			if p.Name == "alloy" {
				ctr = "grafana-alloy"
			}
			results = append(results, nscapture.MemberResult{CheckpointID: "ck-" + p.Name, Container: ctr, Registrations: regs[p.Name], HostNames: hostNames[p.Name]})
			rec.Slots, rec.Checkpoints = append(rec.Slots, s), append(rec.Checkpoints, "ck-"+p.Name)
			rec.GPU = append(rec.GPU, nscapture.IsGPUPod(p))
			rec.Controllers[s.ControllerKey()]++
		}
		nscapture.DecideNamespace(&rec, members, "sr-a", results, nil, realRefs("sr-a"))
		for i, m := range members {
			t.Logf("%-14s gpu=%-5v dependsOn=%q registration=%v", m.Pod.Name, m.GPU, rec.DependsOn[i], rec.Registrations[i] != "")
		}
		t.Logf("bound=%q by %q; cold elsewhere %+v", rec.BoundNamespace, rec.BoundBy, rec.ColdElsewhere)
		return rec
	}
	index := func(t *testing.T, rec nscapture.Record, part string) int {
		for i, ck := range rec.Checkpoints {
			if strings.Contains(ck, part) {
				return i
			}
		}
		t.Fatalf("no member %s", part)
		return -1
	}

	// The platform's utils and storage pods are not members: the
	// platform recreates them, cold, in every namespace.
	// The decode gang's leader address as deployed (redacted in the
	// fixtures): the leader's name under the headless service, made of the
	// pods' labels.
	leaderAddress := func(ps map[string]*corev1.Pod) {
		for _, n := range []string{"decode-leader", "decode-worker"} {
			for i := range ps[n].Spec.Containers {
				for j := range ps[n].Spec.Containers[i].Env {
					if e := &ps[n].Spec.Containers[i].Env[j]; e.Name == "DYNAMO_LEADER_ADDRESS" {
						e.Value = "$(GROVE_PCSG_NAME)-$(GROVE_PCSG_INDEX)-decode-ldr-0.$(GROVE_HEADLESS_SERVICE)"
					}
				}
			}
		}
	}
	// The names kubelet's /etc/hosts gave each GPU pod (hostname
	// <clique>-<index>, subdomain the headless service).
	deployedNames := func() map[string][]string {
		return map[string][]string{
			"decode-leader": {"dsv-pd-0-decode-0-decode-ldr-0.dsv-pd-0.sr-a.svc.cluster.local", "dsv-pd-0-decode-0-decode-ldr-0"},
			"decode-worker": {"dsv-pd-0-decode-0-decode-wkr-0.dsv-pd-0.sr-a.svc.cluster.local", "dsv-pd-0-decode-0-decode-wkr-0"},
			"prefill":       {"dsv-pd-0-prefill-0.dsv-pd-0.sr-a.svc.cluster.local", "dsv-pd-0-prefill-0"},
		}
	}
	// The gang reaches its leader by name; the group restore points the
	// captured names at the new pods (agent restore_hostnames.go), so a
	// restore into the function's next namespace follows them.
	t.Run("as deployed: the multi-pod decode gang restores elsewhere, its names following its pods", func(t *testing.T) {
		hostNames = deployedNames()
		defer func() { hostNames = nil }()
		rec := capture(t, realPods, leaderAddress, nil)
		if rec.BoundNamespace != "" {
			t.Fatalf("bound %q by %q", rec.BoundNamespace, rec.BoundBy)
		}
		for _, n := range []string{"decode-leader", "decode-worker", "prefill"} {
			if d := rec.DependsOn[index(t, rec, n)]; d != "" {
				t.Fatalf("%s depends %q", n, d)
			}
		}
		if len(rec.ColdElsewhere) != 1 || !strings.Contains(rec.ColdElsewhere[0].Pod, "frontend") {
			t.Fatalf("cold elsewhere %+v", rec.ColdElsewhere)
		}
		v, ok, why := rec.For("sr-b")
		if !ok || len(v.Slots) != 3 || len(v.LeftOut) != 1 {
			t.Fatalf("%v %s %s left out %+v", ok, why, nscapture.DescribeSlots(v.Slots), v.LeftOut)
		}
	})
	// Fail closed: a gang member whose names were not captured would keep
	// its name resolving to the captured namespace.
	t.Run("the decode leader captured without its host names binds", func(t *testing.T) {
		hostNames = deployedNames()
		delete(hostNames, "decode-leader")
		defer func() { hostNames = nil }()
		rec := capture(t, realPods, leaderAddress, nil)
		if rec.BoundNamespace != "sr-a" || !strings.Contains(rec.BoundBy, "decode-leader/main: GROVE_HEADLESS_SERVICE") ||
			!strings.Contains(rec.BoundBy, "without its host names") {
			t.Fatalf("bound %q by %q", rec.BoundNamespace, rec.BoundBy)
		}
		if _, ok, _ := rec.For("sr-b"); ok {
			t.Fatal("restorable elsewhere")
		}
	})
	t.Run("no host names captured: the multi-pod decode gang binds", func(t *testing.T) {
		rec := capture(t, realPods, leaderAddress, nil)
		if len(rec.Slots) != 4 {
			t.Fatalf("members %s", nscapture.DescribeSlots(rec.Slots))
		}
		if rec.BoundNamespace != "sr-a" || !strings.Contains(rec.BoundBy, "main: GROVE_HEADLESS_SERVICE") || !strings.Contains(rec.BoundBy, "decode") {
			t.Fatalf("bound %q by %q", rec.BoundNamespace, rec.BoundBy)
		}
		if rec.DependsOn[index(t, rec, "frontend")] == "" || rec.DependsOn[index(t, rec, "prefill")] != "" {
			t.Fatalf("depends %q", rec.DependsOn)
		}
		if ok, why := rec.Restorable("sr-b"); ok {
			t.Fatal("restorable elsewhere")
		} else if strings.Contains(why, "()") {
			t.Fatal(why)
		}
		if _, ok, why := rec.For("sr-a"); !ok {
			t.Fatal(why)
		}
	})
	t.Run("one-pod roles: the frontend and the collector start cold, the prefill restores", func(t *testing.T) {
		rec := capture(t, []string{"frontend", "prefill", "alloy"}, nil, nil)
		if rec.BoundNamespace != "" || len(rec.ColdElsewhere) != 2 {
			t.Fatalf("bound %q (%s) cold %+v", rec.BoundNamespace, rec.BoundBy, rec.ColdElsewhere)
		}
		if a := rec.DependsOn[index(t, rec, "alloy")]; !strings.Contains(a, "volume grafana-alloy-config (ConfigMap grafana-alloy-config key config.alloy)") {
			t.Fatalf("collector depends %q", a)
		}
		v, ok, why := rec.For("sr-b")
		if !ok || len(v.Slots) != 1 || !strings.Contains(v.Checkpoints[0], "prefill") || len(v.LeftOut) != 2 {
			t.Fatalf("%v %s %s left out %+v", ok, why, nscapture.DescribeSlots(v.Slots), v.LeftOut)
		}
		if own, ok, _ := rec.For("sr-a"); !ok || len(own.Slots) != 3 {
			t.Fatal("own namespace restores every member")
		}
	})
	readsPodNamespace := func(ps map[string]*corev1.Pod) {
		for i := range ps["prefill"].Spec.Containers {
			c := &ps["prefill"].Spec.Containers[i]
			if c.Name == "main" {
				c.Env = append(c.Env, corev1.EnvVar{Name: "POD_NAMESPACE", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.namespace"}}})
			}
		}
	}
	t.Run("a worker that registers from its restored container: covered by its registration", func(t *testing.T) {
		pf := realAdmitted(t, "prefill", "sr-a").Name
		rec := capture(t, []string{"frontend", "prefill"}, readsPodNamespace, map[string]string{pf: `{"podIP":"10.0.0.1","objects":[]}`})
		i := index(t, rec, "prefill")
		if rec.BoundNamespace != "" || rec.Registrations[i] == "" || !strings.Contains(rec.DependsOn[i], "POD_NAMESPACE") {
			t.Fatalf("bound %q (%s) registration %q depends %q", rec.BoundNamespace, rec.BoundBy, rec.Registrations[i], rec.DependsOn[i])
		}
		v, ok, _ := rec.For("sr-b")
		if !ok || len(v.Registrations) != 1 || v.Registrations[0] != rec.Registrations[i] {
			t.Fatalf("view %+v", v.Registrations)
		}
	})
	t.Run("a worker that registers from its restored container, registration not kept: bound", func(t *testing.T) {
		rec := capture(t, []string{"frontend", "prefill"}, readsPodNamespace, nil)
		if rec.BoundNamespace != "sr-a" || !strings.Contains(rec.BoundBy, "no registration of it was kept") {
			t.Fatalf("bound %q by %q", rec.BoundNamespace, rec.BoundBy)
		}
	})
}

// A host-network pod whose scaling-group size envFrom may set (no literal
// entry) is not taken as one pod: its headless service is not exempt.
func TestV1EnvFromGroupSizeIsNotExempt(t *testing.T) {
	p := realPod(t, "prefill", "sr-a")
	p.Namespace, p.Spec.HostNetwork = "sr-a", true
	var main *corev1.Container
	for i := range p.Spec.Containers {
		if p.Spec.Containers[i].Name == "main" {
			main = &p.Spec.Containers[i]
		}
	}
	main.Env = append(main.Env, corev1.EnvVar{Name: dynNamespaceEnv, Value: "nvcf-nvsnap"})
	if !kubeDiscoveryExempt(p, main, "GROVE_HEADLESS_SERVICE") {
		t.Fatal("precondition: a host-network pod with no size is one pod, exempt")
	}
	main.EnvFrom = append(main.EnvFrom, corev1.EnvFromSource{ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "grove"}}})
	if kubeDiscoveryExempt(p, main, "GROVE_HEADLESS_SERVICE") {
		t.Error("a host-network pod whose group size envFrom may set is exempt")
	}
	main.Env = append(main.Env, corev1.EnvVar{Name: nscapture.GroveScalingGroupSizeEnv, Value: "1"})
	if !kubeDiscoveryExempt(p, main, "GROVE_HEADLESS_SERVICE") {
		t.Error("a literal size of one, over envFrom, is not exempt")
	}
}
