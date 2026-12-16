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

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// moveSpec moves workerSpec("10.0.0.1"), changed by mut, from pod w-old
// (10.0.0.1) in namespace a to pod w-new (10.0.0.9) in namespace ns.
func moveSpec(t *testing.T, mut func(m map[string]any), ns string) (map[string]any, error) {
	t.Helper()
	spec := workerSpec("10.0.0.1")
	mut(spec)
	raw, err := json.Marshal(spec)
	if err != nil {
		t.Fatal(err)
	}
	from := podIdentity{IPs: []string{"10.0.0.1"}, Hostname: "w-old", Namespace: "a"}
	to := podIdentity{IPs: []string{"10.0.0.9"}, Hostname: "w-new", Namespace: ns}
	return moveRegistration(raw, from, to)
}

// rev4187 review R1 (TestReview4187b_SGLangGroupIDKeepsOldAddress): every
// leaf whose Dynamo writer builds it from the pod's address or hostname
// is moved, whatever it is used for. The SGLang group ID
// (dist_init:tcp://<address>) moves its address and keeps its prefix, as
// bootstrap_host of the same record moves; the gateway engine
// (<hostname>:<pid>) moves its host and keeps the pid; the stable routing
// ID moves when it is the pod's name, and is data otherwise.
func TestRegistrationSchema_LeavesBuiltFromThePodAreMoved(t *testing.T) {
	for _, ns := range []string{"a", "b"} {
		out, err := moveSpec(t, func(m map[string]any) {
			runtimeConfig(m)["disaggregated_endpoint"] = map[string]any{"bootstrap_host": "10.0.0.1", "bootstrap_port": 8998}
			runtimeConfig(m)["stable_routing_id"] = "w-old"
			runtimeData(m)["sglang_worker_group_id"] = "dist_init:tcp://10.0.0.1:5000"
			runtimeData(m)["dynamo.sglang.gateway_engine"] = "w-old:4242"
		}, ns)
		if err != nil {
			t.Fatalf("into %s: %v", ns, err)
		}
		rc, rd := runtimeConfig(out), runtimeData(out)
		for k, want := range map[string]any{
			"bootstrap_host":    "10.0.0.9",
			"group id":          "dist_init:tcp://10.0.0.9:5000",
			"gateway engine":    "w-new:4242",
			"stable routing id": "w-new",
		} {
			got := map[string]any{
				"bootstrap_host":    rc["disaggregated_endpoint"].(map[string]any)["bootstrap_host"],
				"group id":          rd["sglang_worker_group_id"],
				"gateway engine":    rd["dynamo.sglang.gateway_engine"],
				"stable routing id": rc["stable_routing_id"],
			}[k]
			if got != want {
				t.Errorf("into %s: %s = %v, want %v", ns, k, got, want)
			}
		}
	}
	// A stable routing ID that is not the pod's name is the deployment's.
	out, err := moveSpec(t, func(m map[string]any) { runtimeConfig(m)["stable_routing_id"] = "replica-7" }, "b")
	if err != nil || runtimeConfig(out)["stable_routing_id"] != "replica-7" {
		t.Errorf("a stable routing ID of the deployment's: %v, %v", out, err)
	}
	// Shapes the kinds do not know, or a host that is not the pod's, refuse.
	for name, mut := range map[string]func(m map[string]any){
		"group id without its prefix":     func(m map[string]any) { runtimeData(m)["sglang_worker_group_id"] = "tcp://10.0.0.1:5000" },
		"group id of another address":     func(m map[string]any) { runtimeData(m)["sglang_worker_group_id"] = "dist_init:tcp://10.0.0.7:5000" },
		"group id not a string":           func(m map[string]any) { runtimeData(m)["sglang_worker_group_id"] = 5 },
		"gateway engine of another host":  func(m map[string]any) { runtimeData(m)["dynamo.sglang.gateway_engine"] = "w-other:4242" },
		"gateway engine without a pid":    func(m map[string]any) { runtimeData(m)["dynamo.sglang.gateway_engine"] = "w-old" },
		"gateway engine with a word tag":  func(m map[string]any) { runtimeData(m)["dynamo.sglang.gateway_engine"] = "w-old:pid" },
		"gateway engine with a signed id": func(m map[string]any) { runtimeData(m)["dynamo.sglang.gateway_engine"] = "w-old:+42" },
	} {
		if _, err := moveSpec(t, mut, "a"); err == nil {
			t.Errorf("%s: moved", name)
		}
	}
}

// rev4187 review R4 (TestReview4187b_DataAddrNamingSourceNamespace): a
// leaf naming a service in the captured pod's namespace. A service kind
// (the Mooncake KV events endpoint) names it in the restored pod's
// namespace; any leaf without a rewriting kind refuses with
// REGISTRATION_SOURCE_NAMESPACE_SERVICE in a cross-namespace restore, and
// is copied in the same namespace.
func TestRegistrationSchema_ASourceNamespaceServiceIsRenamedOrRefused(t *testing.T) {
	mooncake := func(ep string) func(m map[string]any) {
		return func(m map[string]any) {
			runtimeData(m)["sglang_hicache_mooncake"] = map[string]any{"backend": "mooncake", "kv_events_endpoint": ep}
		}
	}
	for ep, want := range map[string]string{
		"tcp://mooncake-master.a.svc.cluster.local:5557":   "tcp://mooncake-master.b.svc.cluster.local:5557",
		"tcp://mooncake-master.a.svc:5557":                 "tcp://mooncake-master.b.svc:5557",
		"tcp://MOONCAKE.A.SVC:5557":                        "tcp://MOONCAKE.b.SVC:5557",
		"tcp://mooncake-master:5557":                       "tcp://mooncake-master:5557",    // per namespace already
		"tcp://mooncake.other.svc:5557":                    "tcp://mooncake.other.svc:5557", // another namespace's, named so
		"tcp://10.0.0.1:5557":                              "tcp://10.0.0.9:5557",           // the pod's own
		"tcp://mooncake.ab.svc:5557":                       "tcp://mooncake.ab.svc:5557",    // not "a"
		"tcp://mooncake.a.svcx:5557":                       "tcp://mooncake.a.svcx:5557",    // not .svc
		"tcp://10.0.0.7:5557":                              "tcp://10.0.0.7:5557",           // another host's
		"tcp://mooncake-master.a.svc.cluster.local:5557/x": "tcp://mooncake-master.b.svc.cluster.local:5557/x",
	} {
		out, err := moveSpec(t, mooncake(ep), "b")
		if err != nil {
			t.Errorf("%s: %v", ep, err)
			continue
		}
		if got := runtimeData(out)["sglang_hicache_mooncake"].(map[string]any)["kv_events_endpoint"]; got != want {
			t.Errorf("%s into b = %v, want %s", ep, got, want)
		}
	}
	// Same namespace: the service is the same one.
	if out, err := moveSpec(t, mooncake("tcp://mooncake-master.a.svc:5557"), "a"); err != nil ||
		runtimeData(out)["sglang_hicache_mooncake"].(map[string]any)["kv_events_endpoint"] != "tcp://mooncake-master.a.svc:5557" {
		t.Errorf("same namespace: %v, %v", out, err)
	}
	// A data leaf (a tree's included) naming the source namespace's
	// service, no kind rewriting it.
	for name, mut := range map[string]func(m map[string]any){
		"user_data tree": func(m map[string]any) {
			firstCard(m)["user_data"] = map[string]any{"store": "http://kv.a.svc.cluster.local:80/x"}
		},
		"a data leaf":    func(m map[string]any) { runtimeData(m)["grpc_service"] = "router.a.svc:9000" },
		"bare name":      func(m map[string]any) { runtimeData(m)["grpc_service"] = "router.a.svc" },
		"a list element": func(m map[string]any) { runtimeConfig(m)["taints"] = []any{"x", "db.a.svc.cluster.local"} },
		"a map key": func(m map[string]any) {
			runtimeData(m)["router_hint_source_control_endpoints"] = map[string]any{"db.a.svc": "tcp://10.0.0.1:5"}
		},
		"a card map key": func(m map[string]any) {
			runtimeConfig(m)["topology_domains"] = map[string]any{"router.a.svc.cluster.local": "z"}
		},
	} {
		_, err := moveSpec(t, mut, "b")
		if !errors.Is(err, errRegistrationSourceNamespace) {
			t.Errorf("%s into b: %v, want %v", name, err, errRegistrationSourceNamespace)
		}
		if _, err := moveSpec(t, mut, "a"); err != nil {
			t.Errorf("%s in its own namespace: %v", name, err)
		}
	}
	// Two services of the source namespace in one service address.
	if _, err := moveSpec(t, mooncake("tcp://m.a.svc:5557/x.a.svc"), "b"); !errors.Is(err, errRegistrationSourceNamespace) {
		t.Errorf("two source services: %v", err)
	}
	// Not a service of the source namespace.
	for name, mut := range map[string]func(m map[string]any){
		"another namespace": func(m map[string]any) { runtimeData(m)["grpc_service"] = "router.ab.svc:9000" },
		"a word":            func(m map[string]any) { runtimeData(m)["grpc_service"] = "the.a.svc-like name" },
	} {
		if _, err := moveSpec(t, mut, "b"); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
}

// rev4187 review (round 4): a self-hosted card file on the scheme's
// default port, as the url crate writes it (no port), moves its host and
// keeps its shape.
func TestRegistrationSchema_ACardURLOnTheDefaultPortMoves(t *testing.T) {
	for in, want := range map[string]string{
		"http://10.0.0.1/v1/metadata/x/config.json":      "http://10.0.0.9/v1/metadata/x/config.json",
		"https://10.0.0.1/v1/metadata/x/config.json":     "https://10.0.0.9/v1/metadata/x/config.json",
		"http://10.0.0.1:8080/v1/metadata/x/config.json": "http://10.0.0.9:8080/v1/metadata/x/config.json",
		"http://10.0.0.1:80/v1/metadata/x/config.json":   "http://10.0.0.9:80/v1/metadata/x/config.json",
		"http://w-old/v1/metadata/x/config.json":         "http://w-new/v1/metadata/x/config.json",
		"http://10.0.0.1":                                "http://10.0.0.9",
	} {
		spec := withCardPath("10.0.0.1", in)
		raw, _ := json.Marshal(spec)
		out, err := moveRegistration(raw, podIdentity{IPs: []string{"10.0.0.1"}, Hostname: "w-old", Namespace: "a"},
			podIdentity{IPs: []string{"10.0.0.9"}, Hostname: "w-new", Namespace: "a"})
		if err != nil {
			t.Errorf("%s: %v", in, err)
			continue
		}
		if got := cardPath(t, out); got != want {
			t.Errorf("%s = %s, want %s", in, got, want)
		}
	}
	for _, in := range []string{"http://10.0.0.7/v1/x", "http://u@10.0.0.1/v1/x", "http:///v1/x", "http://10.0.0.1:/v1/x"} {
		raw, _ := json.Marshal(withCardPath("10.0.0.1", in))
		if out, err := moveRegistration(raw, podIdentity{IPs: []string{"10.0.0.1"}, Hostname: "w-old", Namespace: "a"},
			podIdentity{IPs: []string{"10.0.0.9"}, Hostname: "w-new", Namespace: "a"}); err == nil {
			t.Errorf("%s moved: %s", in, strings.TrimSpace(cardPath(t, out)))
		}
	}
	// IPv6, bracketed.
	v6 := podIdentity{IPs: []string{"fd00::1"}, Hostname: "w-old", Namespace: "a"}
	to := podIdentity{IPs: []string{"fd00::9"}, Hostname: "w-new", Namespace: "a"}
	if got, err := moveFile("http://[fd00::1]/v1/x", v6, to); err != nil || got != "http://[fd00::9]/v1/x" {
		t.Errorf("IPv6 on the default port = %q, %v", got, err)
	}
}

// sglangRank is a 2-node SGLang rank's registration: every rank of the
// group publishes its leader's resolved dist_init address as the group
// ID and the bootstrap host (dynamo components/src/dynamo/sglang/
// _disagg.py:97,143), whatever its own address.
func sglangRank(own, leader string, id int64) map[string]any {
	spec := workerSpecID(own, id)
	rc := runtimeConfig(spec)
	rc["disaggregated_endpoint"] = map[string]any{"bootstrap_host": leader, "bootstrap_port": int64(8998)}
	runtimeData(spec)["sglang_worker_group_id"] = "dist_init:tcp://" + leader + ":5000"
	return spec
}

// The unit is the group: an addr-like leaf naming any member of the
// captured group moves to that member's restored address, through one
// map of the group built once per restore (groupMoves). A 2-node SGLang
// group: the non-leader's group ID and bootstrap host name the leader,
// and after the restore name the new leader, in the same namespace and
// in another. An address of no member still refuses, at capture and at
// restore.
func TestWriteRegistrations_AGroupMovesEveryMembersAddress(t *testing.T) {
	ctx := context.Background()
	leader, follower := kubeRank("a", "s-0", "u0", "10.0.0.1", "kubernetes"), kubeRank("a", "s-1", "u1", "10.0.0.2", "kubernetes")
	src := &Agent{kubeClient: noServices(), dynClient: fakeDyn(
		workerCR("a", "s-0", "s-0", "u0", true, sglangRank("10.0.0.1", "10.0.0.1", 1)),
		workerCR("a", "s-1", "s-1", "u1", true, sglangRank("10.0.0.2", "10.0.0.1", 2)))}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{leader, follower})
	if err != nil {
		t.Fatalf("capture of the group: %v", err)
	}
	for _, ns := range []string{"a", "b"} {
		dyn := fakeDyn()
		dst := &Agent{dynClient: dyn, kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
		ph := []*corev1.Pod{kubeRank(ns, "s-0", "n0", "10.0.9.1", "kubernetes"), kubeRank(ns, "s-1", "n1", "10.0.9.2", "kubernetes")}
		later, err := dst.writeRegistrations(ctx, "attempt-1", record, ph)
		if err != nil {
			t.Fatalf("into %s: %v", ns, err)
		}
		if len(later) != 2 {
			t.Fatalf("into %s: %d registrations", ns, len(later))
		}
		for _, r := range later {
			rc, rd := runtimeConfig(r.spec), runtimeData(r.spec)
			host := rc["disaggregated_endpoint"].(map[string]any)["bootstrap_host"]
			if host != "10.0.9.1" || rd["sglang_worker_group_id"] != "dist_init:tcp://10.0.9.1:5000" {
				t.Errorf("into %s: %s names bootstrap_host=%v group id=%v; want the new leader's 10.0.9.1", ns, r.name, host, rd["sglang_worker_group_id"])
			}
		}
	}
	// An address of no member of the group: refused at capture...
	foreign := &Agent{kubeClient: noServices(), dynClient: fakeDyn(
		workerCR("a", "s-0", "s-0", "u0", true, sglangRank("10.0.0.1", "10.0.0.1", 1)),
		workerCR("a", "s-1", "s-1", "u1", true, sglangRank("10.0.0.2", "10.0.0.7", 2)))}
	if _, err := foreign.recordRegistrations(ctx, []*corev1.Pod{leader, follower}); err == nil {
		t.Error("a registration naming no member's address was captured")
	}
	// ... and at restore (a record written before the rule).
	regs, err := registrationsIn(follower, []unstructured.Unstructured{*workerCR("a", "s-1", "s-1", "u1", true, workerSpecID("10.0.0.2", 2))})
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(sglangRank("10.0.0.2", "10.0.0.7", 2))
	regs.Objects[0].Spec = raw
	b, _ := json.Marshal(regs)
	bad := map[string]string{fmt.Sprintf(kubeRegistrationKey, 0): record[fmt.Sprintf(kubeRegistrationKey, 0)], fmt.Sprintf(kubeRegistrationKey, 1): string(b)}
	dst := &Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
	if _, err := dst.writeRegistrations(ctx, "attempt-1", bad, []*corev1.Pod{kubeRank("b", "s-0", "n0", "10.0.9.1", "kubernetes"), kubeRank("b", "s-1", "n1", "10.0.9.2", "kubernetes")}); err == nil {
		t.Error("a registration naming no member's address was restored")
	}
	// A lone rank (a group of one) naming another pod refuses as before.
	if _, err := registrationsIn(follower, []unstructured.Unstructured{*workerCR("a", "s-1", "s-1", "u1", true, sglangRank("10.0.0.2", "10.0.0.1", 2))}); err == nil {
		t.Error("a lone rank naming another pod's address was captured")
	}
}

// A service leaf, or a host in any composite kind, that holds the
// worker's own or a group member's FQDN moves to the restored member's
// name in place and across namespaces: the host is moved from the value
// as captured (the group's map first), the namespace only after, so the
// rename never hides the name from its move. Values from the #4187 delta
// review (mooncake kv_events_endpoint, ZMQ xsub/xpub).
func TestRegistrationSchema_AMembersFQDNMovesAcrossNamespaces(t *testing.T) {
	withService := func(ep string) func(map[string]any) {
		return func(m map[string]any) {
			runtimeData(m)["sglang_hicache_mooncake"] = map[string]any{"backend": "mooncake", "kv_events_endpoint": ep}
			m["data"].(map[string]any)["event_channels"].(map[string]any)["kv"].(map[string]any)["transport"].(map[string]any)["config"].(map[string]any)["xsub_endpoints"] = []any{ep}
		}
	}
	gotService := func(out map[string]any) []any {
		cfg := out["data"].(map[string]any)["event_channels"].(map[string]any)["kv"].(map[string]any)["transport"].(map[string]any)["config"].(map[string]any)
		return []any{runtimeData(out)["sglang_hicache_mooncake"].(map[string]any)["kv_events_endpoint"], cfg["xsub_endpoints"].([]any)[0]}
	}
	move := func(ep string, from, to podIdentity) map[string]any {
		t.Helper()
		spec := workerSpec(from.IPs[0])
		withService(ep)(spec)
		raw, err := json.Marshal(spec)
		if err != nil {
			t.Fatal(err)
		}
		out, err := moveRegistration(raw, from, to)
		if err != nil {
			t.Fatalf("%s into %s: %v", ep, to.Namespace, err)
		}
		return out
	}
	from := podIdentity{IPs: []string{"10.0.0.1"}, Hostname: "w-old", Subdomain: "hl", Namespace: "a"}
	m0f := podIdentity{IPs: []string{"10.0.0.1"}, Hostname: "w-0", Subdomain: "hl", Namespace: "a"}
	m1f := podIdentity{IPs: []string{"10.0.0.2"}, Hostname: "w-1", Subdomain: "hl", Namespace: "a"}
	for _, ns := range []string{"a", "b"} {
		to := podIdentity{IPs: []string{"10.0.0.9"}, Hostname: "w-new", Subdomain: "hl", Namespace: ns}
		for ep, want := range map[string]string{
			"tcp://w-old.hl.a.svc.cluster.local:5557": "tcp://w-new.hl." + ns + ".svc.cluster.local:5557",
			"tcp://w-old.hl.a.svc:5555":               "tcp://w-new.hl." + ns + ".svc:5555",
			"w-old.hl.a.svc.cluster.local":            "w-new.hl." + ns + ".svc.cluster.local",
			"tcp://other.a.svc:5555":                  "tcp://other." + ns + ".svc:5555",
		} {
			out := move(ep, from, to)
			for _, got := range gotService(out) {
				if got != want {
					t.Errorf("own FQDN into %s: %s moved to %v, want %s", ns, ep, got, want)
				}
			}
		}
		m0t := podIdentity{IPs: []string{"10.0.1.1"}, Hostname: "w-0x", Subdomain: "hl", Namespace: ns}
		m1t := podIdentity{IPs: []string{"10.0.1.2"}, Hostname: "w-1x", Subdomain: "hl", Namespace: ns}
		olds := groupMoves([]podIdentity{m0f, m1f}, []podIdentity{m0t, m1t})
		ep, want := "tcp://w-1.hl.a.svc.cluster.local:5557", "tcp://w-1x.hl."+ns+".svc.cluster.local:5557"
		out := move(ep, olds[0], m0t)
		for _, got := range gotService(out) {
			if got != want {
				t.Errorf("member FQDN into %s: %s moved to %v, want %s", ns, ep, got, want)
			}
		}
	}
}

// topologyPod is pod as the Dynamo operator and its topology label
// controller leave it: labels nvidia.com/dynamo-topology.<domain>
// copied from its node (consts.go:163-177), projected by a downward API
// volume into its runtime container (component_worker.go:131-173). The
// volume is only there to show it is not read.
func topologyPod(pod *corev1.Pod, labels map[string]string, domains ...string) *corev1.Pod {
	var items []corev1.DownwardAPIVolumeFile
	for _, d := range domains {
		items = append(items, corev1.DownwardAPIVolumeFile{Path: d, FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.labels['nvidia.com/dynamo-topology." + d + "']"}})
	}
	pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: "topology-labels", VolumeSource: corev1.VolumeSource{DownwardAPI: &corev1.DownwardAPIVolumeSource{Items: items}}})
	if len(pod.Spec.Containers) == 0 {
		pod.Spec.Containers = []corev1.Container{{Name: "main"}}
	}
	pod.Spec.Containers[0].VolumeMounts = append(pod.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "topology-labels", MountPath: "/etc/dynamo/topology", ReadOnly: true})
	if pod.Labels == nil {
		pod.Labels = map[string]string{}
	}
	for d, v := range labels {
		pod.Labels["nvidia.com/dynamo-topology."+d] = v
	}
	return pod
}

// placementRecord is the capture of a worker in zone us-east-1a rack r1
// whose runtime_config carries the operator's topology (kvTransferPolicy
// domain zone, required), or none when bare.
func placementRecord(t *testing.T, bare bool) map[string]string {
	t.Helper()
	spec := workerSpec("10.0.0.1")
	if !bare {
		rc := runtimeConfig(spec)
		rc["topology_domains"] = map[string]any{"zone": "us-east-1a", "rack": "r1"}
		rc["taints"] = []any{"dynamo.topology/rack=r1", "dynamo.topology/zone=us-east-1a", "maintenance"}
		rc["kv_transfer_domain"] = "zone"
		rc["kv_transfer_enforcement"] = "required"
	}
	src := topologyPod(kubeRank("a", "w-0", "u0", "10.0.0.1", "kubernetes"), map[string]string{"zone": "us-east-1a", "rack": "r1"}, "zone", "rack")
	record, err := (&Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-0", "w-0", "u0", true, spec))}).recordRegistrations(context.Background(), []*corev1.Pod{src})
	if err != nil {
		t.Fatalf("capture: %v", err)
	}
	return record
}

// A registration's topology domains and taints come from its pod's
// labels, which carry its node's placement, and the restored process
// keeps the captured ones in memory: a restore is a precondition on
// placement, never a rewrite. It proceeds, copying them, only when the
// restored pod's labels give exactly the captured domains, whatever
// container runs the runtime (a user sidecar, the native-sidecar shape);
// a changed, missing or extra domain refuses with
// REGISTRATION_PLACEMENT_CHANGED (the pod starts cold). A capture
// without topology is restored as before. (#4187 review D1, D2.)
func TestWriteRegistrations_PlacementIsAPrecondition(t *testing.T) {
	ctx := context.Background()
	write := func(record map[string]string, ph *corev1.Pod) (map[string]any, error) {
		t.Helper()
		later, err := (&Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}).writeRegistrations(ctx, "attempt-1", record, []*corev1.Pod{ph})
		if err != nil {
			return nil, err
		}
		return runtimeConfig(later[0].spec), nil
	}
	same := map[string]string{"zone": "us-east-1a", "rack": "r1"}
	sidecar := func(p *corev1.Pod) *corev1.Pod {
		p.Spec.Containers = append(p.Spec.Containers, corev1.Container{Name: "log-shipper"})
		return p
	}
	nativeSidecar := func(p *corev1.Pod) *corev1.Pod {
		rt := p.Spec.Containers[0]
		rt.Name = "runtime"
		always := corev1.ContainerRestartPolicyAlways
		rt.RestartPolicy = &always
		p.Spec.InitContainers = []corev1.Container{rt}
		p.Spec.Containers = []corev1.Container{{Name: "main"}}
		return p
	}
	record := placementRecord(t, false)
	for _, ns := range []string{"a", "b"} {
		for name, ph := range map[string]*corev1.Pod{
			"same zone":            topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), same, "zone", "rack"),
			"user sidecar":         sidecar(topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), same, "zone", "rack")),
			"native sidecar":       nativeSidecar(topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), same, "zone", "rack")),
			"stripped":             topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), map[string]string{"zone": " us-east-1a ", "rack": "r1"}, "zone", "rack"),
			"an empty extra label": topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), map[string]string{"zone": "us-east-1a", "rack": "r1", "block": " "}, "zone", "rack"),
		} {
			got, err := write(record, ph)
			if err != nil {
				t.Errorf("%s into %s: %v", name, ns, err)
				continue
			}
			if fmt.Sprint(got["topology_domains"]) != "map[rack:r1 zone:us-east-1a]" || fmt.Sprint(got["taints"]) != "[dynamo.topology/rack=r1 dynamo.topology/zone=us-east-1a maintenance]" || got["kv_transfer_domain"] != "zone" {
				t.Errorf("%s into %s: domains %v taints %v transfer domain %v, want the captured ones copied", name, ns, got["topology_domains"], got["taints"], got["kv_transfer_domain"])
			}
		}
		for name, ph := range map[string]*corev1.Pod{
			"another zone":          topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), map[string]string{"zone": "us-west-2b", "rack": "r1"}, "zone", "rack"),
			"another rack":          topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), map[string]string{"zone": "us-east-1a", "rack": "r7"}, "zone", "rack"),
			"labels not copied":     topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), nil, "zone", "rack"),
			"zone label missing":    topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), map[string]string{"rack": "r1"}, "zone", "rack"),
			"zone label empty":      topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), map[string]string{"zone": " ", "rack": "r1"}, "zone", "rack"),
			"an extra domain":       topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), map[string]string{"zone": "us-east-1a", "rack": "r1", "block": "b2"}, "zone", "rack"),
			"sidecar, another zone": sidecar(topologyPod(kubeRank(ns, "w-0", "n0", "10.0.9.1", "kubernetes"), map[string]string{"zone": "us-west-2b", "rack": "r1"}, "zone", "rack")),
		} {
			if _, err := write(record, ph); !errors.Is(err, errRegistrationPlacementChanged) {
				t.Errorf("%s into %s: %v, want %v", name, ns, err, errRegistrationPlacementChanged)
			}
		}
	}
	// No topology captured: restored as before, wherever.
	got, err := write(placementRecord(t, true), topologyPod(kubeRank("b", "w-0", "n0", "10.0.9.1", "kubernetes"), map[string]string{"zone": "us-west-2b"}, "zone"))
	if err != nil || got["topology_domains"] != nil || got["taints"] != nil {
		t.Errorf("no topology captured: %v, domains %v taints %v", err, got["topology_domains"], got["taints"])
	}
}

// The single-domain shape: the operator copies one node label under its
// own key, named by the pod's nvidia.com/topology-label-key annotation
// (component_worker.go:152-160, consts.go:163-170).
func TestCheckPlacement_TheSingleLabelShape(t *testing.T) {
	spec := map[string]any{"data": map[string]any{"model_cards": map[string]any{"c": map[string]any{"card_json": map[string]any{"runtime_config": map[string]any{
		"topology_domains": map[string]any{"zone": "us-east-1a"},
	}}}}}}
	ann := map[string]string{topologyLabelKeyAnnotation: "topology.kubernetes.io/zone"}
	placement := func(labels map[string]string) *podLabels {
		p := topologyPod(&corev1.Pod{}, nil, "zone")
		p.Spec.Volumes[0].DownwardAPI.Items[0].FieldRef.FieldPath = "metadata.labels['topology.kubernetes.io/zone']"
		p.Labels, p.Annotations = labels, ann
		return podLabelsOf(p)
	}
	if err := checkPlacement(spec, placement(map[string]string{"topology.kubernetes.io/zone": "us-east-1a"})); err != nil {
		t.Errorf("same zone: %v", err)
	}
	for name, labels := range map[string]map[string]string{
		"another zone": {"topology.kubernetes.io/zone": "us-west-2b"},
		"no label":     {},
		"prefix label": {"nvidia.com/dynamo-topology.zone": "us-east-1a"},
	} {
		if err := checkPlacement(spec, placement(labels)); !errors.Is(err, errRegistrationPlacementChanged) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if err := checkPlacement(spec, nil); err != nil {
		t.Errorf("a capture's check: %v", err)
	}
}

// A group restore takes no instance claim before every rank's checks
// passed, and a claim that fails takes back those before it: a rank
// that refuses leaves no claim of another rank behind, and a later
// restore of the same capture is not refused for it (#4187 review D2).
func TestWriteRegistrations_ARefusedRankLeavesNoClaim(t *testing.T) {
	ctx := context.Background()
	s0, s1 := workerSpecID("10.0.0.1", 111), workerSpecID("10.0.0.2", 222)
	for _, s := range []map[string]any{s0, s1} {
		runtimeConfig(s)["topology_domains"] = map[string]any{"zone": "z0"}
	}
	labels := map[string]string{"zone": "z0"}
	mk := func(name, uid, ip string, l map[string]string) *corev1.Pod {
		return topologyPod(kubeRank("a", name, uid, ip, "kubernetes"), l, "zone")
	}
	record, err := (&Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-0", "w-0", "u0", true, s0), workerCR("a", "w-1", "w-1", "u1", true, s1))}).
		recordRegistrations(ctx, []*corev1.Pod{mk("w-0", "u0", "10.0.0.1", labels), mk("w-1", "u1", "10.0.0.2", labels)})
	if err != nil {
		t.Fatalf("capture: %v", err)
	}
	claims := func(kc *k8sfake.Clientset) []string {
		cms, _ := kc.CoreV1().ConfigMaps("a").List(ctx, metav1.ListOptions{})
		var out []string
		for _, cm := range cms.Items {
			if strings.HasPrefix(cm.Name, instanceClaimPrefix) {
				out = append(out, cm.Name+"@"+cm.OwnerReferences[0].Name)
			}
		}
		return out
	}
	live := func(kc *k8sfake.Clientset, pods ...*corev1.Pod) {
		for _, p := range pods {
			if _, err := kc.CoreV1().Pods("a").Create(ctx, p, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
		}
	}
	// Rank 1's check refuses (its placement changed) after rank 0's passed.
	kc := k8sfake.NewSimpleClientset()
	a := &Agent{dynClient: fakeDyn(), kubeClient: kc, log: logrus.New()}
	p0, p1 := mk("p-0", "n0", "10.0.9.1", labels), mk("p-1", "n1", "10.0.9.2", map[string]string{"zone": "z9"})
	live(kc, p0, p1)
	if _, err := a.writeRegistrations(ctx, "attempt-1", record, []*corev1.Pod{p0, p1}); !errors.Is(err, errRegistrationPlacementChanged) {
		t.Fatalf("rank 1 moved: %v", err)
	}
	if c := claims(kc); len(c) != 0 {
		t.Errorf("a refused restore left claims %v", c)
	}
	// p-0 lives on, cold. The same capture restores onto q-0/q-1.
	q0, q1 := mk("q-0", "m0", "10.0.8.1", labels), mk("q-1", "m1", "10.0.8.2", labels)
	live(kc, q0, q1)
	if _, err := a.writeRegistrations(ctx, "attempt-1", record, []*corev1.Pod{q0, q1}); err != nil {
		t.Errorf("a later restore of the capture: %v", err)
	}
	if c := claims(kc); fmt.Sprint(c) != "[nvsnap-dynamo-instance-111@q-0 nvsnap-dynamo-instance-222@q-1]" {
		t.Errorf("claims %v, want q-0's and q-1's", c)
	}
	// Rank 1's claim fails after rank 0 claimed: rank 0's claim is taken
	// back, and a later restore is not refused for it.
	kc = k8sfake.NewSimpleClientset()
	kc.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if cm := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap); cm.Name == instanceClaimPrefix+"222" && cm.OwnerReferences[0].Name == "p-1" {
			return true, nil, apierrors.NewInternalError(errors.New("claim refused"))
		}
		return false, nil, nil
	})
	a = &Agent{dynClient: fakeDyn(), kubeClient: kc, log: logrus.New()}
	p1 = mk("p-1", "n1", "10.0.9.2", labels)
	live(kc, p0, p1)
	if _, err := a.writeRegistrations(ctx, "attempt-1", record, []*corev1.Pod{p0, p1}); err == nil {
		t.Fatal("rank 1's claim failed and the restore went on")
	}
	if c := claims(kc); len(c) != 0 {
		t.Errorf("a restore whose claim failed left claims %v", c)
	}
	live(kc, q0, q1)
	if _, err := a.writeRegistrations(ctx, "attempt-1", record, []*corev1.Pod{q0, q1}); err != nil {
		t.Errorf("a later restore of the capture: %v", err)
	}
}

// The instance claims of a restore that is not published are released
// (releaseClaimsOf), and only while their pod still holds them.
func TestReleaseClaimsOf(t *testing.T) {
	ctx := context.Background()
	kc := k8sfake.NewSimpleClientset()
	a := &Agent{kubeClient: kc, log: logrus.New()}
	p, o := kubeRank("a", "p-0", "n0", "10.0.9.1", "kubernetes"), kubeRank("a", "o-0", "o0", "10.0.9.7", "kubernetes")
	for _, x := range []*corev1.Pod{p, o} {
		if _, err := kc.CoreV1().Pods("a").Create(ctx, x, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	if err := a.claimInstanceID(ctx, "attempt-1", p, "1"); err != nil {
		t.Fatal(err)
	}
	if err := a.claimInstanceID(ctx, "attempt-1", o, "2"); err != nil {
		t.Fatal(err)
	}
	// Another attempt on the same pod holds instance 3.
	if err := a.claimInstanceID(ctx, "attempt-2", p, "3"); err != nil {
		t.Fatal(err)
	}
	a.releaseClaimsOf(ctx, []pendingRegistration{{pod: p, claims: []string{"1", "2", "3"}, attempt: "attempt-1"}, {pod: p, claims: []string{"1"}, attempt: "attempt-1"}})
	if _, err := kc.CoreV1().ConfigMaps("a").Get(ctx, instanceClaimPrefix+"1", metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("p's claim kept: %v", err)
	}
	if _, err := kc.CoreV1().ConfigMaps("a").Get(ctx, instanceClaimPrefix+"2", metav1.GetOptions{}); err != nil {
		t.Errorf("another pod's claim released: %v", err)
	}
	if _, err := kc.CoreV1().ConfigMaps("a").Get(ctx, instanceClaimPrefix+"3", metav1.GetOptions{}); err != nil {
		t.Errorf("another attempt's claim on the same pod released: %v", err)
	}
}

// The group map is built from every rank of the group, registered or
// not: a service leaf naming a member that registers no worker of its
// own (here a ZMQ broker endpoint naming rank 1's FQDN) names its
// restored pod, in place and across namespaces, through a group record
// and through a namespace capture alike (#4187 review D3).
func TestWriteRegistrations_AMemberWithoutARegistrationMoves(t *testing.T) {
	ctx := context.Background()
	spec := workerSpec("10.0.0.1")
	cfg := spec["data"].(map[string]any)["event_channels"].(map[string]any)["kv"].(map[string]any)["transport"].(map[string]any)["config"].(map[string]any)
	cfg["xsub_endpoints"] = []any{"tcp://w-1.hl.a.svc.cluster.local:5555"}
	named := func(p *corev1.Pod, host string) *corev1.Pod {
		p.Spec.Hostname, p.Spec.Subdomain = host, "hl"
		p.Labels = map[string]string{"worker": p.Name}
		return p
	}
	r0, r1 := named(kubeRank("a", "w-0", "u0", "10.0.0.1", "kubernetes"), "w-0"), named(kubeRank("a", "w-1", "u1", "10.0.0.2", ""), "w-1")
	cr := workerCR("a", "w-0", "w-0", "u0", true, spec)
	record, err := (&Agent{kubeClient: noServices(), dynClient: fakeDyn(cr)}).recordRegistrations(ctx, []*corev1.Pod{r0, r1})
	if err != nil {
		t.Fatalf("capture: %v", err)
	}
	ns, refusal := (&Agent{kubeClient: noServices(), dynClient: fakeDyn(cr)}).memberRegistrations(ctx, &nscapture.Plan{Namespace: "a",
		Members: []nscapture.Member{{Pod: r0, GPU: true}, {Pod: r1, GPU: true}}})
	if refusal != nil {
		t.Fatalf("namespace capture: %v", refusal)
	}
	xsub := func(later []pendingRegistration) any {
		return later[0].spec["data"].(map[string]any)["event_channels"].(map[string]any)["kv"].(map[string]any)["transport"].(map[string]any)["config"].(map[string]any)["xsub_endpoints"]
	}
	for _, to := range []string{"a", "b"} {
		ph := []*corev1.Pod{named(kubeRank(to, "w-0x", "n0", "10.0.9.1", "kubernetes"), "w-0x"), named(kubeRank(to, "w-1x", "n1", "10.0.9.2", ""), "w-1x")}
		want := "[tcp://w-1x.hl." + to + ".svc.cluster.local:5555]"
		// The registration belongs to rank 0 but connects to rank 1.
		wrong := k8sfake.NewSimpleClientset(ph[0], ph[1], registrationService(ph[0]))
		a := &Agent{dynClient: fakeDyn(), kubeClient: wrong, log: logrus.New()}
		rec := nscapture.Record{Namespace: "a", GPU: []bool{true, true}, Registrations: ns}
		if _, err := a.writeNamespaceRegistrations(ctx, rec, ph); err == nil || len(claimsLeft(t, wrong)) != 0 {
			t.Errorf("namespace record into %s: Service selects only the publishing rank, got %v", to, err)
		}
		dst := &Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset(ph[0], ph[1], registrationService(ph[1])), log: logrus.New()}
		later, err := dst.writeRegistrations(ctx, "attempt-1", record, ph)
		if err != nil {
			t.Fatalf("group record into %s: %v", to, err)
		}
		if got := fmt.Sprint(xsub(later)); got != want {
			t.Errorf("group record into %s: xsub_endpoints %s, want %s", to, got, want)
		}
		dst = &Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset(ph[0], ph[1], registrationService(ph[1])), log: logrus.New()}
		later, err = dst.writeNamespaceRegistrations(ctx, nscapture.Record{Namespace: "a", GPU: []bool{true, true}, Registrations: ns}, ph)
		if err != nil {
			t.Fatalf("namespace record into %s: %v", to, err)
		}
		if got := fmt.Sprint(xsub(later)); got != want {
			t.Errorf("namespace record into %s: xsub_endpoints %s, want %s", to, got, want)
		}
	}
	// The group map is kept once, in the first registered rank's record.
	var regs rankRegistrations
	if err := json.Unmarshal([]byte(record[fmt.Sprintf(kubeRegistrationKey, 0)]), &regs); err != nil || len(regs.Group) != 2 {
		t.Errorf("rank 0's record keeps group %+v (%v), want both ranks", regs.Group, err)
	}
	// A group whose member is not the pod that registered refuses.
	for name, change := range map[string]func(m *capturedMember){
		"another address":  func(m *capturedMember) { m.PodIPs = []string{"10.0.0.7"} },
		"an extra address": func(m *capturedMember) { m.PodIPs = append(m.PodIPs, "fd00::7") },
		"another name":     func(m *capturedMember) { m.Hostname = "w-9" },
		"no address":       func(m *capturedMember) { m.PodIPs = nil },
	} {
		var r rankRegistrations
		if err := json.Unmarshal([]byte(record[fmt.Sprintf(kubeRegistrationKey, 0)]), &r); err != nil {
			t.Fatal(err)
		}
		change(&r.Group[0])
		b, _ := json.Marshal(r)
		ph := []*corev1.Pod{named(kubeRank("a", "w-0x", "n0", "10.0.9.1", "kubernetes"), "w-0x"), named(kubeRank("a", "w-1x", "n1", "10.0.9.2", ""), "w-1x")}
		if _, err := (&Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}).writeRegistrations(ctx, "attempt-1", map[string]string{fmt.Sprintf(kubeRegistrationKey, 0): string(b)}, ph); err == nil {
			t.Errorf("a group member with %s restored", name)
		}
	}
	// A record whose group does not match its ranks refuses.
	bad := map[string]string{fmt.Sprintf(kubeRegistrationKey, 0): record[fmt.Sprintf(kubeRegistrationKey, 0)]}
	if _, err := (&Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}).writeRegistrations(ctx, "attempt-1", bad, []*corev1.Pod{named(kubeRank("a", "w-0x", "n0", "10.0.9.1", "kubernetes"), "w-0x")}); err == nil {
		t.Error("a group of two restored onto one rank")
	}
}

// Every kind with a host part goes through one parse (parseEndpoint),
// which takes a host only when it is an IP address or a DNS name: a
// value of an endpoint's shape whose host is anything else refuses,
// whatever its kind, rather than be copied with a member's name inside
// it. A bare bracketed IPv6 host and a host_tag's are parsed and moved
// as any other (#4187 review, P3).
func TestRegistrationSchema_OneParseValidatesTheHost(t *testing.T) {
	from := podIdentity{IPs: []string{"10.0.0.1", "fd00::1"}, Hostname: "w-old", Subdomain: "hl", Namespace: "a"}
	set := map[string]func(m map[string]any, v string){
		"service": func(m map[string]any, v string) {
			runtimeData(m)["sglang_hicache_mooncake"] = map[string]any{"kv_events_endpoint": v}
		},
		"host": func(m map[string]any, v string) {
			runtimeConfig(m)["disaggregated_endpoint"] = map[string]any{"bootstrap_host": v}
		},
		"host_tag": func(m map[string]any, v string) { runtimeData(m)["dynamo.sglang.gateway_engine"] = v },
		"addr": func(m map[string]any, v string) {
			runtimeData(m)["router_hint_source_control_endpoints"] = map[string]any{"0": v}
		},
		"embedded": func(m map[string]any, v string) { runtimeData(m)["sglang_worker_group_id"] = "dist_init:" + v },
	}
	get := map[string]func(m map[string]any) any{
		"service": func(m map[string]any) any {
			return runtimeData(m)["sglang_hicache_mooncake"].(map[string]any)["kv_events_endpoint"]
		},
		"host": func(m map[string]any) any {
			return runtimeConfig(m)["disaggregated_endpoint"].(map[string]any)["bootstrap_host"]
		},
		"host_tag": func(m map[string]any) any { return runtimeData(m)["dynamo.sglang.gateway_engine"] },
		"addr": func(m map[string]any) any {
			return runtimeData(m)["router_hint_source_control_endpoints"].(map[string]any)["0"]
		},
		"embedded": func(m map[string]any) any {
			return strings.TrimPrefix(runtimeData(m)["sglang_worker_group_id"].(string), "dist_init:")
		},
	}
	for _, ns := range []string{"a", "b"} {
		to := podIdentity{IPs: []string{"10.0.0.9", "fd00::9"}, Hostname: "w-new", Subdomain: "hl", Namespace: ns}
		for _, c := range []struct{ kind, v, want string }{
			// Moved: hosts of the pod, in every shape.
			{"service", "[fd00::1]", "[fd00::9]"},
			{"service", "fd00::1", "fd00::9"},
			{"service", "tcp://[fd00::1]:5555", "tcp://[fd00::9]:5555"},
			{"host", "[fd00::1]", "[fd00::9]"},
			{"host", "w-old.hl.a.svc", "w-new.hl." + ns + ".svc"},
			{"host", "10.0.0.1:8998", "10.0.0.9:8998"},
			{"host_tag", "w-old:42", "w-new:42"},
			{"host_tag", "[fd00::1]:42", "[fd00::9]:42"},
			{"host_tag", "w-old.hl.a.svc:4194304", "w-new.hl." + ns + ".svc:4194304"},
			{"addr", "tcp://w-old.hl.a.svc:5557", "tcp://w-new.hl." + ns + ".svc:5557"},
			{"embedded", "tcp://10.0.0.1:5000", "tcp://10.0.0.9:5000"},
			// Refused: a host that is not an address or a DNS name.
			{"service", "tcp://eth0;w-old.hl.a.svc:5556", ""},
			{"service", "tcp://*:5555", ""},
			{"service", "tcp://[fe80::1%eth0]:5555", ""},
			{"service", "tcp://w_old.hl.a.svc:5556", ""},
			{"addr", "tcp://eth0;w-old.hl.a.svc:5556", ""},
			{"embedded", "tcp://eth0;10.0.0.1:5000", ""},
			{"host", "eth0;w-old", ""},
			{"host", "[10.0.0.1]", ""},
			{"host_tag", "eth0;w-old:42", ""},
			{"host_tag", "fd00::1:42", ""},
			{"host_tag", "w-old:042", ""},
			{"host_tag", "w-old", ""},
		} {
			spec := workerSpec("10.0.0.1")
			set[c.kind](spec, c.v)
			raw, _ := json.Marshal(spec)
			out, err := moveRegistration(raw, from, to)
			switch {
			case c.want == "" && err == nil:
				t.Errorf("%s %q into %s: moved to %v, want refused", c.kind, c.v, ns, get[c.kind](out))
			case c.want != "" && err != nil:
				t.Errorf("%s %q into %s: %v, want %s", c.kind, c.v, ns, err, c.want)
			case c.want != "" && get[c.kind](out) != c.want:
				t.Errorf("%s %q into %s: %v, want %s", c.kind, c.v, ns, get[c.kind](out), c.want)
			}
		}
	}
	// A service value of no endpoint shape is copied as before, unless it
	// names a source-namespace service across namespaces.
	for ns, wantErr := range map[string]bool{"a": false, "b": true} {
		to := podIdentity{IPs: []string{"10.0.0.9"}, Hostname: "w-new", Subdomain: "hl", Namespace: ns}
		spec := workerSpec("10.0.0.1")
		set["service"](spec, "ipc:///tmp/w-old.hl.a.svc")
		raw, _ := json.Marshal(spec)
		if _, err := moveRegistration(raw, from, to); (err != nil) != wantErr {
			t.Errorf("an ipc path into %s: %v", ns, err)
		}
	}
}

// The operator gives the label its domain through the projected file
// name. The same label key and value can denote another logical domain.
func TestWriteRegistrations_SingleDomainProjection(t *testing.T) {
	ctx := context.Background()
	spec := workerSpec("10.0.0.1")
	runtimeConfig(spec)["topology_domains"] = map[string]any{"zone": "east"}
	src := &Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "old", true, spec))}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "w-old", "old", "10.0.0.1", "kubernetes")})
	if err != nil {
		t.Fatal(err)
	}
	const key = "local.example/topology"
	project := func(name, label string) corev1.DownwardAPIVolumeFile {
		return corev1.DownwardAPIVolumeFile{Path: name, FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.labels['" + label + "']"}}
	}
	for name, items := range map[string][]corev1.DownwardAPIVolumeFile{
		"matching":         {project("zone", key)},
		"renamed":          {project("rack", key)},
		"other label":      {project("zone", "another")},
		"two projections":  {project("zone", key), project("rack", key)},
		"unrelated volume": nil,
		"no field":         {{Path: "zone"}},
	} {
		t.Run(name, func(t *testing.T) {
			p := kubeRank("b", "w-new", "new", "10.0.1.5", "kubernetes")
			p.Annotations = map[string]string{topologyLabelKeyAnnotation: key}
			p.Labels = map[string]string{key: "east"}
			// An unrelated projection of the same label must not be used.
			volume := func(name string, items ...corev1.DownwardAPIVolumeFile) corev1.Volume {
				return corev1.Volume{Name: name, VolumeSource: corev1.VolumeSource{DownwardAPI: &corev1.DownwardAPIVolumeSource{Items: items}}}
			}
			p.Spec.Volumes = []corev1.Volume{volume("unrelated", project("zone", key))}
			if len(items) > 0 {
				p.Spec.Volumes = append(p.Spec.Volumes, volume("topology-labels", items...))
				p.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{{Name: "topology-labels", MountPath: "/etc/dynamo/topology", ReadOnly: true}}
			}
			kc := k8sfake.NewSimpleClientset(p)
			dst := &Agent{kubeClient: kc, dynClient: fakeDyn(), log: logrus.New()}
			later, err := dst.writeRegistrations(ctx, "attempt", record, []*corev1.Pod{p})
			if name == "matching" {
				if err != nil || len(later) != 1 {
					t.Fatalf("matching projection refused: %v", err)
				}
			} else if !errors.Is(err, errRegistrationPlacementChanged) || len(later) != 0 || len(claimsLeft(t, kc)) != 0 {
				t.Fatalf("expected placement refusal before claims, got %v, registrations %d", err, len(later))
			}
		})
	}
}
