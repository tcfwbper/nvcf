// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"errors"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

func TestMembersExcludesPlatformAndTerminalPods(t *testing.T) {
	c := DefaultConfig()
	pods := append(shapes[0].pods("sr-a", "1"), platformPods("sr-a")...)
	done := newPod("sr-a", "job-x", ownedBy("batch/v1", "Job", "job"))
	done.Status.Phase = corev1.PodSucceeded
	evicted := newPod("sr-a", "worker-old", ownedBy("apps/v1", "StatefulSet", "worker"))
	evicted.Status.Phase = corev1.PodFailed
	deleting := newPod("sr-a", "worker-gone", ownedBy("apps/v1", "StatefulSet", "worker"))
	deleting.DeletionTimestamp = &metav1.Time{Time: t0}
	optOut := newPod("sr-a", "scraper", label(ExcludeLabel, "true"))
	worker := newPod("sr-b", "nvcf-worker", func(p *corev1.Pod) {
		p.Spec.Containers[0].Name = "llm-worker"
		p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, corev1.EnvVar{Name: "INSTANCE_ID", Value: "i"})
	})
	pods = append(pods, *done, *evicted, *deleting, *optOut, *worker)
	m := c.Members(pods)
	var names []string
	for _, p := range m.Members {
		names = append(names, p.Name)
	}
	if got := strings.Join(names, ","); got != "etcd-0,worker-0,worker-1" {
		t.Fatalf("members = %s", got)
	}
	if len(m.Excluded) != 5 || m.GPU != 2 {
		t.Fatalf("excluded %d (want utils, smb, infra, scraper, worker), gpu %d", len(m.Excluded), m.GPU)
	}
}

func TestExcludeSelectorIsConfigurable(t *testing.T) {
	c := DefaultConfig()
	c.Exclude.Selector = "app=sidecar"
	if !c.Exclude.Excluded(newPod("ns", "x", label("app", "sidecar"))) || c.Exclude.Excluded(newPod("ns", "y", label("app", "worker"))) {
		t.Fatal("selector exclude")
	}
	c.Exclude = ExcludeRules{}
	if c.Exclude.Excluded(newPod("sr-a", "utils")) {
		t.Fatal("an empty rule set excludes nothing")
	}
}

func TestQualifies(t *testing.T) {
	c := DefaultConfig()
	m := c.Members(shapes[0].pods("sr-a", "1"))
	if s, ok := c.Qualifies(fnLabels, m); !ok || s != "function-version/fv-123" {
		t.Fatalf("scope %q %v", s, ok)
	}
	if _, ok := c.Qualifies(map[string]string{"function-id": "f"}, m); ok {
		t.Fatal("the function id is not a scope: it would mix versions")
	}
	if _, ok := c.Qualifies(fnLabels, c.Members(deref(etcd("sr-a")))); ok {
		t.Fatal("a namespace without GPU members is not a unit")
	}
}

// Every controller shape: two deploys of one function version, in
// different namespaces with different random suffixes and template
// hashes, give every member the same slot.
func TestSlotsIdenticalAcrossDeploys(t *testing.T) {
	c := DefaultConfig()
	for _, sh := range shapes {
		t.Run(sh.name, func(t *testing.T) {
			a, err := c.Plan("sr-aaa", fnLabels, sh.pods("sr-aaa", "1"), nil)
			if err != nil {
				t.Fatal(err)
			}
			b, err := c.Plan("sr-bbb", fnLabels, sh.pods("sr-bbb", "2"), nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(a.Members) != sh.members {
				t.Fatalf("%d members, want %d", len(a.Members), sh.members)
			}
			if DescribeSlots(a.Slots()) != DescribeSlots(b.Slots()) {
				t.Fatalf("slots differ between deploys:\n%s\n%s", DescribeSlots(a.Slots()), DescribeSlots(b.Slots()))
			}
			idx := 0
			for _, s := range a.Slots() {
				if !s.Pool() {
					idx++
				}
				if strings.Contains(s.Name, "sr-aaa") {
					t.Fatalf("slot %s carries the namespace", s)
				}
			}
			if idx != sh.indexed {
				t.Fatalf("%d indexed slots, want %d: %s", idx, sh.indexed, DescribeSlots(a.Slots()))
			}
		})
	}
}

func TestSlotParts(t *testing.T) {
	c := DefaultConfig()
	rs := newPod("ns", "frontend-5d8f-abcde", ownedBy("apps/v1", "ReplicaSet", "frontend-5d8f"), label("pod-template-hash", "5d8f"), stamped())
	s, err := c.SlotOf(rs)
	if err != nil || s.Group != "apps" || s.Kind != "ReplicaSet" || s.Name != "frontend" || !s.Pool() {
		t.Fatalf("replicaset slot %+v %v", s, err)
	}
	grove := newPod("ns", "dsv-0-decode-4567", ownedBy("grove.io/v1alpha1", "PodClique", "dsv-0-decode"), label("grove.io/podclique-pod-index", "3"), stamped())
	if s, _ := c.SlotOf(grove); s.Index != "3" || s.Group != "grove.io" || s.Name != "dsv-0-decode" {
		t.Fatalf("grove slot %+v: the random digit suffix must never be read as an index", s)
	}
	sts := newPod("ns", "w-12", ownedBy("apps/v1", "StatefulSet", "w"), label("statefulset.kubernetes.io/pod-name", "w-12"), stamped())
	if s, _ := c.SlotOf(sts); s.Index != "12" {
		t.Fatalf("pod-name label ordinal: %+v", s)
	}
	embedded := newPod("sr-x-1", "e", ownedBy("apps/v1", "StatefulSet", "sr-x-1-etcd"), stamped())
	if s, _ := c.SlotOf(embedded); s.Name != "{ns}-etcd" {
		t.Fatalf("namespace in the controller name: %+v", s)
	}
	if s, _ := c.SlotOf(newPod("sr-x", "e", ownedBy("apps/v1", "StatefulSet", "sr-xy-etcd"), stamped())); s.Name != "sr-xy-etcd" {
		t.Fatalf("only whole segments are the namespace: %+v", s)
	}
	if _, err := c.SlotOf(newPod("ns", "bare", stamped())); !errors.Is(err, ErrNoController) {
		t.Fatalf("bare pod: %v", err)
	}
	if _, err := c.SlotOf(newPod("ns", "x", ownedBy("apps/v1", "StatefulSet", "w"))); !errors.Is(err, ErrNoFingerprint) {
		t.Fatalf("unstamped pod: %v", err)
	}
	round, err := ParseSlot(s.String())
	if err != nil || round != s {
		t.Fatalf("round trip %v %v", round, err)
	}
}

func TestFingerprintIsOfTheProcessNotThePlacement(t *testing.T) {
	a := newPod("ns-a", "x", gpu(8))
	b := newPod("ns-b", "y", gpu(8))
	b.Spec.NodeName = "node-7"
	b.Spec.Containers[0].Env[0].Value = "per-pod value"
	if Fingerprint(&a.Spec, a.Namespace) != Fingerprint(&b.Spec, b.Namespace) {
		t.Fatal("node and env values must not change the fingerprint")
	}
	c := newPod("ns", "z", gpu(8), image("registry.example/engine:2.0"))
	d := newPod("ns", "z", gpu(4))
	e := newPod("ns", "z", gpu(8))
	e.Spec.Containers[0].Env = append(e.Spec.Containers[0].Env, corev1.EnvVar{Name: "NEW_SETTING"})
	for _, p := range []*corev1.Pod{c, d, e} {
		if Fingerprint(&p.Spec, p.Namespace) == Fingerprint(&a.Spec, a.Namespace) {
			t.Fatalf("image, resources and env names are the process: %v", p.Spec.Containers[0])
		}
	}
}

func TestPlanRefusals(t *testing.T) {
	c := DefaultConfig()
	pods := shapes[0].pods("sr-a", "1")
	bare := newPod("sr-a", "bare", stamped(), warmSince(t0, true))
	_, err := c.Plan("sr-a", fnLabels, append(pods, *bare), nil)
	var r *Refusal
	if !errors.As(err, &r) || r.Reason != ReasonNoController || r.Class() != Structural {
		t.Fatalf("a member without a controller: %v", err)
	}
	job := newPod("sr-a", "job", ownedBy("batch/v1", "Job", "job"), stamped(), warmSince(t0, true))
	if _, err := c.Plan("sr-a", fnLabels, append(pods, *job), nil); !errors.As(err, &r) || r.Reason != ReasonNoScale {
		t.Fatalf("a controller without /scale: %v", err)
	}
	unstamped := shapes[0].pods("sr-a", "1")
	delete(unstamped[0].Annotations, FingerprintAnnotation)
	if _, err := c.Plan("sr-a", fnLabels, unstamped, nil); !errors.As(err, &r) || r.Reason != ReasonNoFingerprint || r.Class() != Transient {
		t.Fatalf("a member admitted before namespace capture: %v", err)
	}
	if _, err := c.Plan("sr-a", nil, pods, nil); !errors.Is(err, ErrNotQualified) {
		t.Fatalf("no scope: %v", err)
	}
}

func TestPlanLeaderAndControllers(t *testing.T) {
	c := DefaultConfig()
	p, err := c.Plan("sr-a", fnLabels, append(shapes[0].pods("sr-a", "1"), platformPods("sr-a")...), nil)
	if err != nil {
		t.Fatal(err)
	}
	// The leader is the lowest slot, whatever its role or GPU.
	if p.Leader().Name != "etcd-0" {
		t.Fatalf("leader %s", p.Leader().Name)
	}
	if p.Controllers["apps/StatefulSet/worker"] != 2 || p.Controllers["apps/StatefulSet/etcd"] != 1 {
		t.Fatalf("controllers %v", p.Controllers)
	}
	if p.EdgeKnown || len(p.Edge) != 3 {
		t.Fatalf("no edge Service: every member is the edge, got %d known=%v", len(p.Edge), p.EdgeKnown)
	}
}

func TestWarm(t *testing.T) {
	now := t0.Add(10 * time.Minute)
	ready := newPod("ns", "a", warmSince(now.Add(-2*time.Minute), false)) // held: only ContainersReady
	if ok, _, why := Warm([]*corev1.Pod{ready}, now, time.Minute); !ok {
		t.Fatalf("a held pod whose containers are ready is warm: %s", why)
	}
	recent := newPod("ns", "b", warmSince(now.Add(-30*time.Second), true))
	if ok, at, _ := Warm([]*corev1.Pod{ready, recent}, now, time.Minute); ok || !at.Equal(now.Add(30*time.Second)) {
		t.Fatalf("warm for 30s of 60s: ok=%v at=%v", ok, at)
	}
	restarted := newPod("ns", "c", warmSince(now.Add(-time.Hour), true))
	restarted.Status.ContainerStatuses[0].RestartCount = 1
	if ok, _, why := Warm([]*corev1.Pod{restarted}, now, time.Minute); ok || !strings.Contains(why, "restarted") {
		t.Fatalf("restarted: %v %s", ok, why)
	}
	pending := newPod("ns", "d")
	pending.Status.Phase = corev1.PodPending
	if ok, _, _ := Warm([]*corev1.Pod{pending}, now, time.Minute); ok {
		t.Fatal("pending")
	}
	notStarted := newPod("ns", "e", warmSince(now.Add(-time.Hour), true))
	no := false
	notStarted.Status.ContainerStatuses[0].Started = &no
	if ok, _, _ := Warm([]*corev1.Pod{notStarted}, now, time.Minute); ok {
		t.Fatal("not started")
	}
}

// helmUtils is a Helm function's utils pod: the NVCF worker, naming the
// Service it health-checks in env key.
func helmUtils(ns, key, svc string) corev1.Pod {
	u := newPod(ns, "utils", warmSince(t0, true))
	u.Spec.Containers[0].Name = "utils"
	u.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i"}, {Name: key, Value: svc}}
	return *u
}

// frontendServices are a Dynamo namespace's Services, with only the
// generic labels NVCF puts on them.
func frontendServices() []corev1.Service {
	generic := map[string]string{"FUNCTION_ID": "fn-1"}
	return []corev1.Service{
		{ObjectMeta: metav1.ObjectMeta{Name: "dynamo-frontend", Labels: generic},
			Spec: corev1.ServiceSpec{Selector: map[string]string{"app": "frontend"}, ClusterIP: "172.20.0.10"}},
		{ObjectMeta: metav1.ObjectMeta{Name: "dynamo-decode", Labels: generic},
			Spec: corev1.ServiceSpec{Selector: map[string]string{"app": "decode"}, ClusterIP: "172.20.0.11"}},
	}
}

// A Helm (or operator) function: the edge is the pods of the Service the
// worker health-checks, named in its env.
func TestEdgeFromWorkerService(t *testing.T) {
	c := DefaultConfig()
	svcs := frontendServices()
	for _, key := range []string{"HELM_CHART_INFERENCE_SERVICE_NAME", "INFERENCE_SERVICE_NAME"} {
		t.Run(key, func(t *testing.T) {
			pods := append(shapes[1].pods("sr-a", "1"), helmUtils("sr-a", key, "dynamo-frontend"))
			p, err := c.Plan("sr-a", fnLabels, pods, svcs)
			if err != nil {
				t.Fatal(err)
			}
			if !p.EdgeKnown || len(p.Edge) != 1 || !strings.Contains(p.Edge[0].Name, "frontend") {
				t.Fatalf("edge %v known=%v", p.Edge, p.EdgeKnown)
			}
			if e, known := c.IsEdge(&pods[2], pods, svcs); e || !known {
				t.Fatal("a decode pod is not the edge")
			}
			if e, known := c.IsEdge(&pods[0], pods, svcs); !e || !known {
				t.Fatal("the frontend is the edge at admission")
			}
		})
	}
	t.Run("the worker is admitted later", func(t *testing.T) {
		pods := shapes[1].pods("sr-a", "1")
		if _, known := c.IsEdge(&pods[2], pods, svcs); known {
			t.Fatal("no worker yet: edge unknown, the pod is held")
		}
		// The worker itself, being admitted, names the edge; it is not on it.
		u := helmUtils("sr-a", "HELM_CHART_INFERENCE_SERVICE_NAME", "dynamo-frontend")
		if e, known := c.IsEdge(&u, pods, svcs); e || !known {
			t.Fatalf("utils admitted: edge=%v known=%v", e, known)
		}
	})
	t.Run("the named Service does not exist yet", func(t *testing.T) {
		pods := append(shapes[1].pods("sr-a", "1"), helmUtils("sr-a", "HELM_CHART_INFERENCE_SERVICE_NAME", "dynamo-frontend"))
		if _, known := c.IsEdge(&pods[2], pods, svcs[1:]); known {
			t.Fatal("named Service missing: edge unknown")
		}
		p, err := c.Plan("sr-a", fnLabels, pods, svcs[1:])
		if err != nil || p.EdgeKnown || len(p.Edge) != 4 {
			t.Fatalf("named Service missing: every member is the edge: %v %v %v", err, p.EdgeKnown, len(p.Edge))
		}
	})
}

// A container function: the worker sidecar names no Service (it checks
// 127.0.0.1), so the edge is the pod that holds it.
func TestEdgeContainerFunction(t *testing.T) {
	c := DefaultConfig()
	fe := newPod("sr-a", "fn-0", ownedBy("apps/v1", "StatefulSet", "fn"), gpu(8), label("apps.kubernetes.io/pod-index", "0"),
		stamped(), warmSince(t0, true), withWorker())
	other := newPod("sr-a", "fn-1", ownedBy("apps/v1", "StatefulSet", "fn"), gpu(8), label("apps.kubernetes.io/pod-index", "1"),
		stamped(), warmSince(t0, true))
	pods := deref(fe, other)
	svcs := frontendServices()
	p, err := c.Plan("sr-a", fnLabels, pods, svcs)
	if err != nil {
		t.Fatal(err)
	}
	if !p.EdgeKnown || len(p.Edge) != 1 || p.Edge[0].Name != "fn-0" {
		t.Fatalf("edge %v known=%v", p.Edge, p.EdgeKnown)
	}
	if e, known := c.IsEdge(&pods[0], pods, svcs); !e || !known {
		t.Fatal("the worker's pod is the edge at admission")
	}
	if e, known := c.IsEdge(&pods[1], pods, svcs); e || !known {
		t.Fatal("a pod without the worker is not the edge")
	}
}

// The configured selector overrides the worker's Service; with no worker
// and no selector the edge is unknown.
func TestEdgeOverride(t *testing.T) {
	c := DefaultConfig()
	c.EdgeServiceSelector = "nvcf.nvidia.com/ingress=true"
	pods := append(shapes[1].pods("sr-a", "1"), helmUtils("sr-a", "HELM_CHART_INFERENCE_SERVICE_NAME", "dynamo-frontend"))
	svcs := frontendServices()
	svcs[1].Labels = map[string]string{"nvcf.nvidia.com/ingress": "true"}
	p, err := c.Plan("sr-a", fnLabels, pods, svcs)
	if err != nil {
		t.Fatal(err)
	}
	if !p.EdgeKnown || len(p.Edge) != 2 || !strings.Contains(p.Edge[0].Name, "decode") {
		t.Fatalf("override: edge %v known=%v", p.Edge, p.EdgeKnown)
	}
	if e, known := c.IsEdge(&pods[0], pods, svcs); e || !known {
		t.Fatal("override: the worker's Service is not used")
	}
	c.EdgeServiceSelector = ""
	bare := shapes[1].pods("sr-a", "1")
	if _, known := c.IsEdge(&bare[0], bare, svcs); known {
		t.Fatal("no selector and no worker: edge unknown")
	}
	if p, _ := c.Plan("sr-a", fnLabels, bare, svcs); p.EdgeKnown || len(p.Edge) != 4 {
		t.Fatal("no source: every member is the edge")
	}
}

func TestEdgeDependency(t *testing.T) {
	now := t0.Add(time.Hour)
	edge := newPod("ns", "frontend", warmSince(now.Add(-10*time.Minute), false))
	waiting := newPod("ns", "w")
	waiting.Status.Phase = corev1.PodPending
	if who, ok := EdgeDependency([]*corev1.Pod{edge, waiting}, []*corev1.Pod{edge}, now, 5*time.Minute); !ok || who != "w" {
		t.Fatalf("a member pending 10 min after the edge is ready waits on it: %v %s", ok, who)
	}
	if _, ok := EdgeDependency([]*corev1.Pod{edge, waiting}, []*corev1.Pod{edge}, now, 15*time.Minute); ok {
		t.Fatal("within the wait")
	}
	up := newPod("ns", "w", warmSince(now, true))
	if _, ok := EdgeDependency([]*corev1.Pod{edge, up}, []*corev1.Pod{edge}, now, 5*time.Minute); ok {
		t.Fatal("every member started")
	}
}

func TestMemberAddrs(t *testing.T) {
	a := newPod("ns", "a", label("app", "etcd"), ip("10.0.0.1"))
	b := newPod("ns", "b", label("app", "fe"), ip("10.0.0.2"))
	scraper := newPod("ns", "scraper", label("app", "fe"), ip("10.0.0.9"))
	svcs := []corev1.Service{
		{ObjectMeta: metav1.ObjectMeta{Name: "etcd"}, Spec: corev1.ServiceSpec{Selector: map[string]string{"app": "etcd"}, ClusterIP: "172.20.0.5"}},
		{ObjectMeta: metav1.ObjectMeta{Name: "fe"}, Spec: corev1.ServiceSpec{Selector: map[string]string{"app": "fe"}, ClusterIP: "172.20.0.6"}},
		{ObjectMeta: metav1.ObjectMeta{Name: "hl"}, Spec: corev1.ServiceSpec{Selector: map[string]string{"app": "etcd"}, ClusterIP: corev1.ClusterIPNone}},
	}
	got := MemberAddrs([]*corev1.Pod{a, b}, deref(a, b, scraper), svcs)
	if strings.Join(got, ",") != "10.0.0.1,10.0.0.2,172.20.0.5" {
		t.Fatalf("addrs %v: a Service that also leads to a non-member is not a member address", got)
	}
}

func TestActiveInbound(t *testing.T) {
	members := []string{"10.0.0.1", "172.20.0.5"}
	before := []Conn{
		{Local: "10.0.0.2:8000", Remote: "10.9.9.9:5555", Inbound: true, BytesReceived: 100},
		{Local: "10.0.0.2:8000", Remote: "10.0.0.1:4444", Inbound: true, BytesReceived: 100},
		{Local: "10.0.0.2:8000", Remote: "10.9.9.8:5555", Inbound: true, BytesReceived: 100},
	}
	after := []Conn{
		{Local: "10.0.0.2:8000", Remote: "10.9.9.9:5555", Inbound: true, BytesReceived: 180},   // traffic from outside
		{Local: "10.0.0.2:8000", Remote: "10.0.0.1:4444", Inbound: true, BytesReceived: 900},   // a member
		{Local: "10.0.0.2:8000", Remote: "10.9.9.8:5555", Inbound: true, BytesReceived: 100},   // idle (a scraper's keepalive)
		{Local: "10.0.0.2:40000", Remote: "10.9.9.7:443", Inbound: false, BytesReceived: 5000}, // outbound
		{Local: "127.0.0.1:8000", Remote: "127.0.0.1:5000", Inbound: true, BytesReceived: 50},  // loopback
	}
	got, _ := ActiveInbound(before, after, members, nil)
	if len(got) != 1 || got[0].Remote != "10.9.9.9:5555" {
		t.Fatalf("active inbound %v", got)
	}
	queued := []Conn{{Local: "10.0.0.2:8000", Remote: "10.9.9.8:5555", Inbound: true, BytesReceived: 100, RecvQ: 12}}
	if got, _ := ActiveInbound(before, queued, members, nil); len(got) != 1 {
		t.Fatal("unread data is traffic")
	}
}

func TestClassesAndStickyKey(t *testing.T) {
	for reason, want := range map[string]Class{ReasonNoController: Structural, ReasonTransport: Structural,
		ReasonEdgeNotHeld: Transient, ReasonMemberChanged: Transient, "something-new": Transient} {
		if ClassOf(reason) != want {
			t.Errorf("%s: %s", reason, ClassOf(reason))
		}
	}
	k := StickyKey("ns2-x", "b1", map[string]string{"gpushareIBV": "false"})
	if k == StickyKey("ns2-x", "b2", map[string]string{"gpushareIBV": "false"}) || k == StickyKey("ns2-x", "b1", map[string]string{"gpushareIBV": "true"}) {
		t.Fatal("a bundle or shim flag change retries a structural refusal")
	}
}

// An image with Mooncake (or NIXL, libfabric) installed but not using
// RDMA is captured: only device files the shim did not open refuse.
func TestSameMembers(t *testing.T) {
	c := DefaultConfig()
	pods := shapes[0].pods("sr-a", "1")
	p, err := c.Plan("sr-a", fnLabels, pods, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := c.SameMembers(p, pods); err != nil {
		t.Fatal(err)
	}
	restarted := shapes[0].pods("sr-a", "1")
	restarted[1].Status.ContainerStatuses[0].RestartCount = 1
	var r *Refusal
	if err := c.SameMembers(p, restarted); !errors.As(err, &r) || r.Reason != ReasonMemberChanged {
		t.Fatalf("restart: %v", err)
	}
	if err := c.SameMembers(p, pods[:2]); err == nil {
		t.Fatal("a member gone")
	}
}

func TestRecordRoundTripAndRestorable(t *testing.T) {
	c := DefaultConfig()
	p, err := c.Plan("sr-a", fnLabels, shapes[2].pods("sr-a", "1"), nil)
	if err != nil {
		t.Fatal(err)
	}
	r := Record{Key: RecordKey(p.Scope, 580), State: StateVerifying, Scope: p.Scope, Slots: p.Slots(),
		Checkpoints: []string{"c0", "c1", "c2", "c3"}, Nodes: []string{"n0", "n1", "n2", "n3"},
		GPU: []bool{false, false, false, true}, Controllers: p.Controllers, SourceNamespace: "sr-a", Edge: "edge-unknown"}
	d := map[string]string{}
	r.Encode(d)
	got, ok, err := DecodeRecord(r.Key, d)
	if !ok || err != nil {
		t.Fatal(ok, err)
	}
	if DescribeSlots(got.Slots) != DescribeSlots(r.Slots) || got.Controllers["apps/ReplicaSet/frontend"] != 2 || got.GPU[3] != true || got.GPU[0] {
		t.Fatalf("round trip: %+v", got)
	}
	if ok, why := got.Restorable("sr-b"); ok {
		t.Fatal("verifying: only its own namespace")
	} else if why == "" {
		t.Fatal("no reason")
	}
	if ok, _ := got.Restorable("sr-a"); !ok {
		t.Fatal("its own namespace verifies it")
	}
	if _, ok, _ := DecodeRecord("abc", map[string]string{"state": "complete", "size": "2"}); ok {
		t.Fatal("a v1 record is not read")
	}
	if !strings.HasPrefix(r.Key, RecordKeyPrefix) || RecordKey(p.Scope, 580) == RecordKey(p.Scope, 590) {
		t.Fatal("key")
	}
}

// R8-H5: a container function's GPU pod carries the worker sidecar, which
// the platform rule matches. A pod with a GPU container is never excluded:
// excluding is about freezing, and the sidecar is frozen with its pod.
func TestGPUPodIsNeverExcluded(t *testing.T) {
	c := DefaultConfig()
	fn := newPod("sr-a", "fn-0", ownedBy("apps/v1", "StatefulSet", "fn"), gpu(8), withWorker())
	if c.Exclude.Excluded(fn) {
		t.Fatal("a GPU pod with the worker sidecar is excluded")
	}
	m := c.Members([]corev1.Pod{*fn})
	if len(m.Members) != 1 || m.GPU != 1 {
		t.Fatalf("members %d gpu %d", len(m.Members), m.GPU)
	}
	for _, opt := range []podOpt{label(ExcludeLabel, "true"), func(p *corev1.Pod) { p.Annotations["nvca.nvcf.nvidia.io/nvca-infra-object"] = "true" }} {
		p := newPod("sr-a", "fn-1", gpu(1))
		opt(p)
		if c.Exclude.Excluded(p) {
			t.Errorf("GPU pod excluded: labels %v annotations %v", p.Labels, p.Annotations)
		}
	}
	if !c.Exclude.Excluded(newPod("sr-a", "utils-x", withWorker())) {
		t.Error("the CPU worker pod (a Helm function's utils) stays excluded")
	}
}

// waitsForPeers adds the init containers an operator gives its pods: they
// wait for services of their own namespace, by its name.
func waitsForPeers(p *corev1.Pod) {
	p.Spec.InitContainers = append(p.Spec.InitContainers,
		corev1.Container{Name: "wait-for-nats", Image: "registry.example/busybox:1.36", Command: []string{"sh", "-c"},
			Args: []string{"until nc -z mini-service-nats." + p.Namespace + ".svc.cluster.local 4222; do sleep 1; done"}},
		corev1.Container{Name: "wait-for-etcd", Image: "registry.example/busybox:1.36", Command: []string{"sh", "-c"},
			Args: []string{"until nc -z mini-service-etcd." + p.Namespace + ".svc.cluster.local 2379; do sleep 1; done"}})
}

// One configuration deployed into two namespaces has one fingerprint, also
// when its containers name their namespace in command or args (an init
// that waits for <service>.<ns>.svc): every deployment runs in its own.
func TestFingerprintIsOfTheConfigurationNotTheNamespace(t *testing.T) {
	a := newPod("sr-a", "w-0", gpu(8))
	b := newPod("sr-b", "w-0", gpu(8))
	for _, p := range []*corev1.Pod{a, b} {
		waitsForPeers(p)
		p.Spec.Containers[0].Args = append(p.Spec.Containers[0].Args, "--peer=frontend."+p.Namespace+".svc", p.Namespace+"-cache")
	}
	fa, fb := Fingerprint(&a.Spec, a.Namespace), Fingerprint(&b.Spec, b.Namespace)
	if fa != fb {
		t.Fatalf("fingerprints %s and %s: the namespace must not change it", fa, fb)
	}
	if !CurrentFingerprint(fa) {
		t.Fatalf("fingerprint %s does not name its rule", fa)
	}
	// What is not the namespace as a whole token is the configuration:
	// a longer name that starts with it, another image, other args.
	for name, change := range map[string]func(p *corev1.Pod){
		"image":      func(p *corev1.Pod) { p.Spec.InitContainers[0].Image = "registry.example/busybox:1.37" },
		"main image": func(p *corev1.Pod) { p.Spec.Containers[0].Image = "registry.example/engine:2.0" },
		"another port": func(p *corev1.Pod) {
			p.Spec.InitContainers[1].Args[0] = strings.Replace(p.Spec.InitContainers[1].Args[0], "2379", "2380", 1)
		},
		"a longer name": func(p *corev1.Pod) {
			p.Spec.InitContainers[0].Args[0] = strings.Replace(p.Spec.InitContainers[0].Args[0], ".sr-b.", ".sr-bx.", 1)
		},
	} {
		c := b.DeepCopy()
		change(c)
		if Fingerprint(&c.Spec, c.Namespace) == fb {
			t.Errorf("%s: same fingerprint", name)
		}
	}
	// An image that names the namespace is kept as it is: the restored
	// container runs on it.
	ia, ib := a.DeepCopy(), b.DeepCopy()
	ia.Spec.Containers[0].Image, ib.Spec.Containers[0].Image = "registry.example/engine:sr-a", "registry.example/engine:sr-b"
	if Fingerprint(&ia.Spec, ia.Namespace) == Fingerprint(&ib.Spec, ib.Namespace) {
		t.Error("images that differ have one fingerprint")
	}
}

// A member stamped under an older fingerprint rule has no fingerprint a
// restore admitted now would match: the capture refuses it (transient),
// rather than record a slot nothing restores into.
func TestSlotOfAnOlderRuleStampIsNoFingerprint(t *testing.T) {
	p := newPod("sr-a", "w-0", ownedBy("apps/v1", "StatefulSet", "w"), gpu(8), stamped())
	if _, err := DefaultConfig().SlotOf(p); err != nil {
		t.Fatalf("current stamp: %v", err)
	}
	p.Annotations[FingerprintAnnotation] = "01b2b0956e538ebe"
	if _, err := DefaultConfig().SlotOf(p); !errors.Is(err, ErrNoFingerprint) {
		t.Fatalf("older stamp: %v", err)
	}
}

// A complete capture whose slots carry fingerprints of an older rule is
// of an older rule: its configuration is captured again.
func TestRecordWithOlderRuleFingerprintsIsOfAnOlderRule(t *testing.T) {
	r := Record{Key: "ns2-x", State: StateComplete, Scope: "s", Namespace: "sr-a", ServicesRecorded: true, Checkpoints: []string{"c", "c2"},
		Slots: []Slot{{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: FingerprintRule + "-0a", Index: "0"},
			{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: "01b2b0956e538ebe", Index: "1"}}}
	d := map[string]string{}
	r.Encode(d)
	if !RecordedUnderOlderRule(d) {
		t.Fatal("a record with an older-rule fingerprint is not of an older rule")
	}
	r.Slots[1].Fingerprint = FingerprintRule + "-0b"
	d = map[string]string{}
	r.Encode(d)
	if RecordedUnderOlderRule(d) {
		t.Fatal("a record of the current rule is of an older one")
	}
}
