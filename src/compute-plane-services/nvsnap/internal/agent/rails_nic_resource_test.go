// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
)

// Device-plugin NICs, as on an OCI GB300 cluster: each node publishes four
// SR-IOV virtual functions as nvidia.com/mlnxnics, and a pod gets one VF
// per NIC requested through the network-operator/sriov-net attachment.

const testNICResource = "nvidia.com/mlnxnics"

func resourceRailsConfig() RailsConfig {
	cfg := testRailsConfig()
	cfg.NICMode = RailsNICsResource
	cfg.NICResource = testNICResource
	cfg.NICCount = 4
	cfg.NICNetwork = "network-operator/sriov-net"
	cfg.ClaimTemplate = ""
	return cfg
}

// nicNode is a node with n NICs allocatable.
func nicNode(name string, n int64) *corev1.Node {
	return &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: name},
		Status: corev1.NodeStatus{Allocatable: corev1.ResourceList{
			corev1.ResourceName(testNICResource): *resource.NewQuantity(n, resource.DecimalSI),
		}},
	}
}

// nicWorker is a pod bound to node whose one container requests n NICs.
func nicWorker(name, node string, n int64, phase corev1.PodPhase) *corev1.Pod {
	q := *resource.NewQuantity(n, resource.DecimalSI)
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "workload"},
		Spec: corev1.PodSpec{NodeName: node, Containers: []corev1.Container{{
			Name: "main",
			Resources: corev1.ResourceRequirements{
				Requests: corev1.ResourceList{corev1.ResourceName(testNICResource): q},
				Limits:   corev1.ResourceList{corev1.ResourceName(testNICResource): q},
			},
		}}},
		Status: corev1.PodStatus{Phase: phase},
	}
}

// The rails pod requests the NICs as a worker does: the device-plugin
// resource, one network attachment per NIC, no DRA claim, not privileged,
// not on the host network, IPC_LOCK only; nvstor-peer takes the VFs of
// its own network namespace.
func TestRailsResourceNICMode_PodSpec(t *testing.T) {
	cfg := resourceRailsConfig()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("resource mode: %v", err)
	}
	cfg.NICCount = 3
	pod := railsServePod(cfg, "src-node", "/var/lib/containerd/nvsnap-checkpoints", testOwner, time.Now())
	s, c := pod.Spec, pod.Spec.Containers[0]
	if len(s.ResourceClaims) != 0 || len(c.Resources.Claims) != 0 {
		t.Errorf("claims %+v %+v; device-plugin NICs need no DRA claim", s.ResourceClaims, c.Resources.Claims)
	}
	name := corev1.ResourceName(testNICResource)
	if q := c.Resources.Requests[name]; q.Value() != 3 {
		t.Errorf("requests %v, want 3 %s", c.Resources.Requests, testNICResource)
	}
	if q := c.Resources.Limits[name]; q.Value() != 3 {
		t.Errorf("limits %v, want 3 %s", c.Resources.Limits, testNICResource)
	}
	if q := c.Resources.Limits.Cpu().String(); q != "32" {
		t.Errorf("CPU limit %s, want 32 still", q)
	}
	want := "network-operator/sriov-net,network-operator/sriov-net,network-operator/sriov-net"
	if got := pod.Annotations[railsNetworksAnnotation]; got != want {
		t.Errorf("networks annotation %q, want %q (one attachment per NIC)", got, want)
	}
	if pod.Annotations[railsAnnoWantedUntil] == "" {
		t.Error("the networks annotation replaced the serve pod's claim")
	}
	if s.HostNetwork {
		t.Error("hostNetwork: the VFs are in the pod's own network namespace")
	}
	if c.SecurityContext.Privileged != nil && *c.SecurityContext.Privileged {
		t.Error("privileged: the device plugin hands over the RDMA device files")
	}
	if !slices.Equal(c.SecurityContext.Capabilities.Add, []corev1.Capability{"IPC_LOCK"}) {
		t.Errorf("capabilities %v, want IPC_LOCK only", c.SecurityContext.Capabilities.Add)
	}
	if got := strings.Join(c.Args, " "); !strings.Contains(got, "--devices netns") {
		t.Errorf("serve args %q, want --devices netns", got)
	}
	if got := strings.Join(railsFetchArgs(cfg, []string{"10.0.0.1:9890"}, "ck"), " "); !strings.Contains(got, "--devices netns") {
		t.Errorf("fetch args %q, want --devices netns", got)
	}
	// No attachment named: no annotation.
	cfg.NICNetwork = ""
	if _, ok := railsServePod(cfg, "n", "/x", testOwner, time.Now()).Annotations[railsNetworksAnnotation]; ok {
		t.Error("networks annotation without a network")
	}
}

func TestRailsResourceNICMode_Validate(t *testing.T) {
	for name, c := range map[string]struct {
		mut  func(*RailsConfig)
		want bool
	}{
		"resource mode":                {func(*RailsConfig) {}, true},
		"no resource name":             {func(c *RailsConfig) { c.NICResource = "" }, false},
		"no count":                     {func(c *RailsConfig) { c.NICCount = 0 }, false},
		"resource name in claim mode":  {func(c *RailsConfig) { c.NICMode = RailsNICsClaim; c.ClaimTemplate = "nvsnap-rails" }, false},
		"resource name in host mode":   {func(c *RailsConfig) { c.NICMode = RailsNICsHost }, false},
		"resource mode needs no claim": {func(c *RailsConfig) { c.ClaimTemplate = "" }, true},
	} {
		cfg := resourceRailsConfig()
		c.mut(&cfg)
		if err := cfg.Validate(); (err == nil) != c.want {
			t.Errorf("%s: Validate() = %v, want ok=%v", name, err, c.want)
		}
	}
}

// Free NICs are counted as the scheduler counts them: allocatable less
// the requests of the pods bound to the node that have not ended, an init
// container counting only when it asks for more than the containers.
func TestRailsFreeNICs(t *testing.T) {
	initHeavy := nicWorker("init-heavy", "n1", 0, corev1.PodPending)
	initHeavy.Spec.InitContainers = []corev1.Container{{Name: "init", Resources: corev1.ResourceRequirements{
		Requests: corev1.ResourceList{corev1.ResourceName(testNICResource): *resource.NewQuantity(1, resource.DecimalSI)}}}}
	c := newRailsCluster(t,
		nicNode("n1", 4), nicNode("n2", 4), nicNode("cpu", 0),
		nicWorker("w1", "n1", 2, corev1.PodRunning),
		nicWorker("done", "n1", 2, corev1.PodSucceeded),
		initHeavy,
		nicWorker("w2", "n2", 4, corev1.PodRunning),
	)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, resourceRailsConfig())
	for node, want := range map[string]int64{"n1": 1, "n2": 0, "cpu": 0} {
		got, err := a.railsFreeNICs(t.Context(), node)
		if err != nil || got != want {
			t.Errorf("%s: %d free (%v), want %d", node, got, err, want)
		}
	}
	if _, err := a.railsFreeNICs(t.Context(), "gone"); err == nil {
		t.Error("a node that does not exist has free NICs")
	}
}

// A node with fewer NICs free than the most a rails pod takes gets a pod
// asking for the free ones, not one that waits unschedulable.
func TestAcquireServePod_ResourceModeTakesTheFreeNICs(t *testing.T) {
	c := newRailsCluster(t, nicNode("node-A", 4), nicWorker("prefill", "node-A", 2, corev1.PodRunning))
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, resourceRailsConfig())
	if _, err := a.acquireServePod(t.Context(), "node-A", time.Now().Add(time.Minute)); err != nil {
		t.Fatal(err)
	}
	if len(c.created) != 1 {
		t.Fatalf("created %v", c.createdNames())
	}
	if q := c.created[0].Spec.Containers[0].Resources.Requests[corev1.ResourceName(testNICResource)]; q.Value() != 2 {
		t.Errorf("serve pod requests %s NICs, want the 2 free", q.String())
	}
	if n := strings.Count(c.created[0].Annotations[railsNetworksAnnotation], "sriov-net"); n != 2 {
		t.Errorf("%d network attachments, want 2", n)
	}
}

// A node whose NICs workers hold gets no rails pod, and the fetch falls
// through to the next tier at once: no pod is created on any node, so no
// source's NICs are held for a fetch that cannot run.
func TestFetchOverRails_NoFreeNICsHereFallsThroughAtOnce(t *testing.T) {
	peerURL, id, _ := newPeerAgent(t)
	c := newRailsCluster(t,
		nicNode("receiver-node", 4), nicNode("node-A", 4),
		nicWorker("decode", "receiver-node", 4, corev1.PodRunning))
	a, dir := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, resourceRailsConfig())
	local := filepath.Join(dir, id)
	if err := os.MkdirAll(local, 0o755); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	err := a.fetchOverRails(t.Context(), id, local, []peerInfo{{NodeName: "node-A", AgentURL: peerURL}})
	if !errors.Is(err, errRailsUnavailable) || !errors.Is(err, errRailsNoNICs) || !strings.Contains(err.Error(), "receiver-node") {
		t.Errorf("err %v, want errRailsNoNICs naming this node", err)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("gave up after %s, want at once", d)
	}
	if got := c.createdNames(); len(got) != 0 {
		t.Errorf("created %v, want no pod on any node", got)
	}
}

// A source whose NICs workers hold is dropped before any pod is created;
// with no source left, nothing is created here either.
func TestFetchOverRails_NoFreeNICsOnTheSourceFallsThroughAtOnce(t *testing.T) {
	peerURL, id, _ := newPeerAgent(t)
	c := newRailsCluster(t,
		nicNode("receiver-node", 4), nicNode("node-A", 4),
		nicWorker("decode", "node-A", 4, corev1.PodRunning))
	a, dir := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, resourceRailsConfig())
	local := filepath.Join(dir, id)
	if err := os.MkdirAll(local, 0o755); err != nil {
		t.Fatal(err)
	}
	err := a.fetchOverRails(t.Context(), id, local, []peerInfo{{NodeName: "node-A", AgentURL: peerURL}})
	if !errors.Is(err, errRailsUnavailable) {
		t.Errorf("err %v, want errRailsUnavailable", err)
	}
	if got := c.createdNames(); len(got) != 0 {
		t.Errorf("created %v, want no pod on any node", got)
	}
}

// A node that already runs its rails pod can serve whatever its NICs: the
// pod holds them.
func TestFetchOverRails_ResourceModeUsesARunningServePod(t *testing.T) {
	peerURL, id, _ := newPeerAgent(t)
	src := servePodOn("node-A", time.Now().Add(72*time.Hour), "1")
	c := newRailsCluster(t,
		nicNode("receiver-node", 4), nicNode("node-A", 4),
		nicWorker("other", "node-A", 4, corev1.PodRunning), runtime.Object(src))
	a, dir := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, resourceRailsConfig())
	local := filepath.Join(dir, id)
	if err := os.MkdirAll(local, 0o755); err != nil {
		t.Fatal(err)
	}
	c.fetchFn = func([]string) { _ = os.WriteFile(filepath.Join(local, "inventory.img"), []byte("inv"), 0o600) }
	if err := a.fetchOverRails(t.Context(), id, local, []peerInfo{{NodeName: "node-A", AgentURL: peerURL}}); err != nil {
		t.Fatalf("fetch: %v", err)
	}
	if got := c.createdNames(); !slices.Equal(got, []string{"nvsnap-rails-serve-receiver-node"}) {
		t.Errorf("created %v, want only this node's rails pod", got)
	}
	jobs := c.jobArgs()
	if len(jobs) != 1 || !slices.Contains(jobs[0], "10.0.1.1:9890") {
		t.Errorf("jobs %v, want one fetch from node-A's serve pod", jobs)
	}
}

// With one source allowed, a node that lists the checkpoint but whose NICs
// workers hold does not take the source slot: the next node that lists it
// and has a NIC free serves the fetch.
func TestFetchOverRails_NoFreeNICsSourceDoesNotTakeTheSlot(t *testing.T) {
	peerURL, id, _ := newPeerAgent(t)
	c := newRailsCluster(t,
		nicNode("receiver-node", 4), nicNode("node-A", 4), nicNode("node-B", 4),
		nicWorker("decode", "node-A", 4, corev1.PodRunning))
	a, dir := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, resourceRailsConfig())
	a.config.Rails.MaxSources = 1
	local := filepath.Join(dir, id)
	if err := os.MkdirAll(local, 0o755); err != nil {
		t.Fatal(err)
	}
	c.fetchFn = func([]string) { _ = os.WriteFile(filepath.Join(local, "inventory.img"), []byte("inv"), 0o600) }
	peers := []peerInfo{{NodeName: "node-A", AgentURL: peerURL}, {NodeName: "node-B", AgentURL: peerURL}}
	if err := a.fetchOverRails(t.Context(), id, local, peers); err != nil {
		t.Fatalf("fetch: %v; want it served by node-B", err)
	}
	got := c.createdNames()
	if !slices.Contains(got, railsServePodName("node-B")) || slices.Contains(got, railsServePodName("node-A")) {
		t.Errorf("created %v, want a serve pod on node-B and none on node-A", got)
	}
	if jobs := c.jobArgs(); len(jobs) != 1 {
		t.Errorf("jobs %v, want one fetch", jobs)
	}
}
