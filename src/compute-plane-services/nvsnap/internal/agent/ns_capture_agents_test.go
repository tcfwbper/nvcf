// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strings"
	"syscall"
	"testing"

	"github.com/vishvananda/netlink"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// closedPort is a local TCP port nothing listens on: a node agent that is
// restarting refuses the connection.
func closedPort(t *testing.T) string {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	_, port, _ := net.SplitHostPort(l.Addr().String())
	_ = l.Close()
	return port
}

// unreachableEngine is an nsEngine whose member node, node-b, has a
// settled agent (one revision, Ready) that does not answer on port: the
// agent restarted after the settled check, mid rollout.
func unreachableEngine(t *testing.T, port string) *nsEngine {
	t.Helper()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-b"},
		Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: "127.0.0.1"}}}}
	agentB := agentPod("nvsnap-agent-b", "node-b", "r1", true)
	agentB.Namespace = "nvsnap-system"
	agentB.Labels["app"] = "nvsnap-agent"
	a := newTestAgent(t, t.TempDir())
	a.kubeClient = fake.NewSimpleClientset(node, &agentB)
	a.config.NodeName = "node-a"
	a.config.ListenAddr = ":" + port
	return &nsEngine{n: &nsCapture{a: a}, log: quietEntry(), containers: map[string]string{}}
}

func companionPlan(containers ...string) *nscapture.Plan {
	p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-a", Name: "dynamo-frontend-0"},
		Spec: corev1.PodSpec{NodeName: "node-b"}}
	for _, c := range containers {
		p.Spec.Containers = append(p.Spec.Containers, corev1.Container{Name: c, Image: "registry.example/" + c + ":1"})
	}
	return &nscapture.Plan{Namespace: "sr-a", Members: []nscapture.Member{{Pod: p}}, Edge: []*corev1.Pod{p}, Addrs: []string{"10.0.0.2"}}
}

// A companion's peers call to an agent that refuses the connection (the
// agent restarting in a rollout) is agents-unsettled, waited out with the
// namespace held: not a preflight refusal that serves it cold.
func TestNSPreflightPeersAgentUnreachableIsAgentsUnsettled(t *testing.T) {
	e := unreachableEngine(t, closedPort(t))
	r := e.Preflight(context.Background(), companionPlan("mini-service-frontend", "frontend-readiness-http"))
	if r == nil || r.Reason != nscapture.ReasonAgentsUnsettled || !nscapture.Waits(r.Reason) {
		t.Fatalf("want agents-unsettled, got %+v", r)
	}
	if !strings.Contains(r.Detail, "connection refused") {
		t.Fatalf("detail %q", r.Detail)
	}
}

// The host checks of a member whose agent cannot be reached did not run:
// agents-unsettled, not a capture without them (the disk check off) and
// not a preflight refusal (the disk check on).
func TestNSPreflightHostChecksAgentUnreachableIsAgentsUnsettled(t *testing.T) {
	for _, keep := range []int{0, 10} {
		t.Run(fmt.Sprintf("diskKeep=%d", keep), func(t *testing.T) {
			e := unreachableEngine(t, closedPort(t))
			e.n.a.config.CaptureDiskKeepPercent = keep
			r := e.Preflight(context.Background(), companionPlan("etcd"))
			if r == nil || r.Reason != nscapture.ReasonAgentsUnsettled {
				t.Fatalf("want agents-unsettled, got %+v", r)
			}
		})
	}
}

// A peers call the agent answers with an error is not unreachability: it
// stays a preflight refusal.
func TestNSPreflightPeersAgentErrorStaysPreflight(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "container not found", http.StatusNotFound)
	}))
	defer srv.Close()
	_, port, _ := net.SplitHostPort(strings.TrimPrefix(srv.URL, "http://"))
	e := unreachableEngine(t, port)
	r := e.Preflight(context.Background(), companionPlan("mini-service-frontend", "frontend-readiness-http"))
	if r == nil || r.Reason != nscapture.ReasonPreflight {
		t.Fatalf("want preflight, got %+v", r)
	}
}

// The edge sample through an agent that refuses the connection carries
// nscapture.ErrAgentUnreachable, so the capture waits it out.
func TestNSInboundConnsAgentUnreachable(t *testing.T) {
	e := unreachableEngine(t, closedPort(t))
	_, err := e.InboundConns(context.Background(), companionPlan("x").Edge[0])
	if !errors.Is(err, nscapture.ErrAgentUnreachable) {
		t.Fatalf("err %v: want ErrAgentUnreachable", err)
	}
}

func TestAgentUnreachable(t *testing.T) {
	ue := func(err error) error { return &url.Error{Op: "Get", URL: "http://192.0.2.1:8081/v1", Err: err} }
	for name, tc := range map[string]struct {
		err  error
		want bool
	}{
		"refused":      {fmt.Errorf("container x: connections: %w", ue(&net.OpError{Op: "dial", Err: syscall.ECONNREFUSED})), true},
		"no route":     {ue(&net.OpError{Op: "dial", Err: syscall.EHOSTUNREACH}), true},
		"dial timeout": {ue(&net.OpError{Op: "dial", Err: os.ErrDeadlineExceeded}), true},
		// Connected, then failed: a sick handler, not a restart.
		"reset after the request": {ue(&net.OpError{Op: "read", Err: syscall.ECONNRESET}), false},
		"answer timed out":        {ue(context.DeadlineExceeded), false},
		"closed early":            {ue(io.EOF), false},
		"cancelled":               {ue(context.Canceled), false},
		"answered 404":            {errors.New("404 Not Found: container not found"), false},
		"bad json":                {errors.New("invalid character 'x'"), false},
		"no node":                 {errors.New("get node node-b: not found"), false},
		"nil":                     {nil, false},
	} {
		if got := agentUnreachable(tc.err); got != tc.want {
			t.Errorf("%s: agentUnreachable = %v, want %v", name, got, tc.want)
		}
	}
}

// A connection from one of the node's own addresses (cilium_host, cni0,
// the InternalIP) is marked FromNode: the kubelet probes from one.
func TestInboundConnsMarksNodeAddresses(t *testing.T) {
	got := inboundConns([]*netlink.InetDiagTCPInfoResp{
		diagConn(tcpStateListen, "0.0.0.0", 8001, "0.0.0.0", 0, 0, 0),
		diagConn(tcpStateEstablished, "10.0.28.147", 8001, "10.0.28.9", 58470, 0, 120),
		diagConn(tcpStateEstablished, "10.0.28.147", 8001, "10.9.9.9", 5555, 0, 120),
	}, map[string]bool{"10.0.28.9": true, "192.0.2.10": true})
	if len(got) != 2 || !got[0].FromNode || got[1].FromNode {
		t.Fatalf("%+v", got)
	}
}

// The node's addresses are read from a network namespace's links: here
// the test's own, which has loopback.
func TestNetNSAddrs(t *testing.T) {
	addrs, err := threadNetnsAddrs()
	if err != nil {
		t.Skipf("netlink unavailable: %v", err)
	}
	if !addrs["127.0.0.1"] && !addrs["::1"] {
		t.Fatalf("no loopback in %v", addrs)
	}
}

// A structural finding on one member is not masked by another member's
// unreachable agent: it is recorded for the configuration.
func TestNSPreflightStructuralBeatsUnreachable(t *testing.T) {
	b := []PreflightFinding{
		{Pod: "a", Severity: preflightBlock, Check: "rdma", Detail: "process 7 holds RDMA devices"},
		{Pod: "b", Severity: preflightWarn, Check: "host", Detail: "host checks did not run", agentUnreachable: true},
	}
	if r := preflightRefusal(blocking(b)); r.Class() != nscapture.Structural {
		t.Fatalf("%+v", r)
	}
}

// fromNode survives the agent's JSON answer to the deciding agent.
func TestConnFromNodeRoundTrip(t *testing.T) {
	in := []nscapture.Conn{{Local: "10.0.0.2:8001", Remote: "10.0.28.9:1", Inbound: true, FromNode: true}}
	raw, err := json.Marshal(in)
	if err != nil {
		t.Fatal(err)
	}
	var out []nscapture.Conn
	if err := json.Unmarshal(raw, &out); err != nil || len(out) != 1 || !out[0].FromNode {
		t.Fatalf("%s -> %+v %v", raw, out, err)
	}
}
