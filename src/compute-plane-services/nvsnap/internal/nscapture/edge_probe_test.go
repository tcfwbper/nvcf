// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"fmt"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
)

// probedEdge gives the bed's first pod, the edge, a readiness and a
// liveness probe on a sidecar's named port 8001, and returns its name.
func probedEdge(t *testing.T, b *captureBed) string {
	t.Helper()
	p := &b.eng.pods[0]
	if len(p.Spec.Containers) == 0 {
		t.Fatal("the edge has no container")
	}
	c := &p.Spec.Containers[0]
	c.Ports = append(c.Ports, corev1.ContainerPort{Name: "readiness", ContainerPort: 8001})
	c.ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Path: "/health", Port: intstr.FromString("readiness")}}}
	c.LivenessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{Port: intstr.FromInt32(8001)}}}
	return p.Name
}

// A kubelet probe comes from an address of the pod's own node (a CNI's
// host-side address such as cilium_host, not the node's InternalIP), and
// is caught carrying data by the edge sample. It is not traffic from
// outside the namespace: the capture goes ahead.
func TestCaptureEdgeKubeletProbeIsNotOutsideTraffic(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	edge := probedEdge(t, b)
	probe := Conn{Local: "10.0.0.2:8001", Remote: "10.0.28.9:58470", Inbound: true, BytesReceived: 120, FromNode: true}
	b.eng.inbound[edge] = [][]Conn{nil, {probe}}
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured || len(b.eng.checkpoints) != 1 {
		t.Fatalf("a kubelet probe refused the capture: %+v", res)
	}
}

// The exemption is the probe ports of a node address, nothing wider: a
// node address on a port no probe uses (a hostNetwork client, or a
// NodePort client SNATed to the node) is traffic, and so is any address
// that is not the node's on the probe port.
func TestCaptureEdgeOutsideTrafficStillAborts(t *testing.T) {
	for name, c := range map[string]Conn{
		"node address, not a probe port":    {Local: "10.0.0.2:8000", Remote: "10.0.28.9:58470", Inbound: true, BytesReceived: 400, FromNode: true},
		"probe port, not a node address":    {Local: "10.0.0.2:8001", Remote: "10.9.9.9:5555", Inbound: true, BytesReceived: 400},
		"serving port, not node, not probe": {Local: "10.0.0.2:8000", Remote: "10.9.9.9:5555", Inbound: true, BytesReceived: 400},
	} {
		t.Run(name, func(t *testing.T) {
			b := newCaptureBed(t, shapes[0], "sr-a")
			edge := probedEdge(t, b)
			b.eng.inbound[edge] = [][]Conn{nil, {c}}
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonEdgeNotHeld || len(b.eng.checkpoints) != 0 || len(b.eng.released) != 1 {
				t.Fatalf("%+v", res)
			}
		})
	}
}

// An edge pod's node agent that cannot be reached (restarting in a
// rollout) is agents-unsettled: the namespace stays held and is decided
// again, not refused.
func TestCaptureEdgeSampleAgentUnreachableIsWaitedOut(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(7 * time.Minute)
	b.eng.inboundErr = fmt.Errorf("%w: dial tcp 192.0.2.1:8081: connect: connection refused", ErrAgentUnreachable)
	assertDeferred(t, b, b.cap.Attempt(context.Background(), "sr-a"), ReasonAgentsUnsettled)

	b.eng.inboundErr = nil
	b.now = t0.Add(8 * time.Minute)
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured {
		t.Fatalf("the agent is back: want captured, got %+v", res)
	}
}

// Any other failure to read the edge's connections fails closed, at once.
func TestCaptureEdgeSampleUnreadableIsRefused(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(7 * time.Minute)
	b.eng.inboundErr = fmt.Errorf("500 Internal Server Error: setns: operation not permitted")
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonEdgeNotHeld || len(b.eng.released) != 1 {
		t.Fatalf("%+v", res)
	}
}

func TestProbePorts(t *testing.T) {
	p := &corev1.Pod{Spec: corev1.PodSpec{
		InitContainers: []corev1.Container{{Name: "sidecar",
			StartupProbe: &corev1.Probe{ProbeHandler: corev1.ProbeHandler{GRPC: &corev1.GRPCAction{Port: 9090}}}}},
		Containers: []corev1.Container{
			{Name: "main", Ports: []corev1.ContainerPort{{Name: "http", ContainerPort: 8000}},
				ReadinessProbe: &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Port: intstr.FromString("http")}}},
				// Probes another host: not this pod.
				LivenessProbe: &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Host: "203.0.113.4", Port: intstr.FromInt32(7000)}}}},
			{Name: "ready", Ports: []corev1.ContainerPort{{Name: "probe", ContainerPort: 8001}},
				LivenessProbe: &corev1.Probe{ProbeHandler: corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{Port: intstr.FromString("probe")}}},
				// A named port of another container is not resolved.
				ReadinessProbe: &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Port: intstr.FromString("http")}}},
				StartupProbe:   &corev1.Probe{ProbeHandler: corev1.ProbeHandler{Exec: &corev1.ExecAction{Command: []string{"true"}}}}},
		},
	}}
	got := ProbePorts(p)
	want := map[int]time.Duration{8000: time.Second, 8001: time.Second, 9090: time.Second}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("probe ports %v, want %v", got, want)
	}
}

// A node-address connection to a probe port already open at the first
// sample is not a probe (the kubelet opens one per probe): a client
// masqueraded to the node, or a hostNetwork one, on a pod that probes
// the port it serves on. Traffic.
func TestCaptureEdgeHeldOpenNodeConnOnProbePortAborts(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	edge := probedEdge(t, b)
	c := Conn{Local: "10.0.0.2:8001", Remote: "10.0.28.9:41000", Inbound: true, BytesReceived: 100, FromNode: true}
	after := c
	after.BytesReceived = 900
	b.eng.inbound[edge] = [][]Conn{{c}, {after}}
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonEdgeNotHeld || len(b.eng.checkpoints) != 0 {
		t.Fatalf("%+v", res)
	}
}

// A host-network proxy on the node (its peer is a node address) opens a
// new connection to a port that serves both inference and the readiness
// probe. It is not a probe when it holds unread data, carries more than a
// probe request, or is still open a window later (the kubelet closes a
// probe connection once answered): traffic, the capture aborts.
func TestCaptureEdgeNodeProxyOnSharedProbePortAborts(t *testing.T) {
	const local, remote = "10.0.0.2:8001", "10.0.28.9:51000"
	for name, samples := range map[string][][]Conn{
		"unread request bytes": {nil, {{Local: local, Remote: remote, Inbound: true, BytesReceived: 63 << 10, RecvQ: 63 << 10, FromNode: true}}},
		"more than a probe":    {nil, {{Local: local, Remote: remote, Inbound: true, BytesReceived: 63 << 10, FromNode: true}}},
		"still open a window later": {nil,
			{{Local: local, Remote: remote, Inbound: true, BytesReceived: 300, FromNode: true}},
			{{Local: local, Remote: remote, Inbound: true, BytesReceived: 300, FromNode: true}}},
	} {
		t.Run(name, func(t *testing.T) {
			b := newCaptureBed(t, shapes[0], "sr-a")
			edge := probedEdge(t, b)
			b.eng.inbound[edge] = samples
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonEdgeNotHeld || len(b.eng.checkpoints) != 0 {
				t.Fatalf("a node proxy's request on a shared probe port was taken for a probe: %+v", res)
			}
		})
	}
}

// A readiness probe slower than the edge window (timeoutSeconds 10) is
// not taken for traffic: the third sample waits past the probe's timeout,
// by when the kubelet has closed it, and the capture goes ahead.
func TestCaptureEdgeSlowProbeWaitsPastItsTimeout(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	edge := probedEdge(t, b)
	b.eng.pods[0].Spec.Containers[0].ReadinessProbe.TimeoutSeconds = 10
	var slept []time.Duration
	b.cap.Sleep = func(_ context.Context, d time.Duration) error { slept = append(slept, d); return nil }
	probe := Conn{Local: "10.0.0.2:8001", Remote: "10.0.28.9:58470", Inbound: true, BytesReceived: 120, FromNode: true}
	b.eng.inbound[edge] = [][]Conn{nil, {probe}, nil}
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured {
		t.Fatalf("%+v", res)
	}
	if len(slept) != 2 || slept[1] < 10*time.Second {
		t.Fatalf("slept %v: the third sample must come past the probe's 10 s timeout", slept)
	}
}

func TestProbePortTimeouts(t *testing.T) {
	p := &corev1.Pod{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main",
		ReadinessProbe: &corev1.Probe{TimeoutSeconds: 10, ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Port: intstr.FromInt32(8000)}}},
		LivenessProbe:  &corev1.Probe{TimeoutSeconds: 3, ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Port: intstr.FromInt32(8000)}}},
		StartupProbe:   &corev1.Probe{ProbeHandler: corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{Port: intstr.FromInt32(8001)}}}}}}}
	if got := ProbePorts(p); got[8000] != 10*time.Second || got[8001] != time.Second {
		t.Fatalf("%v", got)
	}
}
