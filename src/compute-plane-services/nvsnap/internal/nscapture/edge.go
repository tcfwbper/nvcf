// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"errors"
	"fmt"
	"net"
	"sort"
	"strconv"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/util/intstr"
)

// edgeSource is where a namespace's edge comes from, in order: the
// configured Service selector (an override); the Service the NVCF worker
// health-checks, named in its container's env; the pod holding a worker
// container that names none (a container function's worker checks
// 127.0.0.1, its own pod). With none of them the edge is unknown.
type edgeSource struct {
	svcs       []*corev1.Service
	workerPods map[string]bool // namespace/name of pods whose worker names no Service
}

func (e edgeSource) known() bool {
	return len(e.svcs) > 0 || len(e.workerPods) > 0
}

func (e edgeSource) selects(p *corev1.Pod) bool {
	if e.workerPods[p.Namespace+"/"+p.Name] {
		return true
	}
	for _, s := range e.svcs {
		if selects(s, p) {
			return true
		}
	}
	return false
}

// edgeOf finds the edge source of a namespace from its pods (all of them,
// excluded ones too: a Helm function's worker is in its own utils pod)
// and Services.
func (c Config) edgeOf(pods []*corev1.Pod, svcs []corev1.Service) edgeSource {
	var e edgeSource
	if c.EdgeServiceSelector != "" {
		sel, err := labels.Parse(c.EdgeServiceSelector)
		if err != nil {
			return e
		}
		for i := range svcs {
			if sel.Matches(labels.Set(svcs[i].Labels)) && len(svcs[i].Spec.Selector) > 0 {
				e.svcs = append(e.svcs, &svcs[i])
			}
		}
		return e
	}
	names := map[string]bool{}
	for _, p := range pods {
		if p == nil || p.DeletionTimestamp != nil || Terminal(p) {
			continue
		}
		name, ok := c.Exclude.WorkerContainer(p)
		if !ok {
			continue
		}
		if svc := c.workerService(p, name); svc != "" {
			names[svc] = true
			continue
		}
		if e.workerPods == nil {
			e.workerPods = map[string]bool{}
		}
		e.workerPods[p.Namespace+"/"+p.Name] = true
	}
	for i := range svcs {
		if names[svcs[i].Name] && len(svcs[i].Spec.Selector) > 0 {
			e.svcs = append(e.svcs, &svcs[i])
		}
	}
	return e
}

// workerService is the Service the worker container of p health-checks:
// the value of the first of EdgeServiceEnv it sets. Empty when it sets
// none.
func (c Config) workerService(p *corev1.Pod, container string) string {
	for _, ct := range p.Spec.Containers {
		if ct.Name != container {
			continue
		}
		for _, key := range c.EdgeServiceEnv {
			for _, env := range ct.Env {
				if env.Name == key && env.Value != "" {
					return env.Value
				}
			}
		}
	}
	return ""
}

// selects reports whether Service s selects pod p.
func selects(s *corev1.Service, p *corev1.Pod) bool {
	if len(s.Spec.Selector) == 0 {
		return false
	}
	return labels.SelectorFromSet(s.Spec.Selector).Matches(labels.Set(p.Labels))
}

// IsEdge reports whether pod p, being admitted, is an edge pod, given the
// namespace's live pods and Services (p is counted among the pods). known
// is false when the namespace has no edge source yet, or its worker names
// a Service that does not exist yet: then every pod that may be captured
// is held (edge-unknown).
func (c Config) IsEdge(p *corev1.Pod, pods []corev1.Pod, svcs []corev1.Service) (edge, known bool) {
	all := []*corev1.Pod{p}
	for i := range pods {
		if pods[i].Namespace == p.Namespace && pods[i].Name == p.Name {
			continue
		}
		all = append(all, &pods[i])
	}
	e := c.edgeOf(all, svcs)
	if !e.known() {
		return false, false
	}
	return e.selects(p), true
}

// Edge returns the members that are the edge. known is false when the
// namespace has no edge source, or its source selects no member: every
// member is the edge then.
func (c Config) Edge(members []*corev1.Pod, pods []corev1.Pod, svcs []corev1.Service) (edge []*corev1.Pod, known bool) {
	all := make([]*corev1.Pod, 0, len(pods))
	for i := range pods {
		all = append(all, &pods[i])
	}
	e := c.edgeOf(all, svcs)
	for _, p := range members {
		if e.selects(p) {
			edge = append(edge, p)
		}
	}
	if len(edge) == 0 {
		return members, false
	}
	return edge, true
}

// EdgeDependency reports a member that waits on the held edge: the edge's
// own containers have been ready for wait while that member has not
// started (rev 9, R7-4). The hold is released then (edge-dependency); the
// namespace is not captured.
func EdgeDependency(members, edge []*corev1.Pod, now time.Time, wait time.Duration) (string, bool) {
	isEdge := map[*corev1.Pod]bool{}
	var latest time.Time
	for _, e := range edge {
		isEdge[e] = true
		since, notReady := containersReadySince(e)
		if notReady {
			return "", false // the edge itself is not ready: nothing waits on it yet
		}
		if since.After(latest) {
			latest = since
		}
	}
	if now.Sub(latest) < wait {
		return "", false
	}
	for _, p := range members {
		if isEdge[p] {
			continue
		}
		if !started(p) {
			return p.Name, true
		}
	}
	return "", false
}

// edgeReadySince is when the last edge pod's containers became ready;
// zero when one is not ready.
func edgeReadySince(edge []*corev1.Pod) time.Time {
	var latest time.Time
	for _, e := range edge {
		since, notReady := containersReadySince(e)
		if notReady {
			return time.Time{}
		}
		if since.After(latest) {
			latest = since
		}
	}
	return latest
}

// containersReadySince is when p's containers became ready; notReady
// when they are not.
func containersReadySince(p *corev1.Pod) (since time.Time, notReady bool) {
	for _, c := range p.Status.Conditions {
		if c.Type == corev1.ContainersReady && c.Status == corev1.ConditionTrue {
			return c.LastTransitionTime.Time, false
		}
	}
	return time.Time{}, true
}

func started(p *corev1.Pod) bool {
	if p.Status.Phase != corev1.PodRunning || len(p.Status.ContainerStatuses) < len(p.Spec.Containers) {
		return false
	}
	for _, cs := range p.Status.ContainerStatuses {
		if cs.Started == nil || !*cs.Started {
			return false
		}
	}
	return true
}

// MemberAddrs are the addresses a member's connection may lead to and
// still be inside the namespace's capture: every member's pod IPs, and the
// cluster IPs of every Service whose selected pods are all members (a
// connection through it reaches a member; rev 9, R7-2). pods are all the
// namespace's live pods, excluded ones too.
func MemberAddrs(members []*corev1.Pod, pods []corev1.Pod, svcs []corev1.Service) []string {
	isMember := map[string]bool{}
	set := map[string]bool{}
	for _, m := range members {
		isMember[m.Namespace+"/"+m.Name] = true
		for _, ip := range podIPs(m) {
			set[ip] = true
		}
	}
	for i := range svcs {
		s := &svcs[i]
		if s.Spec.ClusterIP == "" || s.Spec.ClusterIP == corev1.ClusterIPNone || len(s.Spec.Selector) == 0 {
			continue
		}
		any, all := false, true
		for j := range pods {
			p := &pods[j]
			if p.DeletionTimestamp != nil || Terminal(p) || !selects(s, p) {
				continue
			}
			any = true
			if !isMember[p.Namespace+"/"+p.Name] {
				all = false
				break
			}
		}
		if !any || !all {
			continue
		}
		ips := s.Spec.ClusterIPs
		if len(ips) == 0 {
			ips = []string{s.Spec.ClusterIP}
		}
		for _, ip := range ips {
			set[ip] = true
		}
	}
	out := make([]string, 0, len(set))
	for ip := range set {
		out = append(out, ip)
	}
	sort.Strings(out)
	return out
}

func podIPs(p *corev1.Pod) []string {
	var out []string
	for _, ip := range p.Status.PodIPs {
		if ip.IP != "" {
			out = append(out, ip.IP)
		}
	}
	if len(out) == 0 && p.Status.PodIP != "" {
		out = append(out, p.Status.PodIP)
	}
	return out
}

// Conn is one TCP connection of a member's network namespace, as its
// node's agent sampled it.
type Conn struct {
	Local  string `json:"local"`  // ip:port
	Remote string `json:"remote"` // ip:port
	// Inbound: the local port is one the namespace listens on.
	Inbound bool `json:"inbound"`
	// BytesReceived is the connection's tcpi_bytes_received; RecvQ the
	// bytes queued and not yet read.
	BytesReceived uint64 `json:"bytesReceived"`
	RecvQ         uint32 `json:"recvQ"`
	// FromNode: the remote address is one of the pod's own node's
	// addresses, any interface of its host network namespace (the
	// InternalIP, a CNI's host-side address such as cilium_host or cni0),
	// as that node's agent listed them. The kubelet probes a pod from one.
	FromNode bool `json:"fromNode,omitempty"`
}

// ErrAgentUnreachable marks a failure to reach a member's node agent at
// all (connection refused or reset, timed out): an agent restarting in a
// rollout, or not up yet. It clears on its own (ReasonAgentsUnsettled).
var ErrAgentUnreachable = errors.New("node agent unreachable")

// ProbePorts are the ports the kubelet probes pod p on: every container's
// (sidecars' too) readiness, liveness and startup probe that is an HTTP
// GET, TCP or gRPC check of the pod itself (no host of its own), a named
// port resolved against that container's ports, as the kubelet resolves
// it. A port that does not resolve is left out. Each port maps to the
// longest timeout of the probes on it (timeoutSeconds, 1 s when unset):
// the kubelet gives up on a probe, and closes its connection, by then.
func ProbePorts(p *corev1.Pod) map[int]time.Duration {
	out := map[int]time.Duration{}
	set := func(port int, timeout time.Duration) {
		if timeout > out[port] {
			out[port] = timeout
		}
	}
	add := func(c *corev1.Container, host string, port intstr.IntOrString, timeout time.Duration) {
		if host != "" {
			return
		}
		if port.Type == intstr.Int {
			if port.IntVal > 0 {
				set(int(port.IntVal), timeout)
			}
			return
		}
		for _, cp := range c.Ports {
			if cp.Name == port.StrVal && cp.ContainerPort > 0 {
				set(int(cp.ContainerPort), timeout)
				return
			}
		}
	}
	cs := make([]*corev1.Container, 0, len(p.Spec.InitContainers)+len(p.Spec.Containers))
	for i := range p.Spec.InitContainers {
		cs = append(cs, &p.Spec.InitContainers[i])
	}
	for i := range p.Spec.Containers {
		cs = append(cs, &p.Spec.Containers[i])
	}
	for _, c := range cs {
		for _, pr := range []*corev1.Probe{c.ReadinessProbe, c.LivenessProbe, c.StartupProbe} {
			if pr == nil {
				continue
			}
			timeout := time.Second
			if pr.TimeoutSeconds > 0 {
				timeout = time.Duration(pr.TimeoutSeconds) * time.Second
			}
			switch {
			case pr.HTTPGet != nil:
				add(c, pr.HTTPGet.Host, pr.HTTPGet.Port, timeout)
			case pr.TCPSocket != nil:
				add(c, pr.TCPSocket.Host, pr.TCPSocket.Port, timeout)
			case pr.GRPC != nil:
				add(c, "", intstr.FromInt32(pr.GRPC.Port), timeout)
			}
		}
	}
	return out
}

// maxProbeRequest is the most a kubelet probe sends on its connection: an
// HTTP GET with the kubelet's headers and the probe's own, a gRPC health
// check, or nothing (a TCP probe). A connection that received more is a
// request, not a probe.
const maxProbeRequest = 4 << 10

// ActiveInbound returns the inbound connections from peers that are not
// members that carried data between two samples, or hold unread data: the
// edge is serving, so the routing gate did not keep traffic out (rev 9,
// R7-1). The capture aborts (edge-not-held); it would freeze requests in
// flight. Loopback peers are the pod's own.
//
// probes are the connections that may be the kubelet probing the pod:
// new in the second sample (the kubelet opens a fresh connection for
// every probe), from an address of the pod's own node, to one of its
// probe ports (probePorts), with nothing left unread and no more than a
// probe request received (maxProbeRequest). They are not in active; the
// caller samples once more, past the longest timeout of the probes on
// their ports, and counts any still open as traffic (StillOpen): the
// kubelet closes a probe connection once answered or timed out. A
// node address is not the kubelet's alone (a hostNetwork proxy on the
// node, or a NodePort client masqueraded to it, has one too, and a pod
// often serves on the port it is probed on), so a node-address connection
// already open at the first sample, on any other port, holding unread
// data, carrying more than a probe, or still open a window later, is
// traffic.
func ActiveInbound(before, after []Conn, memberAddrs []string, probePorts map[int]time.Duration) (active, probes []Conn) {
	member := map[string]bool{}
	for _, ip := range memberAddrs {
		member[ip] = true
	}
	prev := map[string]uint64{}
	for _, c := range before {
		prev[connKey(c)] = c.BytesReceived
	}
	for _, c := range after {
		if !c.Inbound {
			continue
		}
		host, _, err := net.SplitHostPort(c.Remote)
		if err != nil {
			host = c.Remote
		}
		if ip := net.ParseIP(host); ip != nil && ip.IsLoopback() {
			continue
		}
		if member[host] {
			continue
		}
		was, seen := prev[connKey(c)]
		_, probePort := probePorts[localPort(c)]
		if c.FromNode && !seen && probePort && c.RecvQ == 0 && c.BytesReceived <= maxProbeRequest {
			probes = append(probes, c)
			continue
		}
		if c.RecvQ > 0 || (seen && c.BytesReceived > was) || (!seen && c.BytesReceived > 0) {
			active = append(active, c)
		}
	}
	return active, probes
}

// StillOpen returns the connections of probes that are still open in
// sample now.
func StillOpen(probes, now []Conn) []Conn {
	open := map[string]bool{}
	for _, c := range now {
		open[connKey(c)] = true
	}
	var out []Conn
	for _, c := range probes {
		if open[connKey(c)] {
			out = append(out, c)
		}
	}
	return out
}

func connKey(c Conn) string { return c.Local + "|" + c.Remote }

// localPort is c's local port; 0 when it cannot be read.
func localPort(c Conn) int {
	_, port, err := net.SplitHostPort(c.Local)
	if err != nil {
		return 0
	}
	n, err := strconv.Atoi(port)
	if err != nil {
		return 0
	}
	return n
}

// DescribeConns lists connections for a log line.
func DescribeConns(cs []Conn) string {
	s := ""
	for i, c := range cs {
		if i > 0 {
			s += ", "
		}
		s += fmt.Sprintf("%s<-%s", c.Local, c.Remote)
	}
	return s
}
