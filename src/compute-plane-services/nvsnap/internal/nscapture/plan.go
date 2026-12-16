// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// Member is one member of a capture: its pod, the slot it restores into,
// and whether it has GPU state (it votes in the quiesce and is held at
// the vote; any other member is held at the freeze point).
type Member struct {
	Pod  *corev1.Pod
	Slot Slot
	GPU  bool
	// Container is the container the capture dumps, as the engine's
	// Preflight chose it; "" when not known before the dump.
	Container string
}

// Plan is what a capture of a namespace does, decided from its objects.
type Plan struct {
	Namespace string
	Scope     string
	// Members in slot order; Members[0] is the leader, whose node's agent
	// drives the capture.
	Members []Member
	// Edge are the members traffic enters by, held out of service until
	// the capture is decided; EdgeKnown is false when no edge Service
	// was found and every member is the edge (edge-unknown).
	Edge      []*corev1.Pod
	EdgeKnown bool
	// Addrs are the member addresses (MemberAddrs): a connection to any
	// other is closed before the dump.
	Addrs []string
	// Controllers counts the members of each controller (by
	// ControllerKey): what its /scale must say at restore.
	Controllers map[string]int
	// LeftOut are the namespace's members the capture leaves out
	// (LeaveOut), not in Members.
	LeftOut []LeftOutMember
	// leftOutPods are the left-out members' pods.
	leftOutPods []*corev1.Pod
}

// Leader is the member whose node's agent drives the capture.
func (p *Plan) Leader() *corev1.Pod { return p.Members[0].Pod }

// Pods are the members' pods, in slot order.
func (p *Plan) Pods() []*corev1.Pod {
	out := make([]*corev1.Pod, len(p.Members))
	for i := range p.Members {
		out[i] = p.Members[i].Pod
	}
	return out
}

// Slots are the members' slots, in order.
func (p *Plan) Slots() []Slot {
	out := make([]Slot, len(p.Members))
	for i := range p.Members {
		out[i] = p.Members[i].Slot
	}
	return out
}

// ErrNotQualified is a namespace namespace capture does not apply to: no
// scope label, or no GPU member.
var ErrNotQualified = errors.New("the namespace is not a function namespace with GPU pods")

// Plan decides a capture of a namespace from its labels, its pods and its
// Services. It refuses (a *Refusal) a namespace with a member it cannot
// restore into a slot; it returns ErrNotQualified for one it does not
// apply to.
func (c Config) Plan(ns string, nsLabels map[string]string, pods []corev1.Pod, svcs []corev1.Service) (*Plan, error) {
	ms := c.Members(pods)
	scope, ok := c.Qualifies(nsLabels, ms)
	if !ok {
		return nil, ErrNotQualified
	}
	p := &Plan{Namespace: ns, Scope: scope, Controllers: map[string]int{}}
	for _, pod := range ms.Members {
		s, err := c.SlotOf(pod)
		switch {
		case errors.Is(err, ErrNoController):
			return nil, refuse(ReasonNoController, "pod %s: deleted for its restore, nothing would recreate it", pod.Name)
		case errors.Is(err, ErrNoFingerprint):
			return nil, refuse(ReasonNoFingerprint, "pod %s: %v", pod.Name, err)
		case err != nil:
			return nil, refuse(ReasonNoController, "pod %s: %v", pod.Name, err)
		}
		if _, ok := c.ScaleResources[s.Group+"/"+s.Kind]; !ok {
			return nil, refuse(ReasonNoScale, "pod %s: its controller %s/%s has no configured /scale; its replicas cannot be checked at restore", pod.Name, s.Group, s.Kind)
		}
		p.Members = append(p.Members, Member{Pod: pod, Slot: s, GPU: IsGPUPod(pod)})
		p.Controllers[s.ControllerKey()]++
	}
	sort.SliceStable(p.Members, func(i, j int) bool {
		a, b := p.Members[i], p.Members[j]
		if a.Slot.String() == b.Slot.String() {
			return a.Pod.Name < b.Pod.Name
		}
		return Less(a.Slot, b.Slot)
	})
	if err := uniqueIndexed(p.Members); err != nil {
		return nil, err
	}
	p.Edge, p.EdgeKnown = c.Edge(p.Pods(), pods, svcs)
	p.Addrs = MemberAddrs(p.Pods(), pods, svcs)
	return p, nil
}

// LeaveOut returns plan without the members that are broken on their own,
// or plan itself when there are none. A member is left out when, read
// from its pod:
//
//   - it can hold no GPU (MayHoldGPU): no state the instance is warm in;
//   - it is not an edge pod (traffic does not enter by it; with the edge
//     unknown every member is the edge, and none is left out);
//   - it is crash-looping: Running, not Ready, a container restarted and
//     waiting in CrashLoopBackOff now, so no process of it runs. A member
//     that restarted and runs again, Ready or not (a dependency coming
//     back), or one not Ready that never restarted, is not;
//   - reaches says no member the capture keeps reaches it (an established
//     connection to its pod IP, or to the cluster IP of a Service that
//     selects it): nothing captured depends on it. reaches is asked once
//     per such member, with the members that would be kept. When it
//     cannot tell (its error), the member is kept and named in undecided:
//     the capture waits on it (Capturer, settling);
//   - every member of its controller is left out too, so the capture's
//     count of each controller (Controllers, its /scale at restore) and
//     its slots stay whole.
//
// A member left out is not held, dumped or deleted: it runs on as it
// does, and a restore never waits on it. Its controller's pods are
// admitted cold at restore (Sessions.Admit), where a pod of a controller
// the capture does not have would otherwise end the session cold. The
// members' connections to it would be closed before the dump, as to any
// pod outside the capture (Addrs); reaches found none. notLeftOut says,
// for a crash-looping member kept because a member reaches it, why. pods
// and svcs are what the plan was made from (Plan).
func (c Config) LeaveOut(plan *Plan, pods []corev1.Pod, svcs []corev1.Service,
	reaches func(p *corev1.Pod, addrs []string, kept []*corev1.Pod) (who string, err error)) (out *Plan, notLeftOut, undecided map[string]string) {
	edge := map[*corev1.Pod]bool{}
	for _, e := range plan.Edge {
		edge[e] = true
	}
	why := map[*corev1.Pod]string{}
	notLeftOut, undecided = map[string]string{}, map[string]string{}
	// broken: by controller, whether every member of it is a candidate.
	broken := map[string]bool{}
	candidate := func(m Member) bool {
		if MayHoldGPU(m.Pod) || edge[m.Pod] {
			return false
		}
		w, ok := crashLoop(m.Pod)
		if ok {
			why[m.Pod] = w
		}
		return ok
	}
	mark := func(m Member, ok bool) {
		k := m.Slot.ControllerKey()
		if seen, was := broken[k]; was && !seen {
			return
		}
		broken[k] = ok
	}
	for _, m := range plan.Members {
		mark(m, candidate(m))
	}
	// Whether a kept member reaches a candidate: kept are the members of
	// the controllers that stay.
	var kept []*corev1.Pod
	for _, m := range plan.Members {
		if !broken[m.Slot.ControllerKey()] {
			kept = append(kept, m.Pod)
		}
	}
	if len(kept) == len(plan.Members) {
		return plan, notLeftOut, undecided
	}
	reached := map[string]bool{}
	for _, m := range plan.Members {
		k := m.Slot.ControllerKey()
		if !broken[k] {
			continue
		}
		who, err := reaches(m.Pod, LeftOutAddrs(m.Pod, svcs), kept)
		if err != nil {
			reached[k] = true
			undecided[m.Pod.Name] = "whether a member reaches it cannot be read: " + err.Error()
			continue
		}
		if who != "" {
			reached[k] = true
			notLeftOut[m.Pod.Name] = fmt.Sprintf("it crash-loops, but member %s holds a connection to it", who)
		}
	}
	res := *plan
	res.Members, res.Controllers, res.LeftOut, res.leftOutPods = nil, map[string]int{}, nil, nil
	for _, m := range plan.Members {
		k := m.Slot.ControllerKey()
		if broken[k] && !reached[k] {
			res.LeftOut = append(res.LeftOut, LeftOutMember{Pod: m.Pod.Name, Controller: k, Why: why[m.Pod]})
			res.leftOutPods = append(res.leftOutPods, m.Pod)
			continue
		}
		res.Members = append(res.Members, m)
		res.Controllers[k]++
	}
	if len(res.LeftOut) == 0 || len(res.Members) == 0 {
		return plan, notLeftOut, undecided
	}
	res.Addrs = MemberAddrs(res.Pods(), pods, svcs)
	return &res, notLeftOut, undecided
}

// LeftOutAddrs are the addresses a member reaching pod p connects to:
// its pod IPs, and the cluster IPs of the Services that select it (a
// connection through one shows the cluster IP, or, with socket load
// balancing, the pod IP).
func LeftOutAddrs(p *corev1.Pod, svcs []corev1.Service) []string {
	out := podIPs(p)
	for i := range svcs {
		s := &svcs[i]
		if !selects(s, p) {
			continue
		}
		for _, ip := range append([]string{s.Spec.ClusterIP}, s.Spec.ClusterIPs...) {
			if ip != "" && ip != corev1.ClusterIPNone {
				out = append(out, ip)
			}
		}
	}
	return out
}

// crashLoop says why pod p is crash-looping (LeaveOut), ok false when it
// is not: Running, not Ready, a container (or init container) that
// restarted waiting in CrashLoopBackOff now, and no container running.
func crashLoop(p *corev1.Pod) (why string, ok bool) {
	if p.Status.Phase != corev1.PodRunning {
		return "", false
	}
	var restarts int32
	backOff := false
	for _, list := range [][]corev1.ContainerStatus{p.Status.InitContainerStatuses, p.Status.ContainerStatuses} {
		for _, cs := range list {
			restarts += cs.RestartCount
			if cs.RestartCount > 0 && cs.State.Waiting != nil && cs.State.Waiting.Reason == "CrashLoopBackOff" {
				backOff = true
			}
		}
	}
	if !backOff || containersReady(p) {
		return "", false
	}
	// No container of it runs: a running sibling (an etcd beside a
	// crashing metrics sidecar) is a live pod.
	for _, list := range [][]corev1.ContainerStatus{p.Status.InitContainerStatuses, p.Status.ContainerStatuses} {
		for _, cs := range list {
			if cs.State.Running != nil {
				return "", false
			}
		}
	}
	return fmt.Sprintf("member %s is not Ready (CrashLoopBackOff, %d restarts): left out; it starts fresh", p.Name, restarts), true
}

// mayCrashLoop reports a pod that may be crash-looping, read between two
// back-offs: Running, a container restarted, every container that runs
// is one that restarted (a crash-looping container up for a moment; a
// container that runs and never restarted makes it a live pod), and it is
// either not Ready, or Ready for less than warmFor at now since its
// latest restart (restartedAt). A container with no probes is Ready the
// moment it runs, so a crash-looper read in the second it restarts looks
// Ready; only Ready for warmFor is recovered.
func mayCrashLoop(p *corev1.Pod, now time.Time, warmFor time.Duration) bool {
	if p.Status.Phase != corev1.PodRunning {
		return false
	}
	restarted := false
	for _, list := range [][]corev1.ContainerStatus{p.Status.InitContainerStatuses, p.Status.ContainerStatuses} {
		for _, cs := range list {
			if cs.RestartCount > 0 {
				restarted = true
			} else if cs.State.Running != nil {
				return false
			}
		}
	}
	if !restarted {
		return false
	}
	if !containersReady(p) {
		return true
	}
	return now.Sub(restartedAt(p)) < warmFor
}

// restartedAt is when pod p's containers last came up after a restart:
// the latest of a restarted container's running start, its last run's
// end, and the ContainersReady transition. Zero when none is known.
func restartedAt(p *corev1.Pod) time.Time {
	var at time.Time
	later := func(t metav1.Time) {
		if t.Time.After(at) {
			at = t.Time
		}
	}
	for _, list := range [][]corev1.ContainerStatus{p.Status.InitContainerStatuses, p.Status.ContainerStatuses} {
		for _, cs := range list {
			if cs.RestartCount == 0 {
				continue
			}
			if r := cs.State.Running; r != nil {
				later(r.StartedAt)
			}
			if t := cs.LastTerminationState.Terminated; t != nil {
				later(t.FinishedAt)
			}
		}
	}
	for _, c := range p.Status.Conditions {
		if c.Type == corev1.ContainersReady && c.Status == corev1.ConditionTrue {
			later(c.LastTransitionTime)
		}
	}
	return at
}

func containersReady(p *corev1.Pod) bool {
	for _, c := range p.Status.Conditions {
		if c.Type == corev1.ContainersReady && c.Status == corev1.ConditionTrue {
			return true
		}
	}
	return false
}

// uniqueIndexed refuses two members with one indexed slot: a restore
// could not tell them apart.
func uniqueIndexed(ms []Member) error {
	seen := map[string]string{}
	for _, m := range ms {
		if m.Slot.Pool() {
			continue
		}
		k := m.Slot.String()
		if other, ok := seen[k]; ok {
			return refuse(ReasonMemberChanged, "pods %s and %s have the same slot %s", other, m.Pod.Name, k)
		}
		seen[k] = m.Pod.Name
	}
	return nil
}

// Snapshot is a pod set's identity for an attempt: each member's UID and
// restart count. A different snapshot later in the attempt is a member
// added, removed or restarted (member-changed).
func Snapshot(pods []*corev1.Pod) string {
	parts := make([]string, 0, len(pods))
	for _, p := range pods {
		n := int32(0)
		for _, cs := range p.Status.ContainerStatuses {
			n += cs.RestartCount
		}
		for _, cs := range p.Status.InitContainerStatuses {
			n += cs.RestartCount
		}
		parts = append(parts, string(p.UID)+":"+strconv.Itoa(int(n)))
	}
	sort.Strings(parts)
	return strings.Join(parts, ",")
}

// SameMembers refuses an attempt whose members changed since the plan:
// now is the namespace's pods as read again.
func (c Config) SameMembers(plan *Plan, now []corev1.Pod) error {
	ms := c.Members(now)
	// A member left out runs on, restarting as it does: its restarts are
	// not a change here (Capturer.leftOutUnchanged checks it is the same
	// pod, still crash-looping, still reached by no member). Replaced, the
	// new pod is a member, and a change.
	out := map[string]bool{}
	for _, p := range plan.leftOutPods {
		out[string(p.UID)] = true
	}
	var members []*corev1.Pod
	for _, p := range ms.Members {
		if !out[string(p.UID)] {
			members = append(members, p)
		}
	}
	ms.Members = members
	if a, b := Snapshot(plan.Pods()), Snapshot(ms.Members); a != b {
		return refuse(ReasonMemberChanged, "the namespace's members changed during the attempt (%d then, %d now)", len(plan.Members), len(ms.Members))
	}
	return nil
}

// DescribeSlots lists a plan's slots for a log line.
func DescribeSlots(slots []Slot) string {
	parts := make([]string, len(slots))
	for i, s := range slots {
		parts[i] = s.String()
	}
	return fmt.Sprintf("[%s]", strings.Join(parts, " "))
}
