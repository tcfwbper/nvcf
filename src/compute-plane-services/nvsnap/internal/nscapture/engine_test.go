// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"
)

// fakeEngine is a CaptureEngine over an in-memory namespace: the pods a
// test gives it, records in a map, and restore sessions in a fake
// clientset.
type fakeEngine struct {
	mu sync.Mutex

	nsLabels map[string]string
	pods     []corev1.Pod
	svcs     []corev1.Service
	// onRead runs before the nth Read (1-based) returns, to change the
	// namespace mid-attempt.
	onRead func(n int, pods []corev1.Pod)
	reads  int
	// svcsAt, when set, is the nth Read's Services (else svcs).
	svcsAt func(n int) []corev1.Service
	// readErrAt, when set, is the nth Read's error.
	readErrAt func(n int) error

	blocks string
	busy   bool
	// serving: MarkCapturing's answer; marks counts its calls, unmarks
	// UnmarkCapturing's.
	serving        string
	marks, unmarks int
	preflight      *Refusal
	// inbound: pod name -> its successive connection samples.
	inbound map[string][][]Conn
	sampled map[string]int
	// inboundErr: InboundConns's error, for every pod; inboundErrFor, by
	// pod name. unmarkedSamples: the pods sampled while no edge was
	// marked as being captured (MarkCapturing).
	inboundErr      error
	inboundErrFor   map[string]error
	unmarkedSamples []string
	// inboundDelay: pod name -> how long its InboundConns takes (or until
	// its context ends).
	inboundDelay map[string]time.Duration
	// preflightContainers: pod name -> the container Preflight says the
	// dump saves.
	preflightContainers map[string]string
	// claims counts ClaimRecord's calls: a capture attempt counted
	// against the configuration's budget.
	claims int

	// registrations: pod name -> the registration its Checkpoint result
	// carries; dumped: pod name -> the container its dump says it saved
	// (default: its first container).
	registrations map[string]string
	dumped        map[string]string
	// hostNames: pod name -> the host names its Checkpoint result carries.
	hostNames map[string][]string

	notClaimed bool
	// commitErr fails CommitRecord; notWritten has it find the record
	// taken over; resetErr fails ResetSession; noCheckpoint: pod names
	// whose dump returns no checkpoint ID.
	commitErr    error
	commitLanded bool
	// ended: the reasons EndCapture ended a record with.
	ended        []string
	notWritten   bool
	resetErr     error
	noCheckpoint map[string]bool
	// kc, when set, is the API server DeleteMembers deletes pods through:
	// a test asserts on its actions that no pod was deleted.
	kc          kubernetes.Interface
	ckErr       error
	ckStopped   bool
	checkpoints [][]string
	keepPeers   [][]string

	records  map[string]Record
	failures []*Refusal
	refusals []*Refusal

	sessions *Sessions
	resets   []string
	deleted  []string
	// ckStoppedOK: a successful Checkpoint reports the members stopped,
	// as the real engine does after a dump without leave-running.
	ckStoppedOK bool
	released    []string

	// workers: pod name -> the worker state file, absent when not
	// written; workerErr fails every read.
	workers   map[string]WorkerState
	workerErr error
	// releasedWorkers: the namespaces whose worker holds were cleared.
	releasedWorkers []string
}

func (e *fakeEngine) WorkerState(_ context.Context, p *corev1.Pod, _ string) (WorkerState, bool, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.workerErr != nil {
		return WorkerState{}, false, e.workerErr
	}
	st, ok := e.workers[p.Name]
	return st, ok, nil
}

func (e *fakeEngine) ReleaseWorkers(_ context.Context, ns string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.releasedWorkers = append(e.releasedWorkers, ns)
	for i := range e.pods {
		delete(e.pods[i].Annotations, HoldAnnotation)
	}
	return nil
}

func newFakeEngine(pods []corev1.Pod, sessions *Sessions) *fakeEngine {
	return &fakeEngine{nsLabels: fnLabels, pods: pods, records: map[string]Record{}, sessions: sessions,
		inbound: map[string][][]Conn{}, sampled: map[string]int{}, workers: map[string]WorkerState{}}
}

func (e *fakeEngine) Read(_ context.Context, _ string) (map[string]string, []corev1.Pod, []corev1.Service, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.reads++
	pods := make([]corev1.Pod, len(e.pods))
	for i := range e.pods {
		pods[i] = *e.pods[i].DeepCopy()
	}
	if e.onRead != nil {
		e.onRead(e.reads, pods)
	}
	if e.readErrAt != nil {
		if err := e.readErrAt(e.reads); err != nil {
			return nil, nil, nil, err
		}
	}
	if e.svcsAt != nil {
		return e.nsLabels, pods, e.svcsAt(e.reads), nil
	}
	return e.nsLabels, pods, e.svcs, nil
}

func (e *fakeEngine) RecordBlocks(_ context.Context, key, _ string) (string, bool, error) {
	if e.blocks != "" {
		return e.blocks, e.busy, nil
	}
	if r, ok := e.records[key]; ok && r.State == StateComplete {
		return "a capture exists", false, nil
	}
	return "", false, nil
}

func (e *fakeEngine) MarkCapturing(_ context.Context, edge []*corev1.Pod) (string, error) {
	e.marks++
	if e.serving == "" {
		e.setHold(edge, corev1.ConditionFalse, capturehold.CapturingReason, "")
	}
	return e.serving, nil
}

func (e *fakeEngine) UnmarkCapturing(_ context.Context, edge []*corev1.Pod) {
	e.unmarks++
	e.setHold(edge, corev1.ConditionFalse, capturehold.AwaitingReason, capturehold.CapturingReason)
}

// setHold sets the gate condition of the gated, unsettled pods of edge to
// status and reason; only those whose reason is onlyFrom, when set.
func (e *fakeEngine) setHold(edge []*corev1.Pod, status corev1.ConditionStatus, reason, onlyFrom string) {
	for _, p := range edge {
		for i := range e.pods {
			q := &e.pods[i]
			if q.Name != p.Name || !capturehold.Held(q) {
				continue
			}
			if c := capturehold.Get(q); onlyFrom != "" && (c == nil || c.Reason != onlyFrom) {
				continue
			}
			conds := q.Status.Conditions[:0]
			for _, c := range q.Status.Conditions {
				if c.Type != capturehold.Condition {
					conds = append(conds, c)
				}
			}
			q.Status.Conditions = append(conds, corev1.PodCondition{Type: capturehold.Condition, Status: status, Reason: reason})
		}
	}
}

func (e *fakeEngine) Preflight(_ context.Context, plan *Plan) *Refusal {
	for i, m := range plan.Members {
		plan.Members[i].Container = e.preflightContainers[m.Pod.Name]
	}
	return e.preflight
}

func (e *fakeEngine) InboundConns(ctx context.Context, p *corev1.Pod) ([]Conn, error) {
	e.mu.Lock()
	d := e.inboundDelay[p.Name]
	e.mu.Unlock()
	if d > 0 {
		select {
		case <-time.After(d):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.marks == e.unmarks {
		e.unmarkedSamples = append(e.unmarkedSamples, p.Name)
	}
	if e.inboundErr != nil {
		return nil, e.inboundErr
	}
	if err := e.inboundErrFor[p.Name]; err != nil {
		return nil, err
	}
	s := e.inbound[p.Name]
	n := e.sampled[p.Name]
	e.sampled[p.Name]++
	if n < len(s) {
		return s[n], nil
	}
	return nil, nil
}

func (e *fakeEngine) ClaimRecord(context.Context, string, *Plan) (bool, string, error) {
	e.mu.Lock()
	e.claims++
	e.mu.Unlock()
	return !e.notClaimed, "started-1", nil
}

func (e *fakeEngine) Checkpoint(_ context.Context, plan *Plan) ([]MemberResult, bool, error) {
	var names []string
	for _, p := range plan.Pods() {
		names = append(names, p.Name)
	}
	e.checkpoints = append(e.checkpoints, names)
	e.keepPeers = append(e.keepPeers, plan.Addrs)
	if e.ckErr != nil {
		return nil, e.ckStopped, e.ckErr
	}
	out := make([]MemberResult, len(plan.Members))
	for i, m := range plan.Members {
		ctr, ok := e.dumped[m.Pod.Name]
		if !ok {
			ctr = m.Pod.Spec.Containers[0].Name
		}
		id := "ck-" + m.Pod.Name
		if e.noCheckpoint[m.Pod.Name] {
			id = ""
		}
		out[i] = MemberResult{CheckpointID: id, Container: ctr, Bundle: "b1", Registrations: e.registrations[m.Pod.Name], HostNames: e.hostNames[m.Pod.Name]}
	}
	return out, e.ckStoppedOK, nil
}

func (e *fakeEngine) CommitRecord(_ context.Context, key, started string, rec Record, failure *Refusal) (bool, error) {
	if started != "started-1" {
		return false, errors.New("not the claim")
	}
	if e.commitErr != nil {
		if e.commitLanded {
			e.records[key] = rec
		}
		return false, e.commitErr
	}
	if e.notWritten {
		return false, nil
	}
	if failure != nil {
		e.failures = append(e.failures, failure)
	}
	e.records[key] = rec
	return true, nil
}

func (e *fakeEngine) EndCapture(_ context.Context, key, started, why string) {
	r, ok := e.records[key]
	if started != "started-1" || !ok || (r.State != StateVerifying && r.State != StateCapturing) {
		return
	}
	r.State = StateRestoreFailed
	e.records[key] = r
	e.ended = append(e.ended, why)
}

func (e *fakeEngine) RecordRefusal(_ context.Context, _, _ string, r *Refusal) error {
	e.refusals = append(e.refusals, r)
	return nil
}

func (e *fakeEngine) ServiceAddrs(context.Context, *Plan) string { return "" }

func (e *fakeEngine) ResetSession(ctx context.Context, ns, key, claim string) error {
	e.resets = append(e.resets, ns)
	if e.resetErr != nil {
		return e.resetErr
	}
	if e.sessions == nil {
		return nil
	}
	return e.sessions.Reset(ctx, ns, key, claim)
}

// DeleteMembers deletes the pods; a test recreates them as their
// controllers would.
func (e *fakeEngine) DeleteMembers(ctx context.Context, d Deletion, pods []*corev1.Pod) {
	if e.sessions != nil && len(pods) > 0 {
		_ = e.sessions.MembersDeleted(ctx, pods[0].Namespace, d)
	}
	if e.kc != nil {
		for _, p := range pods {
			_ = e.kc.CoreV1().Pods(p.Namespace).Delete(ctx, p.Name, metav1.DeleteOptions{})
		}
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	gone := map[string]bool{}
	for _, p := range pods {
		e.deleted = append(e.deleted, p.Name)
		gone[p.Name] = true
	}
	var keep []corev1.Pod
	for _, p := range e.pods {
		if !gone[p.Name] {
			keep = append(keep, p)
		}
	}
	e.pods = keep
}

func (e *fakeEngine) ReleaseEdge(_ context.Context, edge []*corev1.Pod, _, message string) {
	e.released = append(e.released, message)
	// Settle each released pod's gate, as the agent does; never one
	// marked as being captured.
	var free []*corev1.Pod
	for _, p := range edge {
		for i := range e.pods {
			if e.pods[i].Name == p.Name && !capturing(&e.pods[i]) {
				free = append(free, p)
			}
		}
	}
	e.setHold(free, corev1.ConditionTrue, "NotCaptured", "")
}

func (e *fakeEngine) Sticky(key string) string { return key + "|bundle-1" }

// onNode places every pod on node.
func onNode(pods []corev1.Pod, node string) []corev1.Pod {
	for i := range pods {
		pods[i].Spec.NodeName = node
	}
	return pods
}

// scaleOf is a /scale that matches pods' controllers.
func scaleOf(t *testing.T, pods []corev1.Pod) *fakeScale {
	t.Helper()
	p, err := DefaultConfig().Plan("sr-x", fnLabels, pods, nil)
	if err != nil {
		t.Fatal(err)
	}
	s := &fakeScale{replicas: map[string]int32{}}
	for _, m := range p.Members {
		s.replicas[metav1.GetControllerOf(m.Pod).Name] = int32(p.Controllers[m.Slot.ControllerKey()])
	}
	return s
}

type captureBed struct {
	kc       *fake.Clientset
	sessions *Sessions
	eng      *fakeEngine
	scale    *fakeScale
	cap      *Capturer
	now      time.Time
}

// newCaptureBed is shape sh running warm in namespace ns on node-a, with
// sessions in a fake clientset.
func newCaptureBed(t *testing.T, sh shape, ns string) *captureBed {
	t.Helper()
	pods := onNode(sh.pods(ns, "1"), "node-a")
	b := &captureBed{kc: fake.NewSimpleClientset(), scale: scaleOf(t, pods), now: t0.Add(time.Hour)}
	casConfigMaps(b.kc)
	clock := func() time.Time { return b.now }
	b.sessions = &Sessions{Client: b.kc, Namespace: "nvsnap-system", Config: DefaultConfig(), Scale: b.scale, Now: clock}
	b.eng = newFakeEngine(pods, b.sessions)
	b.eng.kc = b.kc
	seen := map[string]time.Time{}
	b.cap = &Capturer{Config: DefaultConfig(), Engine: b.eng, Scale: b.scale, Node: "node-a", Now: clock,
		Seen: func(key string) time.Time {
			if t, ok := seen[key]; ok {
				return t
			}
			seen[key] = b.now
			return b.now
		},
		Sleep: func(context.Context, time.Duration) error { return nil }}
	return b
}
