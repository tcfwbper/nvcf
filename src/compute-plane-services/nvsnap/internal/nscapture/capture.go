// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

// The capture of a namespace, the same steps for every namespace
// (docs/design/NAMESPACE-CAPTURE-V2.md, Sequence): plan, record check,
// ordered start, warm, preflight, edge check, members unchanged, mark the
// namespace, claim the record, checkpoint every member as one group (vote,
// holds, close non-member connections, dump, post-dump barrier), write the
// record, open the namespace's restore session, delete every member. Any
// step before the dump that fails releases the edge and leaves the
// namespace serving; a checkpoint that stopped the namespace and failed
// replaces its pods cold. Members are deleted after a dump only for a
// restore: a capture its namespace will not restore from leaves them to
// their kubelet (captureNotRestored).

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"net"
	"sort"
	"strings"
	"sync"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"
)

// MemberResult is one member's checkpoint.
type MemberResult struct {
	CheckpointID string
	// Container is the container the dump saved, "" when not known.
	Container string
	Bundle    string
	// Registrations is the member's Kubernetes discovery registration,
	// read while it served, that its restore can write again for its
	// placeholder (Record.Registrations); "" when it has none or it could
	// not be read.
	Registrations string
	// HostNames are the pod's own names its /etc/hosts gave it at the
	// capture, which a group restore points at the new pod; none when
	// they were not captured.
	HostNames []string
}

// CaptureEngine is what the capture needs from the agent.
type CaptureEngine interface {
	// Read returns a namespace's labels, pods and Services.
	Read(ctx context.Context, ns string) (map[string]string, []corev1.Pod, []corev1.Service, error)
	// RecordBlocks reports why record key may not be captured now (one
	// exists and is usable, being captured, out of attempts, or refused
	// for good under the same sticky key); "" when it may. busy is set
	// when the reason is another capture writing it, which ends.
	RecordBlocks(ctx context.Context, key, sticky string) (why string, busy bool, err error)
	// Preflight returns why the plan's capture would fail before anything
	// stops: transient (ReasonPreflight; ReasonAgentsUnsettled, waited
	// out) or structural (ReasonTransport).
	Preflight(ctx context.Context, plan *Plan) *Refusal
	// InboundConns samples an edge pod's TCP connections.
	InboundConns(ctx context.Context, p *corev1.Pod) ([]Conn, error)
	// WorkerState reads the state file of worker container c of pod p
	// (WorkerStateDir/WorkerStateFile), on its node; present is false
	// when it has written none.
	WorkerState(ctx context.Context, p *corev1.Pod, c string) (st WorkerState, present bool, err error)
	// ReleaseWorkers clears HoldAnnotation on every pod of namespace ns
	// that carries it: the namespace is decided.
	ReleaseWorkers(ctx context.Context, ns string) error
	// ClaimRecord claims record key for this capture; false when another
	// capture holds it. claim is the claim's ID: unique to this claim of
	// the record, whoever claims it again and however soon.
	ClaimRecord(ctx context.Context, key string, plan *Plan) (claimed bool, claim string, err error)
	// Checkpoint dumps every member as one group, every member's
	// connections to addresses outside plan.Addrs closed after the hold;
	// stopped reports a failed checkpoint that got as far as stopping
	// the namespace.
	Checkpoint(ctx context.Context, plan *Plan) (results []MemberResult, stopped bool, err error)
	// CommitRecord writes rec over record key, of claim claim; false
	// when another capture took it over.
	CommitRecord(ctx context.Context, key, claim string, rec Record, failure *Refusal) (bool, error)
	// RecordRefusal records a structural refusal under sticky.
	RecordRefusal(ctx context.Context, key, sticky string, r *Refusal) error
	// ServiceAddrs are the members' single-backend Service addresses,
	// read while they serve.
	ServiceAddrs(ctx context.Context, plan *Plan) string
	// ResetSession opens namespace ns's restore session for record key's
	// claim claim: only that claim's verification reads it as its own.
	ResetSession(ctx context.Context, ns, key, claim string) error
	// DeleteMembers deletes the members' pods, each bound to its UID,
	// first recording the deletion d on their namespace's session
	// (Sessions.MembersDeleted).
	DeleteMembers(ctx context.Context, d Deletion, pods []*corev1.Pod)
	// EndCapture ends record key, of claim claim, restore-failed with
	// why when it is still this capture's and capturing or verifying: no
	// restore will verify it, and a verifying record with no session
	// would block the configuration's later captures. It is captured
	// again within its attempts. A failure is logged.
	EndCapture(ctx context.Context, key, claim, why string)
	// ReleaseEdge lets the edge pods serve; never one marked as being
	// captured (MarkCapturing), read fresh: its capture unmarks it first.
	ReleaseEdge(ctx context.Context, edge []*corev1.Pod, reason, message string)
	// MarkCapturing marks the held edge pods as being captured, so that
	// their hold lasts the capture's timeout from now rather than running
	// out from when they became warm; serving names an edge pod already
	// released into service. UnmarkCapturing undoes it for a capture that
	// did not start.
	MarkCapturing(ctx context.Context, edge []*corev1.Pod) (serving string, err error)
	UnmarkCapturing(ctx context.Context, edge []*corev1.Pod)
	// Sticky is the sticky key of record key: the bundle version and shim
	// flags with it.
	Sticky(key string) string
}

// Capture outcomes.
const (
	CaptureNotApplicable = "not-applicable"
	CaptureNotLeader     = "not-leader"
	CaptureWait          = "wait"
	// CaptureDeferred: refused for a reason that clears on its own
	// (Waits); the namespace stays held and is decided again, until
	// RetryAt, the bound.
	CaptureDeferred = "deferred"
	CaptureSkipped  = "skipped"
	CaptureRefused  = "refused"
	CaptureFailed   = "failed"
	CaptureCaptured = "captured"
)

// CaptureResult is one attempt's outcome.
type CaptureResult struct {
	Outcome string
	Key     string
	Refusal *Refusal
	// RetryAt is when a waiting attempt may go on (members warm); for a
	// deferred one, the bound past which the refusal is final.
	RetryAt time.Time
	Detail  string
	Members int
	// HoldMode is how the attempt kept invocations away (HoldModeWorker,
	// HoldModeEdge), once it got that far; HoldDetail says why it fell
	// back to the edge.
	HoldMode   string
	HoldDetail string
	// LeftOut says, for each member the attempt left out of the capture
	// (Config.LeaveOut), why.
	LeftOut []string
	// ReleaseErr is set when the worker holds of a decided namespace
	// could not all be cleared: the decision is to be made again.
	ReleaseErr string
	// RuleRecaptureErr is set when a refusal could not be counted toward
	// spending a due rule recapture (RuleRecaptureRefusals): the next
	// refusal of a held namespace counts it.
	RuleRecaptureErr string
	// stopped: the attempt stopped the members (dumped them); they are
	// deleted, not released into service.
	stopped bool
}

// Capturer captures namespaces.
type Capturer struct {
	Config Config
	Engine CaptureEngine
	Scale  ScaleReader
	// Driver is the cluster's driver major for the record key.
	Driver int
	// Node is this agent's node: only the leader's node drives.
	Node string
	// EdgeWindow is the time between the two inbound samples.
	EdgeWindow time.Duration
	// SampleDeadline bounds one sweep of the members' connections when
	// sampling the clients of a member that may start cold elsewhere
	// (default 10 s); a sweep past it is a transient refusal.
	SampleDeadline time.Duration
	// ReadRef reads ConfigMap name of namespace ns, what a member's
	// dumped container references (Refs); nil reads none. An error
	// wrapping ErrRefTransient (a timeout, throttling, a server error) is
	// tried again; any other leaves the reference unknown.
	ReadRef func(ctx context.Context, ns, name string) (Ref, error)
	// RefTimeout bounds one ReadRef (default 5 s), RefDeadline all of an
	// attempt's (default 10 s).
	RefTimeout, RefDeadline time.Duration
	// Registrations reads, before anything is held or claimed, the
	// Kubernetes registration of each member that has one to keep (a
	// Kubernetes-discovery GPU worker), by member; "" for a member
	// without. A refusal ends the attempt: transient when it may read
	// later, structural when a member can never have one kept. nil: the
	// Checkpoint results' registrations are used.
	Registrations func(ctx context.Context, plan *Plan) ([]string, *Refusal)
	Now           func() time.Time
	Sleep         func(context.Context, time.Duration) error
	// Seen returns when key was first asked about (and remembers now on
	// the first call): when a worker was first seen unheld with its
	// inference ready. nil: always now, so no worker ever times out.
	Seen func(key string) time.Time
}

func (c *Capturer) now() time.Time {
	if c.Now != nil {
		return c.Now()
	}
	return time.Now()
}

func (c *Capturer) sleep(ctx context.Context, d time.Duration) error {
	if c.Sleep != nil {
		return c.Sleep(ctx, d)
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(d):
		return nil
	}
}

// Attempt runs one capture attempt of namespace ns. Every decision (any
// outcome but waiting, deferred, or another node's lead) clears the
// namespace's worker holds: nothing will capture it now. A decision that
// leaves the members running (not applicable, skipped, refused, failed
// before the stop) also releases every pod of the namespace still held by
// its readiness gate (releaseHeld), whatever admission gated it as: the
// edge, or every member while the edge was unknown.
func (c *Capturer) Attempt(ctx context.Context, ns string) CaptureResult {
	res := c.attempt(ctx, ns)
	switch res.Outcome {
	case CaptureWait, CaptureDeferred, CaptureNotLeader:
	default:
		if err := c.Engine.ReleaseWorkers(context.WithoutCancel(ctx), ns); err != nil {
			res.ReleaseErr = err.Error()
		}
		if res.Outcome != CaptureCaptured && !res.stopped {
			c.releaseHeld(context.WithoutCancel(ctx), ns, res)
		}
	}
	return res
}

// releaseHeld releases into service every live pod of namespace ns that
// its capture readiness gate still holds, after res decided the namespace
// with its members running. Nothing is released while any pod of the
// namespace is marked as being captured: another node's attempt (a node
// that read the namespace differently) is dumping it, and a pod released
// now would serve frozen. A namespace that cannot be read is left: the
// agent's hold limit releases its pods.
func (c *Capturer) releaseHeld(ctx context.Context, ns string, res CaptureResult) {
	_, pods, _, err := c.Engine.Read(ctx, ns)
	if err != nil {
		return
	}
	var held []*corev1.Pod
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || Terminal(p) {
			continue
		}
		if capturing(p) {
			return
		}
		if capturehold.Held(p) {
			held = append(held, p)
		}
	}
	if len(held) == 0 {
		return
	}
	why := res.Outcome
	if res.Detail != "" {
		why += ": " + res.Detail
	}
	c.Engine.ReleaseEdge(ctx, held, "NotCaptured", why)
}

func (c *Capturer) attempt(ctx context.Context, ns string) CaptureResult {
	nsLabels, pods, svcs, err := c.Engine.Read(ctx, ns)
	if err != nil {
		return CaptureResult{Outcome: CaptureWait, Detail: "cannot read the namespace: " + err.Error()}
	}
	res := c.decide(ctx, ns, nsLabels, pods, svcs)
	// Every refusal comes before the claim (refuse): the engine is told
	// how admission let the namespace in, so that only a namespace held
	// for a due rule recapture spends it (RuleRecaptureRefusals).
	if rr, ok := c.Engine.(RuleRecaptureRefusals); ok && res.Outcome == CaptureRefused && res.Key != "" && res.Refusal != nil {
		if err := rr.RefusedBeforeClaim(ctx, res.Key, AdmissionOf(ns, pods), res.Refusal); err != nil {
			res.RuleRecaptureErr = err.Error()
		}
	}
	return res
}

// decide is attempt's decision on namespace ns, read as nsLabels, pods and
// svcs.
func (c *Capturer) decide(ctx context.Context, ns string, nsLabels map[string]string, pods []corev1.Pod, svcs []corev1.Service) CaptureResult {
	plan, err := c.Config.Plan(ns, nsLabels, pods, svcs)
	_, function := c.Config.Scope(nsLabels)
	if function && (err == nil || errors.Is(err, ErrNotQualified)) {
		// Nothing is decided while the namespace comes up: a GPU pod not
		// created yet may still make it a capture.
		if why := c.comingUp(ctx, ns, pods); why != "" {
			return CaptureResult{Outcome: CaptureWait, Detail: why}
		}
	}
	if errors.Is(err, ErrNotQualified) {
		return CaptureResult{Outcome: CaptureNotApplicable}
	}
	key := ""
	if scope, ok := c.Config.Scope(nsLabels); ok {
		key = RecordKey(scope, c.Driver)
	}
	var ref *Refusal
	if errors.As(err, &ref) {
		// Only the node of the lowest member by name speaks for a
		// namespace it cannot plan: one decision, not one per node.
		ms := c.Config.Members(pods)
		if len(ms.Members) > 0 && ms.Members[0].Spec.NodeName != c.Node {
			return CaptureResult{Outcome: CaptureNotLeader}
		}
		return c.refuse(ctx, key, ms.Members, ref)
	}
	if err != nil {
		return CaptureResult{Outcome: CaptureWait, Detail: err.Error()}
	}
	if plan.Leader().Spec.NodeName != c.Node {
		return CaptureResult{Outcome: CaptureNotLeader, Key: key}
	}
	// The leader is the whole namespace's, so one node decides whatever
	// each reads of a broken member. A member broken on its own (no GPU,
	// not the edge, crash-looping, reached by no kept member) is left out
	// from here: the rest is decided, held, checked and captured without
	// it (LeaveOut).
	plan, notLeftOut, undecided := c.Config.LeaveOut(plan, pods, svcs, c.reaches(ctx))
	res := CaptureResult{Key: key, Members: len(plan.Members)}
	for _, l := range plan.LeftOut {
		res.LeftOut = append(res.LeftOut, l.Why)
	}
	// Nothing holds a member left out: one admitted with the capture
	// readiness gate (held as if at the edge) is released now.
	for i, p := range plan.leftOutPods {
		if capturehold.Held(p) {
			c.Engine.ReleaseEdge(ctx, []*corev1.Pod{p}, "NotCaptured", plan.LeftOut[i].Why)
		}
	}
	// A record another capture is writing is waited out once the
	// namespace is warm (refuseOrWait); any other block is final.
	why, busy, err := c.Engine.RecordBlocks(ctx, key, c.Engine.Sticky(key))
	if err != nil {
		res.Outcome, res.Detail = CaptureWait, "cannot read the record: "+err.Error()
		return res
	} else if why != "" && !busy {
		c.Engine.ReleaseEdge(ctx, plan.Edge, "NotCaptured", why)
		res.Outcome, res.Detail = CaptureSkipped, why
		return res
	}
	recordBusy := why
	// A namespace whose controllers start its members in order is never
	// restored (StartsInOrder): decided now, before anything stops, from
	// the controllers' spec, never from when pods were created (a pod
	// replaced late is no ordered start), and before the warm wait, so
	// the edge is not held for a capture that will not happen.
	if lister, ok := c.Scale.(ControllerLister); ok {
		ctrls, err := c.listControllers(ctx, lister, ns)
		if err != nil {
			res.Outcome, res.Detail = CaptureWait, "cannot list the namespace's controllers: "+err.Error()
			return res
		}
		if why := orderedStart(ctrls, plan.Pods()); why != "" {
			return c.with(res, c.refuse(ctx, key, plan.Edge, refuse(ReasonOrderedStart, "%s; not captured", why)))
		}
	}
	mode, held, why, wait := c.holdMode(ctx, plan, pods)
	res.HoldMode = mode
	if mode == HoldModeEdge && why != "" {
		res.HoldDetail = why
		if anyHeld(pods) {
			// The fallback: no worker stays held behind an edge hold.
			if err := c.Engine.ReleaseWorkers(context.WithoutCancel(ctx), ns); err != nil {
				res.Outcome, res.Detail = CaptureWait, "cannot release the worker holds: "+err.Error()
				return res
			}
		}
	}
	if wait {
		res.Outcome, res.Detail = CaptureWait, why
		return res
	}
	ok, warmAt, why := WarmHeld(plan.Pods(), held, c.now(), c.Config.WarmFor)
	if !ok {
		// Members that may yet be left out: waited on, not refused, while
		// the rest is warm, up to the transient bound (settling).
		settling := c.settling(plan, notLeftOut, undecided)
		var others []*corev1.Pod
		for _, p := range plan.Pods() {
			if settling[p.Name] == "" {
				others = append(others, p)
			}
		}
		if who, restarted := restartedMember(others); restarted {
			// Never warm again: nothing would capture this pod set.
			r := refuse(ReasonNotWarm, "member %s restarted before the capture", who)
			if w := notLeftOut[who]; w != "" {
				r = refuse(ReasonNotWarm, "member %s restarted before the capture; not left out: %s", who, w)
			}
			return c.with(res, c.refuse(ctx, key, plan.Edge, r))
		}
		ok, warmAt, why = WarmHeld(others, held, c.now(), c.Config.WarmFor)
		if len(settling) == 0 || !ok {
			if who, waits := EdgeDependency(others, plan.Edge, c.now(), c.Config.EdgeDependencyWait); waits {
				return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, refuse(ReasonEdgeDepends, "member %s has not started while the edge is held", who), edgeReadySince(plan.Edge)))
			}
			if len(others) == 0 {
				ok, warmAt, why = false, time.Time{}, "no members"
			}
			res.Outcome, res.RetryAt, res.Detail = CaptureWait, warmAt, why
			return res
		}
		// The rest is warm: only settling members keep it from the capture.
		names := make([]string, 0, len(settling))
		for n := range settling {
			names = append(names, n)
		}
		sort.Strings(names)
		detail := fmt.Sprintf("member %s restarted before the capture; %s", names[0], settling[names[0]])
		if until := warmAt.Add(c.Config.TransientWait); c.Config.TransientWait > 0 && c.now().Before(until) {
			r := refuse(ReasonMemberSettling, "%s", detail)
			return c.with(res, CaptureResult{Outcome: CaptureDeferred, Key: key, Refusal: r, RetryAt: until, Detail: r.Error()})
		}
		return c.with(res, c.refuse(ctx, key, plan.Edge, refuse(ReasonNotWarm, "%s (still so %s after it could first be captured)", detail, c.Config.TransientWait)))
	}
	// From here, a refusal that clears on its own is waited out from
	// warmAt, when the namespace could first have been captured.
	if recordBusy != "" {
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, refuse(ReasonRecordBusy, "%s", recordBusy), warmAt))
	}
	if r := c.Engine.Preflight(ctx, plan); r != nil {
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, r, warmAt))
	}
	scale, r := c.readScale(ctx, plan, pods)
	if r != nil {
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, r, warmAt))
	}
	if mode == HoldModeEdge {
		// Held workers pull nothing: the edge sample is the fallback's.
		if r := c.edgeHeld(ctx, plan); r != nil {
			return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, r, warmAt))
		}
	}
	// The pod set the plan was made of, still: a member added, gone or
	// restarted, or a controller rescaled, is another namespace.
	_, now, nowSvcs, err := c.Engine.Read(ctx, ns)
	if err != nil {
		res.Outcome, res.Detail = CaptureWait, err.Error()
		return res
	}
	if r := c.Config.SameMembers(plan, now); r != nil {
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, asRefusal(r), warmAt))
	}
	if mode == HoldModeWorker && !c.workersStillHeld(ctx, plan, now, held) {
		return c.with(res, c.refuse(ctx, key, plan.Edge, refuse(ReasonEdgeNotHeld, "the worker holds changed during capture preflight")))
	}
	// The Services the record names (Record.Services) are the ones the
	// namespace still has: one added or changed since the plan's read
	// could be a name a member holds that a restore elsewhere would not
	// point at the new namespace.
	if was, is := strings.Join(RecordedServices(svcs), ","), strings.Join(RecordedServices(nowSvcs), ","); was != is {
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, refuse(ReasonMemberChanged, "the namespace's Services changed during the attempt (%q, now %q)", was, is), warmAt))
	}
	if r := c.leftOutUnchanged(ctx, plan, now, nowSvcs); r != nil {
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, r, warmAt))
	}
	if again, r := c.readScale(ctx, plan, now); r != nil {
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, r, warmAt))
	} else if fmt.Sprint(again) != fmt.Sprint(scale) {
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, refuse(ReasonMemberChanged, "a controller's replicas changed during the attempt"), warmAt))
	}
	// What the members reference (ConfigMaps), read before anything is
	// held or claimed: a read that fails is a refusal tried again, never
	// a dependence that cannot be told recorded for good.
	refs, r := c.readRefs(ctx, plan)
	if r != nil {
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, r, warmAt))
	}
	// So are the registrations a restore writes again: one that cannot
	// be read now must not leave a capture that restores unroutable.
	var regs []string
	if c.Registrations != nil {
		if regs, r = c.Registrations(ctx, plan); r != nil {
			return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, r, warmAt))
		}
	}
	// The edge's hold runs out from when it became warm; a capture that
	// starts late (after a wait) must not outlive it, so the hold is
	// restarted for the capture's timeout from now.
	serving, err := c.Engine.MarkCapturing(ctx, plan.Edge)
	if err != nil {
		c.Engine.UnmarkCapturing(context.WithoutCancel(ctx), plan.Edge)
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, refuse(ReasonMemberChanged, "mark the edge as being captured: %v", err), warmAt))
	}
	if serving != "" && mode == HoldModeEdge {
		c.Engine.UnmarkCapturing(context.WithoutCancel(ctx), plan.Edge)
		return c.with(res, c.refuse(ctx, key, plan.Edge, refuse(ReasonEdgeNotHeld, "edge pod %s already serves", serving)))
	}
	// Which members that may start cold in another namespace another
	// member is a client of: read with the edge held, while they run.
	clients, r := c.clientsOfDependent(ctx, plan, ns, nowSvcs, refs)
	if r != nil {
		c.Engine.UnmarkCapturing(context.WithoutCancel(ctx), plan.Edge)
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, r, warmAt))
	}
	claimed, claim, err := c.Engine.ClaimRecord(ctx, key, plan)
	if err != nil {
		c.Engine.UnmarkCapturing(context.WithoutCancel(ctx), plan.Edge)
		res.Outcome, res.Detail = CaptureWait, "cannot claim the record: "+err.Error()
		return res
	}
	if !claimed {
		c.Engine.UnmarkCapturing(context.WithoutCancel(ctx), plan.Edge)
		return c.with(res, c.refuseOrWait(ctx, key, plan.Edge, refuse(ReasonRecordBusy, "another capture holds the record"), warmAt))
	}
	addrs := c.Engine.ServiceAddrs(ctx, plan)
	if mode == HoldModeWorker {
		// Claiming the record and looking up Services can outlast a
		// lease. The edge was never sampled in worker mode, so losing
		// even one acknowledgement cannot fall back to the edge here.
		_, latest, _, readErr := c.Engine.Read(ctx, ns)
		if readErr != nil || c.Config.SameMembers(plan, latest) != nil || !c.workersStillHeld(ctx, plan, latest, held) {
			r := refuse(ReasonEdgeNotHeld, "cannot confirm the worker holds before the checkpoint")
			c.Engine.EndCapture(context.WithoutCancel(ctx), key, claim, r.Error())
			c.Engine.UnmarkCapturing(context.WithoutCancel(ctx), plan.Edge)
			return c.with(res, c.refuse(ctx, key, plan.Edge, r))
		}
	}
	results, stopped, err := c.Engine.Checkpoint(ctx, plan)
	if err == nil && len(results) != len(plan.Members) {
		err = fmt.Errorf("%d checkpoints for %d members", len(results), len(plan.Members))
	}
	var f *Refusal
	var q *Refusal
	switch {
	case err != nil && !stopped && errors.As(err, &q) && q.Class() == Structural:
		// Refused at the quiesce by name for what the workload's code
		// holds (ReasonQuiesceRefused): every process resumed, nothing
		// frozen past the vote. A refusal for the configuration, not a
		// failed capture: committed over the claim with the refusal
		// (the engine keys it sticky and gives the attempt back), so the
		// configuration's later instances are neither held nor frozen.
		_, _ = c.Engine.CommitRecord(context.WithoutCancel(ctx), key, claim, Record{Key: key, State: StateFailed, Scope: plan.Scope, Slots: plan.Slots()}, q)
		c.Engine.UnmarkCapturing(context.WithoutCancel(ctx), plan.Edge)
		c.Engine.ReleaseEdge(ctx, plan.Edge, "NotCaptured", q.Error())
		res.Outcome, res.Refusal, res.Detail = CaptureRefused, q, q.Error()
		return res
	case err != nil:
		f = refuse(ReasonCaptureFailed, "%v", err)
	default:
		// The references read before the hold are the container the
		// preflight said the dump saves; a dump of another one was not
		// judged on what it reads: tried again, not bound on a
		// reference "not read".
		for i, m := range plan.Members {
			if m.Container != "" && results[i].Container != m.Container {
				f = refuse(ReasonMemberChanged, "pod %s: the dump saved container %q, not %q whose references were read", m.Pod.Name, results[i].Container, m.Container)
				break
			}
		}
	}
	if f != nil {
		if f.Reason == ReasonCaptureFailed {
			_, _ = c.Engine.CommitRecord(context.WithoutCancel(ctx), key, claim, Record{Key: key, State: StateFailed, Scope: plan.Scope, Slots: plan.Slots()}, f)
		}
		// Otherwise (member-changed) nothing is committed: the record is
		// left capturing, and a later attempt takes it over once its
		// capture is past its time, within the configuration's attempts.
		if f.Reason != ReasonCaptureFailed {
			// The dump succeeded; only this capture is not used.
			// Members are deleted only for a restore of them: their
			// containers restart in place, cold, as for any capture
			// that is not restored.
			res = c.captureNotRestored(ctx, res, plan, f.Error())
			res.Refusal = f
			return res
		}
		if stopped {
			// Never resumed: what keeps time around a stopped engine has
			// seen the stop. Its controllers replace every member, cold.
			c.Engine.DeleteMembers(context.WithoutCancel(ctx), Deletion{Record: key, Why: "the capture failed after it stopped the members: " + f.Error()}, plan.Pods())
			res.stopped = true
		} else {
			c.Engine.UnmarkCapturing(context.WithoutCancel(ctx), plan.Edge)
			c.Engine.ReleaseEdge(ctx, plan.Edge, "NotCaptured", f.Error())
		}
		res.Outcome, res.Refusal, res.Detail = CaptureFailed, f, f.Error()
		return res
	}
	rec := Record{Key: key, State: StateVerifying, Scope: plan.Scope, Slots: plan.Slots(), Controllers: plan.Controllers,
		SourceNamespace: ns, ServiceAddrs: addrs, Edge: "held", HoldMode: mode, LeftOut: plan.LeftOut,
		Services: RecordedServices(svcs), ServicesRecorded: true}
	if !plan.EdgeKnown {
		rec.Edge = "edge-unknown"
	}
	// How each member's restored container depends on the namespace;
	// known only now, from the container each member's dump saved.
	if regs != nil {
		for i := range results {
			results[i].Registrations = ""
			if i < len(regs) {
				results[i].Registrations = regs[i]
			}
		}
	}
	DecideNamespace(&rec, plan.Members, ns, results, clients, refs)
	// The Services once more, now that the members are dumped: one added
	// after the second read, while they still ran, may be a name a member
	// holds that the record does not name. A change, or a read that fails,
	// binds the capture to its namespace (it restores only there).
	if rec.BoundNamespace == "" {
		if _, _, lastSvcs, err := c.Engine.Read(ctx, ns); err != nil {
			rec.BoundNamespace, rec.BoundBy = ns, "the namespace's Services could not be read again after the dump: "+err.Error()
		} else if was, is := strings.Join(rec.Services, ","), strings.Join(RecordedServices(lastSvcs), ","); was != is {
			rec.BoundNamespace, rec.BoundBy = ns, fmt.Sprintf("the namespace's Services changed while the members ran (%q, after the dump %q)", was, is)
		}
	}
	for i, m := range plan.Members {
		rec.Checkpoints = append(rec.Checkpoints, results[i].CheckpointID)
		rec.Nodes = append(rec.Nodes, m.Pod.Spec.NodeName)
		rec.Containers = append(rec.Containers, results[i].Container)
		rec.Bundles = append(rec.Bundles, results[i].Bundle)
		rec.GPU = append(rec.GPU, m.GPU)
		var id map[string]string
		for _, k := range c.Config.IdentityAnnotations {
			if v, ok := m.Pod.Annotations[k]; ok {
				if id == nil {
					id = map[string]string{}
				}
				id[k] = v
			}
		}
		rec.Identity = append(rec.Identity, id)
	}
	// The verify restore is from the namespace's own capture: one its
	// namespace may not restore from is committed failed, never
	// verifying.
	var failure *Refusal
	if ok, why := rec.Restorable(ns); !ok {
		failure = refuse(ReasonCaptureFailed, "captured, no restore offered: %s", why)
		rec.State, rec.SourceNamespace = StateFailed, ""
	}
	written, err := c.Engine.CommitRecord(context.WithoutCancel(ctx), key, claim, rec, failure)
	var notRestored string
	// endRecord: the record may stand verifying (a commit that failed
	// after its write landed, or one with no session), which nothing
	// else would end.
	endRecord := false
	switch {
	case err != nil:
		notRestored, endRecord = "the capture could not be recorded: "+err.Error(), true
	case !written:
		notRestored = "another capture took the record over"
	case failure != nil:
		notRestored = failure.Error()
	default:
		// Before the delete: the replacements are admitted against it.
		if err := c.Engine.ResetSession(context.WithoutCancel(ctx), ns, key, claim); err != nil {
			notRestored, endRecord = "the capture could not open the restore session: "+err.Error(), true
		}
	}
	if notRestored != "" {
		if endRecord {
			c.Engine.EndCapture(context.WithoutCancel(ctx), key, claim, notRestored)
		}
		return c.captureNotRestored(ctx, res, plan, notRestored)
	}
	// Dumped without leave-running, the members are stopped for good:
	// deleted, their replacements restore from the capture.
	c.Engine.DeleteMembers(context.WithoutCancel(ctx), Deletion{Record: key}, plan.Pods())
	res.stopped = true
	res.Outcome = CaptureCaptured
	return res
}

// captureNotRestored ends an attempt that dumped the members but whose
// namespace will not restore from it (why): no record to verify, or no
// restore session. The members are not deleted: nothing would restore
// their replacements, and a deleted pod is rescheduled, pulled and
// initialised again. The dump ended their processes, and each kubelet
// restarts its containers in place, cold; the edge, unmarked, is released
// into service, so they serve again once ready.
func (c *Capturer) captureNotRestored(ctx context.Context, res CaptureResult, plan *Plan, why string) CaptureResult {
	ctx = context.WithoutCancel(ctx)
	c.Engine.UnmarkCapturing(ctx, plan.Edge)
	c.Engine.ReleaseEdge(ctx, plan.Edge, "NotCaptured", why)
	res.Outcome, res.Detail = CaptureFailed, "captured, but not restored: "+why
	return res
}

// DecideNamespace records in rec, by member of members, how its restored container depends
// on namespace ns (NamespaceDependence), and what a restore into another
// namespace does with it:
//
//   - a GPU member that only reads the namespace from the downward API,
//     and whose registration was kept (results' Registrations: a
//     Kubernetes discovery Dynamo worker), restores; its restore writes
//     the registration again in the new namespace, for its placeholder.
//     Its own watches of the old namespace are refused there, as a v1
//     restore's are.
//   - any other GPU member that depends on it binds the capture to ns.
//   - a member that names pods under its Grove headless service
//     (Dependence.Follows) depends on ns by name unless each is a captured
//     name of a GPU member, which a restore points at that member's new
//     pod; so does a pod of a multi-pod Grove scaling group
//     (Dependence.Gang) whose own names were not captured, since its peers
//     reach it by them (namesFollow).
//   - a member that holds no GPU state starts cold (ColdElsewhere), with
//     every member of its controller, unless one of them holds GPU state
//     or another member was a client of one (clients): the restored
//     client would find its server gone. Then it binds the capture.
//
// A bound capture restores only into ns.
//
// refs reads what the members' containers reference (NamespaceDependence).
func DecideNamespace(rec *Record, members []Member, ns string, results []MemberResult, clients map[string]string, refs Refs) {
	rec.Namespace = ns
	deps := make([]Dependence, len(members))
	bind := func(i int, why string) {
		if rec.BoundNamespace == "" {
			rec.BoundNamespace, rec.BoundBy = ns, members[i].Pod.Name+"/"+why
		}
	}
	var cold []string
	first := map[string]int{}
	captured := map[string]bool{}
	for i, m := range members {
		if m.GPU {
			for _, n := range results[i].HostNames {
				captured[n] = true
			}
		}
	}
	for i, m := range members {
		deps[i] = NamespaceDependence(m.Pod, ns, results[i].Container, refs)
		if why := namesFollow(deps[i], results[i], captured); why != "" && !deps[i].ByName {
			deps[i] = Dependence{Why: why, ByName: true}
		}
		d := deps[i]
		// A kept registration is written again by every restore, the
		// verify restore into ns included: the restored worker keeps its
		// instance and does not register again, and its captured pod's
		// registration went with that pod. Binding, not dropping it, is
		// what stops a restore elsewhere.
		reg := results[i].Registrations
		switch {
		case d.Why == "":
		case m.GPU && !d.ByName && reg != "":
		case m.GPU && !d.ByName:
			bind(i, d.Why+"; no registration of it was kept for a restore elsewhere to write again")
		case m.GPU:
			bind(i, d.Why)
		default:
			if k := m.Slot.ControllerKey(); !contains(cold, k) {
				cold, first[k] = append(cold, k), i
			}
		}
		rec.DependsOn = append(rec.DependsOn, d.Why)
		rec.Registrations = append(rec.Registrations, reg)
	}
	for _, k := range cold {
		i := first[k]
		why := deps[i].Why
		for _, m := range members {
			switch {
			case m.Slot.ControllerKey() != k:
				continue
			case m.GPU:
				why += "; its controller's member " + m.Pod.Name + " holds GPU state"
			case clients[m.Pod.Name] != "":
				why += "; " + clients[m.Pod.Name]
			default:
				continue
			}
			bind(i, why)
			break
		}
		if why == deps[i].Why {
			rec.ColdElsewhere = append(rec.ColdElsewhere, LeftOutMember{Pod: members[i].Pod.Name, Controller: k, Why: why})
		}
	}
	if rec.BoundNamespace != "" {
		rec.ColdElsewhere = nil
	}
}

// namesFollow says why the names d follows would not reach the restored
// pods in another namespace: a name that is no GPU member's captured name
// (captured), or a multi-pod Grove scaling group's pod whose own names r
// lacks. "" when they would.
func namesFollow(d Dependence, r MemberResult, captured map[string]bool) string {
	if d.Gang && len(r.HostNames) == 0 {
		return r.Container + ": GROVE_HEADLESS_SERVICE: a pod of a multi-pod Grove scaling group captured without its host names, " +
			"which its peers reach it by: a restore elsewhere could not point them at its new pod"
	}
	for _, n := range d.Follows {
		if !captured[n] {
			return r.Container + ": names " + n + ", which no GPU member was captured with: a restore elsewhere could not point it at a new pod"
		}
	}
	return ""
}

// clientsOfDependent says, for each member that holds no GPU state, of a
// controller with a member that depends on namespace ns in any container
// (a candidate to start cold in another namespace, DecideNamespace),
// which member of another controller is its client: holds an established
// connection from a port it does not listen on to one of the member's
// addresses, in two samples a window apart. It runs once the edge is
// held (MarkCapturing), and a connection must last across both samples:
// a short connection a request makes (a worker's response stream dialled
// back to a frontend) is not a client the restore would break. A sample
// that cannot be read refuses the attempt (agents-unsettled for an agent
// that cannot be reached, else member-changed): waited out and tried
// again, never recorded. Members that do not depend are not sampled.
func (c *Capturer) clientsOfDependent(ctx context.Context, plan *Plan, ns string, svcs []corev1.Service, refs Refs) (map[string]string, *Refusal) {
	out := map[string]string{}
	dependent := map[string]bool{}
	for _, m := range plan.Members {
		if m.GPU || dependent[m.Slot.ControllerKey()] {
			continue
		}
		for _, cs := range [][]corev1.Container{m.Pod.Spec.InitContainers, m.Pod.Spec.Containers} {
			for _, ct := range cs {
				// One that follows names may depend on ns, as
				// DecideNamespace judges them.
				if d := NamespaceDependence(m.Pod, ns, ct.Name, refs); d.Why != "" || len(d.Follows) > 0 || d.Gang {
					dependent[m.Slot.ControllerKey()] = true
				}
			}
		}
	}
	if len(dependent) == 0 {
		return out, nil
	}
	window := c.EdgeWindow
	if window == 0 {
		window = 2 * time.Second
	}
	deadline := c.SampleDeadline
	if deadline == 0 {
		deadline = 10 * time.Second
	}
	// One sweep reads every member at once, within deadline: the edge
	// stays held while it runs, so a slow agent must not hold it longer.
	sample := func() (map[*corev1.Pod][]Conn, *Refusal) {
		sctx, cancel := context.WithTimeout(ctx, deadline)
		defer cancel()
		conns := make([][]Conn, len(plan.Members))
		errs := make([]error, len(plan.Members))
		var wg sync.WaitGroup
		for i, m := range plan.Members {
			wg.Add(1)
			go func() {
				defer wg.Done()
				conns[i], errs[i] = c.Engine.InboundConns(sctx, m.Pod)
			}()
		}
		wg.Wait()
		got := map[*corev1.Pod][]Conn{}
		for i, m := range plan.Members {
			err := errs[i]
			switch {
			case err == nil:
				got[m.Pod] = conns[i]
				continue
			case errors.Is(err, ErrAgentUnreachable):
				return nil, refuse(ReasonAgentsUnsettled, "whether a member is the client of a member that depends on its namespace: pod %s: %v", m.Pod.Name, err)
			case sctx.Err() != nil && ctx.Err() == nil:
				return nil, refuse(ReasonAgentsUnsettled, "whether a member is the client of a member that depends on its namespace: pod %s: its connections were not read within %s: %v", m.Pod.Name, deadline, err)
			}
			return nil, refuse(ReasonMemberChanged, "whether a member is the client of a member that depends on its namespace: pod %s: cannot read its connections: %v", m.Pod.Name, err)
		}
		return got, nil
	}
	first, r := sample()
	if r != nil {
		return nil, r
	}
	if err := c.sleep(ctx, window); err != nil {
		return nil, refuse(ReasonMemberChanged, "%v", err)
	}
	second, r := sample()
	if r != nil {
		return nil, r
	}
	for _, m := range plan.Members {
		k := m.Slot.ControllerKey()
		if m.GPU || !dependent[k] {
			continue
		}
		to := map[string]bool{}
		for _, a := range LeftOutAddrs(m.Pod, svcs) {
			to[a] = true
		}
		for _, o := range plan.Members {
			if o.Slot.ControllerKey() == k {
				continue
			}
			lasting := map[Conn]bool{}
			for _, conn := range first[o.Pod] {
				lasting[Conn{Local: conn.Local, Remote: conn.Remote}] = true
			}
			for _, conn := range second[o.Pod] {
				if !conn.Inbound && to[connHost(conn.Remote)] && lasting[Conn{Local: conn.Local, Remote: conn.Remote}] {
					out[m.Pod.Name] = "member " + o.Pod.Name + " held a connection to it as its client"
				}
			}
			if out[m.Pod.Name] != "" {
				break
			}
		}
	}
	return out, nil
}

// errSecretNotRead is what a Secret reference reads as: the agent has no
// access to Secrets, so what one supplies cannot be told.
var errSecretNotRead = errors.New("the agent does not read Secrets")

// ErrRefTransient marks a ReadRef error that may clear on its own: a
// timeout, throttling, or a server error.
var ErrRefTransient = errors.New("transient")

// readRefs reads, through c.ReadRef, every ConfigMap that the dumped
// container of a member of plan references (Member.Container; every
// regular container when not known), at once, each within RefTimeout and
// all within RefDeadline, and returns them as the Refs the namespace
// dependence is judged with. A transient error (ErrRefTransient, or a
// read past its time) is a transient refusal (member-changed), tried
// again. Any other error (Forbidden) leaves that reference unknown, which
// counts as depending on the namespace by name: a member that cannot be
// judged binds the capture, or starts cold elsewhere, rather than keep
// the namespace from being captured at all. Secrets are not read; nil
// ReadRef reads nothing (every reference is then unknown).
func (c *Capturer) readRefs(ctx context.Context, plan *Plan) (Refs, *Refusal) {
	if c.ReadRef == nil {
		return nil, nil
	}
	per, all := c.RefTimeout, c.RefDeadline
	if per == 0 {
		per = 5 * time.Second
	}
	if all == 0 {
		all = 10 * time.Second
	}
	actx, cancel := context.WithTimeout(ctx, all)
	defer cancel()
	type entry struct {
		ref Ref
		err error
		by  string
	}
	got := map[string]*entry{}
	for _, m := range plan.Members {
		for _, name := range ReferencedConfigMaps(m.Pod, m.Container) {
			if got[name] == nil {
				got[name] = &entry{by: m.Pod.Name}
			}
		}
	}
	var wg sync.WaitGroup
	for name, e := range got {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rctx, cancel := context.WithTimeout(actx, per)
			defer cancel()
			e.ref, e.err = c.ReadRef(rctx, plan.Namespace, name)
			if e.err != nil && rctx.Err() != nil {
				e.err = fmt.Errorf("%w: %w", ErrRefTransient, e.err)
			}
		}()
	}
	wg.Wait()
	names := make([]string, 0, len(got))
	for n := range got {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		if e := got[n]; errors.Is(e.err, ErrRefTransient) || errors.Is(e.err, context.DeadlineExceeded) {
			return nil, refuse(ReasonMemberChanged, "pod %s: ConfigMap %s it references cannot be read now: %v", e.by, n, e.err)
		}
	}
	return func(kind, name string) (Ref, error) {
		if kind != "ConfigMap" {
			return Ref{}, errSecretNotRead
		}
		e := got[name]
		if e == nil {
			return Ref{}, fmt.Errorf("ConfigMap %s was not read before the capture", name)
		}
		return e.ref, e.err
	}, nil
}

// settling are the members of plan that LeaveOut kept but may yet leave
// out, by name, with why: whether a member reaches one could not be read
// (undecided), or one that can hold no GPU, is not the edge and is not
// reached by a member may be crash-looping, read between two back-offs
// (mayCrashLoop).
func (c *Capturer) settling(plan *Plan, notLeftOut, undecided map[string]string) map[string]string {
	edge := map[*corev1.Pod]bool{}
	for _, e := range plan.Edge {
		edge[e] = true
	}
	out := map[string]string{}
	for _, p := range plan.Pods() {
		switch {
		case undecided[p.Name] != "":
			out[p.Name] = undecided[p.Name]
		case notLeftOut[p.Name] != "" || MayHoldGPU(p) || edge[p]:
		case mayCrashLoop(p, c.now(), c.Config.WarmFor):
			out[p.Name] = "it may be crash-looping (read between two back-offs: not Ready, or Ready for less than the warm time since its restart)"
		}
	}
	return out
}

// reaches returns LeaveOut's question for this attempt: which of kept
// holds an established connection (either way) to one of addrs, by
// sampling each kept member's connections (CaptureEngine.InboundConns,
// every established connection of its network namespace) once per
// attempt. Only a crash-looping member asks: a namespace without one is
// not sampled.
func (c *Capturer) reaches(ctx context.Context) func(p *corev1.Pod, addrs []string, kept []*corev1.Pod) (string, error) {
	sampled := map[*corev1.Pod][]Conn{}
	return func(_ *corev1.Pod, addrs []string, kept []*corev1.Pod) (string, error) {
		return c.reachedBy(ctx, addrs, kept, sampled)
	}
}

// reachedBy names the first of members with an established connection to
// one of addrs, "" for none; sampled caches each member's sample.
func (c *Capturer) reachedBy(ctx context.Context, addrs []string, members []*corev1.Pod, sampled map[*corev1.Pod][]Conn) (string, error) {
	return c.connectedBy(ctx, addrs, members, sampled, func(Conn) bool { return true })
}

// connectedBy is reachedBy over the connections that count says count.
func (c *Capturer) connectedBy(ctx context.Context, addrs []string, members []*corev1.Pod, sampled map[*corev1.Pod][]Conn, count func(Conn) bool) (string, error) {
	to := map[string]bool{}
	for _, a := range addrs {
		to[a] = true
	}
	for _, m := range members {
		cs, ok := sampled[m]
		if !ok {
			var err error
			if cs, err = c.Engine.InboundConns(ctx, m); err != nil {
				return "", fmt.Errorf("pod %s: %w", m.Name, err)
			}
			sampled[m] = cs
		}
		for _, conn := range cs {
			if to[connHost(conn.Remote)] && count(conn) {
				return m.Name, nil
			}
		}
	}
	return "", nil
}

func connHost(addr string) string {
	if h, _, err := net.SplitHostPort(addr); err == nil {
		return h
	}
	return addr
}

// leftOutUnchanged checks, just before the record is claimed, that every
// member the plan left out is still the same pod (by UID, not being
// deleted), still crash-looping, and still reached by no captured member
// (sampled again): otherwise the plan is not the namespace any more
// (member-changed).
func (c *Capturer) leftOutUnchanged(ctx context.Context, plan *Plan, now []corev1.Pod, svcs []corev1.Service) *Refusal {
	if len(plan.leftOutPods) == 0 {
		return nil
	}
	byUID := map[string]*corev1.Pod{}
	for i := range now {
		byUID[string(now[i].UID)] = &now[i]
	}
	sampled := map[*corev1.Pod][]Conn{}
	for _, was := range plan.leftOutPods {
		p := byUID[string(was.UID)]
		switch {
		case p == nil || p.DeletionTimestamp != nil || Terminal(p):
			return refuse(ReasonMemberChanged, "left-out member %s is gone or being replaced", was.Name)
		case func() bool { _, ok := crashLoop(p); return !ok && !mayCrashLoop(p, c.now(), c.Config.WarmFor) }():
			// Up between two back-offs is still crash-looping; Ready for
			// the warm time since its restart, or a container that runs
			// and never restarted, is not.
			return refuse(ReasonMemberChanged, "left-out member %s is no longer crash-looping", was.Name)
		}
		who, err := c.reachedBy(ctx, LeftOutAddrs(p, svcs), plan.Pods(), sampled)
		if err != nil {
			if errors.Is(err, ErrAgentUnreachable) {
				return refuse(ReasonAgentsUnsettled, "whether a member reaches left-out member %s: %v", was.Name, err)
			}
			return refuse(ReasonMemberChanged, "whether a member reaches left-out member %s cannot be read: %v", was.Name, err)
		}
		if who != "" {
			return refuse(ReasonMemberChanged, "member %s now holds a connection to left-out member %s", who, was.Name)
		}
	}
	return nil
}

// capturing reports a pod marked as being captured (MarkCapturing).
func capturing(p *corev1.Pod) bool {
	c := capturehold.Get(p)
	return capturehold.HasGate(p) && c != nil && c.Status == corev1.ConditionFalse && c.Reason == capturehold.CapturingReason
}

func asRefusal(err error) *Refusal {
	var r *Refusal
	if errors.As(err, &r) {
		return r
	}
	return refuse(ReasonPreflight, "%v", err)
}

// with is r, an outcome of an attempt that got as far as res, with res's
// counts and hold mode.
func (c *Capturer) with(res, r CaptureResult) CaptureResult {
	r.Members, r.HoldMode, r.HoldDetail, r.LeftOut = res.Members, res.HoldMode, res.HoldDetail, res.LeftOut
	return r
}

// refuseOrWait is refuse, but for a refusal that clears on its own
// (Waits): until since+TransientWait the namespace stays held (deferred)
// and is decided again; past it, or with since zero, refuse. since is read
// from the pods, so the bound is the same after an agent restart.
func (c *Capturer) refuseOrWait(ctx context.Context, key string, edge []*corev1.Pod, r *Refusal, since time.Time) CaptureResult {
	if Waits(r.Reason) && !since.IsZero() && c.Config.TransientWait > 0 {
		until := since.Add(c.Config.TransientWait)
		if c.now().Before(until) {
			return CaptureResult{Outcome: CaptureDeferred, Key: key, Refusal: r, RetryAt: until, Detail: r.Error()}
		}
		r = &Refusal{Reason: r.Reason, Detail: fmt.Sprintf("%s (still so %s after it could first be captured)", r.Detail, c.Config.TransientWait)}
	}
	return c.refuse(ctx, key, edge, r)
}

// RuleRecaptureRefusals is a CaptureEngine that is told of every refusal,
// all of them before the claim, of either class, with how admission let
// the refused namespace in (a): a capture whose record is due its rule
// recapture (RuleRecaptureDue) holds new namespaces at admission, and the
// refusal of one it held must spend that recapture, or bring it nearer to
// spent, so the holds end (SpendRuleRecapture; the agent's nsEngine).
type RuleRecaptureRefusals interface {
	RefusedBeforeClaim(ctx context.Context, key string, a NamespaceAdmission, r *Refusal) error
}

// NamespaceAdmission is how admission let a namespace in, read from its
// live pods (AdmissionOf).
type NamespaceAdmission struct {
	Namespace string
	// HeldForRule is the RecordRule a live pod was stamped with
	// (HeldForRuleAnnotation): admission held it because its record was
	// due its rule recapture. The current RecordRule when any pod carries
	// it; "" when none is stamped.
	HeldForRule string
	// Pod is a stamped pod: where an event about the namespace goes.
	Pod *corev1.Pod
}

// AdmissionOf reads how admission let namespace ns, with pods, in.
func AdmissionOf(ns string, pods []corev1.Pod) NamespaceAdmission {
	a := NamespaceAdmission{Namespace: ns}
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || Terminal(p) {
			continue
		}
		v := p.Annotations[HeldForRuleAnnotation]
		if v == "" || a.HeldForRule == RecordRule {
			continue
		}
		a.HeldForRule, a.Pod = v, p
	}
	return a
}

// refuse ends an attempt before anything stopped: the edge serves, and a
// structural refusal is recorded for the configuration.
func (c *Capturer) refuse(ctx context.Context, key string, edge []*corev1.Pod, r *Refusal) CaptureResult {
	if r.Class() == Structural && key != "" {
		_ = c.Engine.RecordRefusal(ctx, key, c.Engine.Sticky(key), r)
	}
	c.Engine.ReleaseEdge(ctx, edge, "NotCaptured", r.Error())
	return CaptureResult{Outcome: CaptureRefused, Key: key, Refusal: r, Detail: r.Error()}
}

// readScale reads each member controller's /scale through a member it
// owns, then every controller of the configured kinds in the namespace: one
// that wants pods none of which is live (a role scaled up from zero, its
// pods not created yet) means the plan is not the whole namespace. pods
// are the namespace's pods as last read.
func (c *Capturer) readScale(ctx context.Context, plan *Plan, pods []corev1.Pod) (map[string]int32, *Refusal) {
	out := map[string]int32{}
	for _, m := range plan.Members {
		k := m.Slot.ControllerKey()
		if _, done := out[k]; done {
			continue
		}
		ref := metav1.GetControllerOf(m.Pod)
		res := c.Config.ScaleResources[m.Slot.Group+"/"+m.Slot.Kind]
		if c.Scale == nil || ref == nil || res == "" {
			return nil, refuse(ReasonNoScale, "pod %s: no /scale for its controller", m.Pod.Name)
		}
		n, err := c.Scale.Replicas(ctx, plan.Namespace, ref.APIVersion, res, ref.Name)
		if err != nil {
			return nil, refuse(ReasonMemberChanged, "%s %s/scale: %v", m.Slot.Kind, ref.Name, err)
		}
		if int(n) != plan.Controllers[k] {
			return nil, refuse(ReasonMemberChanged, "%s %s wants %d pods, %d are members", m.Slot.Kind, ref.Name, n, plan.Controllers[k])
		}
		out[k] = n
	}
	lister, ok := c.Scale.(ControllerLister)
	if !ok {
		return nil, refuse(ReasonNoScale, "cannot list the namespace's controllers")
	}
	all, err := c.listControllers(ctx, lister, plan.Namespace)
	if err != nil {
		return nil, refuse(ReasonMemberChanged, "%v", err)
	}
	for _, ct := range all {
		out[ct.groupKind+"/"+ct.Name] = ct.Replicas
	}
	if ct, bad := unaccountedController(all, pods); bad {
		return nil, refuse(ReasonMemberChanged, "%s %s wants %d pods and none runs yet", ct.Kind, ct.Name, ct.Replicas)
	}
	return out, nil
}

// listControllers lists namespace ns's controllers of every configured
// kind (Config.ScaleResources), in kind order.
func (c *Capturer) listControllers(ctx context.Context, lister ControllerLister, ns string) ([]Controller, error) {
	kinds := make([]string, 0, len(c.Config.ScaleResources))
	for gk := range c.Config.ScaleResources {
		kinds = append(kinds, gk)
	}
	sort.Strings(kinds)
	var all []Controller
	for _, gk := range kinds {
		cs, err := lister.Controllers(ctx, ns, gk, c.Config.ScaleResources[gk])
		if err != nil {
			return nil, fmt.Errorf("list %s: %w", gk, err)
		}
		for i := range cs {
			cs[i].groupKind = gk
		}
		all = append(all, cs...)
	}
	return all, nil
}

// edgeHeld samples every edge pod's inbound connections twice, a window
// apart: data from a non-member means traffic reaches the edge, and a
// capture would freeze requests in flight (edge-not-held). A kubelet
// probe is not traffic (ActiveInbound); a connection taken for one is
// sampled a third time and must be closed by then. An edge pod's node agent that
// cannot be reached is agents-unsettled, waited out; any other failure to
// read the connections fails closed (edge-not-held).
func (c *Capturer) edgeHeld(ctx context.Context, plan *Plan) *Refusal {
	window := c.EdgeWindow
	if window == 0 {
		window = 2 * time.Second
	}
	unreadable := func(p *corev1.Pod, err error) *Refusal {
		if errors.Is(err, ErrAgentUnreachable) {
			return refuse(ReasonAgentsUnsettled, "pod %s: its node agent cannot be reached for its connections: %v", p.Name, err)
		}
		return refuse(ReasonEdgeNotHeld, "pod %s: cannot read its connections: %v", p.Name, err)
	}
	before := make([][]Conn, len(plan.Edge))
	for i, p := range plan.Edge {
		cs, err := c.Engine.InboundConns(ctx, p)
		if err != nil {
			return unreadable(p, err)
		}
		before[i] = cs
	}
	if err := c.sleep(ctx, window); err != nil {
		return refuse(ReasonEdgeNotHeld, "%v", err)
	}
	probes := make([][]Conn, len(plan.Edge))
	anyProbe := false
	// The third sample comes a window later, and past the longest timeout
	// of the probes the connections taken for probes are on: a slow probe
	// is closed by the kubelet by then.
	third := window
	for i, p := range plan.Edge {
		after, err := c.Engine.InboundConns(ctx, p)
		if err != nil {
			return unreadable(p, err)
		}
		ports := ProbePorts(p)
		active, pr := ActiveInbound(before[i], after, plan.Addrs, ports)
		if len(active) > 0 {
			return refuse(ReasonEdgeNotHeld, "pod %s receives traffic from outside the namespace: %s", p.Name, DescribeConns(active))
		}
		for _, conn := range pr {
			if t := ports[localPort(conn)] + time.Second; t > third {
				third = t
			}
		}
		probes[i] = pr
		anyProbe = anyProbe || len(pr) > 0
	}
	if !anyProbe {
		return nil
	}
	// A probe connection is closed once answered or timed out; one still
	// open past that is a request from the node (a hostNetwork proxy),
	// traffic.
	if err := c.sleep(ctx, third); err != nil {
		return refuse(ReasonEdgeNotHeld, "%v", err)
	}
	for i, p := range plan.Edge {
		if len(probes[i]) == 0 {
			continue
		}
		now, err := c.Engine.InboundConns(ctx, p)
		if err != nil {
			return unreadable(p, err)
		}
		if open := StillOpen(probes[i], now); len(open) > 0 {
			return refuse(ReasonEdgeNotHeld, "pod %s: a connection from its node on a probe port is still open past the probe's timeout, not a probe: %s", p.Name, DescribeConns(open))
		}
	}
	return nil
}

// holdMode decides how this attempt keeps invocations away (design rev 11
// §2a). The expected workers are the namespace's live pods with a worker
// container. Worker mode needs every one held: its pod carries a future
// HoldAnnotation, its worker is not Ready, and its state file says held.
// held are the members whose worker reported (their warm runs from the
// report). A worker not held yet while its inference is not ready, or for
// less than WorkerAckWait after it is, is waited for. Anything else falls
// back to the edge hold (mode HoldModeEdge, why the reason): no worker, a
// worker without a hold or Ready while held, a state that cannot be read,
// or no report within WorkerAckWait.
func (c *Capturer) holdMode(ctx context.Context, plan *Plan, pods []corev1.Pod) (mode string, held map[string]HeldWorker, why string, wait bool) {
	now := c.now()
	members := plan.Pods()
	inferenceReady := true
	for _, p := range members {
		w, _ := c.Config.Exclude.WorkerContainer(p)
		inferenceReady = inferenceReady && ownContainersReady(p, w)
	}
	held = map[string]HeldWorker{}
	workers := 0
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || Terminal(p) {
			continue
		}
		w, ok := c.Config.Exclude.WorkerContainer(p)
		if !ok {
			continue
		}
		workers++
		if dl, ok := HoldDeadline(p); !ok || !dl.After(now) {
			return HoldModeEdge, nil, fmt.Sprintf("pod %s: its worker is not held", p.Name), false
		}
		for _, cs := range p.Status.ContainerStatuses {
			if cs.Name == w && cs.Ready {
				return HoldModeEdge, nil, fmt.Sprintf("pod %s: worker %s is Ready while held; it does not support the hold", p.Name, w), false
			}
		}
		st, present, err := c.Engine.WorkerState(ctx, p, w)
		if err != nil {
			return HoldModeEdge, nil, fmt.Sprintf("pod %s: cannot read worker %s's state: %v", p.Name, w, err), false
		}
		if present && st.Held {
			held[p.Name] = HeldWorker{PodUID: string(p.UID), Container: w, Since: st.Since}
			continue
		}
		if !inferenceReady || !ownContainersReady(p, w) {
			why, wait = fmt.Sprintf("pod %s: waiting for its inference to be ready", p.Name), true
			continue
		}
		first := now
		if c.Seen != nil {
			first = c.Seen(plan.Namespace + "/" + p.Name + "/" + string(p.UID))
		}
		if now.Sub(first) >= WorkerAckWait {
			return HoldModeEdge, nil, fmt.Sprintf("pod %s: worker %s reported no hold within %s of its inference being ready", p.Name, w, WorkerAckWait), false
		}
		why, wait = fmt.Sprintf("pod %s: waiting for worker %s to report itself held", p.Name, w), true
	}
	if workers == 0 {
		return HoldModeEdge, nil, "no worker container in the namespace", false
	}
	return HoldModeWorker, held, why, wait
}

// workersStillHeld checks the active lease and the same worker's
// acknowledgement, including workers outside the captured members.
func (c *Capturer) workersStillHeld(ctx context.Context, plan *Plan, pods []corev1.Pod, held map[string]HeldWorker) bool {
	mode, current, _, wait := c.holdMode(ctx, plan, pods)
	if mode != HoldModeWorker || wait || !maps.Equal(current, held) {
		return false
	}
	// Peer state reads can themselves outlast a worker's deadline.
	now := c.now()
	for i := range pods {
		if _, ok := held[pods[i].Name]; ok {
			if deadline, ok := HoldDeadline(&pods[i]); !ok || !deadline.After(now) {
				return false
			}
		}
	}
	return true
}

// anyHeld reports whether a pod carries a worker hold.
func anyHeld(pods []corev1.Pod) bool {
	for i := range pods {
		if _, ok := pods[i].Annotations[HoldAnnotation]; ok {
			return true
		}
	}
	return false
}

// comingUp says why namespace ns is still coming up, "" when it is not:
// a controller of the configured kinds wants more pods than it has live
// (missingPods), and the namespace's first pod is younger than HoldLimit.
// It cannot tell without a controller lister: "".
func (c *Capturer) comingUp(ctx context.Context, ns string, pods []corev1.Pod) string {
	var first time.Time
	for i := range pods {
		if t := pods[i].CreationTimestamp.Time; !t.IsZero() && (first.IsZero() || t.Before(first)) {
			first = t
		}
	}
	if !first.IsZero() && c.now().Sub(first) >= HoldLimit {
		return ""
	}
	lister, ok := c.Scale.(ControllerLister)
	if !ok {
		return ""
	}
	all, err := c.listControllers(ctx, lister, ns)
	if err != nil {
		return "cannot " + err.Error()
	}
	if ct, missing := missingPods(all, pods); missing {
		return fmt.Sprintf("coming up: %s %s wants %d pods", ct.Kind, ct.Name, ct.Replicas)
	}
	return ""
}
