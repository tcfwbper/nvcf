// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Namespace capture v2 (docs/design/NAMESPACE-CAPTURE-V2.md): a function
// namespace's pods captured and restored as one unit. The decisions are
// internal/nscapture's, the same for every workload; this file gives them
// the agent's mechanisms, called as they are: the preflight, the group
// checkpoint (vote, holds, freeze point, post-dump barrier), the group
// restore, the records and the capture hold. Nothing here branches on a
// controller type, an engine or a role.
//
// Every pod of a function namespace (one carrying a scope label) is v2's:
// the v1 instance capture, its hold and its companion placeholders leave
// such a namespace alone. There is no switch: which nvsnap version is
// deployed decides.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"
	"github.com/vishvananda/netlink"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// NamespaceCaptureConfig is namespace capture v2's configuration.
type NamespaceCaptureConfig struct {
	// EdgeServiceSelector, when set, overrides the edge: the Services
	// traffic enters a function namespace by. Empty: the Service the NVCF
	// worker health-checks, or the worker's own pod.
	EdgeServiceSelector string
	// ExcludeSelector excludes more pods than the platform's own.
	ExcludeSelector string
	// IndexLabelKeys override the pod labels that carry a pod's index.
	IndexLabelKeys []string
	// WarmFor, RestoreWait and TransientWait override nscapture's
	// defaults when set.
	WarmFor       time.Duration
	RestoreWait   time.Duration
	TransientWait time.Duration
}

// nsConfig is the nscapture configuration of c.
func (c NamespaceCaptureConfig) nsConfig() nscapture.Config {
	cfg := nscapture.DefaultConfig()
	cfg.EdgeServiceSelector = c.EdgeServiceSelector
	cfg.Exclude.Selector = c.ExcludeSelector
	if len(c.IndexLabelKeys) > 0 {
		cfg.IndexLabelKeys = c.IndexLabelKeys
	}
	if c.WarmFor > 0 {
		cfg.WarmFor = c.WarmFor
	}
	if c.RestoreWait > 0 {
		cfg.RestoreWait = c.RestoreWait
	}
	if c.TransientWait > 0 {
		cfg.TransientWait = c.TransientWait
	}
	// The record key's scope is v1's (criu_group_scope.go).
	cfg.ScopeLabels = append([]string(nil), criuScopeLabels...)
	return cfg
}

// nsCapture is the agent's namespace capture.
type nsCapture struct {
	a        *Agent
	c        *criuAutoRestorer
	cfg      nscapture.Config
	sessions *nscapture.Sessions
	scale    nscapture.ScaleReader

	// running: namespace -> an attempt of it runs on this agent.
	running sync.Map
	// next: namespace -> time.Time before which it is not attempted again.
	next sync.Map
	// decided: namespace -> the member snapshot an attempt decided on;
	// the same pod set is not attempted again.
	decided sync.Map
	// driving: "<namespace>/<record>/<session created>" -> that restore
	// session is driven from here.
	driving sync.Map
	// seen: "<namespace>/<pod>/<uid>" -> when its worker was first seen
	// unheld with its inference ready (nscapture.Capturer.Seen).
	seen sync.Map
	// deferred: namespace -> the reason its last attempt was deferred for,
	// so that a deferral is logged at Info once per reason.
	deferred sync.Map
	// lapsed: pod UID -> its lapsed worker hold was counted toward
	// spending a rule recapture (considerWorkerHoldLapse); dropped when
	// the pod is deleted (forgetPod).
	lapsed sync.Map
}

// seenAt is nscapture.Capturer.Seen over n.seen.
func (n *nsCapture) seenAt(key string) time.Time {
	t, _ := n.seen.LoadOrStore(key, time.Now())
	return t.(time.Time)
}

// forget drops what n.seen and n.deferred hold of namespace ns: it is
// decided.
func (n *nsCapture) forget(ns string) {
	n.deferred.Delete(ns)
	n.seen.Range(func(k, _ any) bool {
		if strings.HasPrefix(k.(string), ns+"/") {
			n.seen.Delete(k)
		}
		return true
	})
}

// namespaceCapture returns the agent's namespace capture; nil with no
// Kubernetes client, or a configuration it cannot run with (logged).
func (a *Agent) namespaceCapture() *nsCapture {
	if a.kubeClient == nil {
		return nil
	}
	a.nsCaptureOnce.Do(func() {
		n := &nsCapture{a: a, c: a.criuRestorer(), cfg: a.config.NamespaceCapture.nsConfig()}
		if a.dynClient != nil {
			n.scale = nscapture.DynamicScale{Client: a.dynClient, Discovery: a.kubeClient.Discovery()}
		}
		n.sessions = &nscapture.Sessions{Client: a.kubeClient, Namespace: a.criuFailedNamespace(), Config: n.cfg, Scale: n.scale}
		if err := n.cfg.Validate(); err != nil {
			a.log.WithError(err).Error("namespace capture: invalid configuration; function namespaces are not captured")
			return
		}
		a.nsCapture = n
	})
	return a.nsCapture
}

// owns reports whether pod is namespace capture's: a pod of a function
// namespace (one carrying a scope label). An excluded pod is owned too:
// nothing captures it, v1 neither. ok is false when the namespace's labels
// cannot be read: nothing acts on the pod then.
func (n *nsCapture) owns(ctx context.Context, pod *corev1.Pod) (owned, ok bool) {
	labels, err := n.a.namespaceLabels(ctx, pod.Namespace)
	if err != nil {
		return false, false
	}
	_, owned = n.cfg.Scope(labels)
	return owned, true
}

// waitingV1Placeholder distinguishes a running idle pod admitted for a
// v1 restore from a v2 member whose session is not yet readable. Never
// infer the admission generation from the namespace's current labels.
func waitingV1Placeholder(p *corev1.Pod) bool {
	if p.Annotations[nscapture.SessionAnnotation] != "" || p.Annotations[nscapture.SessionIDAnnotation] != "" ||
		strings.HasPrefix(p.Annotations[webhook.CRIUGroupAnnotation], nscapture.RecordKeyPrefix) ||
		!webhook.HasRestoredGate(p) || restoredConditionTrue(p) {
		return false
	}
	_, container, waiting := criuRestoreTarget(p)
	if !waiting {
		return false
	}
	for i := range p.Spec.Containers {
		c := &p.Spec.Containers[i]
		if c.Name == container && len(c.Command) > 0 && c.Command[0] == webhook.IdleBin {
			return true
		}
	}
	return false
}

// considerNamespace handles pod, a pod of this node, under namespace
// capture. It reports whether pod is namespace capture's; when it is not,
// the v1 paths handle it as before.
func (c *criuAutoRestorer) considerNamespace(ctx context.Context, pod *corev1.Pod) bool {
	n := c.a.namespaceCapture()
	if n == nil {
		return false
	}
	owned, ok := n.owns(ctx, pod)
	if !ok {
		return true // not decided: neither path acts on it until its labels read
	}
	if !owned {
		return false
	}
	if pod.DeletionTimestamp != nil {
		return true
	}
	// An idle pod admitted before this node upgraded has no v2 session.
	// Let its original restore driver apply its identity, claim and scope
	// checks. The restored mark and claim still fence duplicate attempts.
	if waitingV1Placeholder(pod) {
		return false
	}
	n.renewWorkerHold(ctx, pod)
	n.considerWorkerHoldLapse(ctx, pod)
	if n.cfg.Exclude.Excluded(pod) {
		// A platform worker pod (a Helm function's utils) is not captured,
		// but the attempt it triggers decides its hold too.
		if _, worker := n.cfg.Exclude.WorkerContainer(pod); worker {
			n.considerAttempt(ctx, pod)
		}
		return true
	}
	n.considerHold(ctx, pod)
	n.considerPlaceholder(ctx, pod)
	n.considerAttempt(ctx, pod)
	return true
}

// considerHold releases a held edge pod of this node past the hold limit:
// longer than any capture takes. The capture releases the edge it decides
// on; this covers a capture that never decides (its leader's agent gone).
// A pod admission held for a due rule recapture (stamped for the current
// RecordRule) gets no refusal then, so in edge hold mode its expiry counts
// as a transient one (countExpiredHold): otherwise, when no instance is
// decided, the recapture stays due and every scale-up waits out the hold
// limit. In worker hold mode the gate's expiry is not the capture's end
// (the workers stay held and it may still be decided), so the worker
// hold lapsing counts instead (considerWorkerHoldLapse).
func (n *nsCapture) considerHold(ctx context.Context, pod *corev1.Pod) {
	if capturehold.Held(pod) && holdExpired(pod) {
		n.c.releaseCaptureHold(ctx, pod, "HoldExpired", "held longer than any capture takes")
		if nscapture.AdmissionOf(pod.Namespace, []corev1.Pod{*pod}).HeldForRule != nscapture.RecordRule {
			return
		}
		live, err := n.workerHoldLive(ctx, pod.Namespace)
		if err != nil {
			n.a.log.WithError(err).WithField("namespace", pod.Namespace).Warn("namespace capture: cannot read whether the namespace's workers are held; its expired edge hold is not counted toward spending the rule recapture")
			return
		}
		if !live {
			n.countExpiredHold(ctx, pod, "held longer than any capture takes")
		}
	}
}

// workerHoldLive reports whether a live pod of namespace ns carries a
// worker hold not past its deadline: the namespace is in worker hold mode
// and may still be decided (an edge-mode fallback clears the worker holds).
func (n *nsCapture) workerHoldLive(ctx context.Context, ns string) (bool, error) {
	pods, err := n.a.kubeClient.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{})
	if err != nil {
		return false, err
	}
	now := time.Now()
	for i := range pods.Items {
		p := &pods.Items[i]
		if p.DeletionTimestamp != nil || nscapture.Terminal(p) {
			continue
		}
		if dl, ok := nscapture.HoldDeadline(p); ok && now.Before(dl) {
			return true, nil
		}
	}
	return false, nil
}

// considerWorkerHoldLapse counts pod's worker hold toward spending its
// record's rule recapture when it lapsed undecided (countExpiredHold):
// past nsWorkerHoldLimit, so no longer renewed, its deadline passed, and
// no decision cleared it. Each pod is counted once by this agent (lapsed);
// the record counts each namespace once.
func (n *nsCapture) considerWorkerHoldLapse(ctx context.Context, pod *corev1.Pod) {
	if _, ok := pod.Annotations[nscapture.HoldAnnotation]; !ok || time.Since(pod.CreationTimestamp.Time) <= nsWorkerHoldLimit {
		return
	}
	if dl, ok := nscapture.HoldDeadline(pod); ok && time.Now().Before(dl) {
		return
	}
	if nscapture.AdmissionOf(pod.Namespace, []corev1.Pod{*pod}).HeldForRule != nscapture.RecordRule {
		return
	}
	if _, done := n.lapsed.LoadOrStore(pod.UID, struct{}{}); done {
		return
	}
	if !n.countExpiredHold(ctx, pod, "its worker hold lapsed undecided") {
		n.lapsed.Delete(pod.UID) // tried again on the pod's next event
	}
}

// countExpiredHold counts pod's expired hold, pod stamped for the current
// RecordRule, as a transient refusal of its namespace toward spending its
// record's rule recapture (nsEngine.RefusedBeforeClaim: each namespace
// once, the spent metric and event). The record is the one admission
// read: the namespace's scope under the cluster's driver, which is
// ambiguous with several driver majors (admission holds nothing for a
// recapture then). It reports whether it is done: false to try again.
func (n *nsCapture) countExpiredHold(ctx context.Context, pod *corev1.Pod, detail string) bool {
	log := n.a.log.WithField("namespace", pod.Namespace)
	labels, err := n.a.namespaceLabels(ctx, pod.Namespace)
	if err != nil {
		log.WithError(err).Warn("namespace capture: cannot read the namespace's labels; its expired hold is not counted toward spending the rule recapture")
		return false
	}
	scope, ok := n.cfg.Scope(labels)
	drivers := n.a.clusterDriver(ctx)
	if !ok || len(drivers.Majors) > 1 {
		return true
	}
	e := &nsEngine{n: n, log: log, containers: map[string]string{}}
	r := &nscapture.Refusal{Reason: nscapture.ReasonHoldExpired, Detail: detail}
	a := nscapture.AdmissionOf(pod.Namespace, []corev1.Pod{*pod})
	if err := e.RefusedBeforeClaim(ctx, nscapture.RecordKey(scope, drivers.Major()), a, r); err != nil {
		log.WithError(err).Warn("namespace capture: cannot count an expired hold toward spending the rule recapture")
		return false
	}
	return true
}

// attemptEvery bounds how often one namespace is read for an attempt.
const (
	nsAttemptEvery   = 15 * time.Second
	nsDecidedRecheck = time.Minute
)

// considerAttempt starts an attempt to capture pod's namespace when none
// runs here and one is due. Only the leader's node's agent goes past the
// plan (Capturer.Attempt).
func (n *nsCapture) considerAttempt(ctx context.Context, pod *corev1.Pod) {
	ns := pod.Namespace
	if pod.Annotations[nscapture.SessionAnnotation] != "" {
		return // a placeholder: its namespace is being restored
	}
	if t, ok := n.next.Load(ns); ok && time.Now().Before(t.(time.Time)) {
		return
	}
	if _, busy := n.running.LoadOrStore(ns, struct{}{}); busy {
		return
	}
	go func() {
		defer n.running.Delete(ns)
		n.next.Store(ns, time.Now().Add(n.attempt(ctx, ns)))
	}()
}

// attempt runs one capture attempt of ns and returns how long to wait
// before the next.
func (n *nsCapture) attempt(ctx context.Context, ns string) time.Duration {
	log := n.a.log.WithField("namespace", ns)
	if why := n.a.driverGate(ctx); why != "" {
		return nsDecidedRecheck
	}
	eng := &nsEngine{n: n, log: log, containers: map[string]string{}}
	pods, err := n.a.kubeClient.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nsAttemptEvery
	}
	snap := nscapture.Snapshot(n.cfg.Members(pods.Items).Members)
	if d, ok := n.decided.Load(ns); ok && d.(string) == snap {
		// A replacement utils worker can still be held even though it
		// is excluded from the capture snapshot. Reconcile its hold
		// through the normal leader and record checks.
		if !slices.ContainsFunc(pods.Items, func(p corev1.Pod) bool {
			_, held := p.Annotations[nscapture.HoldAnnotation]
			return held && p.DeletionTimestamp == nil && !nscapture.Terminal(&p)
		}) {
			return nsDecidedRecheck
		}
	}
	capt := &nscapture.Capturer{Config: n.cfg, Engine: eng, Scale: n.scale, Driver: n.a.keyDriver(ctx), Node: n.a.config.NodeName, Seen: n.seenAt,
		ReadRef: n.a.readMemberRef, Registrations: n.a.memberRegistrations}
	res := capt.Attempt(ctx, ns)
	fields := logrus.Fields{"outcome": res.Outcome, "record": res.Key, "members": res.Members, "holdMode": res.HoldMode}
	if res.HoldDetail != "" {
		fields["holdFallback"] = res.HoldDetail
	}
	if len(res.LeftOut) > 0 {
		fields["leftOut"] = strings.Join(res.LeftOut, "; ")
	}
	if res.Refusal != nil {
		fields["reason"], fields["class"] = res.Refusal.Reason, res.Refusal.Class()
	}
	if res.RuleRecaptureErr != "" {
		// Not counted toward spending a due rule recapture: the next
		// refusal of a namespace held for it is.
		log.WithFields(fields).WithField("error", res.RuleRecaptureErr).Warn("namespace capture: cannot record the refusal on the record's rule recapture")
	}
	switch res.Outcome {
	case nscapture.CaptureNotApplicable, nscapture.CaptureNotLeader:
		return nsDecidedRecheck
	case nscapture.CaptureWait:
		if res.Detail != "" {
			log.WithFields(fields).WithField("detail", res.Detail).Debug("namespace capture: not yet")
		}
		if d := time.Until(res.RetryAt); d > 0 && d < nsDecidedRecheck {
			return d
		}
		return nsAttemptEvery
	case nscapture.CaptureDeferred:
		// Not decided: the namespace stays held (its worker holds renewed,
		// its edge held) and the next attempt decides again, until the
		// bound (RetryAt), past which the refusal is final.
		fields["waitUntil"] = res.RetryAt.UTC().Format(time.RFC3339)
		entry := log.WithFields(fields).WithField("detail", res.Detail)
		if last, ok := n.deferred.Swap(ns, res.Refusal.Reason); !ok || last != res.Refusal.Reason {
			entry.Info("namespace capture: not captured yet; the namespace stays held and is decided again")
		} else {
			entry.Debug("namespace capture: not captured yet; the namespace stays held and is decided again")
		}
		return nsAttemptEvery
	}
	if res.ReleaseErr != "" {
		// Decided, but a worker is still held: decide again.
		log.WithFields(fields).WithField("error", res.ReleaseErr).Warn("namespace capture: cannot release the worker holds; trying again")
		return nsAttemptEvery
	}
	n.forget(ns)
	if res.HoldMode != "" && res.Outcome != nscapture.CaptureNotApplicable {
		metrics.NamespaceCaptureHoldModes.WithLabelValues(res.HoldMode, res.Outcome).Inc()
	}
	switch res.Outcome {
	case nscapture.CaptureCaptured:
		log.WithFields(fields).WithField("detail", res.Detail).Info("namespace capture: captured; the namespace restores from it to verify it")
	default:
		log.WithFields(fields).WithField("detail", res.Detail).Warn("namespace capture: not captured; the namespace serves cold")
	}
	n.decided.Store(ns, snap)
	return nsDecidedRecheck
}

// nsEngine is nscapture.CaptureEngine over the agent.
type nsEngine struct {
	n   *nsCapture
	log *logrus.Entry
	// containers: member pod name -> the container its checkpoint is
	// taken from, chosen at the preflight.
	containers map[string]string
	// failedUnder, set by a Checkpoint that failed with its GPU members
	// on another bundle than this agent's (sameBundle false), is the
	// bundle the failure is recorded under (CommitRecord): the members'.
	failedUnder *string
	// key is the record ClaimRecord claimed; priorRacy the racy quiesce
	// refusal (nsRacyRefusalKey) the attempt before it recorded, read at
	// the claim. racyRefusal, set by a Checkpoint whose quiesce was
	// refused that way for the first time, is what CommitRecord records
	// for the next attempt to compare.
	key, priorRacy, racyRefusal string
	dispatch                    *captureDispatch
	// failedAfterStop means DeleteMembers must replace this claim after an unsuccessful dump.
	failedAfterStop bool
	// scanChurn is set by a Checkpoint that failed because a member's
	// shim answered busy for scan churn (scanChurned): CommitRecord
	// records nsScanChurnKey.
	scanChurn bool
}

// nsScanChurnKey, in a failed record's data, says the capture failed on
// scan churn (scanChurned): tried again under the same bundle within the
// attempts (criuGroupRecaptures), never a refusal. Any other outcome of
// the next attempt drops it (CommitRecord keeps only nsKeptKeys).
const nsScanChurnKey = "scanChurn"

// nsRacyRefusalKey, in record data, is the last attempt's racy quiesce
// refusal (racyQuiesceKind, under the sticky key it was found under): the
// next attempt's same refusal is stable, and the configuration's. Any
// other outcome of the next attempt drops it (CommitRecord keeps only
// nsKeptKeys).
const nsRacyRefusalKey = "racyQuiesceRefusal"

func (e *nsEngine) Read(ctx context.Context, ns string) (map[string]string, []corev1.Pod, []corev1.Service, error) {
	a := e.n.a
	labels, err := a.namespaceLabels(ctx, ns)
	if err != nil {
		return nil, nil, nil, err
	}
	pods, err := a.kubeClient.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, nil, nil, err
	}
	svcs, err := a.kubeClient.CoreV1().Services(ns).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, nil, nil, err
	}
	return labels, pods.Items, svcs.Items, nil
}

// Record data keys of a structural refusal. refusedStickies lists every
// sticky key (nsSticky) the configuration was refused under, kept across
// the claims that took a refusal over: each agent configuration (bundle,
// shim flags, build) tries a refused configuration once, so two agents of
// different keys cannot take a refusal from each other again and again
// (each refusal gives its capture attempt back, so the attempts would
// never end it).
const (
	nsRefusedStickyKey   = "refusedSticky"
	nsRefusedStickiesKey = "refusedStickies"
	nsRefusalClassKey    = "refusalClass"
)

// nsRefusedStickiesMax bounds refusedStickies: the oldest go first.
const nsRefusedStickiesMax = 16

// refusedStickies are the sticky keys record data d was refused under:
// refusedStickies and refusedSticky.
func refusedStickies(d map[string]string) []string {
	l := nscapture.SplitList(d[nsRefusedStickiesKey])
	if s := d[nsRefusedStickyKey]; s != "" && !slices.Contains(l, s) {
		l = append(l, s)
	}
	return l
}

// refusedUnder reports record data d refused under sticky key sticky.
func refusedUnder(d map[string]string, sticky string) bool {
	return sticky != "" && slices.Contains(refusedStickies(d), sticky)
}

// keepRefusedStickies sets refusedStickies of record data d to stickies
// (deduplicated, the newest nsRefusedStickiesMax).
func keepRefusedStickies(d map[string]string, stickies []string) {
	var l []string
	for _, s := range stickies {
		if s != "" && !slices.Contains(l, s) {
			l = append(l, s)
		}
	}
	if len(l) > nsRefusedStickiesMax {
		l = l[len(l)-nsRefusedStickiesMax:]
	}
	if len(l) == 0 {
		delete(d, nsRefusedStickiesKey)
		return
	}
	d[nsRefusedStickiesKey] = strings.Join(l, ",")
}

func (e *nsEngine) RecordBlocks(ctx context.Context, key, sticky string) (string, bool, error) {
	cms := e.n.a.kubeClient.CoreV1().ConfigMaps(e.n.a.criuFailedNamespace())
	cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return "", false, nil
	}
	if err != nil {
		return "", false, err
	}
	// A capture whose verify restore ended cold is failed first
	// (resolveColdVerify), whichever path ended it: else it stays
	// verifying, and its namespace is never captured again.
	if ns := cm.Data["sourceNamespace"]; cm.Data["state"] == criuGroupStateVerifying && ns != "" && e.n.resolveColdVerify(ctx, key, ns, e.log) {
		if cm, err = cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{}); err != nil {
			return "", false, err
		}
	}
	// No namespace: a v1 preflight refusal (isRefusal) is not lifted for
	// it, and groupRecaptures reads none, so it returns no error.
	return recordBlocks(cm.Data, sticky, func(d map[string]string) bool {
		again, _ := e.n.c.groupRecaptures(ctx, d, "")
		return again
	})
}

// recordBlocks is RecordBlocks over record data d: busy when another
// capture is writing it (state capturing, not yet stale: recaptures says
// it may not be taken over), which ends.
func recordBlocks(d map[string]string, sticky string, recaptures func(map[string]string) bool) (string, bool, error) {
	if d[nsRefusalClassKey] == string(nscapture.Structural) {
		if refusedUnder(d, sticky) {
			return "refused for this configuration, bundle, shim flags and agent build: " + d["reason"], false, nil
		}
		return "", false, nil // the bundle, a shim flag or the agent changed: tried again
	}
	if !recaptures(d) {
		return "the record is " + d["state"], d["state"] == criuGroupStateCapturing, nil
	}
	return "", false, nil
}

// Sticky keys a structural refusal by what decided it: the node bundle
// (the shim and its tool: what they release), the cluster's shim flags,
// and this agent's build, whose preflight read them (an unversioned
// bundle's id is a hash of its files, which an agent fix does not change).
// A change of any of them tries the configuration again.
func (e *nsEngine) Sticky(key string) string { return e.n.a.nsSticky(key) }

// nsSticky is nsEngine.Sticky: what a structural refusal of record key
// is keyed on.
func (a *Agent) nsSticky(key string) string {
	return nscapture.StickyKey(key, a.currentBundle(), map[string]string{
		"gpushareIBV": "true",
		"nixlPause":   strconv.FormatBool(a.config.Webhook.NIXLPause),
		"agent":       agentBuildID(),
	})
}

// structuralRefusalHolds reports v2 record data d of a structural refusal
// of record key that holds for this agent: found under its bundle, shim
// flags and build (nsSticky), now or at an earlier refusal of the
// configuration (refusedStickies). It returns why.
func (a *Agent) structuralRefusalHolds(key string, d map[string]string) (string, bool) {
	if d[nsRefusalClassKey] != string(nscapture.Structural) || !refusedUnder(d, a.nsSticky(key)) {
		return "", false
	}
	return d["reason"], true
}

// structuralRefusalLifted reports v2 record data d of a structural
// refusal of record key found under another bundle, shim flag or agent
// build than this agent's: what decided it changed, so a capture may take
// the record over (claimGroupRecord), even under the same node bundle,
// which criuGroupRecaptures alone would refuse.
func (a *Agent) structuralRefusalLifted(key string, d map[string]string) bool {
	_, holds := a.structuralRefusalHolds(key, d)
	return d[nsRefusalClassKey] == string(nscapture.Structural) && !holds
}

// agentBuildID identifies this agent's build: a hash of its executable,
// read once; "" when it cannot be read. A variable for tests.
var agentBuildID = sync.OnceValue(func() string {
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	f, err := os.Open(exe) //nolint:gosec // the agent's own executable
	if err != nil {
		return ""
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil)[:8])
})

// memberIPs is the set of plan's member addresses.
func memberIPs(plan *nscapture.Plan) map[string]bool {
	out := map[string]bool{}
	for _, ip := range plan.Addrs {
		out[ip] = true
	}
	return out
}

func (e *nsEngine) Preflight(ctx context.Context, plan *nscapture.Plan) *nscapture.Refusal {
	a := e.n.a
	var ranks, companions []*corev1.Pod
	companionContainers := map[string]string{}
	// The container each member's dump saves: its references are what
	// the capture reads (nscapture.Member.Container).
	defer func() {
		for i, m := range plan.Members {
			plan.Members[i].Container = e.containers[m.Pod.Name]
		}
	}()
	// A member namespace capture admitted cold (fallback-reason=ns-cold)
	// runs with the cachedir, which a dump does not carry: never dumped.
	// A v1 reason does not change namespace capture.
	for _, m := range plan.Members {
		if r := m.Pod.Annotations[webhook.FallbackReasonAnnotation]; r == webhook.FallbackNSCold {
			return &nscapture.Refusal{Reason: nscapture.ReasonPreflight,
				Detail: fmt.Sprintf("pod %s falls back to the cachedir (%s=%s)", m.Pod.Name, webhook.FallbackReasonAnnotation, r)}
		}
	}
	for _, m := range plan.Members {
		if m.GPU {
			if !a.gpushareEnabledFor(m.Pod) {
				return &nscapture.Refusal{Reason: nscapture.ReasonPreflight, Detail: "pod " + m.Pod.Name + " does not run under gpushare"}
			}
			ranks = append(ranks, m.Pod)
			e.containers[m.Pod.Name] = gpuContainer(m.Pod)
			continue
		}
		ctr, err := a.companionContainer(ctx, m.Pod, memberIPs(plan))
		if err != nil {
			if agentUnreachable(err) {
				return agentsRefusal(fmt.Errorf("pod %s: %w", m.Pod.Name, err))
			}
			return &nscapture.Refusal{Reason: nscapture.ReasonPreflight, Detail: "pod " + m.Pod.Name + ": " + err.Error()}
		}
		companions = append(companions, m.Pod)
		companionContainers[m.Pod.Name] = ctr
		e.containers[m.Pod.Name] = ctr
	}
	if err := freezeTolerated(plan.Pods(), a.config.Webhook.CaptureLivenessBudget); err != nil {
		return &nscapture.Refusal{Reason: nscapture.ReasonPreflight, Detail: err.Error()}
	}
	if err := a.agentsSettled(ctx, plan.Pods()); err != nil {
		return agentsRefusal(err)
	}
	fs := a.capturePreflight(withCaptureIntent(ctx), ranks, companions, companionContainers, e.log)
	b := blocking(fs)
	// A structural finding on any member stands whatever the others'
	// agents do: recorded for the configuration, not waited out.
	if r := preflightRefusal(b); len(b) > 0 && r.Class() == nscapture.Structural {
		return r
	}
	// A member's host checks did not run because its agent did not
	// answer: waited out, never a capture without them.
	for _, f := range fs {
		if f.agentUnreachable {
			return agentsRefusal(fmt.Errorf("%s: %s", f.Pod, f.Detail))
		}
	}
	if len(b) == 0 {
		return nil
	}
	return preflightRefusal(b)
}

// agentsRefusal is the refusal for node agents not settled for a capture
// (agentsSettled), or one that does not answer (agentUnreachable): it
// clears on its own, a rollout ending, and is waited out with the
// namespace held (nscapture.Waits).
func agentsRefusal(err error) *nscapture.Refusal {
	return &nscapture.Refusal{Reason: nscapture.ReasonAgentsUnsettled, Detail: err.Error()}
}

// preflightRefusal classes blocking preflight findings: RDMA device files
// a process holds outside the shim's (the preflight tells those by the
// device files, not by the libraries mapped) are a transport the shim does
// not release, structural; anything else may clear, transient.
func preflightRefusal(b []PreflightFinding) *nscapture.Refusal {
	reason := nscapture.ReasonPreflight
	var why []string
	for _, f := range b {
		if f.Check == "rdma" {
			reason = nscapture.ReasonTransport
		}
		why = append(why, f.Pod+": "+f.Check+": "+f.Detail)
	}
	return &nscapture.Refusal{Reason: reason, Detail: strings.Join(why, "; ")}
}

func (e *nsEngine) InboundConns(ctx context.Context, p *corev1.Pod) ([]nscapture.Conn, error) {
	base, err := e.n.a.peerAgentURL(ctx, p.Spec.NodeName)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, peersTimeout)
	defer cancel()
	u := fmt.Sprintf("%s/v1/pods/%s/%s/inbound", base, url.PathEscape(p.Namespace), url.PathEscape(p.Name))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := fabricHTTPClient.Do(req)
	if err != nil {
		if agentUnreachable(err) {
			return nil, fmt.Errorf("%w: %w", nscapture.ErrAgentUnreachable, err)
		}
		return nil, err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if resp.StatusCode != http.StatusOK {
		return nil, peerBodyFailure(ctx, "inbound", resp.StatusCode, b)
	}
	var out []nscapture.Conn
	if err := json.Unmarshal(b, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func (e *nsEngine) ClaimRecord(ctx context.Context, key string, plan *nscapture.Plan) (bool, string, error) {
	c := e.n.c
	rec, err := c.claimCapture(ctx, key, e.n.a.keyDriver(ctx), plan.Pods())
	if err != nil || rec == nil {
		return false, "", err
	}
	claim := rec.Data[nsClaimKey]
	// Read as v2 from the claim on: a v1 reader refuses it.
	marked := false
	err = c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		marked = false
		if d[nsClaimKey] != claim || d["state"] != criuGroupStateCapturing {
			return false
		}
		d[nscapture.SchemaVersionKey] = nscapture.SchemaVersion
		delete(d, nsRefusalClassKey)
		delete(d, nsRefusedStickyKey)
		marked = true
		return true
	})
	if err != nil {
		// Claimed but unmarked: ended now, not left capturing (and
		// blocking the configuration) until it is stale.
		e.EndCapture(context.WithoutCancel(ctx), key, claim, "the capture could not mark its record: "+err.Error())
		return false, "", err
	}
	if !marked {
		return false, "", nil // another capture took the record between the writes
	}
	e.key, e.priorRacy = key, rec.Data[nsRacyRefusalKey]
	e.dispatch = dispatchOf(key, rec)
	return true, claim, nil
}

// nsCaptureTimeout bounds a namespace's group checkpoint, as v1's.
var nsCaptureTimeout = criuGroupCaptureTimeout

func (e *nsEngine) Checkpoint(ctx context.Context, plan *nscapture.Plan) (results []nscapture.MemberResult, stopped bool, err error) {
	defer func() { e.failedAfterStop = stopped && err != nil }()
	a := e.n.a
	capture := time.Now().UTC().Format("20060102T150405.000000000")
	reqs := make([]CheckpointRequest, len(plan.Members))
	for i, m := range plan.Members {
		if m.Pod.UID == "" {
			return nil, false, errSourcePodChanged
		}
		reqs[i] = CheckpointRequest{Namespace: m.Pod.Namespace, PodName: m.Pod.Name, SourcePodUID: string(m.Pod.UID), ContainerName: e.containers[m.Pod.Name],
			CaptureID: capture, Companion: !m.GPU, KeepPeers: plan.Addrs}
	}
	cctx, cancel := context.WithTimeout(ctx, nsCaptureTimeout)
	defer cancel()
	res, err := a.groupCheckpoint(cctx, GroupCheckpointRequest{Members: reqs, minMembers: 1, dispatch: e.dispatch}, e.log)
	stopped = res != nil && res.Fabric.Went
	if err != nil {
		// A quiesce the shim refused by name, before anything stopped:
		// a structural refusal of the configuration, not a failed
		// capture (ns_quiesce_refusal.go).
		if b, ok := membersBundle(plan, a.currentBundle()); !ok {
			e.failedUnder = &b
		}
		if res != nil && !stopped && sameBundle(plan, a.currentBundle()) {
			if r := quiesceRefusal(res.Members); r != nil {
				if kind := racyQuiesceKind(r); kind != "" {
					// A count a scan took at one moment: the
					// configuration's only when the attempt before
					// refused the same way, under the same bundle, shim
					// flags and build.
					sig := e.Sticky(e.key) + "|" + kind
					if sig != e.priorRacy {
						e.racyRefusal = sig
						e.log.WithError(err).WithField("reason", r.Error()).Warn("namespace capture: a member's quiesce was refused for RDMA a scan counted; a count of one moment, so a failed capture, tried again: the configuration is refused only if the next attempt refuses the same way")
						return nil, false, fmt.Errorf("%s (the first such refusal in a row: a scan's count may be of one moment, so it is not yet the configuration's)", r.Error())
					}
				}
				e.log.WithError(err).WithField("reason", r.Error()).Warn("namespace capture: a member's quiesce was refused by name for what its code holds; the configuration is refused until nvsnap or the function version changes")
				return nil, false, r
			}
			if scanChurned(res.Members) {
				e.scanChurn = true
				e.log.WithError(err).Warn("namespace capture: a member's shim was busy, NCCL's RDMA files changing through every scan; a failed capture, tried again under this bundle while attempts remain")
			}
		}
		return nil, stopped, err
	}
	if len(res.Members) != len(plan.Members) {
		return nil, stopped, fmt.Errorf("%d checkpoints for %d members", len(res.Members), len(plan.Members))
	}
	// No volume is taken for unused on restore: a dump shows only the
	// files open at that instant, not the ones a worker opens later from
	// a volume it mounts. Its placeholders run every init that writes a
	// volume a container reads.
	out := make([]nscapture.MemberResult, len(res.Members))
	for i, m := range res.Members {
		if m.Result == nil || m.Result.CheckpointID == "" {
			return nil, stopped, fmt.Errorf("member %s/%s returned no checkpoint", m.Namespace, m.PodName)
		}
		// The container the dump saved: what its namespace dependence is
		// read from (nscapture.NamespaceDependence). One not known ("")
		// is taken as depending on it.
		dumped := m.Result.ContainerName
		if dumped == "" {
			dumped = reqs[i].ContainerName
		}
		// HostNames: what a restore elsewhere points at the new pods
		// (nscapture.DecideNamespace); an agent that does not report them
		// leaves a multi-pod Grove gang bound to its namespace.
		out[i] = nscapture.MemberResult{CheckpointID: m.Result.CheckpointID, Container: dumped,
			Bundle: webhook.PodBundleID(plan.Members[i].Pod), HostNames: m.Result.HostNames}
	}
	return out, stopped, nil
}

// sameBundle reports every GPU member of plan mounting bundle, the node
// bundle the capturing agent runs ("" for none: never). A quiesce refusal
// is the shim's in the bundle a pod mounted at admission, and a
// structural refusal is keyed on the agent's (nsSticky): one from a
// member of another bundle (admitted before an agent rollout) would be
// keyed on a bundle whose shim never answered, which a fix in it would
// then never be tried under. Such a refusal stays a failed capture.
func sameBundle(plan *nscapture.Plan, bundle string) bool {
	if bundle == "" {
		return false
	}
	for _, m := range plan.Members {
		if m.GPU && webhook.PodBundleID(m.Pod) != bundle {
			return false
		}
	}
	return true
}

// membersBundle is the bundle a failure of plan's GPU members is the
// shim's of: bundle, ok true, when every one mounts this agent's bundle
// (sameBundle); else the first other bundle a GPU member mounts ("" for
// none, or for an agent with no bundle), ok false. A failure recorded
// under it lets this agent's bundle be tried (criuGroupRecaptures
// recaptures a failure of another bundle while attempts remain).
func membersBundle(plan *nscapture.Plan, bundle string) (string, bool) {
	if sameBundle(plan, bundle) {
		return bundle, true
	}
	for _, m := range plan.Members {
		if b := webhook.PodBundleID(m.Pod); m.GPU && (b != bundle || bundle == "") {
			return b, false
		}
	}
	return "", false
}

// nsKeptKeys are the record keys a commit keeps from the claim: the
// attempts (captures, and those abandoned, which do not spend one) among
// them.
var nsKeptKeys = []string{"captures", groupAbandonedCapturesKey, "startedAt", nsClaimKey, "source", groupAgentBundleKey, recordDriverKey, "previousReason", nscapture.RuleRecaptureKey, nsRefusedStickiesKey, boundRecapturesKey}

func (e *nsEngine) CommitRecord(ctx context.Context, key, claim string, rec nscapture.Record, failure *nscapture.Refusal) (bool, error) {
	written := false
	gpushare := false
	for i, g := range rec.GPU {
		gpushare = gpushare || (g && i < len(rec.Checkpoints))
	}
	rec.GPUShare = gpushare
	err := e.n.c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		written = false
		if d["state"] != criuGroupStateCapturing || d[nsClaimKey] != claim {
			return false // another capture took the record over
		}
		kept := map[string]string{}
		for _, k := range nsKeptKeys {
			if v, ok := d[k]; ok {
				kept[k] = v
			}
		}
		for k := range d {
			delete(d, k)
		}
		for k, v := range kept {
			d[k] = v
		}
		rec.Encode(d)
		if failure != nil {
			d["state"] = criuGroupStateFailed
			setFailure(d, "reason", nsRefusalReason(failure))
			// A stopped failure commits before DeleteMembers. Preserve its
			// exact claim and original UIDs across that crash window.
			if e.failedAfterStop && e.dispatch != nil && e.dispatch.Claim == claim {
				d[captureCleanupKey], d[captureMembersKey] = claim, e.dispatch.members
			}
		}
		if failure != nil && e.racyRefusal != "" {
			d[nsRacyRefusalKey] = e.racyRefusal
		}
		if failure != nil && failure.Class() != nscapture.Structural && e.scanChurn {
			d[nsScanChurnKey] = "true"
		}
		if failure != nil && failure.Class() != nscapture.Structural && e.failedUnder != nil {
			// The members' shim failed, not this agent bundle's: recorded
			// under theirs, so the next instance, admitted under this
			// bundle, tries it (membersBundle).
			d[groupAgentBundleKey] = *e.failedUnder
		}
		if failure != nil && failure.Class() == nscapture.Structural {
			// A refusal for the configuration found after the claim (a
			// quiesce refused by name): sticky as one found before it
			// (RecordRefusal), and the attempt the claim counted is
			// given back, since nothing was frozen past the vote.
			sticky := e.Sticky(key)
			d[nsRefusalClassKey], d[nsRefusedStickyKey] = string(failure.Class()), sticky
			keepRefusedStickies(d, append(refusedStickies(d), sticky))
			if n, _ := strconv.Atoi(d["captures"]); n > 0 {
				d["captures"] = strconv.Itoa(n - 1)
			}
		}
		written = true
		return true
	})
	if failure != nil && failure.Class() == nscapture.Structural {
		if err != nil {
			// Kept for the recovery sweep to write again as the refusal
			// (retryRefusals): left capturing, the claim would go stale
			// and the configuration be captured again as an ordinary
			// attempt, freezing its next instance for a known refusal.
			e.n.c.pendingRefusals.Store(key, func(ctx context.Context) error {
				if _, err := e.CommitRecord(ctx, key, claim, rec, failure); err != nil && !apierrors.IsNotFound(err) {
					return err
				}
				e.n.c.pendingRefusals.Delete(key) // written, taken over, or the record is gone
				return nil
			})
		} else {
			e.n.c.pendingRefusals.Delete(key)
		}
	}
	return written, err
}

// retryRefusals writes again each structural refusal whose commit failed
// (nsEngine.CommitRecord), until it is written or its claim was taken
// over. One kept only in this agent's memory is lost with the agent: its
// claim then goes stale and is captured again.
func (c *criuAutoRestorer) retryRefusals(ctx context.Context) {
	c.pendingRefusals.Range(func(k, v any) bool {
		if err := v.(func(context.Context) error)(ctx); err != nil {
			c.a.log.WithError(err).WithField("record", k).Warn("namespace capture: cannot write a structural refusal; trying on the next sweep")
		}
		return true
	})
}

// verifyOrphanAfter is how long after its claim a capture being verified
// may have no session of its own: past the time a capture can still be
// committing (criuGroupCaptureTimeout), as a stale claim is.
const verifyOrphanAfter = criuGroupCaptureTimeout + 10*time.Minute

// nsClaimKey is the record key naming its current claim: a fresh ID each
// time it is claimed (claimGroupRecord). A capture's writes, and the
// restore session it opens (Sessions.Reset), carry it, so nothing done
// for one claim is read as another's: a claim's startedAt is only to the
// second, and a session's creation time says nothing of which claim it
// was opened for.
const nsClaimKey = "claim"

// ownSession reports whether sess is the restore session opened for
// record d's current claim of key.
func ownSession(d map[string]string, key string, sess *nscapture.Session) bool {
	return sess != nil && sess.Record == key && sess.Claim != "" && sess.Claim == d[nsClaimKey]
}

// verifyOrphaned says why v2 record d of key, a capture being verified in
// its own namespace, can no longer be verified, given its namespace's
// session sess (nil: none) and why that session is past its wait
// (Sessions.ExpiredWhy, "" when it is not): "" when it still can. A
// failed write, or an agent stopped between two writes, leaves one:
// published verifying with no session opened (none, or an older
// capture's); its session pending or restoring past its wait with no
// pods recorded (the members ran on, or the restore's writes were lost;
// nothing admitted drives it); restored, not completed, past its wait; or
// completed with its pods unrecorded (verification reads only those; the
// driver records them before it completes the session, so only a record
// rewritten since leaves this). A restored session not yet completed, within
// its wait, is still being completed: its pods are recorded first.
func verifyOrphaned(d map[string]string, key string, sess *nscapture.Session, expired string, now time.Time) string {
	if d[nscapture.SchemaVersionKey] != nscapture.SchemaVersion || d["state"] != criuGroupStateVerifying || d["sourceNamespace"] == "" {
		return ""
	}
	started, err := time.Parse(time.RFC3339, d["startedAt"])
	if err != nil || now.Sub(started) <= verifyOrphanAfter {
		return ""
	}
	switch {
	case sess == nil:
		return "its namespace has no restore session"
	case !ownSession(d, key, sess):
		return "its namespace's restore session is another capture's"
	case d[groupRestoredPodsKey] != "":
		return ""
	case sess.State == nscapture.SessionRestored && !sess.CompletedAt.IsZero():
		return "its verify restore's pods were not recorded"
	case expired != "":
		return "its restore session is " + sess.State + " past its wait: " + expired
	}
	return ""
}

// resolveOrphanedVerify ends record key, read as d, when nothing can
// verify it (verifyOrphaned): restore-failed, so the configuration is
// captured again while attempts remain, rather than left verifying and
// refusing its other namespaces until its own ends.
func (n *nsCapture) resolveOrphanedVerify(ctx context.Context, key string, d map[string]string, now time.Time, log *logrus.Entry) {
	ctx = context.WithoutCancel(ctx)
	sess, err := n.sessions.Get(ctx, d["sourceNamespace"])
	if err != nil {
		return
	}
	if sess != nil && sess.State == nscapture.SessionCold && ownSession(d, key, sess) {
		// Its own verify restore ended cold (or the sweep flipped its
		// expired session cold, or opened it cold, and the record write
		// failed): failed as such, each sweep until written. Another
		// claim's cold session is not its own: that is the orphan case
		// below.
		n.resolveColdVerify(ctx, key, d["sourceNamespace"], log)
		return
	}
	expired := ""
	if sess != nil {
		expired = n.sessions.ExpiredWhy(sess)
	}
	if verifyOrphaned(d, key, sess, expired, now) == "" {
		return
	}
	if expired != "" && ownSession(d, key, sess) && d[groupRestoredPodsKey] == "" &&
		(sess.State == nscapture.SessionPending || sess.State == nscapture.SessionRestoring) {
		// Its own session expired: fenced on the session as it is at the
		// write (a driver may have renewed it, or begun its restore, since
		// the read). Flipped cold, the capture fails as any whose verify
		// restore ended cold (resolveColdVerify).
		why, err := n.sessions.FlipColdIfExpired(ctx, d["sourceNamespace"], key, d[nsClaimKey])
		if err != nil {
			log.WithError(err).WithField("record", key).Warn("namespace restore: cannot end the expired restore session of a capture being verified; trying on the next sweep")
			return
		}
		if why != "" {
			n.resolveColdVerify(ctx, key, d["sourceNamespace"], log)
		}
		return
	}
	if sess == nil {
		// No session at the lookup: fenced on the session's creation. A
		// cold one opened for the claim read fails that claim as any
		// whose verify restore ended cold; one admission or the capture
		// opened since keeps it. The session is the read claim's alone:
		// if the record was claimed again since the read (or the create
		// landed with its reply lost, and a later sweep finds it), it
		// decides nothing for the newer claim (ownSession), whose own
		// Reset replaces it.
		ns := d["sourceNamespace"]
		created, err := n.sessions.CreateCold(ctx, ns, key, d[nsClaimKey], "nothing can verify the capture: "+verifyOrphaned(d, key, nil, "", now))
		if err != nil {
			log.WithError(err).WithField("record", key).Warn("namespace restore: cannot end a capture nothing can verify; trying on the next sweep")
			return
		}
		if created {
			n.resolveColdVerify(ctx, key, ns, log)
		}
		return
	}
	var why string
	if err := n.c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		// The session read again with the record: decided on both as
		// they are at the write, not on the sweep's first look.
		why = ""
		fresh, err := n.sessions.Get(ctx, d["sourceNamespace"])
		if err != nil || fresh == nil {
			return false // gone since: the next sweep fences its absence
		}
		if ownSession(d, key, fresh) && fresh.State != nscapture.SessionRestored {
			return false // its own session now: the fenced paths above decide, next sweep
		}
		why = verifyOrphaned(d, key, fresh, n.sessions.ExpiredWhy(fresh), now)
		return why != "" && endCapture(d, d[nsClaimKey], report.Join(codeRestoreFailed.Safe(), report.Msg("nothing can verify the capture")))
	}); err != nil {
		if !apierrors.IsNotFound(err) {
			log.WithError(err).WithField("record", key).Warn("namespace restore: cannot end a capture nothing can verify; trying on the next sweep")
		}
		return
	}
	if why != "" {
		log.WithFields(logrus.Fields{"record": key, "reason": why}).Warn("namespace restore: nothing can verify the capture; it failed, and a later warm instance captures again while attempts remain")
	}
}

func (e *nsEngine) EndCapture(ctx context.Context, key, claim, why string) {
	// The engine's explanation can include an API error. Keep only
	// which step failed on the record.
	step := report.Msg("the capture could not be restored")
	switch {
	case strings.HasPrefix(why, "the capture could not mark its record:"):
		step = report.Msg("the capture could not mark its record")
	case strings.HasPrefix(why, "the capture could not be recorded:"):
		step = report.Msg("the capture could not be recorded")
	case strings.HasPrefix(why, "the capture could not open the restore session:"):
		step = report.Msg("the capture could not open the restore session")
	}
	err := e.n.c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		return endCapture(d, claim, report.Join(codeRestoreFailed.Safe(), step))
	})
	if err != nil && !apierrors.IsNotFound(err) {
		e.log.WithError(err).WithField("record", key).Error("namespace capture: cannot end a capture that will not be restored; its record may block later captures")
	}
}

// endCapture ends record d restore-failed with why when it is still the
// capture of claim claim and capturing or verifying. A record of another
// claim is left as it is.
func endCapture(d map[string]string, claim string, why report.Safe) bool {
	if d[nsClaimKey] != claim || (d["state"] != criuGroupStateCapturing && d["state"] != criuGroupStateVerifying) {
		return false
	}
	d["state"] = criuGroupStateRestoreFailed
	setFailure(d, "reason", why)
	return true
}

// A refusal names a reason from nscapture. Its detail can include
// workload, API and peer text and must not go on the group record.
func nsRefusalReason(r *nscapture.Refusal) report.Safe {
	return report.Join(codeCaptureFailed.Safe(), report.KV("refusal", report.Name(r.Reason)))
}

func (e *nsEngine) RecordRefusal(ctx context.Context, key, sticky string, r *nscapture.Refusal) error {
	cms := e.n.a.kubeClient.CoreV1().ConfigMaps(e.n.a.criuFailedNamespace())
	data := map[string]string{nscapture.SchemaVersionKey: nscapture.SchemaVersion, "state": criuGroupStateFailed,
		nsRefusalClassKey: string(r.Class()), nsRefusedStickyKey: sticky,
		nsRefusedStickiesKey: sticky, "startedAt": time.Now().UTC().Format(time.RFC3339)}
	setFailure(data, "reason", nsRefusalReason(r))
	_, err := cms.Create(ctx, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key),
		Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}}, Data: data}, metav1.CreateOptions{})
	if !apierrors.IsAlreadyExists(err) {
		return err
	}
	return e.n.c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		if d["state"] != criuGroupStateFailed {
			return false // a capture or a usable record: not a refusal's to overwrite
		}
		was := refusedStickies(d)
		for k, v := range data {
			d[k] = v
		}
		keepRefusedStickies(d, append(was, sticky))
		return true
	})
}

// RefusedBeforeClaim spends, or counts toward spending, the rule
// recapture of record key when it is due and admission held namespace a
// for it (its pods stamped nscapture.HeldForRuleAnnotation;
// nscapture.SpendRuleRecapture): otherwise every new namespace of
// the configuration is held at admission for a capture that is refused
// each time. Spent, the configuration is cold (its older-rule capture
// restores nowhere) until its record is retired: said by a warning, an
// event on the held pod and nvsnap_namespace_capture_rule_recapture_spent_total.
func (e *nsEngine) RefusedBeforeClaim(ctx context.Context, key string, a nscapture.NamespaceAdmission, r *nscapture.Refusal) error {
	spent := false
	err := e.n.c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		due := nscapture.RuleRecaptureDue(d)
		changed := nscapture.SpendRuleRecapture(d, a, &nscapture.Refusal{Reason: r.Reason})
		spent = due && !nscapture.RuleRecaptureDue(d)
		return changed
	})
	if apierrors.IsNotFound(err) {
		return nil
	}
	if err == nil && spent {
		metrics.CountRuleRecaptureSpent(string(r.Class()))
		e.log.WithFields(logrus.Fields{"record": key, "rule": nscapture.RecordRule, "heldNamespace": a.Namespace, "reason": r.Error(), "class": r.Class()}).
			Warn("namespace capture: the recapture for the current rule was refused in namespaces admission held for it; it is spent, and the configuration's older-rule capture is served (it restores nowhere: cold until the record is retired) instead of holding new namespaces")
		e.n.a.podEvent(a.Pod, true, eventRuleRecaptureSpent,
			report.Msg("nvsnap: recapture for the current rule was refused. New instances start cold until the capture record is retired."))
	}
	return err
}

func (e *nsEngine) ServiceAddrs(ctx context.Context, plan *nscapture.Plan) string {
	return e.n.a.instanceServiceAliases(ctx, plan.Pods())
}

func (e *nsEngine) ResetSession(ctx context.Context, ns, key, claim string) error {
	return e.n.sessions.Reset(ctx, ns, key, claim)
}

func (e *nsEngine) DeleteMembers(ctx context.Context, d nscapture.Deletion, pods []*corev1.Pod) {
	if len(pods) > 0 {
		e.n.membersDeleted(ctx, pods[0].Namespace, d, e.log)
	}
	recoverable := e.failedAfterStop && e.dispatch != nil && d.Record == e.dispatch.Key
	done := true
	for _, p := range pods {
		var err error
		if recoverable {
			err = e.n.a.replaceCaptureMember(ctx, p.Namespace, captureMember{Name: p.Name, UID: p.UID})
		} else {
			err = e.n.a.deletePodRetrying(ctx, p.Namespace, p.Name, p.UID)
		}
		if err != nil {
			done = false
			e.log.WithError(err).WithField("pod", p.Name).Error("namespace capture: cannot delete a member's pod")
		}
	}
	if done && recoverable {
		if err := e.n.c.clearCaptureCleanup(ctx, e.dispatch); err != nil {
			e.log.WithError(err).Warn("namespace capture: cannot clear the recovery marker")
		}
	}
}

// membersDeleted records on namespace ns's session that nvsnap deletes
// members of it next (Sessions.MembersDeleted): a namespace with no
// session gets a cold one, so the replacements start cold. A failure is
// logged: the deletion goes on.
func (n *nsCapture) membersDeleted(ctx context.Context, ns string, d nscapture.Deletion, log *logrus.Entry) {
	if err := n.sessions.MembersDeleted(context.WithoutCancel(ctx), ns, d); err != nil {
		log.WithError(err).WithField("namespace", ns).Warn("namespace capture: cannot record the members' deletion on the namespace's session")
	}
}

func (e *nsEngine) ReleaseEdge(ctx context.Context, edge []*corev1.Pod, reason, message string) {
	for _, p := range edge {
		for attempt := 0; attempt < 3; attempt++ {
			cur, err := e.n.a.kubeClient.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{})
			if err != nil || cur.UID != p.UID || !capturehold.Held(cur) {
				break
			}
			if c := capturehold.Get(cur); c != nil && c.Status == corev1.ConditionFalse && c.Reason == capturehold.CapturingReason {
				// Being captured (by this node's attempt or another's): it
				// would serve frozen. Its capture unmarks it first.
				e.log.WithField("pod", p.Name).Info("namespace capture: edge pod marked as being captured; not released")
				break
			}
			// Bound to the read (resourceVersion): a mark set since fails it.
			if err := e.n.a.patchCaptureHold(ctx, cur, corev1.ConditionTrue, reason, message); err == nil {
				e.log.WithFields(logrus.Fields{"pod": p.Name, "reason": reason}).Info("namespace capture: edge pod released into service")
				break
			}
		}
	}
}

// MarkCapturing marks the held edge pods as being captured
// (holdForCapture): their hold then lasts the capture's timeout from now.
func (e *nsEngine) MarkCapturing(ctx context.Context, edge []*corev1.Pod) (string, error) {
	// The hold starts feed v1's captured-hold metric
	// (nvsnap_capture_hold_seconds); namespace captures do not report it yet.
	if serving, _, err := e.n.c.holdForCapture(ctx, edge, e.log); serving != "" || err != nil {
		return serving, err
	}
	return e.ungatedServing(ctx, edge)
}

// ungatedServing names an edge pod that admission did not gate (no
// capture-hold readiness gate) and that is Ready: it serves, and nothing
// holds it. Admission decides the gate, possibly on another agent (an
// agent of another build during a rollout, or one that read the record
// as a capture); the capture does not trust that decision but checks it.
// The capturer refuses an edge hold over a serving edge pod
// (ReasonEdgeNotHeld), so a namespace that serves is never frozen. A pod
// that cannot be read counts as serving.
func (e *nsEngine) ungatedServing(ctx context.Context, edge []*corev1.Pod) (string, error) {
	for _, m := range edge {
		if capturehold.HasGate(m) {
			continue
		}
		cur, err := e.n.a.kubeClient.CoreV1().Pods(m.Namespace).Get(ctx, m.Name, metav1.GetOptions{})
		if err != nil {
			return m.Name, nil
		}
		for _, c := range cur.Status.Conditions {
			if c.Type == corev1.PodReady && c.Status == corev1.ConditionTrue {
				return m.Name, nil
			}
		}
	}
	return "", nil
}

// UnmarkCapturing removes the mark of a capture that did not start.
func (e *nsEngine) UnmarkCapturing(ctx context.Context, edge []*corev1.Pod) {
	e.n.c.unholdForCapture(ctx, edge, e.log)
}

// placeholderDeleted records, before pod is deleted, the deletion of a
// namespace restore session's placeholder (nscapture.SessionAnnotation)
// on its namespace's session, whatever path deletes it
// (Sessions.MembersDeleted). Any other pod is left as it is.
func (a *Agent) placeholderDeleted(ctx context.Context, pod *corev1.Pod, why string, log *logrus.Entry) {
	key := pod.Annotations[nscapture.SessionAnnotation]
	if key == "" {
		return
	}
	if n := a.namespaceCapture(); n != nil {
		n.membersDeleted(ctx, pod.Namespace, nscapture.Deletion{Record: key, Why: why}, log)
	}
}

// considerPlaceholder acts on pod, a placeholder of a namespace's restore
// session: deleted when its session went cold or is not the namespace's
// session (its replacement starts cold), and the namespace's restore
// driven from here while the session is pending, restoring, or restored
// and not yet completed. Every placeholder's agent drives, whatever its
// slot: a slot whose placeholder never comes (unschedulable) or an agent
// that restarted mid-restore leaves the others to decide, within the
// session's bounds (nscapture.Sessions.ExpiredWhy). A placeholder marked
// restored is acted on only for its own session (nscapture.OfSession):
// deleted when that session ended cold, and driven while it is restored
// and not completed (a driver that stopped between the marks and the
// completion); one of any other session is left serving.
func (n *nsCapture) considerPlaceholder(ctx context.Context, pod *corev1.Pod) {
	key := pod.Annotations[nscapture.SessionAnnotation]
	if key == "" {
		return
	}
	sess, err := n.sessions.Get(ctx, pod.Namespace)
	if err != nil {
		return
	}
	log := n.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "record": key})
	ours := sess != nil && nscapture.OfSession(pod, key, nscapture.SessionID(sess))
	uncompleted := ours && sess.State == nscapture.SessionRestored && sess.CompletedAt.IsZero()
	// A route can land before the restored mark. Remove this UID's
	// routes before every delete of an owned cold placeholder, even
	// when a previous attempt failed to delete the pod.
	unregisterCold := func() {
		if err := n.a.deleteRegistrationsOf(ctx, []*corev1.Pod{pod}); err != nil {
			log.WithError(err).Warn("namespace restore: cannot remove a cold placeholder's registrations, will retry with its deletion")
		}
	}
	if pod.Annotations[webhook.CRIURestoredAnnotation] != "" {
		if ours && sess.State == nscapture.SessionCold {
			n.resolveColdVerify(ctx, key, pod.Namespace, log)
			n.membersDeleted(ctx, pod.Namespace, nscapture.Deletion{Record: key, Session: nscapture.SessionID(sess)}, logrus.NewEntry(n.a.log))
			unregisterCold()
			if err := n.a.deletePodRetrying(context.WithoutCancel(ctx), pod.Namespace, pod.Name, pod.UID); err == nil {
				log.Info("namespace restore: the session of this restored pod ended cold before it was completed; deleting it, its replacement starts cold")
			}
			return
		}
		if !uncompleted {
			return
		}
	} else {
		if sess != nil && sess.Record == key && sess.State == nscapture.SessionCold {
			n.resolveColdVerify(ctx, key, pod.Namespace, log)
		}
		if !ours || sess.State == nscapture.SessionCold {
			// Recorded only on the placeholder's own session, never on
			// one opened since (Deletion.Session).
			n.membersDeleted(ctx, pod.Namespace, nscapture.Deletion{Record: key, Session: pod.Annotations[nscapture.SessionIDAnnotation],
				Why: "a placeholder of record " + key + " was found with no restore session for it"}, logrus.NewEntry(n.a.log))
			if ours {
				unregisterCold()
			}
			if err := n.a.deletePodRetrying(context.WithoutCancel(ctx), pod.Namespace, pod.Name, pod.UID); err == nil {
				log.Info("namespace restore: the session is cold, or not this placeholder's; deleting the placeholder, whose replacement starts cold")
			}
			return
		}
		if sess.State != nscapture.SessionPending && sess.State != nscapture.SessionRestoring && !uncompleted {
			return
		}
	}
	// Driven from as soon as a placeholder is on this node, not once it
	// runs: the driver watches every placeholder advance, ends a wait that
	// no longer advances, and says what it waits on. One driver per
	// session on this agent.
	if pod.Spec.NodeName == "" || (n.a.config.NodeName != "" && pod.Spec.NodeName != n.a.config.NodeName) {
		return
	}
	id := pod.Namespace + "/" + key + "/" + sess.CreatedAt.UTC().Format(time.RFC3339Nano)
	if _, busy := n.driving.LoadOrStore(id, struct{}{}); busy {
		return
	}
	go func() {
		defer n.driving.Delete(id)
		n.drive(ctx, pod, key)
	}()
}

// readMemberRef reads ConfigMap name of namespace ns for a namespace
// capture (nscapture.Capturer.ReadRef): its content, and when it was last
// written (its newest managedFields time, else its creation; managedFields
// can be stripped, and then an edit is not seen). A timeout, throttling or
// a server error is nscapture.ErrRefTransient; anything else (Forbidden)
// leaves the reference unknown. Secrets are never read: the agent has no
// access to them.
func (a *Agent) readMemberRef(ctx context.Context, ns, name string) (nscapture.Ref, error) {
	cm, err := a.kubeClient.CoreV1().ConfigMaps(ns).Get(ctx, name, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return nscapture.Ref{}, nil
	}
	if err != nil {
		if transientAPIError(err) || ctx.Err() != nil {
			return nscapture.Ref{}, fmt.Errorf("%w: %w", nscapture.ErrRefTransient, err)
		}
		return nscapture.Ref{}, err
	}
	d := map[string]string{}
	for k, v := range cm.Data {
		d[k] = v
	}
	for k, v := range cm.BinaryData {
		d[k] = string(v)
	}
	changed := cm.CreationTimestamp.Time
	for _, f := range cm.ManagedFields {
		if f.Time != nil && f.Time.After(changed) {
			changed = f.Time.Time
		}
	}
	return nscapture.Ref{Data: d, Found: true, Changed: changed}, nil
}

// transientAPIError reports an API error that may clear on its own: a
// timeout, throttling, or a server error.
func transientAPIError(err error) bool {
	return apierrors.IsTimeout(err) || apierrors.IsServerTimeout(err) || apierrors.IsTooManyRequests(err) ||
		apierrors.IsInternalError(err) || apierrors.IsServiceUnavailable(err) || apierrors.IsUnexpectedServerError(err) ||
		errors.Is(err, context.DeadlineExceeded)
}

// nsRegistrationsDeadline bounds the list of a namespace's
// DynamoWorkerMetadata a capture keeps its workers' registrations from,
// as nscapture.Capturer.RefDeadline bounds its reference reads.
var nsRegistrationsDeadline = 10 * time.Second

// memberRegistrations reads, for a namespace capture and before anything
// is held or claimed, the Kubernetes registration of every GPU member
// that registers through Kubernetes (kubeDiscoveryRank), by member: a
// restore writes it again for the member's placeholder, the verify
// restore included, since the restored worker keeps its instance and
// does not register again. A member that can never have one kept
// (registrations past kubeRegistrationBudget) is a structural refusal: any
// restore of it would be unroutable. One that cannot be read now (the
// list failed, it has not registered yet) is transient.
func (a *Agent) memberRegistrations(ctx context.Context, plan *nscapture.Plan) ([]string, *nscapture.Refusal) {
	out := make([]string, len(plan.Members))
	var ranks []int
	for i, m := range plan.Members {
		if !m.GPU || !kubeDiscoveryRank(m.Pod) {
			continue
		}
		ranks = append(ranks, i)
	}
	if len(ranks) == 0 {
		return out, nil
	}
	if a.dynClient == nil {
		return nil, &nscapture.Refusal{Reason: nscapture.ReasonMemberChanged, Detail: "no client for custom resources to read the members' Kubernetes registrations"}
	}
	// One list for the namespace, within nsRegistrationsDeadline: the
	// edge is not held yet, but the attempt must not hang on the API.
	lctx, cancel := context.WithTimeout(ctx, nsRegistrationsDeadline)
	defer cancel()
	list, err := a.dynClient.Resource(dynamoWorkerMetadata).Namespace(plan.Namespace).List(lctx, metav1.ListOptions{})
	if err == nil && lctx.Err() != nil {
		err = fmt.Errorf("past %s: %w", nsRegistrationsDeadline, lctx.Err())
	}
	if err != nil {
		return nil, &nscapture.Refusal{Reason: nscapture.ReasonMemberChanged, Detail: fmt.Sprintf("the members' Kubernetes registrations cannot be read now: list DynamoWorkerMetadata in %s: %v", plan.Namespace, err)}
	}
	// Every GPU member is a member of the group, registered or not, in
	// the order a restore lists their placeholders
	// (writeNamespaceRegistrations): a registration may name any of them.
	var group []*corev1.Pod
	for _, m := range plan.Members {
		if m.GPU {
			group = append(group, m.Pod)
		}
	}
	total := 0
	for j, i := range ranks {
		m := plan.Members[i]
		r, err := registrationsInGroup(m.Pod, list.Items, group)
		if err != nil {
			return nil, &nscapture.Refusal{Reason: nscapture.ReasonMemberChanged, Detail: fmt.Sprintf("pod %s: its Kubernetes registration cannot be read now: %v", m.Pod.Name, err)}
		}
		if j == 0 {
			r.Group = groupOf(group)
			if r.NamespaceIPs, err = a.namespacePodIPs(lctx, plan.Namespace); err != nil {
				return nil, &nscapture.Refusal{Reason: nscapture.ReasonMemberChanged, Detail: fmt.Sprintf("the namespace's pod addresses cannot be read now: %v", err)}
			}
		}
		b, err := json.Marshal(r)
		if err != nil {
			return nil, &nscapture.Refusal{Reason: nscapture.ReasonNoRegistration, Detail: fmt.Sprintf("pod %s: %v", m.Pod.Name, err)}
		}
		if total += len(b); total > kubeRegistrationBudget {
			return nil, &nscapture.Refusal{Reason: nscapture.ReasonNoRegistration, Detail: fmt.Sprintf("the members' registrations take more than %d bytes", kubeRegistrationBudget)}
		}
		out[i] = string(b)
	}
	return out, nil
}

// nsRecordReadBackoff are the waits between reads of a restore's record
// that failed for a reason other than its absence.
var nsRecordReadBackoff = []time.Duration{time.Second, 2 * time.Second, 4 * time.Second, 8 * time.Second}

// drive runs the restore of leader's namespace from record key.
func (n *nsCapture) drive(ctx context.Context, leader *corev1.Pod, key string) {
	log := n.a.log.WithFields(logrus.Fields{"namespace": leader.Namespace, "record": key})
	// The session before the record: a capture commits its record before
	// it opens the session again (ResetSession), so the record read next
	// is at least as new as this session's, and the driver restores only
	// within this session (RestoreDriver.Session).
	opened, err := n.sessions.Get(ctx, leader.Namespace)
	if err != nil {
		log.WithError(err).Warn("namespace restore: cannot read the session; the next look at a placeholder drives it again")
		return
	}
	var cm *corev1.ConfigMap
	for i := 0; ; i++ {
		cm, err = n.a.kubeClient.CoreV1().ConfigMaps(n.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
		if err == nil || apierrors.IsNotFound(err) {
			break
		}
		if i >= len(nsRecordReadBackoff) {
			// Not decided: the next look at a placeholder drives it again.
			log.WithError(err).Warn("namespace restore: cannot read the record; the session is left as it is")
			return
		}
		log.WithError(err).Info("namespace restore: cannot read the record; trying again")
		select {
		case <-ctx.Done():
			return
		case <-time.After(nsRecordReadBackoff[i]):
		}
	}
	var rec nscapture.Record
	ok := false
	if err == nil {
		rec, ok, err = nscapture.DecodeRecord(key, cm.Data)
	}
	why := "the record is gone or unreadable"
	if ok && err == nil {
		// As admission read it for this namespace (nscapture.Record.For):
		// the same slots.
		var view nscapture.Record
		if view, ok, why = rec.For(leader.Namespace); ok {
			rec = view
		}
	}
	if err != nil || !ok {
		// Gone, undecodable, or not restoring here (any more): nothing
		// can restore from it. Only a pending session is ended: a restore
		// already started is its driver's to decide.
		log.WithError(err).WithField("reason", why).Warn("namespace restore: the capture does not restore here; a pending session starts cold")
		// Only a session of this record, as read here and still so at the
		// write (FlipColdSeen): one reset for a newer record since is not
		// this driver's to end.
		bg := context.WithoutCancel(ctx)
		sess, gerr := n.sessions.Get(bg, leader.Namespace)
		if gerr != nil || sess == nil || sess.Record != key {
			return
		}
		switch sess.State {
		case nscapture.SessionPending:
			_, _ = n.sessions.FlipColdSeen(bg, leader.Namespace, sess, why, false)
		case nscapture.SessionRestoring, nscapture.SessionRestored:
			// A restore past its bound (its driver stopped), or a
			// restored session nobody completed past its bound, would
			// otherwise wait for a driver that never comes: no driver
			// runs without the record. A completed session is never
			// expired (ExpiredWhy).
			if exp := n.sessions.ExpiredWhy(sess); exp != "" {
				_, _ = n.sessions.FlipColdSeen(bg, leader.Namespace, sess, why+"; "+exp, true)
			}
		}
		return
	}
	d := &nscapture.RestoreDriver{Sessions: n.sessions, Engine: &nsRestoreEngine{n: n, log: log}, Session: opened,
		Pods: func(ctx context.Context, ns string) ([]corev1.Pod, error) {
			l, err := n.a.kubeClient.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{})
			if err != nil {
				return nil, err
			}
			return l.Items, nil
		},
		Replaced: func(ns string, pods []string, n int, why error) {
			log.WithError(why).WithFields(logrus.Fields{"replace": pods, "replacements": n, "maxReplacements": nscapture.MaxReplacements}).
				Warn("namespace restore: placeholders cannot be restored into where they are; replacing them before restoring")
		},
		Warn: func(what string, err error) {
			log.WithError(err).Warn("namespace restore: " + what)
		},
		Unfilled: func(ctx context.Context, ns string, rec nscapture.Record, why string, owns func(context.Context) (bool, error)) {
			n.unfilledElsewhere(ctx, key, ns, rec, why, owns, log)
		},
		Report: func(waiting string, advanced bool) {
			e := log.WithFields(logrus.Fields{"waitingOn": waiting, "advanced": advanced})
			if waiting == "" {
				e.Info("namespace restore: every placeholder runs")
				return
			}
			e.Info("namespace restore: waiting for the placeholders")
		}}
	t0 := time.Now()
	out, detail, err := d.Drive(ctx, leader.Namespace, rec)
	fields := logrus.Fields{"outcome": out, "detail": detail, "duration": time.Since(t0).Round(time.Millisecond).String()}
	switch {
	case err != nil:
		log.WithError(err).Warn("namespace restore: stopped; the next look at a placeholder drives it again")
	case out == nscapture.OutcomeRestored:
		log.WithFields(fields).Info("namespace restore: restored")
	case out == nscapture.OutcomeCold:
		log.WithFields(fields).Warn("namespace restore: the namespace starts cold")
		n.resolveColdVerify(ctx, key, leader.Namespace, log)
	}
}

// unfilledElsewhere counts against record key a restore into namespace
// ns, not the one captured (rec.Namespace), that ended cold because not
// every slot got a running placeholder within its wait (why). A
// controller there that is created, or creates its pod, only once another
// pod is Ready (an ordered start the spec does not show) never fills its
// slot, and each scale-up would wait RestoreWait before starting cold.
// Counted as a failed restore (recordFailure), the capture is
// restore-failed after criuGroupMaxRestoreFailures such restores in a
// row, and its configuration is captured again within its attempts, never
// past them. A restore into the captured namespace is the verify
// restore's (resolveColdVerify), or one whose controllers already exist.
// It counts only against the capture rec restored from (any of its
// checkpoints, recordOf): a capture that replaced it in the record since
// has a failure budget of its own.
func (n *nsCapture) unfilledElsewhere(ctx context.Context, key, ns string, rec nscapture.Record, why string, owns func(context.Context) (bool, error), log *logrus.Entry) {
	if ns == rec.Namespace || rec.Namespace == "" {
		return
	}
	id := ""
	for _, c := range rec.Checkpoints {
		if c != "" {
			id = c
			break
		}
	}
	cause := fmt.Errorf("a restore into namespace %s ended cold: %s", ns, why)
	counted := false
	// Counted only while the session is still the one the driver ended
	// (owns), checked on each compare-and-swap try of the record: an
	// attempt that lost the namespace counts nothing.
	err := n.c.updateGroupRecord(context.WithoutCancel(ctx), key, func(d map[string]string) bool {
		if ok, oerr := owns(ctx); oerr != nil || !ok {
			counted = false
			return false
		}
		counted = d["state"] == criuGroupStateComplete && recordFailure(d, id, true, cause)
		return counted
	})
	if err != nil && !apierrors.IsNotFound(err) {
		log.WithError(err).Warn("namespace restore: cannot count a restore that ended cold against the capture")
		return
	}
	if !counted {
		log.WithError(cause).Info("namespace restore: not counted; the record holds another capture now, or none usable")
		return
	}
	log.WithError(cause).Warn("namespace restore: counted against the capture; it is captured again after repeated failures")
}

// resolveColdVerify fails the capture of record key being verified in
// namespace ns once ns's restore session for it has ended cold
// (coldVerifyFailed). It reports whether this call failed it.
func (n *nsCapture) resolveColdVerify(ctx context.Context, key, ns string, log *logrus.Entry) bool {
	failed, _ := n.resolveColdVerifyErr(ctx, key, ns, log)
	return failed
}

// resolveColdVerifyErr is resolveColdVerify, with err set when whether the
// verify restore ended cold could not be decided or written (the session
// or the record could not be read or written): the caller must not take
// that for "no cold outcome".
func (n *nsCapture) resolveColdVerifyErr(ctx context.Context, key, ns string, log *logrus.Entry) (bool, error) {
	ctx = context.WithoutCancel(ctx)
	sess, err := n.sessions.Get(ctx, ns)
	if err != nil {
		return false, err
	}
	if sess == nil {
		return false, nil
	}
	failed := false
	var captures, state string
	var after map[string]string
	if err := n.c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		failed = coldVerifyFailed(d, key, sess)
		captures, state = d["captures"], d["state"]
		after = maps.Clone(d)
		return failed
	}); err != nil {
		if !apierrors.IsNotFound(err) {
			log.WithError(err).Warn("namespace restore: cannot fail the capture whose verify restore ended cold; trying again")
			return false, err
		}
		return false, nil
	}
	switch {
	case failed && state == criuGroupStateAbandoned:
		n.c.observeAbandoned(ctx, key, ns, after, time.Now())
		log.WithFields(logrus.Fields{"reason": sess.Reason, "captures": captures, "fingerprintRule": nscapture.FingerprintRule}).
			Warn("namespace restore: the verify restore of a capture recorded under an older slot fingerprint rule ended cold; the capture is abandoned, its attempt given back, and a later warm instance captures again")
	case failed:
		log.WithFields(logrus.Fields{"reason": sess.Reason, "captures": captures, "maxCaptures": criuGroupMaxCaptures}).
			Warn("namespace restore: the verify restore ended cold; the capture failed, and a later warm instance captures again while attempts remain")
	}
	return failed, nil
}

// coldVerifyFailed marks v2 record d of key restore-failed when its verify
// restore, in its own namespace, ended cold (sess): through recordFailure,
// as any failed restore of a capture being verified. The configuration is
// then captured again by its next warm instance while it has attempts left
// (criuGroupRecaptures), and never past criuGroupMaxCaptures, so a restore
// that always ends cold cannot loop. Only a session of this capture
// counts: one opened for the record's current claim (ownSession); a cold
// session left from an earlier claim of the record, however recent, says
// nothing of this one.
func coldVerifyFailed(d map[string]string, key string, sess *nscapture.Session) bool {
	if d[nscapture.SchemaVersionKey] != nscapture.SchemaVersion || d["state"] != criuGroupStateVerifying || sess == nil ||
		sess.State != nscapture.SessionCold || sess.Record != key || d["sourceNamespace"] == "" || sess.Namespace != d["sourceNamespace"] {
		return false
	}
	if !ownSession(d, key, sess) {
		return false
	}
	if nscapture.OlderRuleSlots(d) && strings.Contains(sess.Reason, nscapture.OlderRuleMismatch) {
		// Its members were stamped under an older fingerprint rule (an
		// agent of another build admitted them), which no pod admitted
		// now matches: its verify restore ended cold because a pod could
		// not match a slot (Admit's reason says so), which says nothing
		// of the capture. Abandoned, as a verification whose namespace
		// ended is: the attempt is given back, and the configuration is
		// captured again. Any other cold end of such a capture fails it.
		abandonData(d, d["sourceNamespace"], time.Now(), func(d map[string]string) report.Safe {
			return report.Join(codeRecordAbandoned.Safe(), report.Msg("abandoned: its slots carry fingerprints of an older rule, which its verify restore could not match."), abandonNext(d))
		})
		return true
	}
	// The session may include a peer's error. Retain only a named
	// init container from the controller's waiting-on summary.
	reason := report.Msg("its verify restore ended cold")
	if _, waiting, ok := strings.Cut(sess.Reason, "; waiting on: "); ok {
		if _, init, ok := strings.Cut(waiting, ": init "); ok {
			if name, _, ok := strings.Cut(init, " ("); ok {
				reason = report.Join(reason, report.Msg("waiting for init container"), report.Name(name))
			}
		}
	}
	return recordFailure(d, d["checkpoint.0"], true, report.New(codeRestoreFailed, reason))
}

// nsRestoreEngine is nscapture.RestoreEngine over the agent.
type nsRestoreEngine struct {
	n   *nsCapture
	log *logrus.Entry
	// finished is when this engine's Restore finished, the restored
	// marks' time; zero when another driver (or this agent before a
	// restart) restored the session, and Complete uses its own time.
	finished time.Time
}

func (e *nsRestoreEngine) Running(p *corev1.Pod) bool {
	_, _, running := criuRestoreTarget(p)
	return running
}

// Delete deletes p bound to its UID, a restored one too: the driver
// deletes only pods of a session that is not restored and completed
// (nscapture.RestoreDriver.deleteOwned), where none may keep running.
func (e *nsRestoreEngine) Delete(ctx context.Context, p *corev1.Pod) error {
	return e.n.a.deletePodRetrying(ctx, p.Namespace, p.Name, p.UID)
}

// nsRestoreRequest is the group restore of a namespace's placeholders. A
// member that refuses because its pod already runs a GPU process fails the
// restore (refusedIsFailure).
func nsRestoreRequest(rec nscapture.Record, ph []*corev1.Pod) GroupRestoreRequest {
	req := GroupRestoreRequest{Members: make([]GroupRestoreMember, len(ph)), KeepFailedPods: true, ServiceAddrs: rec.ServiceAddrs, minMembers: 1, group: groupPart{Size: rec.GroupSize, Ranks: rec.GroupRanks}, refusedIsFailure: true}
	for i, p := range ph {
		req.Members[i] = GroupRestoreMember{CheckpointID: p.Annotations[webhook.CRIURestoreAnnotation], PlaceholderNamespace: p.Namespace,
			PlaceholderPodName: p.Name, PlaceholderUID: string(p.UID), PlaceholderContainerName: p.Annotations[webhook.CRIURestoreContainerAnnotation], ReservePIDs: true}
	}
	return req
}

// beforeRestore is what a namespace restore checks before it runs. moves
// and names are the Services a restore into another namespace leads to
// the new one. The registrations written once the restore succeeded
// (Complete, which prepares them again) are checked here: a restore whose
// registrations cannot be written is refused before it runs. Its only
// writes are the instance-ID claims (claimInstanceID), each owned by its
// placeholder and idempotent.
func (e *nsRestoreEngine) beforeRestore(ctx context.Context, rec nscapture.Record, ph []*corev1.Pod) (moves string, names []serviceName, err error) {
	a, c := e.n.a, e.n.c
	// Every placeholder's restore is its own to ask for (restore_trust.go).
	for _, p := range ph {
		why, err := c.restoreRefusal(ctx, p)
		if err != nil {
			return "", nil, err
		}
		if why != "" {
			return "", nil, fmt.Errorf("placeholder %s: %s", p.Name, why)
		}
	}
	if why := c.groupDriverMismatch(ctx, rec.Key, ph); why != "" {
		return "", nil, fmt.Errorf("%w: %s", errCheckpointUnavailable, why)
	}
	// Into another namespace, the captured namespace's Services lead to
	// the new namespace's (restore_services.go), or the restore is
	// refused before anything is restored.
	if to := ph[0].Namespace; rec.Namespace != "" && rec.Namespace != to {
		// Every namespace's: a moved address must be held by no other
		// Service in the cluster (movesCrossTargets).
		svcs, err := a.kubeClient.CoreV1().Services(metav1.NamespaceAll).List(ctx, metav1.ListOptions{})
		if err != nil {
			return "", nil, fmt.Errorf("list the cluster's Services: %w", err)
		}
		slices, err := a.kubeClient.DiscoveryV1().EndpointSlices(to).List(ctx, metav1.ListOptions{})
		if err != nil {
			return "", nil, fmt.Errorf("list the EndpointSlices of %s: %w", to, err)
		}
		pods, err := a.kubeClient.CoreV1().Pods(to).List(ctx, metav1.ListOptions{})
		if err != nil {
			return "", nil, fmt.Errorf("list the pods of %s: %w", to, err)
		}
		own := map[string]bool{}
		for _, p := range ph {
			own[p.Name] = true
		}
		if moves, names, err = crossNamespaceServices(rec.Namespace, to, rec.Services, svcs.Items, slices.Items, pods.Items, own); err != nil {
			return "", nil, err
		}
	}
	// Checked before the restore, written after it, as a v1 group
	// restore does (writeRegistrations): a worker that registers through
	// Kubernetes is routed to only once its registration names its
	// placeholder and its engine is restored. One that cannot be, the
	// namespace starts cold rather than restore unreachable.
	if _, err := a.writeNamespaceRegistrations(ctx, rec, ph); err != nil {
		return "", nil, fmt.Errorf("registrations: %w", err)
	}
	return moves, names, nil
}

// callDeadlineTransient marks err transient (nscapture.ErrTransient) when
// it is a deadline of one call (registrationAttemptTimeout), not of ctx,
// the caller's own: that call may pass when made again.
func callDeadlineTransient(ctx context.Context, err error) error {
	if errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil {
		return fmt.Errorf("%w: %w", nscapture.ErrTransient, err)
	}
	return err
}

// restoreCheckRetry bounds the retries of a namespace restore's checks
// before it runs (beforeRestore) that fail for a reason that may pass.
var restoreCheckRetry = struct{ first, most, total time.Duration }{time.Second, 4 * time.Second, time.Minute}

// restoreRan is an error of a restore that ran: never one the driver
// tries again (nscapture.TransientAPIError), whatever API error it holds.
type restoreRan struct{ msg string }

func (e *restoreRan) Error() string { return e.msg }

func (e *nsRestoreEngine) Restore(ctx context.Context, rec nscapture.Record, ph []*corev1.Pod) error {
	a := e.n.a
	// The checks only read: one that fails for a reason that may pass (a
	// 429, a 5xx, a timeout) is tried again here, then returned as it is,
	// and the driver tries the restore again within the session's wait.
	var moves string
	var names []serviceName
	var err error
	if rerr := retryUntil(ctx, restoreCheckRetry.first, restoreCheckRetry.most, restoreCheckRetry.total, func() (bool, error) {
		moves, names, err = e.beforeRestore(ctx, rec, ph)
		err = callDeadlineTransient(ctx, err)
		if nscapture.TransientAPIError(err) {
			e.log.WithError(err).Info("namespace restore: a check before the restore failed; trying again")
			return false, err
		}
		return true, nil
	}); rerr != nil {
		err = rerr
	}
	if err != nil {
		return err
	}
	req := nsRestoreRequest(rec, ph)
	req.serviceMoves, req.serviceNames = moves, names
	// Bounded by the session's restore timeout: a session left restoring
	// past it ends cold (nscapture.Sessions.ExpiredWhy).
	rctx, cancel := context.WithTimeout(ctx, e.n.cfg.RestoreTimeout)
	defer cancel()
	if _, err := a.groupRestore(rctx, req, e.log); err != nil {
		e.log.WithError(err).Warn("namespace restore: the restore failed")
		return nsRestoreError(callDeadlineTransient(ctx, err))
	}
	e.finished = time.Now()
	return nil
}

// nsRestoreError is what the driver is told of a group restore's error
// err. Placeholders that got addresses other members had at capture:
// nothing was restored; the driver replaces them, as a v1 group restore
// does (replaceColliding). An error from before any member's restore
// started (errBeforeRestore) is returned as it is, so one that may pass
// is tried again. Any other is a restore that ran (restoreRan), never
// tried again.
func nsRestoreError(err error) error {
	if ac := new(addressCollision); errors.As(err, &ac) {
		return &nscapture.ReplacePlaceholders{Pods: ac.Pods, Cause: err}
	}
	if b := new(errBeforeRestore); errors.As(err, &b) {
		return err
	}
	return &restoreRan{msg: err.Error()}
}

// inSlotOrder returns ph ordered by slot (nscapture.SlotAnnotation): one
// pod for each of rec's slots, or an error naming what is missing or
// held twice.
func inSlotOrder(rec nscapture.Record, ph []*corev1.Pod) ([]*corev1.Pod, error) {
	out := make([]*corev1.Pod, len(rec.Slots))
	for _, p := range ph {
		i, err := strconv.Atoi(p.Annotations[nscapture.SlotAnnotation])
		if err != nil || i < 0 || i >= len(out) {
			return nil, fmt.Errorf("pod %s holds slot %q, which the capture does not have", p.Name, p.Annotations[nscapture.SlotAnnotation])
		}
		if out[i] != nil {
			return nil, fmt.Errorf("pods %s and %s both hold slot %d", out[i].Name, p.Name, i)
		}
		out[i] = p
	}
	for i, p := range out {
		if p == nil {
			return nil, fmt.Errorf("no pod holds slot %d", i)
		}
	}
	return out, nil
}

// errLostSession is a Complete that stopped because the session is no
// longer its attempt's.
var errLostSession = errors.New("the session is no longer this restore's")

// Complete is nscapture.RestoreEngine.Complete: the restored pods' watch
// entries, the registrations the restore left for after it, then each
// placeholder's restored mark, bound
// to its UID (patchPodUID), each write preceded by owns. The driver calls
// it only once the session is this attempt's, restored, which nothing but
// this attempt moves on from: no other driver, admission or the session's
// bounds end a restored session. A mark that cannot be written leaves the
// pod unable to serve: an error, on which the driver ends the session
// cold and deletes the pods.
func (e *nsRestoreEngine) Complete(ctx context.Context, rec nscapture.Record, ph []*corev1.Pod, restoredAt time.Time, owns func(context.Context) (bool, error)) error {
	a := e.n.a
	still := func() error {
		ok, err := owns(ctx)
		if err != nil {
			return fmt.Errorf("read the session: %w", err)
		}
		if !ok {
			return errLostSession
		}
		return nil
	}
	if err := still(); err != nil {
		return err
	}
	// By slot: the registrations are the record's by slot index
	// (writeNamespaceRegistrations), so the pods must be too, one per
	// slot.
	ph, err := inSlotOrder(rec, ph)
	if err != nil {
		return err
	}
	// Watched before it is routed to: each restored pod's own entry
	// (restored_watch_entries.go), never the capture's record, which a
	// restore of the same capture into another namespace rewrites.
	if err := a.criuRestorer().recordRestoredWatches(ctx, rec.Key, ph); err != nil {
		return fmt.Errorf("record the restored pods' watch: %w", err)
	}
	// Prepared again from the record and the pods: Complete is the
	// session's, run by whichever driver finds it restored, and writes the
	// same registrations each time.
	later, err := a.writeNamespaceRegistrations(ctx, rec, ph)
	if err != nil {
		return fmt.Errorf("registrations: %w", err)
	}
	if err := still(); err != nil {
		return err
	}
	if err := a.writeRestoredRegistrationsWhile(ctx, later, still); err != nil {
		return fmt.Errorf("registrations: %w", err)
	}
	// When this engine ran the restore, when it finished; otherwise when
	// the session became restored, so a container restart between then
	// and now is seen by the restored-pod watch as one after the restore.
	finished := e.finished
	if finished.IsZero() {
		finished = restoredAt
	}
	if finished.IsZero() {
		finished = time.Now()
	}
	for _, p := range ph {
		if err := still(); err != nil {
			return err
		}
		// Confirmed, as the group path: a rank replaced since it was
		// restored is not marked (errRankNotMarked), and the session is
		// rolled back rather than completed with an unmarked rank.
		if err := a.markRestoredConfirmed(ctx, p.Namespace, p.Name, p.UID, finished, e.log); err != nil {
			return err
		}
	}
	return nil
}

// Unregister is nscapture.RestoreEngine.Unregister: the registrations
// owned by the pods ph are removed (deleteRegistrationsOf, bounded), once
// owns says the session is still the rollback's, cold.
func (e *nsRestoreEngine) Unregister(ctx context.Context, ph []*corev1.Pod, owns func(context.Context) (bool, error)) error {
	ok, err := owns(ctx)
	if err != nil {
		return fmt.Errorf("read the restore session: %w", err)
	}
	if !ok {
		return nil
	}
	return e.n.a.deleteRegistrationsOf(ctx, ph)
}

// RecordRestored is nscapture.RestoreEngine.RecordRestored: any driver
// calls it after Complete and before the session is completed.
func (e *nsRestoreEngine) RecordRestored(ctx context.Context, rec nscapture.Record, ph []*corev1.Pod, owns func(context.Context) (bool, error)) error {
	if len(ph) == 0 {
		return nil
	}
	// In slot order, as Complete took them: whichever driver records the
	// restore writes the same pods.
	ph, err := inSlotOrder(rec, ph)
	if err != nil {
		return err
	}
	uids := make([]string, 0, len(ph))
	for _, p := range ph {
		uids = append(uids, string(p.UID)+"/"+p.Annotations[webhook.CRIURestoreContainerAnnotation])
	}
	return e.recordRestoredPods(ctx, rec.Key, ph[0].Annotations[webhook.CRIURestoreAnnotation], uids, owns)
}

// recordRestoredPods writes the restored pods (uids, "UID/container" in
// slot order) of the restore from checkpoint id onto the record of key,
// while owns.
func (e *nsRestoreEngine) recordRestoredPods(ctx context.Context, key, id string, uids []string, owns func(context.Context) (bool, error)) error {
	pods := strings.Join(uids, ",")
	return e.updateRecordWhile(ctx, key, owns, "its pods are not recorded", func(d map[string]string) bool {
		return recordRestored(d, id, pods)
	})
}

// RecordServed is nscapture.RestoreEngine.RecordServed: the restore, led
// by slot 0's pod, goes into the record's history once (by that pod's
// UID), only once the session is completed.
func (e *nsRestoreEngine) RecordServed(ctx context.Context, rec nscapture.Record, ph []*corev1.Pod, took time.Duration, owns func(context.Context) (bool, error)) error {
	if len(ph) == 0 {
		return nil
	}
	ph, err := inSlotOrder(rec, ph)
	if err != nil {
		return err
	}
	now := time.Now()
	return e.updateRecordWhile(ctx, rec.Key, owns, "the restore is not in its history", func(d map[string]string) bool {
		return recordRestoreHistory(d, ph[0].Annotations[webhook.CRIURestoreAnnotation], now, took, ph[0].UID)
	})
}

// updateRecordWhile applies change to the record of key, but only while
// owns says the session is still the caller's to write for, checked on each
// compare-and-swap try of the record (updateGroupRecord): a newer
// attempt's record write conflicts with it, and the try that follows sees
// the newer attempt. Lost (owns says no), it writes nothing and returns
// nil, logging what was not written (unwritten). A session that cannot be
// read, or a write that fails, is an error; a record gone is a failed
// write too.
func (e *nsRestoreEngine) updateRecordWhile(ctx context.Context, key string, owns func(context.Context) (bool, error), unwritten string, change func(d map[string]string) bool) error {
	var lost bool
	var oerr error
	err := e.n.c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		ok, err := owns(ctx)
		lost, oerr = err == nil && !ok, err
		if !ok || err != nil {
			return false
		}
		return change(d)
	})
	switch {
	case oerr != nil:
		return fmt.Errorf("read the restore session: %w", oerr)
	case lost:
		e.log.WithField("record", key).Warn("namespace restore: the session is no longer this restore's to write for; " + unwritten)
		return nil
	case err != nil:
		return fmt.Errorf("write the record: %w", err)
	}
	return nil
}

// writeNamespaceRegistrations prepares, for each GPU member's placeholder
// of ph (by slot of rec, as nscapture.Record.For gives it) whose member's
// registration the capture kept (rec.Registrations), that registration as
// the placeholder's, in the placeholder's namespace (writeRegistrations),
// for writeRestoredRegistrations once the restore succeeded. A GPU
// placeholder that registers through Kubernetes with none kept is an
// error: its restore would be unroutable.
func (a *Agent) writeNamespaceRegistrations(ctx context.Context, rec nscapture.Record, ph []*corev1.Pod) ([]pendingRegistration, error) {
	// Every GPU member's placeholder (the members whose registration a
	// capture keeps), so that one that registers through Kubernetes and
	// has none kept fails the restore (writeRegistrations) rather than
	// restore unroutable.
	data := map[string]string{}
	var ranks []*corev1.Pod
	for i, p := range ph {
		if i >= len(rec.GPU) || !rec.GPU[i] {
			continue
		}
		if i < len(rec.Registrations) && rec.Registrations[i] != "" {
			data[fmt.Sprintf(kubeRegistrationKey, len(ranks))] = rec.Registrations[i]
		}
		ranks = append(ranks, p)
	}
	// One attempt for the session (nsClaimAttempt): both its calls, and
	// every driver of it, hold the same claims. It never releases them;
	// they go with the placeholders a rollback deletes.
	// A Service can be replaced while restoring even in the original
	// namespace. Resolve the recorded names again before publishing
	// endpoints, in case an old address now belongs to another Service.
	var serviceIPs map[string]string
	if len(data) > 0 && len(rec.Services) > 0 {
		var err error
		serviceIPs, err = a.registrationServiceMoves(ctx, ranks[0].Namespace, rec.Services)
		if err != nil {
			return nil, err
		}
	}
	pending, err := a.writeRegistrationsMoving(ctx, nsClaimAttempt(rec), data, ranks, serviceIPs)
	for i := range pending {
		pending[i].services, pending[i].serviceIPs = rec.Services, serviceIPs
	}
	return pending, err
}

func (a *Agent) registrationServiceMoves(ctx context.Context, ns string, captured []string) (map[string]string, error) {
	if a.kubeClient == nil {
		return nil, fmt.Errorf("no Kubernetes client to list the Services of %s", ns)
	}
	ctx, cancel := context.WithTimeout(ctx, registrationAttemptTimeout)
	defer cancel()
	svcs, err := a.kubeClient.CoreV1().Services(ns).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, fmt.Errorf("list the Services of %s: %w", ns, err)
	}
	moves, err := serviceAddrMoves(captured, svcs.Items)
	if err != nil {
		return nil, fmt.Errorf("registrations in %s: %w", ns, err)
	}
	return moves, nil
}

// serviceAddrMoves maps each cluster address of the captured Services
// (nscapture.Record.Services) to its same-named counterpart's in target
// of the same family, as crossNamespaceServices pairs them. Check again
// at publication: a Service can disappear between beforeRestore and
// Complete. A missing mapping would publish the captured address.
func serviceAddrMoves(captured []string, target []corev1.Service) (map[string]string, error) {
	now := map[string]corev1.Service{}
	for _, s := range target {
		now[s.Name] = s
	}
	out := map[string]string{}
	for _, c := range captured {
		name, olds, _ := strings.Cut(c, "=")
		nw, ok := now[name]
		if !ok || nw.DeletionTimestamp != nil {
			return nil, fmt.Errorf("captured Service %s has no live counterpart", name)
		}
		if olds == corev1.ClusterIPNone && nw.Spec.ClusterIP == corev1.ClusterIPNone {
			continue
		}
		for _, old := range strings.Split(olds, "/") {
			o, err := netip.ParseAddr(old)
			if err != nil {
				return nil, fmt.Errorf("cannot map captured Service %q", c)
			}
			o = o.Unmap()
			for _, ip := range nscapture.ServiceClusterIPs(nw) {
				if n, err := netip.ParseAddr(ip); err == nil && n.Unmap().Is4() == o.Is4() {
					out[o.String()] = n.Unmap().String()
					break
				}
			}
			if out[o.String()] == "" {
				return nil, fmt.Errorf("captured Service %s has no counterpart address for %s", name, old)
			}
		}
	}
	return out, nil
}

// nsClaimAttempt is the attempt that holds a namespace restore's instance
// claims (claimInstanceID): the session's record, the same for every
// driver of it.
func nsClaimAttempt(rec nscapture.Record) string {
	return "namespace/" + rec.Key
}

// nsRestoreRefusal is why pod may not restore checkpoint id from v2
// record key, "" when it may: the record is v2, of the pod's namespace's
// scope, and lists id at the slot the pod holds; a GPU member's
// checkpoint is a capture of that scope too (rankRefusal).
func (c *criuAutoRestorer) nsRestoreRefusal(ctx context.Context, pod *corev1.Pod, key, id string) (string, error) {
	cm, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return "no record of that key", nil
	}
	if err != nil {
		return "", fmt.Errorf("%w: the record: %w", errRestoreUnverified, err)
	}
	rec, ok, err := nscapture.DecodeRecord(key, cm.Data)
	if !ok || err != nil {
		return "the record is not a namespace capture", nil
	}
	scope, err := c.a.criuGroupScope(ctx, pod.Namespace)
	if err != nil {
		return "", fmt.Errorf("%w: the namespace's tenant scope: %w", errRestoreUnverified, err)
	}
	if rec.Scope != scope {
		return "the record is of another tenant scope", nil
	}
	rec, ok, why := rec.For(pod.Namespace)
	if !ok {
		return why, nil
	}
	slot, err := strconv.Atoi(pod.Annotations[nscapture.SlotAnnotation])
	if err != nil || slot < 0 || slot >= len(rec.Checkpoints) || rec.Checkpoints[slot] != id {
		return "the record does not list the checkpoint at the pod's slot", nil
	}
	if rec.GPU[slot] {
		return c.rankRefusal(ctx, pod, id)
	}
	return "", nil
}

// inboundHandler serves the TCP connections of a pod's network namespace,
// each marked inbound when its local port is one the namespace listens on,
// and FromNode when its peer is an address of this node
// (nscapture.ActiveInbound). The node's addresses are read from the host
// network namespace (PID 1's; the agent runs with the host PID namespace),
// every interface, so no CNI's naming is assumed. They are read on every
// call: an interface may come and go.
func (a *Agent) inboundHandler(w http.ResponseWriter, r *http.Request) {
	v := mux.Vars(r)
	info, err := a.runtime.FindContainerByPod(r.Context(), v["namespace"], v["pod"], "")
	if err != nil || info == nil || info.PID == 0 {
		fail(w, http.StatusNotFound, codeNotFound, report.Msg("container not found"))
		return
	}
	var nodeAddrs map[string]bool
	if err := inNetNS(1, func() error {
		var err error
		nodeAddrs, err = threadNetnsAddrs()
		return err
	}); err != nil {
		// Fail closed: without them a probe is traffic, not exempt.
		fail(w, http.StatusInternalServerError, codeInternal, report.Msg("cannot read the node's addresses"))
		return
	}
	var conns []nscapture.Conn
	err = inNetNS(int(info.PID), func() error {
		for _, family := range []uint8{syscall.AF_INET, syscall.AF_INET6} {
			resps, err := netlink.SocketDiagTCPInfo(family)
			if err != nil {
				return err
			}
			conns = append(conns, inboundConns(resps, nodeAddrs)...)
		}
		return nil
	})
	if err != nil {
		failErr(w, http.StatusInternalServerError, err, codeInternal)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(conns)
}

// threadNetnsAddrs are the addresses of every interface of the calling thread's
// network namespace.
func threadNetnsAddrs() (map[string]bool, error) {
	addrs, err := netlink.AddrList(nil, netlink.FAMILY_ALL)
	if err != nil {
		return nil, err
	}
	out := make(map[string]bool, len(addrs))
	for _, ad := range addrs {
		if ad.IPNet != nil && ad.IP != nil {
			out[ad.IP.String()] = true
		}
	}
	return out, nil
}

// inboundConns turns socket diagnostics into connections: the established
// ones, inbound when the namespace listens on their local port, FromNode
// when their peer is one of nodeAddrs.
func inboundConns(resps []*netlink.InetDiagTCPInfoResp, nodeAddrs map[string]bool) []nscapture.Conn {
	listening := map[uint16]bool{}
	for _, r := range resps {
		if r.InetDiagMsg != nil && r.InetDiagMsg.State == tcpStateListen {
			listening[r.InetDiagMsg.ID.SourcePort] = true
		}
	}
	var out []nscapture.Conn
	for _, r := range resps {
		s := r.InetDiagMsg
		if s == nil || s.State != tcpStateEstablished {
			continue
		}
		c := nscapture.Conn{
			Local:    net.JoinHostPort(s.ID.Source.String(), strconv.Itoa(int(s.ID.SourcePort))),
			Remote:   net.JoinHostPort(s.ID.Destination.String(), strconv.Itoa(int(s.ID.DestinationPort))),
			Inbound:  listening[s.ID.SourcePort],
			RecvQ:    s.RQueue,
			FromNode: nodeAddrs[s.ID.Destination.String()],
		}
		if r.TCPInfo != nil {
			c.BytesReceived = r.TCPInfo.Bytes_received
		}
		out = append(out, c)
	}
	return out
}

// agentUnreachable reports a call to a node agent that could not connect:
// the dial refused, unroutable or timed out. That is an agent restarting
// (a rollout) or not up yet, and clears on its own. A call that connected
// and then failed (reset, closed, timed out waiting for the answer: a
// sick handler, not a restart) is not, nor is an answer, even an error
// status.
func agentUnreachable(err error) bool {
	var ue *url.Error
	if !errors.As(err, &ue) {
		return false
	}
	var op *net.OpError
	return errors.As(err, &op) && op.Op == "dial"
}

// endNamespaceRestore ends a namespace restore whose engine died in pod:
// the failure is recorded on v2 record key (blocking the capture once it
// is out of failures to spare, recordFailure) and every pod admitted under
// pod's session (nscapture.SessionIDAnnotation), restored or still a
// placeholder, is deleted, bound to its UID. The replacements start cold:
// the session is no longer pending. A session opened since for a newer
// capture of the same record is not this restore's: neither its pods nor
// the session itself are touched (Deletion.Session).
func (c *criuAutoRestorer) endNamespaceRestore(ctx context.Context, pod *corev1.Pod, key string, cause error, log *logrus.Entry) {
	ctx = context.WithoutCancel(ctx)
	id := pod.Annotations[webhook.CRIURestoreAnnotation]
	// Only a pod that may restore its checkpoint from key records against
	// it (restore_trust.go), or one tenant could fail another's capture.
	why, err := c.restoreRefusal(ctx, pod)
	switch {
	case err != nil || why != "":
		log.WithError(err).WithField("reason", why).Warn("namespace restore: not recording the failure on a record the pod may not act under")
	case onFaultyGPU(cause) != nil:
		log.WithError(cause).Warn("namespace restore failed on a faulty GPU; it is not counted against the capture")
		if err := c.updateGroupRecord(ctx, key, func(d map[string]string) bool { return recordGPUFault(d, id, onFaultyGPU(cause)) }); err != nil && !apierrors.IsNotFound(err) {
			log.WithError(err).Warn("namespace restore: cannot update the record")
		}
	case c.failedRestoreBlocks(ctx, key, id, cause, c.a.podsFailureEvidence(ctx, []*corev1.Pod{pod}, log), log):
		log.WithError(cause).Error("namespace restore failed after it ran; the capture is blocked")
	default:
		log.WithError(cause).Error("namespace restore failed after it ran; its capture was verified and has failures to spare")
	}
	pods, err := c.a.kubeClient.CoreV1().Pods(pod.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		log.WithError(err).Error("namespace restore: cannot list the namespace's pods")
		return
	}
	session := pod.Annotations[nscapture.SessionIDAnnotation]
	victims := sessionPods(pods.Items, key, session)
	if n := c.a.namespaceCapture(); n != nil && len(victims) > 0 && session != "" {
		n.membersDeleted(ctx, pod.Namespace, nscapture.Deletion{Record: key, Session: session, Why: "the namespace's restore failed: " + cause.Error()}, log)
	}
	for _, p := range victims {
		if err := c.a.deletePodRetrying(ctx, p.Namespace, p.Name, p.UID); err != nil {
			log.WithError(err).WithField("placeholder", p.Name).Error("namespace restore: could not delete the pod")
		}
	}
}

// sessionPods are the live pods admitted by the restore session of v2
// record key whose SessionID is session.
func sessionPods(pods []corev1.Pod, key, session string) []*corev1.Pod {
	var out []*corev1.Pod
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || nscapture.Terminal(p) || p.Annotations[nscapture.SessionAnnotation] != key ||
			p.Annotations[nscapture.SessionIDAnnotation] != session {
			continue
		}
		out = append(out, p)
	}
	return out
}

// namespaceCaptureAdmission is what the webhook needs for namespace
// capture; nil when it is off.
func (a *Agent) namespaceCaptureAdmission() *webhook.NamespaceCaptureAdmission {
	n := a.namespaceCapture()
	if n == nil {
		return nil
	}
	return &webhook.NamespaceCaptureAdmission{
		Config:          n.cfg,
		NamespaceLabels: a.namespaceLabels,
		Record:          n.record,
		Sessions:        n.sessions,
		DriverGate:      a.driverGate,
		HoldGate:        a.driverHoldable,
		Pods: func(ctx context.Context, ns string) ([]corev1.Pod, error) {
			l, err := a.kubeClient.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{})
			if err != nil {
				return nil, err
			}
			return l.Items, nil
		},
		Services: func(ctx context.Context, ns string) ([]corev1.Service, error) {
			l, err := a.kubeClient.CoreV1().Services(ns).List(ctx, metav1.ListOptions{})
			if err != nil {
				return nil, err
			}
			return l.Items, nil
		},
	}
}

// record returns the v2 record of the function version namespace ns runs
// (its labels nsLabels), under the cluster's driver: the key the capture
// wrote it under. ok is false when there is none, or no restore runs
// under these drivers (driver_gate.go).
func (n *nsCapture) record(ctx context.Context, ns string, nsLabels map[string]string) (nscapture.Record, bool, error) {
	scope, ok := n.cfg.Scope(nsLabels)
	if !ok || n.a.driverGate(ctx) != "" {
		return nscapture.Record{}, false, nil
	}
	key := nscapture.RecordKey(scope, n.a.keyDriver(ctx))
	cm, err := n.a.kubeClient.CoreV1().ConfigMaps(n.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return nscapture.Record{}, false, nil
	}
	if err != nil {
		return nscapture.Record{}, false, err
	}
	if why, ok := n.a.structuralRefusalHolds(key, cm.Data); ok {
		// Refused for the configuration under this agent: found, so its
		// next instance is neither held for a capture that would be
		// skipped nor restored (Record.Refused); its pods start cold.
		return nscapture.Record{Key: key, Scope: scope, State: nscapture.StateFailed, Refused: why}, true, nil
	}
	ended, err := n.c.verifyEndedForAdmission(ctx, cm.Data)
	if err != nil {
		// Whether the namespace is still the capture's own is not known:
		// the pod starts cold.
		return nscapture.Record{}, false, fmt.Errorf("read the namespace of the capture being verified: %w", err)
	}
	if ended {
		// Its verification ended with its namespace (verify_abandoned.go):
		// it restores nowhere, a same-named namespace included, and the
		// namespace is admitted as one without a capture, held for it.
		return nscapture.Record{}, false, nil
	}
	rec, ok, err := nscapture.DecodeRecord(key, cm.Data)
	if !ok || err != nil {
		return nscapture.Record{}, false, err
	}
	if nscapture.RecordedUnderOlderRule(cm.Data) && criuGroupRecaptures(cm.Data, time.Now(), n.a.currentBundle()) {
		// Restores nowhere and is captured again: admitted as a namespace
		// without a capture, held for it. Held for its rule recapture, the
		// held pods say so (HeldForRule), and only their namespaces'
		// refusals spend it (nsEngine.RefusedBeforeClaim).
		var held nscapture.Record
		if nscapture.RuleRecaptureDue(cm.Data) {
			held.HeldForRule = nscapture.RecordRule
		}
		return held, false, nil
	}
	if n.c.boundToEndedNamespace(ctx, cm.Data) {
		// Bound to a namespace that has ended, and captured again by this
		// build (boundToEndedNamespace): admitted as a namespace without a
		// capture, held for it, so the recapture never freezes a
		// namespace that already serves.
		return nscapture.Record{}, false, nil
	}
	return rec, true, nil
}
