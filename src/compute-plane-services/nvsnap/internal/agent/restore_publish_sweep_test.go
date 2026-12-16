// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The fault sweep over every write a restore makes after its fence
// (docs/design/IDENTITY-RESTORE.md, "Restore completion"): the group path
// and the lone-rank path each fail their N-th write after the restore
// returned, for every N, in three ways. Each run is judged by the final
// state of the fake API, never by return values: the restore is either
// committed (observed restored, every route there, every rank marked) or
// undone (observed not restored, no route left, every rank it restored
// into deleted by its UID, a newer attempt's or replacement's objects
// untouched). A failure after the commit is bookkeeping: the restore stays
// restored.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// faultKind is how the sweep fails one write.
type faultKind string

const (
	// faultError: the write, and every retry of it, fails with a server
	// error.
	faultError faultKind = "error"
	// faultNotFound: the object written is deleted, and the write returns
	// NotFound.
	faultNotFound faultKind = "notfound"
	// faultTakeover: just before the write goes through, the restore loses
	// what it owns: a newer attempt takes the instance over (group), or
	// the pod is replaced under its name (lone).
	faultTakeover faultKind = "takeover"
)

// The faults of a write that lands (external review of dcc8af711, the
// required sweep): its outcome is known only to a read of it.
const (
	// faultLanded401: the write lands, its reply is a 503, and the next
	// read of the object is refused once (401).
	faultLanded401 faultKind = "landed-503-then-401"
	// faultLanded409: the write lands, its reply is a 503, and the next
	// write of the object conflicts once (409).
	faultLanded409 faultKind = "landed-503-then-409"
	// faultLandedRead500: the write lands, and the next read of the
	// object fails once (500).
	faultLandedRead500 faultKind = "landed-then-read-500"
	// faultLandedNotFound: the write lands, its reply is a 503, and the
	// next read of the object answers NotFound once.
	faultLandedNotFound faultKind = "landed-503-then-notfound"
)

var faultKinds = []faultKind{faultError, faultNotFound, faultTakeover, faultLanded401, faultLanded409, faultLandedRead500, faultLandedNotFound}

// landedFaults are the kinds whose write lands.
var landedFaults = map[faultKind]bool{faultLanded401: true, faultLanded409: true, faultLandedRead500: true, faultLandedNotFound: true}

// writeKey names one write: verb, resource, subresource and object.
type writeKey struct{ verb, resource, sub, ns, name string }

func (k writeKey) String() string {
	r := k.resource
	if k.sub != "" {
		r += "/" + k.sub
	}
	return k.verb + " " + r + " " + k.ns + "/" + k.name
}

// writeFaults counts the writes on a kube and a dynamic fake client once
// armed (at the restore's fence) and fails the at-th one as kind.
type writeFaults struct {
	mu       sync.Mutex
	armed    bool
	at       int
	kind     faultKind
	seen     []writeKey
	hit      *writeKey
	takeover func()
	// before runs just before the fault, under w.mu: the test snapshots
	// whether the restore was committed then (atFault).
	before  func() bool
	atFault bool
	kc      *k8sfake.Clientset
	dyn     *dynamicfake.FakeDynamicClient
	// gone: the objects the fault itself deleted (resource/ns/name).
	gone map[string]bool
	// failAlso, when set, fails every write it matches after the fault
	// hit: an undo that fails too.
	failAlso func(writeKey) bool
	// marks are the counted writes (by number, from 1) that mark a pod
	// restored.
	marks map[int]bool
	// off: the API answers again; nothing is faulted or counted.
	off bool
	// next fails, once, the next action of verb nextVerb ("get", or any
	// write: "write") on the object a landed fault wrote, with nextErr.
	next     *writeKey
	nextVerb string
	nextErr  error
	// onLand runs for the write a landed fault applied.
	onLand func(k8stesting.Action)
}

// precondition is the API server's check apiPreconditions adds, for a
// write a landed fault applies itself.
func precondition(kc *k8sfake.Clientset, a k8stesting.Action) error {
	switch {
	case a.GetVerb() == "update" && a.GetResource().Resource == "configmaps":
		cm := a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("configmaps"), a.GetNamespace(), cm.Name)
		if err == nil && o.(*corev1.ConfigMap).ResourceVersion != cm.ResourceVersion {
			return apierrors.NewConflict(corev1.Resource("configmaps"), cm.Name, errors.New("resourceVersion"))
		}
	case a.GetVerb() == "patch" && a.GetResource().Resource == "pods":
		p := a.(k8stesting.PatchAction)
		var body struct {
			Metadata struct {
				UID types.UID `json:"uid"`
			} `json:"metadata"`
		}
		if json.Unmarshal(p.GetPatch(), &body) != nil || body.Metadata.UID == "" {
			return nil
		}
		o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("pods"), p.GetNamespace(), p.GetName())
		if err == nil && o.(*corev1.Pod).UID != body.Metadata.UID {
			return apierrors.NewConflict(corev1.Resource("pods"), p.GetName(), errors.New("Precondition failed: UID in precondition"))
		}
	}
	return nil
}

// apiPreconditions makes the fake API server refuse, as the real one
// does, a ConfigMap update whose resourceVersion is not the stored one
// (Conflict), and a pod patch whose metadata.uid is not the stored pod's
// (Conflict): the fake tracker checks neither, and a write racing a
// takeover would otherwise land over it.
func apiPreconditions(kc *k8sfake.Clientset) {
	kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		cm := a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("configmaps"), a.GetNamespace(), cm.Name)
		if err != nil {
			return false, nil, nil
		}
		if cur := o.(*corev1.ConfigMap).ResourceVersion; cur != cm.ResourceVersion {
			return true, nil, apierrors.NewConflict(corev1.Resource("configmaps"), cm.Name, fmt.Errorf("resourceVersion %s, stored %s", cm.ResourceVersion, cur))
		}
		return false, nil, nil
	})
	kc.PrependReactor("patch", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		p := a.(k8stesting.PatchAction)
		var body struct {
			Metadata struct {
				UID types.UID `json:"uid"`
			} `json:"metadata"`
		}
		if json.Unmarshal(p.GetPatch(), &body) != nil || body.Metadata.UID == "" {
			return false, nil, nil
		}
		o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("pods"), p.GetNamespace(), p.GetName())
		if err != nil {
			return false, nil, nil
		}
		if o.(*corev1.Pod).UID != body.Metadata.UID {
			return true, nil, apierrors.NewConflict(corev1.Resource("pods"), p.GetName(), errors.New("Precondition failed: UID in precondition"))
		}
		return false, nil, nil
	})
}

func newWriteFaults(kc *k8sfake.Clientset, dyn *dynamicfake.FakeDynamicClient, at int, kind faultKind) *writeFaults {
	w := &writeFaults{at: at, kind: kind, kc: kc, dyn: dyn, gone: map[string]bool{}, marks: map[int]bool{}}
	apiPreconditions(kc)
	kc.PrependReactor("*", "*", w.react)
	dyn.PrependReactor("*", "*", w.react)
	return w
}

func (w *writeFaults) arm() {
	w.mu.Lock()
	w.armed = true
	w.mu.Unlock()
}

// sweptResources are the resources a restore's publication writes: its
// records, its pods and its routes. Nothing else is counted or faulted,
// so the N-th write is the same write on every run: the event broadcaster
// writes Events asynchronously, at no fixed place among them.
var sweptResources = map[string]bool{"configmaps": true, "pods": true, "dynamoworkermetadatas": true}

func writeKeyOf(a k8stesting.Action) (writeKey, bool) {
	k := writeKey{verb: a.GetVerb(), resource: a.GetResource().Resource, sub: a.GetSubresource(), ns: a.GetNamespace()}
	if !sweptResources[k.resource] {
		return k, false
	}
	switch t := a.(type) {
	case k8stesting.CreateAction:
		if o, ok := t.GetObject().(metav1.Object); ok {
			k.name = o.GetName()
		}
	case k8stesting.UpdateAction:
		if o, ok := t.GetObject().(metav1.Object); ok {
			k.name = o.GetName()
		}
	case k8stesting.PatchAction:
		k.name = t.GetName()
	case k8stesting.DeleteAction:
		k.name = t.GetName()
	default:
		return k, false
	}
	return k, true
}

func (w *writeFaults) react(a k8stesting.Action) (bool, runtime.Object, error) {
	if err := w.followUp(a); err != nil {
		return true, nil, err
	}
	k, write := writeKeyOf(a)
	if !write {
		return false, nil, nil
	}
	w.mu.Lock()
	if !w.armed || w.off {
		w.mu.Unlock()
		return false, nil, nil
	}
	if w.hit != nil && w.kind == faultError && *w.hit == k {
		w.mu.Unlock()
		return true, nil, apierrors.NewInternalError(errors.New("injected: the write keeps failing"))
	}
	if w.hit != nil && w.failAlso != nil && w.failAlso(k) {
		w.seen = append(w.seen, k)
		w.mu.Unlock()
		return true, nil, apierrors.NewInternalError(errors.New("injected: the undo fails too"))
	}
	w.seen = append(w.seen, k)
	n := len(w.seen)
	if pa, ok := a.(k8stesting.PatchAction); ok && k.resource == "pods" && strings.Contains(string(pa.GetPatch()), webhook.CRIURestoredAnnotation) {
		w.marks[n] = true
	}
	w.mu.Unlock()
	if n != w.at {
		return false, nil, nil
	}
	w.mu.Lock()
	w.hit = &k
	if w.before != nil {
		w.atFault = w.before()
	}
	w.mu.Unlock()
	gr := corev1.SchemeGroupVersion.WithResource(k.resource).GroupResource()
	switch w.kind {
	case faultError:
		return true, nil, apierrors.NewInternalError(errors.New("injected: the write fails"))
	case faultNotFound:
		if k.verb != "create" {
			w.mu.Lock()
			w.gone[k.resource+"/"+k.ns+"/"+k.name] = true
			w.mu.Unlock()
			if k.resource == "dynamoworkermetadatas" {
				_ = w.dyn.Tracker().Delete(dynamoWorkerMetadata, k.ns, k.name)
			} else {
				_ = w.kc.Tracker().Delete(corev1.SchemeGroupVersion.WithResource(k.resource), k.ns, k.name)
			}
		}
		return true, nil, apierrors.NewNotFound(gr, k.name)
	case faultTakeover:
		if w.takeover != nil {
			w.takeover()
		}
	}
	if landedFaults[w.kind] {
		return w.land(a, k)
	}
	return false, nil, nil
}

// land applies write a (k) as the API server would, then answers as the
// landed fault kind says, arming its follow-up.
func (w *writeFaults) land(a k8stesting.Action, k writeKey) (bool, runtime.Object, error) {
	if err := precondition(w.kc, a); err != nil {
		return true, nil, err // refused: it does not land
	}
	tracker := w.kc.Tracker()
	if k.resource == "dynamoworkermetadatas" {
		tracker = w.dyn.Tracker()
	}
	if handled, _, err := k8stesting.ObjectReaction(tracker)(a); !handled || err != nil {
		return handled, nil, err // did not land: answered as it is
	}
	w.mu.Lock()
	if w.onLand != nil {
		w.onLand(a)
	}
	gr := corev1.SchemeGroupVersion.WithResource(k.resource).GroupResource()
	unavailable := apierrors.NewServiceUnavailable("injected: the write landed, its reply lost")
	defer w.mu.Unlock()
	switch w.kind {
	case faultLanded401:
		w.next, w.nextVerb, w.nextErr = &k, "get", apierrors.NewUnauthorized("injected: refused once")
		return true, nil, unavailable
	case faultLanded409:
		w.next, w.nextVerb, w.nextErr = &k, "write", apierrors.NewConflict(gr, k.name, errors.New("injected: conflict once"))
		return true, nil, unavailable
	case faultLandedRead500:
		w.next, w.nextVerb, w.nextErr = &k, "get", apierrors.NewInternalError(errors.New("injected: the read fails once"))
		return true, nil, nil
	}
	w.next, w.nextVerb, w.nextErr = &k, "get", apierrors.NewNotFound(gr, k.name) // faultLandedNotFound
	return true, nil, unavailable
}

// followUp is the armed follow-up's error for action a, once.
func (w *writeFaults) followUp(a k8stesting.Action) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.next == nil || w.off || a.GetResource().Resource != w.next.resource || a.GetNamespace() != w.next.ns {
		return nil
	}
	name := ""
	switch a.GetVerb() {
	case "get":
		if w.nextVerb != "get" {
			return nil
		}
		name = a.(k8stesting.GetAction).GetName()
	default:
		k, write := writeKeyOf(a)
		if !write || w.nextVerb != "write" {
			return nil
		}
		name = k.name
	}
	if name != w.next.name {
		return nil
	}
	err := w.nextErr
	w.next = nil
	return err
}

// result is what the run saw, read under w.mu: the write faulted, whether
// the restore was committed at it, and the objects the fault deleted.
func (w *writeFaults) result() (hit *writeKey, atFault bool, gone map[string]bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	gone = map[string]bool{}
	for k, v := range w.gone {
		gone[k] = v
	}
	if w.hit != nil {
		h := *w.hit
		hit = &h
	}
	return hit, w.atFault, gone
}

func (w *writeFaults) writes() []writeKey {
	w.mu.Lock()
	defer w.mu.Unlock()
	return append([]writeKey(nil), w.seen...)
}

// shortRetries makes every retry budget a restore's publication uses
// short, so a write that keeps failing gives up within the test.
func shortPublishRetries(t *testing.T) {
	t.Helper()
	oldReg, oldMark, oldRec := registrationRetry, markRestoredRetry, groupRecordRetry
	t.Cleanup(func() { registrationRetry, markRestoredRetry, groupRecordRetry = oldReg, oldMark, oldRec })
	registrationRetry.first, registrationRetry.most, registrationRetry.total = time.Millisecond, time.Millisecond, 20*time.Millisecond
	markRestoredRetry.first, markRestoredRetry.most, markRestoredRetry.total = time.Millisecond, time.Millisecond, 20*time.Millisecond
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Millisecond, time.Millisecond, 50*time.Millisecond
}

// loggedTo routes a's log into a buffer the test reads.
func loggedTo(a *Agent) *syncBuffer {
	b := &syncBuffer{}
	lg := logrus.New()
	lg.SetOutput(b)
	a.log = lg
	return b
}

type syncBuffer struct {
	mu sync.Mutex
	sb strings.Builder
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.sb.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.sb.String()
}

// observedRestored reports whether the restore was observed restored.
func observedRestored(logs string) bool { return strings.Contains(logs, "outcome=restored") }

// routesOwnedBy lists the DynamoWorkerMetadata objects of ns owned by one
// of uids.
func routesOwnedBy(t *testing.T, dyn *dynamicfake.FakeDynamicClient, ns string, uids ...types.UID) []string {
	t.Helper()
	l, err := dyn.Resource(dynamoWorkerMetadata).Namespace(ns).List(context.Background(), metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, o := range l.Items {
		for _, r := range o.GetOwnerReferences() {
			for _, u := range uids {
				if r.UID == u {
					out = append(out, o.GetName())
				}
			}
		}
	}
	return out
}

// podState is a pod as the sweep judges it: there under uid, marked
// restored, being deleted.
func podState(kc *k8sfake.Clientset, ns, name string, uid types.UID) (there, marked, deleting bool) {
	o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("pods"), ns, name)
	if err != nil {
		return false, false, false
	}
	p := o.(*corev1.Pod)
	if p.UID != uid {
		return false, false, false
	}
	return true, p.Annotations[webhook.CRIURestoredAnnotation] != "", p.DeletionTimestamp != nil
}

// groupSweepRun is one run of the group path with its N-th write after
// the fence failed as kind (at 0: none).
type groupSweepRun struct {
	writes     []writeKey
	hit        *writeKey
	logs       string
	committed  bool // the record named the restored pods at the fault, or does now
	atFault    bool // ... already at the fault
	routes     []string
	ranks      map[string]types.UID
	newer      *corev1.Pod
	newerEntry string
	gone       map[string]bool
	f          *publishFixture
	// before and after are the group record (the attempt's home) at the
	// fence and at the end.
	before, after map[string]string
	// marks are the writes (by number) that marked a rank restored.
	marks map[int]bool
	dyn   *dynamicfake.FakeDynamicClient
	// apiBack makes the API answer again: no write or read is faulted.
	apiBack func()
}

// groupFaults adds to a group sweep run's fault: failReads, when set,
// fails every read it matches once the fault hit (the rollback's reads),
// until apiBack.
type groupFaults struct {
	verifying bool // the first restore, whose service verifies the capture
	failReads func(k8stesting.Action) bool
	// homed: the attempt is homed on its attempt record
	// (rehomeOnTheAttemptRecord), as when its instance has no group
	// record it may act under.
	homed bool
}

func runGroupSweep(t *testing.T, at int, kind faultKind) groupSweepRun {
	t.Helper()
	return runGroupSweepWith(t, at, kind, groupFaults{})
}

func runGroupSweepWith(t *testing.T, at int, kind faultKind, gf groupFaults) groupSweepRun {
	t.Helper()
	shortPublishRetries(t)
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	setRecord(t, f.kc, seededCounters)
	if gf.verifying {
		setRecord(t, f.kc, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": f.leader.Namespace})
	}
	logs := loggedTo(f.c.a)
	dyn := f.c.a.dynClient.(*dynamicfake.FakeDynamicClient)
	ranks := map[string]types.UID{}
	for _, n := range []string{"kimi-0", "kimi-1"} {
		p, err := f.kc.CoreV1().Pods("fn").Get(context.Background(), n, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		ranks[n] = p.UID
	}
	cmGVR := corev1.SchemeGroupVersion.WithResource("configmaps")
	// The commit is the home record's compare-and-swap alone
	// (commitGroupRestore); the pods are named after it. Committed: that
	// update landed. Prepended ahead of the faults and the API server's
	// checks, this observer runs after them, only for a write that lands.
	var landedMu sync.Mutex
	commitLanded := false
	f.kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if onStack("commitGroupRestore") && !onStack("settleAttempt") {
			landedMu.Lock()
			commitLanded = true
			landedMu.Unlock()
		}
		return false, nil, nil
	})
	restoredNow := func() bool {
		landedMu.Lock()
		defer landedMu.Unlock()
		return commitLanded
	}
	w := newWriteFaults(f.kc, dyn, at, kind)
	w.onLand = func(a k8stesting.Action) {
		if a.GetVerb() == "update" && a.GetResource().Resource == "configmaps" && onStack("commitGroupRestore") && !onStack("settleAttempt") {
			landedMu.Lock()
			commitLanded = true
			landedMu.Unlock()
		}
	}
	run := groupSweepRun{f: f, ranks: ranks, dyn: dyn}
	var readsBack atomic.Bool
	if gf.failReads != nil {
		f.kc.PrependReactor("*", "*", failingReads(gf.failReads, func() bool {
			hit, _, _ := w.result()
			return hit != nil && !readsBack.Load()
		}))
	}
	run.apiBack = func() {
		readsBack.Store(true)
		w.mu.Lock()
		w.off = true
		w.mu.Unlock()
	}
	w.before = restoredNow
	w.takeover = func() {
		// A newer attempt of the instance: a new leader pod and its entry,
		// written straight to the tracker (this runs inside a reactor).
		b := f.leader.DeepCopy()
		b.Name, b.UID, b.ResourceVersion = "kimi-0b", "b-kimi-0", ""
		delete(b.Annotations, restoreClaimAnnotation)
		_ = f.kc.Tracker().Add(b)
		run.newer = b
		o, err := f.kc.Tracker().Get(cmGVR, "nvsnap-system", criuGroupConfigMapName("k1"))
		if err != nil {
			return // the record is gone: nothing to take over on
		}
		cm := o.(*corev1.ConfigMap).DeepCopy()
		run.newerEntry = b.Namespace + "/" + string(b.UID) + "@" + time.Now().UTC().Format(time.RFC3339)
		cm.Data[groupAttemptKey(b)] = run.newerEntry
		cm.ResourceVersion = "takeover"
		_ = f.kc.Tracker().Update(cmGVR, cm, "nvsnap-system")
	}
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		if gf.homed {
			rehomeOnTheAttemptRecord(t, f)
		}
		run.before = recordData(f.kc, criuGroupConfigMapName("k1"))
		w.arm()
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	run.after = recordData(f.kc, criuGroupConfigMapName("k1"))
	run.writes, run.logs = w.writes(), logs.String()
	run.hit, run.atFault, run.gone = w.result()
	w.mu.Lock()
	run.marks = maps.Clone(w.marks)
	w.mu.Unlock()
	run.committed = run.atFault || restoredNow()
	run.routes = routesOwnedBy(t, dyn, "fn", ranks["kimi-0"], ranks["kimi-1"])
	return run
}

// judgeGroup checks one group run's final state.
func judgeGroup(t *testing.T, r groupSweepRun, kind faultKind) {
	t.Helper()
	observed := observedRestored(r.logs)
	if observed != r.committed {
		t.Errorf("observed restored=%v, but the commit landed=%v (fault at %v)", observed, r.committed, r.hit)
	}
	if kind == faultTakeover && r.hit != nil && !r.atFault && observed {
		t.Errorf("taken over before its commit (at %v), yet observed restored", r.hit)
	}
	if observed {
		if len(r.routes) < 2 {
			t.Errorf("restored with routes %v; want every rank's route", r.routes)
		}
		if c := claimsLeft(t, r.f.kc); len(c) != 2 {
			t.Errorf("restored with instance claims %v; want every rank's", c)
		}
		for n, uid := range r.ranks {
			if r.gone["pods/fn/"+n] {
				continue // deleted by the fault itself
			}
			there, marked, deleting := podState(r.f.kc, "fn", n, uid)
			if !there || !marked || deleting || r.f.deletes[n] != 0 {
				t.Errorf("restored, but rank %s is there=%v marked=%v deleting=%v deletes=%d", n, there, marked, deleting, r.f.deletes[n])
			}
		}
		return
	}
	if strings.Contains(r.logs, errCommitUnsettled.Error()) {
		// A commit that could not be settled is neither declared nor
		// undone: its ranks keep their restoring claims, and the sweep
		// settles it once the API answers (review of 2de5a983d, F3). It
		// did not land here, so the sweep ends every rank.
		for n, uid := range r.ranks {
			if there, _, deleting := podState(r.f.kc, "fn", n, uid); there && !deleting {
				if phase, tok := podClaim(trackedPod(t, r.f.kc, n)); phase != claimRestoring || tok == "" {
					t.Errorf("an unsettled restore left rank %s without its restoring claim (%q)", n, phase)
				}
			}
		}
		recoverAsAFreshAgent(t, r)
		r.routes = routesOwnedBy(t, r.dyn, "fn", r.ranks["kimi-0"], r.ranks["kimi-1"])
		for n, uid := range r.ranks {
			if there, _, deleting := podState(r.f.kc, "fn", n, uid); there && !deleting {
				t.Errorf("an unsettled restore that did not land: rank %s left running after the sweep (fault at %v)", n, r.hit)
			}
		}
		if len(r.routes) != 0 {
			t.Errorf("an unsettled restore that did not land: routes %v left after the sweep (fault at %v)", r.routes, r.hit)
		}
		// Its instance claims go with their pods (ownerReferences), and a
		// claim of a pod that is gone is taken over (claimInstanceID).
		return
	}
	if len(r.routes) != 0 {
		t.Errorf("not restored, yet routes %v are left (fault at %v)", r.routes, r.hit)
	}
	if c := claimsLeft(t, r.f.kc); len(c) != 0 {
		t.Errorf("not restored, yet its instance claims %v are left (fault at %v)", c, r.hit)
	}
	if d := recordChanged(r.before, r.after); len(d) != 0 && !r.gone["configmaps/nvsnap-system/"+criuGroupConfigMapName("k1")] {
		t.Errorf("an undone restore changed its record beyond the undo's own fields: %v (fault at %v)", d, r.hit)
	}
	for n, uid := range r.ranks {
		there, _, deleting := podState(r.f.kc, "fn", n, uid)
		if there && !deleting {
			t.Errorf("not restored, yet rank %s (UID %s), which runs its restored engine, is left running (fault at %v)", n, uid, r.hit)
		}
	}
	if r.newer != nil {
		if r.f.deletes["kimi-0b"] != 0 {
			t.Errorf("the newer attempt's leader was deleted (deletes=%v)", r.f.deletes)
		}
		o, err := r.f.kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("configmaps"), "nvsnap-system", criuGroupConfigMapName("k1"))
		if err == nil && r.newerEntry != "" {
			if _, driver, _ := parseAttempt(o.(*corev1.ConfigMap).Data[groupAttemptKey(r.newer)]); driver != r.newer.UID {
				t.Errorf("the newer attempt lost the instance: its entry is %q", o.(*corev1.ConfigMap).Data[groupAttemptKey(r.newer)])
			}
		}
	}
}

// Every write of the group path after its fence, failed every way.
func TestRestorePublishSweep_GroupPath(t *testing.T) {
	base := runGroupSweep(t, 0, faultError)
	if !observedRestored(base.logs) || len(base.writes) < 6 {
		t.Fatalf("the unfaulted run: restored=%v after %d writes %v; want a restore with routes, marks and a commit", observedRestored(base.logs), len(base.writes), base.writes)
	}
	t.Logf("%d writes after the fence: %v", len(base.writes), base.writes)
	for _, kind := range faultKinds {
		for n := 1; n <= len(base.writes); n++ {
			t.Run(fmt.Sprintf("%s/%02d", kind, n), func(t *testing.T) {
				judgeGroup(t, runGroupSweep(t, n, kind), kind)
			})
		}
	}
}

// loneSweepRun is one run of the lone-rank path.
type loneSweepRun struct {
	c         *criuAutoRestorer
	writes    []writeKey
	hit       *writeKey
	logs      string
	committed bool
	atFault   bool
	routes    []string
	replaced  types.UID
	kc        *k8sfake.Clientset
	dyn       *dynamicfake.FakeDynamicClient
	deletes   map[types.UID]int
	group     map[string]string
	// claimAttempts is the attempt each instance claim named while the
	// restore ran (claimAttempts).
	claimAttempts []string
	// undoFaulted: the undo of the group record was failed too.
	undoFaulted bool
	// localRecorded: the agent's record of the restore is left;
	// dropFaulted: its undo was failed.
	localRecorded, dropFaulted bool
	// before is the group record at the fence; groupGone: the fault
	// deleted it.
	before    map[string]string
	groupGone bool
}

const loneUID types.UID = "u1"

// loneFaults are the lone sweep's faults besides the at-th write's.
type loneFaults struct {
	// Pod reads fail from the attempted mark through publication.
	markReadOutage bool
	// failAlso fails every matching write after the fault hit.
	failAlso func(writeKey) bool
	// recordWrite and recordDrop fail the agent's record of the restore:
	// its write, and its undo.
	recordWrite, recordDrop error
	// restore, when set, is the restore's own error: nothing published.
	restore error
}

func runLoneSweep(t *testing.T, at int, kind faultKind) loneSweepRun {
	t.Helper()
	return runLoneSweepWith(t, at, kind, loneFaults{})
}

func runLoneSweepWith(t *testing.T, at int, kind faultKind, lf loneFaults) loneSweepRun {
	t.Helper()
	prevW, prevD := writeLoneRestoreRecord, dropLoneRestoreRecord
	t.Cleanup(func() { writeLoneRestoreRecord, dropLoneRestoreRecord = prevW, prevD })
	if lf.recordWrite != nil {
		writeLoneRestoreRecord = func(*criuAutoRestorer, types.UID, restoreRecord) error { return lf.recordWrite }
	}
	if lf.recordDrop != nil {
		dropLoneRestoreRecord = func(*criuAutoRestorer, types.UID) error { return lf.recordDrop }
	}
	shortPublishRetries(t)
	noServiceAccount(t)
	ctx := context.Background()
	src := &Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.5")))}
	data, err := src.recordRegistrations(ctx, []*corev1.Pod{containerModeRank("a", "w-old", "u-old", "10.0.0.5")})
	if err != nil {
		t.Fatal(err)
	}
	data["state"], data["size"], data["checkpoint.0"] = "complete", "1", "abc__20261008-101010"
	for k, v := range seededCounters {
		data[k] = v
	}
	pod := containerModeRank("sr-1", "fn-0", string(loneUID), "10.0.1.5")
	pod.Annotations = map[string]string{webhook.CRIURestoreAnnotation: "abc__20261008-101010", webhook.CRIURestoreContainerAnnotation: "main", webhook.CRIUGroupAnnotation: "k1"}
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	pod.Status.Phase = corev1.PodRunning
	kc := k8sfake.NewSimpleClientset(pod, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"}, Data: data})
	uidDeleteKube(kc)
	dyn := fakeDyn()
	run := loneSweepRun{kc: kc, dyn: dyn, deletes: map[types.UID]int{}}
	podsGVR := corev1.SchemeGroupVersion.WithResource("pods")
	var mu sync.Mutex
	kc.PrependReactor("delete", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		pc := a.(k8stesting.DeleteAction).GetDeleteOptions().Preconditions
		if o, err := kc.Tracker().Get(podsGVR, a.GetNamespace(), a.(k8stesting.DeleteAction).GetName()); err == nil && (pc == nil || pc.UID == nil || *pc.UID == o.(*corev1.Pod).UID) {
			mu.Lock()
			run.deletes[o.(*corev1.Pod).UID]++
			mu.Unlock()
		}
		return false, nil, nil
	})
	markedNow := func() bool {
		_, marked, _ := podState(kc, "sr-1", "fn-0", loneUID)
		return marked
	}
	w := newWriteFaults(kc, dyn, at, kind)
	// The API tracker accepted the commit. A subsequent undo can
	// delete the pod, so the final annotation alone cannot tell us.
	var markLanded atomic.Bool
	w.onLand = func(a k8stesting.Action) {
		if k, ok := writeKeyOf(a); ok && isMark(k) {
			markLanded.Store(true)
		}
	}
	w.failAlso = lf.failAlso
	run.undoFaulted, run.dropFaulted = lf.failAlso != nil, lf.recordDrop != nil
	w.before = markedNow
	w.takeover = func() {
		// The pod replaced under its name: a rollout's new pod, not
		// restored, with a new UID.
		o, err := kc.Tracker().Get(podsGVR, "sr-1", "fn-0")
		if err != nil {
			return
		}
		b := o.(*corev1.Pod).DeepCopy()
		_ = kc.Tracker().Delete(podsGVR, "sr-1", "fn-0")
		b.UID, b.ResourceVersion = "b-u1", ""
		delete(b.Annotations, webhook.CRIURestoredAnnotation)
		_ = kc.Tracker().Add(b)
		run.replaced = b.UID
	}
	a := &Agent{kubeClient: kc, dynClient: dyn, config: Config{CheckpointDir: t.TempDir()}}
	logs := loggedTo(a)
	prev := restoreForRequest
	t.Cleanup(func() { restoreForRequest = prev })
	restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) {
		run.before = recordData(kc, criuGroupConfigMapName("k1"))
		run.claimAttempts = claimAttempts(t, kc)
		w.arm()
		if lf.restore != nil {
			return nil, lf.restore
		}
		return &RestoreResult{}, nil
	}
	run.c = a.criuRestorer()
	if lf.markReadOutage {
		run.c.attempted.Store(loneUID, struct{}{})
		kc.PrependReactor("get", "pods", failingReads(func(k8stesting.Action) bool { return true }, func() bool {
			w.mu.Lock()
			defer w.mu.Unlock()
			return w.hit != nil && !w.off
		}))
	}
	run.c.restore(ctx, "sr-1", "fn-0", loneUID, "abc__20261008-101010", "main", "k1", true)
	if lf.markReadOutage {
		w.mu.Lock()
		w.off = true
		w.mu.Unlock()
	}
	run.writes, run.logs = w.writes(), logs.String()
	var gone map[string]bool
	run.hit, run.atFault, gone = w.result()
	run.groupGone = gone["configmaps/nvsnap-system/"+criuGroupConfigMapName("k1")]
	run.committed = markLanded.Load() || run.atFault || markedNow()
	run.routes = routesOwnedBy(t, dyn, "sr-1", loneUID)
	_, run.localRecorded = a.criuRestorer().restoredRecordOf(loneUID)
	if o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("configmaps"), "nvsnap-system", criuGroupConfigMapName("k1")); err == nil {
		run.group = o.(*corev1.ConfigMap).Data
	}
	return run
}

func judgeLone(t *testing.T, r loneSweepRun, kind faultKind) {
	t.Helper()
	observed := observedRestored(r.logs)
	if observed != r.committed {
		t.Errorf("observed restored=%v, but the mark (the commit) landed=%v (fault at %v)", observed, r.committed, r.hit)
	}
	if observed {
		there, marked, deleting := podState(r.kc, "sr-1", "fn-0", loneUID)
		if r.atFault && kind != faultError && !there {
			// The pod went after its commit (the fault's own doing):
			// nothing of the restore's to judge but its route.
			return
		}
		if len(r.routes) == 0 {
			t.Errorf("restored with no route (fault at %v)", r.hit)
		}
		if c := claimsLeft(t, r.kc); len(c) != 1 {
			t.Errorf("restored with instance claims %v; want its own (fault at %v)", c, r.hit)
		}
		if !there || !marked || deleting || r.deletes[loneUID] != 0 {
			t.Errorf("restored, but the pod is there=%v marked=%v deleting=%v deletes=%d", there, marked, deleting, r.deletes[loneUID])
		}
		return
	}
	if len(r.routes) != 0 {
		t.Errorf("not restored, yet routes %v are left (fault at %v)", r.routes, r.hit)
	}
	if c := claimsLeft(t, r.kc); len(c) != 0 {
		t.Errorf("not restored, yet its instance claims %v are left (fault at %v)", c, r.hit)
	}
	if got := r.group[groupRestoredPodsKey]; got == string(loneUID)+"/main" && !r.undoFaulted {
		t.Errorf("not restored, yet the group record still names the pod (%q; fault at %v)", got, r.hit)
	}
	if d := recordChanged(r.before, r.group); len(d) != 0 && !r.undoFaulted && !r.groupGone {
		t.Errorf("an undone restore changed the group record beyond the undo's own fields: %v (fault at %v)", d, r.hit)
	}
	if r.localRecorded && !r.dropFaulted {
		t.Errorf("not restored, yet the agent's record of the restore is left (fault at %v)", r.hit)
	}
	if there, _, deleting := podState(r.kc, "sr-1", "fn-0", loneUID); there && !deleting {
		t.Errorf("not restored, yet the pod restored into (UID %s) is left running (fault at %v)", loneUID, r.hit)
	}
	if r.replaced != "" {
		if r.deletes[r.replaced] != 0 {
			t.Errorf("the replacement pod %s was deleted", r.replaced)
		}
		if left := routesOwnedBy(t, r.dyn, "sr-1", r.replaced); len(left) != 0 {
			t.Errorf("the replacement pod has routes %v", left)
		}
	}
}

// Every write of the lone path after its fence, failed every way.
func TestRestorePublishSweep_LonePath(t *testing.T) {
	base := runLoneSweep(t, 0, faultError)
	if !observedRestored(base.logs) || len(base.writes) < 2 {
		t.Fatalf("the unfaulted run: restored=%v after %d writes %v; want a restore with a route and a mark", observedRestored(base.logs), len(base.writes), base.writes)
	}
	t.Logf("%d writes after the fence: %v", len(base.writes), base.writes)
	for _, kind := range faultKinds {
		for n := 1; n <= len(base.writes); n++ {
			t.Run(fmt.Sprintf("%s/%02d", kind, n), func(t *testing.T) {
				judgeLone(t, runLoneSweep(t, n, kind), kind)
			})
		}
	}
}

// nthWrite is the index (from 1) of the first write after the fence in
// the unfaulted run that matches, 0 when none does.
func nthWrite(writes []writeKey, match func(writeKey) bool) int {
	for i, w := range writes {
		if match(w) {
			return i + 1
		}
	}
	return 0
}

func isMark(w writeKey) bool {
	return w.verb == "patch" && w.resource == "pods" && w.sub == ""
}

// The lone path's commit, named: the mark fails, the pod is replaced at
// it, or the pod is gone at it. Each undoes the restore: not observed
// restored, its route withdrawn, the pod it restored into not left
// running, a replacement untouched.
func TestRestorePublish_LoneCommitFailuresUndoTheRestore(t *testing.T) {
	n := nthWrite(runLoneSweep(t, 0, faultError).writes, isMark)
	if n == 0 {
		t.Fatal("the unfaulted run never marked the pod")
	}
	for _, tc := range []struct {
		name string
		kind faultKind
	}{{"mark fails", faultError}, {"pod replaced", faultTakeover}, {"pod gone", faultNotFound}} {
		t.Run(tc.name, func(t *testing.T) {
			r := runLoneSweep(t, n, tc.kind)
			if observedRestored(r.logs) {
				t.Errorf("observed restored although its commit failed (%v)", r.hit)
			}
			judgeLone(t, r, tc.kind)
		})
	}
}

// A failure of a bookkeeping write after the commit (the restored
// condition on the lone path, the lease drop on the group path)
// leaves the restore restored and its routes in place.
func TestRestorePublish_BookkeepingFailureAfterTheCommitKeepsTheRestore(t *testing.T) {
	t.Run("lone", func(t *testing.T) {
		base := runLoneSweep(t, 0, faultError)
		mark := nthWrite(base.writes, isMark)
		// The only write after the mark: the restored condition, which
		// the condition reconciler sets again from the mark.
		after := 0
		if mark != 0 && mark < len(base.writes) {
			after = mark + 1
		}
		if after == 0 || base.writes[after-1].sub != "status" {
			t.Fatalf("the unfaulted run has no condition write after its mark: %v", base.writes)
		}
		r := runLoneSweep(t, after, faultError)
		if !observedRestored(r.logs) {
			t.Errorf("a failed bookkeeping write (%v) after the commit undid the restore", r.hit)
		}
		judgeLone(t, r, faultError)
	})
	t.Run("group", func(t *testing.T) {
		base := runGroupSweep(t, 0, faultError)
		// The writes after the last mark; the last one is bookkeeping
		// (the attempt's lease drop or record retirement).
		last := len(base.writes)
		if nthWrite(base.writes[last-1:], isMark) != 0 {
			t.Fatalf("the last write is a mark: %v", base.writes)
		}
		r := runGroupSweep(t, last, faultError)
		if !observedRestored(r.logs) {
			t.Errorf("a failed bookkeeping write (%v) after the commit undid the restore", r.hit)
		}
		judgeGroup(t, r, faultError)
	})
}

func isGroupRecordWrite(w writeKey) bool {
	return w.resource == "configmaps" && w.name == criuGroupConfigMapName("k1")
}

// The lone path's bookkeeping before its commit, failed: the agent's
// record of the restore, or the group record naming the pod, fails; or
// either is written and the mark fails, and the undo of that write fails
// too. Each ends with no route and the pod disposed of by its UID; an undo
// that fails does not stop the others.
func TestRestorePublish_LoneBookkeepingFailuresUndoTheRestore(t *testing.T) {
	base := runLoneSweep(t, 0, faultError)
	mark, rec := nthWrite(base.writes, isMark), nthWrite(base.writes, isGroupRecordWrite)
	if mark == 0 || rec == 0 || rec > mark {
		t.Fatalf("the unfaulted run does not name the pod in the group record before its mark: %v", base.writes)
	}
	injected := errors.New("injected: the node's record fails")
	for _, tc := range []struct {
		name string
		at   int
		kind faultKind
		lf   loneFaults
	}{
		{"the node record fails", 0, faultError, loneFaults{recordWrite: injected}},
		{"the group record fails", rec, faultError, loneFaults{}},
		{"the group record is gone", rec, faultNotFound, loneFaults{}},
		{"the pod is replaced at the group record", rec, faultTakeover, loneFaults{}},
		{"the mark fails and the node record's undo fails", mark, faultError, loneFaults{recordDrop: injected}},
		{"the mark fails and the group record's undo fails", mark, faultError, loneFaults{failAlso: isGroupRecordWrite}},
		{"the pod is gone at the mark and both undos fail", mark, faultNotFound, loneFaults{failAlso: isGroupRecordWrite, recordDrop: injected}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := runLoneSweepWith(t, tc.at, tc.kind, tc.lf)
			if tc.kind == faultNotFound && tc.at == rec {
				// No group record: nothing to name the pod in; the restore
				// goes on to its mark.
				judgeLone(t, r, tc.kind)
				return
			}
			if observedRestored(r.logs) {
				t.Errorf("observed restored although a step before its commit failed (%v)", r.hit)
			}
			judgeLone(t, r, tc.kind)
			if there, _, deleting := podState(r.kc, "sr-1", "fn-0", loneUID); there && !deleting && r.replaced == "" {
				t.Errorf("the pod restored into is not disposed of (fault at %v)", r.hit)
			}
		})
	}
}

// The commit's own rule, apart from any caller: a commit write that
// returns NotFound (its record or pod gone) is not a commit. The lone
// path's write never returns one (markRestoredConfirmed reports a gone pod
// as errRankNotMarked), so its sweep cannot tell; this does. Each failing
// commit runs every undo once, and reports the failure, never restored.
func TestRestorePublish_ACommitThatFailsIsNotCommitted(t *testing.T) {
	gr := corev1.Resource("pods")
	for _, tc := range []struct {
		name string
		err  error
	}{
		{"not found", apierrors.NewNotFound(gr, "fn-0")},
		{"conflict", apierrors.NewConflict(gr, "fn-0", errors.New("taken over"))},
		{"other", errors.New("the write fails")},
		{"not marked", errRankNotMarked},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := &Agent{kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
			var restored, failed, undone int
			func() {
				pub := a.criuRestorer().beginPublish(context.Background(), publishEnd{
					failed:   func(error) { failed++ },
					restored: func() { restored++ },
				}, logrus.NewEntry(a.log))
				defer pub.undoUnlessCommitted()
				if err := pub.step(func() error { return nil }, func() { undone++ }); err != nil {
					t.Fatal(err)
				}
				if err := pub.commit(func() error { return tc.err }); err == nil {
					t.Error("a failed commit returned nil")
				}
			}()
			if restored != 0 || failed != 1 || undone != 1 {
				t.Errorf("restored %d, failed %d, undone %d; want 0, 1, 1", restored, failed, undone)
			}
		})
	}
}

// The sweep counts and faults only the publication's own writes: an Event
// the broadcaster writes, at no fixed place, is neither counted nor
// faulted, so the N-th write is the same on every run.
func TestRestorePublishSweep_CountsOnlyThePublicationsWrites(t *testing.T) {
	kc, dyn := k8sfake.NewSimpleClientset(), fakeDyn()
	w := newWriteFaults(kc, dyn, 1, faultError)
	w.arm()
	ev := &corev1.Event{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "kimi-0.1"}}
	if _, err := kc.CoreV1().Events("fn").Create(context.Background(), ev, metav1.CreateOptions{}); err != nil {
		t.Errorf("an Event was faulted: %v", err)
	}
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Namespace: "nvsnap-system", Name: "x"}}
	if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Create(context.Background(), cm, metav1.CreateOptions{}); err == nil {
		t.Error("the first publication write was not faulted: the Event was counted")
	}
	if got := w.writes(); len(got) != 1 || got[0].resource != "configmaps" {
		t.Errorf("counted %v; want only the ConfigMap", got)
	}
}

// recordData is the data of ConfigMap name in nvsnap-system, nil when it
// is gone.
func recordData(kc *k8sfake.Clientset, name string) map[string]string {
	o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("configmaps"), "nvsnap-system", name)
	if err != nil {
		return nil
	}
	out := map[string]string{}
	for k, v := range o.(*corev1.ConfigMap).Data {
		out[k] = v
	}
	return out
}

// undoField reports a record field an undone restore may change: the
// reason texts of the failure the undo records (recordFailure), a restore
// failure (which may mark the capture failed), the write tokens of its
// writes (groupWritePrefix) and its attempt's own entry and lease, which
// ending it removes. Everything else (restoredPods, the history, the
// counters a commit clears) must be as it was at the fence; the counters
// recordFailure adds to are held to their exact delta (undoCounters).
func undoField(k string) bool {
	switch k {
	case "lastStall", groupRestoreFailuresKey, groupLastRestoreFailureKey, "state", "reason",
		groupLastNodeRefusalKey, groupLastNodeRefusalAtKey:
		return true
	}
	return strings.HasPrefix(k, groupWritePrefix) || strings.HasPrefix(k, claimLeasePrefix) || strings.HasPrefix(k, groupAttemptPrefix)
}

// undoCounters are the counters an undone restore's failure adds one to
// (recordFailure: a stall, or a node's refusal): at most one of them, by
// exactly one. None is ever cleared or lowered before a commit.
var undoCounters = []string{"stalls", groupNodeRefusalsKey}

// seededCounters are the counters and history a record holds at the fence
// in the sweeps: what a commit clears, and an undone restore must leave.
var seededCounters = map[string]string{
	"stalls": "2", "lastStall": "an earlier stall", "replacements": "1",
	groupNodeRefusalsKey: "3", groupLastNodeRefusalKey: "an earlier refusal", groupLastNodeRefusalAtKey: "2026-12-01T00:00:00Z",
	groupRestoresKey: "c0@2026-12-01T00:00:00Z/1s/u-earlier",
}

// recordChanged lists the fields of a record that differ between before
// and after, the undo's own fields aside, and a counter of undoCounters
// that changed by anything but one added to one of them.
func recordChanged(before, after map[string]string) []string {
	var out []string
	added := 0
	for _, k := range undoCounters {
		b, _ := strconv.Atoi(before[k])
		a, _ := strconv.Atoi(after[k])
		switch {
		case before[k] == after[k]:
		case a == b+1:
			added++
		default:
			out = append(out, fmt.Sprintf("%s: %q -> %q (a counter changed by other than one added)", k, before[k], after[k]))
		}
	}
	if added > 1 {
		out = append(out, fmt.Sprintf("more than one counter added to: %v", undoCounters))
	}
	for k, v := range after {
		// A counted failure may include the corresponding bounded
		// diagnostic. It must not update restore history or verification.
		if k == groupRestoreEvidenceKey && added == 1 && v != "" {
			var e gpushareEvidence
			if decodeReport([]byte(v), &e) == nil && !e.Pod.IsZero() {
				continue
			}
		}
		if before[k] != v && !undoField(k) && !slices.Contains(undoCounters, k) {
			out = append(out, fmt.Sprintf("%s: %q -> %q", k, before[k], v))
		}
	}
	for k, v := range before {
		if _, ok := after[k]; !ok && !undoField(k) && !slices.Contains(undoCounters, k) {
			out = append(out, fmt.Sprintf("%s: %q -> (gone)", k, v))
		}
	}
	return out
}

// claimsLeft is the instance claims (claimInstanceID) in kc, of any
// namespace.
func claimsLeft(t *testing.T, kc *k8sfake.Clientset) []string {
	t.Helper()
	cms, err := kc.CoreV1().ConfigMaps("").List(context.Background(), metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, cm := range cms.Items {
		if strings.HasPrefix(cm.Name, instanceClaimPrefix) {
			out = append(out, cm.Namespace+"/"+cm.Name)
		}
	}
	return out
}

// claimAttempts is the attempt (instanceClaimAttempt) each instance claim
// in kc names.
func claimAttempts(t *testing.T, kc *k8sfake.Clientset) []string {
	t.Helper()
	cms, err := kc.CoreV1().ConfigMaps("").List(context.Background(), metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, cm := range cms.Items {
		if strings.HasPrefix(cm.Name, instanceClaimPrefix) {
			out = append(out, cm.Data[instanceClaimAttempt])
		}
	}
	return out
}

// The instance claims a restore takes name its attempt (#4187 review E1):
// a group restore's, its attempt token, the one its ranks' restore claims
// name; a lone restore's, a nonce of its own, so two restores of one pod
// are two attempts.
func TestRestorePublish_TheClaimsNameTheRestoreAttempt(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	ran := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran = true
		pods, err := f.kc.CoreV1().Pods("fn").List(context.Background(), metav1.ListOptions{})
		if err != nil {
			t.Fatal(err)
		}
		tokens := map[string]bool{}
		for _, p := range pods.Items {
			if _, tok, ok := strings.Cut(p.Annotations[restoreClaimAnnotation], " "); ok {
				tokens[tok] = true
			}
		}
		got := claimAttempts(t, f.kc)
		if len(tokens) != 1 || len(got) == 0 {
			t.Fatalf("ranks' attempt tokens %v, instance claims' attempts %v: want one token and claims", tokens, got)
		}
		for _, a := range got {
			if !tokens[a] {
				t.Errorf("an instance claim names attempt %q, want the group restore's token %v", a, tokens)
			}
		}
		return nil, errors.New("restore failed")
	}
	f.run(t)
	if !ran {
		t.Fatal("the group restore did not run")
	}
	r1 := runLoneSweepWith(t, 0, faultError, loneFaults{restore: errors.New("restore failed")})
	r2 := runLoneSweepWith(t, 0, faultError, loneFaults{restore: errors.New("restore failed")})
	if len(r1.claimAttempts) == 0 || len(r2.claimAttempts) == 0 {
		t.Fatalf("lone restores ran with claims %v, %v: want claims", r1.claimAttempts, r2.claimAttempts)
	}
	for _, a := range r1.claimAttempts {
		if a == "" || slices.Contains(r2.claimAttempts, a) {
			t.Errorf("two lone restores of one pod name attempts %v and %v: want two attempts", r1.claimAttempts, r2.claimAttempts)
		}
	}
}

// A restore that fails before it publishes, a group's or a lone rank's,
// leaves none of the instance claims taken for its registrations
// (writeRegistrations): a later restore of the capture is not refused
// for them while the pod lives on cold (#4187 review D2).
func TestRestorePublish_AFailedRestoreLeavesNoClaim(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		if len(claimsLeft(t, f.kc)) == 0 {
			t.Error("the group restore ran with no instance claim taken")
		}
		return nil, errors.New("restore failed")
	}
	f.run(t)
	if c := claimsLeft(t, f.kc); len(c) != 0 {
		t.Errorf("a failed group restore left claims %v", c)
	}
	r := runLoneSweepWith(t, 0, faultError, loneFaults{restore: errors.New("restore failed")})
	if r.committed || len(r.routes) != 0 {
		t.Fatalf("a failed lone restore was published: committed=%v routes=%v", r.committed, r.routes)
	}
	if c := claimsLeft(t, r.kc); len(c) != 0 {
		t.Errorf("a failed lone restore left claims %v", c)
	}
}

// Patch and delete actions also implement client-go's GetAction. A read
// fault must wait for a GET, and a conflict must reach either write.
func TestRestorePublishSweep_FollowUpUsesTheVerb(t *testing.T) {
	ctx := context.Background()
	for _, verb := range []string{"patch", "delete"} {
		for _, kind := range []faultKind{faultLanded401, faultLanded409} {
			t.Run(verb+"/"+string(kind), func(t *testing.T) {
				p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "p"}}
				kc := k8sfake.NewSimpleClientset(p)
				pods := kc.CoreV1().Pods(p.Namespace)
				w := newWriteFaults(kc, fakeDyn(), 1, kind)
				w.arm()
				write := func() error {
					if verb == "delete" {
						return pods.Delete(ctx, p.Name, metav1.DeleteOptions{})
					}
					_, err := pods.Patch(ctx, p.Name, types.MergePatchType, []byte(`{"metadata":{"labels":{"k":"v"}}}`), metav1.PatchOptions{})
					return err
				}
				if err := write(); !apierrors.IsServiceUnavailable(err) {
					t.Fatalf("first write: %v", err)
				}
				err := write()
				if kind == faultLanded409 {
					if !apierrors.IsConflict(err) {
						t.Errorf("retry: got %v, want conflict", err)
					}
				} else {
					if verb == "patch" && err != nil || verb == "delete" && !apierrors.IsNotFound(err) {
						t.Errorf("retry consumed a read fault: %v", err)
					}
					if _, err = pods.Get(ctx, p.Name, metav1.GetOptions{}); !apierrors.IsUnauthorized(err) {
						t.Errorf("read: got %v, want unauthorized", err)
					}
				}
			})
		}
	}
}

// A lost mark reply cannot undo a committed restore. Even if disposal
// would fail too, the ready pod must keep its registration and watch.
func TestRestorePublish_LandedLoneMark(t *testing.T) {
	setDeleteRetry(t, time.Millisecond, time.Millisecond, 20*time.Millisecond)
	n := nthWrite(runLoneSweep(t, 0, faultError).writes, isMark)
	if n == 0 {
		t.Fatal("missing mark")
	}
	for _, kind := range []faultKind{faultLanded401, faultLanded409, faultLandedRead500, faultLandedNotFound} {
		for _, blockDelete := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/blockDelete=%v", kind, blockDelete), func(t *testing.T) {
				lf := loneFaults{}
				if blockDelete {
					lf.failAlso = func(k writeKey) bool { return k.resource == "pods" && (k.verb == "delete" || k.verb == "patch") }
				}
				r := runLoneSweepWith(t, n, kind, lf)
				if r.hit == nil || !isMark(*r.hit) || !r.committed {
					t.Fatalf("commit fault missed: %v", r.hit)
				}
				judgeLone(t, r, kind)
				if !r.localRecorded || r.group[groupRestoredPodsKey] != string(loneUID)+"/main" {
					t.Errorf("committed rank lost local record or pod list: local=%v, pods=%q", r.localRecorded, r.group[groupRestoredPodsKey])
				}
			})
		}
	}
}

// The API is unreadable all the way through the decision. Once reads
// recover, a stale event must not restore or unpublish a marked pod.
// Recover only the mark and its original provisional group write.
func TestRestorePublish_LoneMarkReadOutage(t *testing.T) {
	n := nthWrite(runLoneSweep(t, 0, faultError).writes, isMark)
	for _, kind := range []faultKind{faultLanded401, faultError} {
		t.Run(string(kind), func(t *testing.T) {
			r := runLoneSweepWith(t, n, kind, loneFaults{markReadOutage: true})
			landed := kind == faultLanded401
			there, marked, deleting := podState(r.kc, "sr-1", "fn-0", loneUID)
			if !there || marked != landed || deleting || observedRestored(r.logs) || !r.localRecorded || len(r.routes) != 1 || len(claimsLeft(t, r.kc)) != 1 || r.group[groupRestoredPodsKey] != "u1/main" {
				t.Fatalf("uncertain commit decided: there=%v marked=%v deleting=%v routes=%v recorded=%v logs=%s", there, marked, deleting, r.routes, r.localRecorded, r.logs)
			}
			p, err := r.kc.CoreV1().Pods("sr-1").Get(t.Context(), "fn-0", metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			delete(p.Annotations, webhook.CRIURestoredAnnotation) // stale event
			w := r.group[groupRestoredPodsByKey]
			if w == "" {
				t.Fatal("missing unsettled writer")
			}
			var replayed atomic.Bool
			restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) {
				replayed.Store(true)
				return nil, errNotPlaceholder
			}
			r.c.consider(t.Context(), p)
			var d map[string]string
			for until := time.Now().Add(2 * time.Second); time.Now().Before(until); {
				d = recordData(r.kc, criuGroupConfigMapName("k1"))
				if d[groupRestoredPodsPrevPrefix+w] == "" {
					break
				}
				time.Sleep(5 * time.Millisecond)
			}
			there, marked, deleting = podState(r.kc, "sr-1", "fn-0", loneUID)
			if replayed.Load() || d[groupRestoredPodsPrevPrefix+w] != "" || d[groupRestoredPodsByKey] != "" || d[groupRestoredPodsKey] != "u1/main" || !there || !marked || deleting || len(routesOwnedBy(t, r.dyn, "sr-1", loneUID)) != 1 {
				t.Errorf("replayed=%v there=%v marked=%v deleting=%v writer=%q", replayed.Load(), there, marked, deleting, d[groupRestoredPodsByKey])
			}
		})
	}
}

// A client can retry a sent patch internally and expose only the
// terminal response. Check the exact mark, the pod and the claim for
// both a rank and the shared lone/namespace writer.
func TestMarkRestored_SettleTerminalPatch(t *testing.T) {
	shortPublishRetries(t)
	for _, rank := range []bool{false, true} {
		for _, outcome := range []string{"landed", "landed then absent", "refused", "replaced", "different mark"} {
			t.Run(fmt.Sprintf("rank=%v/%s", rank, outcome), func(t *testing.T) {
				p := kubeRank("fn", "worker", "old", "10.0.0.1", "kubernetes")
				p.Annotations = map[string]string{restoreClaimAnnotation: claimRestoring + " token"}
				kc := k8sfake.NewSimpleClientset(p)
				a := &Agent{kubeClient: kc}
				var transientAbsence bool
				kc.PrependReactor("get", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
					if transientAbsence {
						transientAbsence = false
						return true, nil, apierrors.NewNotFound(corev1.Resource("pods"), p.Name)
					}
					return false, nil, nil
				})
				kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
					if act.GetSubresource() != "" {
						return false, nil, nil
					}
					if outcome != "refused" {
						if handled, _, err := k8stesting.ObjectReaction(kc.Tracker())(act); !handled || err != nil {
							t.Fatalf("patch: %v", err)
						}
						transientAbsence = outcome == "landed then absent"
						if outcome == "replaced" || outcome == "different mark" {
							gvr := act.GetResource()
							o, err := kc.Tracker().Get(gvr, p.Namespace, p.Name)
							if err != nil {
								t.Fatal(err)
							}
							cur := o.(*corev1.Pod)
							if outcome == "replaced" {
								cur.UID = "new"
							} else {
								cur.Annotations[webhook.CRIURestoredAnnotation] = "different"
							}
							if e := kc.Tracker().Update(gvr, cur, p.Namespace); e != nil {
								t.Fatal(e)
							}
						}
					}
					return true, nil, apierrors.NewConflict(corev1.Resource("pods"), p.Name, errors.New("terminal reply"))
				})
				err := a.markRestoredWith(t.Context(), p.Namespace, p.Name, p.UID, time.Now(), rank, quietEntry())
				got, getErr := kc.CoreV1().Pods(p.Namespace).Get(t.Context(), p.Name, metav1.GetOptions{})
				if getErr != nil {
					t.Fatal(getErr)
				}
				ok := outcome == "landed" || outcome == "landed then absent"
				if (err == nil) != ok || restoredByCondition(got) != ok || errors.Is(err, errRankNotMarked) != (outcome == "replaced") {
					t.Fatalf("mark error=%v restored condition=%v", err, restoredByCondition(got))
				}
				if ok && (got.Annotations[restoreClaimAnnotation] != "") != rank {
					t.Error("wrong rank claim state")
				}
			})
		}
	}
}

// A retry may publish only the original resumed container. Pending
// phases and read failures can clear. A restart after the restore
// proves that the original worker has already died.
func TestPendingLoneMark_RechecksTheWorker(t *testing.T) {
	for _, tc := range []string{"pending", "unknown", "unreadable", "forgotten", "changed record", "changed checkpoint", "cold", "different mark", "restarted"} {
		t.Run(tc, func(t *testing.T) {
			p := idPlaceholder("worker", idNewIP)
			kc := k8sfake.NewSimpleClientset(p, sharedNamespace())
			c := idAgent(t, kc, false).criuRestorer()
			uid := p.UID
			rec := restoreRecord{Checkpoint: "ck", Container: "main", Namespace: p.Namespace, Pod: p.Name, At: time.Now().UTC()}
			m := &pendingLoneMark{record: rec, group: idKey, at: rec.At}
			if tc == "changed record" {
				rec.Container = "new"
			}
			if err := c.recordRestore(uid, rec); err != nil {
				t.Fatal(err)
			}
			c.attempted.Store(uid, struct{}{})
			switch tc {
			case "pending":
				p.Status.Phase = corev1.PodPending
			case "unknown":
				p.Status.Phase = corev1.PodUnknown
			case "changed checkpoint":
				p.Annotations[webhook.CRIURestoreAnnotation] = "new"
			case "cold":
				p.Annotations[webhook.ColdStartedAnnotation] = "started"
			case "different mark":
				p.Annotations[webhook.CRIURestoredAnnotation] = "other"
			case "restarted":
				p.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "main", RestartCount: 1, LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{FinishedAt: metav1.NewTime(rec.At.Add(time.Second))}}}}
			case "unreadable":
				kc.PrependReactor("get", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
					return true, nil, apierrors.NewServiceUnavailable("unavailable")
				})
			case "forgotten":
				c.forgetPod(p)
			}
			if err := kc.Tracker().Update(podsGVR, p, p.Namespace); err != nil {
				t.Fatal(err)
			}
			c.retryLoneMark(t.Context(), uid, m)
			v, present := c.attempted.Load(uid)
			transient := tc == "pending" || tc == "unknown" || tc == "unreadable"
			if !present || (v == m) != transient {
				t.Errorf("another restore possible or retry state incorrect, present=%v pending=%v", present, v == m)
			}
			there, marked, deleting := podState(kc, p.Namespace, p.Name, uid)
			if tc == "restarted" {
				if there && !deleting {
					t.Error("worker restarted but stale pod was kept")
				}
			} else if !there || deleting || marked != (tc == "different mark") {
				t.Error("unexpected publication or disposal")
			}
			for _, act := range kc.Actions() {
				if act.GetVerb() == "patch" && act.GetResource().Resource == "pods" {
					t.Errorf("patched an ineligible pod (%s)", act.GetSubresource())
				}
			}
		})
	}
}

// After a container restart, a failed disposal leaves an unmarked
// pod. Recovery must retry only its disposal, even after agent restart.
func TestPendingLoneMark_FailedDisposal(t *testing.T) {
	for _, restart := range []bool{false, true} {
		t.Run(fmt.Sprintf("restart=%v", restart), func(t *testing.T) {
			p := idPlaceholder("worker", idNewIP)
			uid := p.UID
			rec := restoreRecord{Checkpoint: "ck", Container: "main", Namespace: p.Namespace, Pod: p.Name, At: time.Now().UTC()}
			p.Status.ContainerStatuses = []corev1.ContainerStatus{{
				Name: "main", RestartCount: 1,
				State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}},
				LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{
					FinishedAt: metav1.NewTime(rec.At.Add(time.Second)),
				}},
			}}
			name := criuGroupConfigMapName(idKey)
			kc := k8sfake.NewSimpleClientset(p, sharedNamespace(), &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Namespace: "nvsnap-system", Name: name}, Data: map[string]string{"state": "complete", "size": "1", "checkpoint.0": "ck"}})
			c := idAgent(t, kc, false).criuRestorer()
			if err := c.recordRestore(uid, rec); err != nil {
				t.Fatal(err)
			}
			c.attempted.Store(uid, &pendingLoneMark{record: rec, group: idKey, at: rec.At})
			var reads, restores atomic.Int32
			kc.PrependReactor("get", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
				// Evidence collection can read the pod before disposal.
				// Target the first read after the failure is recorded.
				if recordData(kc, name)[groupRestoreFailuresKey] == "1" && reads.Add(1) == 1 {
					return true, nil, apierrors.NewInternalError(errors.New("failed disposal read"))
				}
				return false, nil, nil
			})
			previous := restoreForRequest
			t.Cleanup(func() { restoreForRequest = previous })
			restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) {
				restores.Add(1)
				return &RestoreResult{}, nil
			}
			c.consider(t.Context(), p)
			waitFor := func(done func() bool) {
				for until := time.Now().Add(2 * time.Second); time.Now().Before(until) && !done(); {
					time.Sleep(time.Millisecond)
				}
			}
			// Let the first event finish persisting both record copies and
			// rearming the retry before delivering the next event.
			waitFor(func() bool {
				value, _ := c.attempted.Load(uid)
				_, pending := value.(*pendingLoneMark)
				return pending
			})
			first, ok := c.restoredRecordOf(uid)
			if !ok || !first.Failed || !first.UnmarkedFailure || reads.Load() != 1 || recordData(kc, name)[groupRestoreFailuresKey] != "1" {
				t.Fatalf("failed disposal not reproduced, record=%v reads=%d state=%v", first, reads.Load(), recordData(kc, name))
			}
			if restart {
				dir := c.a.config.CheckpointDir
				c = idAgent(t, kc, false).criuRestorer()
				c.a.config.CheckpointDir = dir
			}
			c.verdicts.Store(string(uid)+"\x00ck\x00"+idKey, "")
			c.attempted.Store("fetch/ck", struct{}{})
			c.consider(t.Context(), p)
			waitFor(func() bool { _, ok := c.restoredRecordOf(uid); return !ok || restores.Load() != 0 })
			there, marked, deleting := podState(kc, p.Namespace, p.Name, uid)
			_, recorded := c.restoredRecordOf(uid)
			if there && !deleting || marked || recorded || restores.Load() != 0 || recordData(kc, name)[groupRestoreFailuresKey] != "1" || reads.Load() > 5 {
				t.Fatalf("stale worker present=%v marked=%v deleting=%v recorded=%v restores=%d reads=%d failures=%s", there, marked, deleting, recorded, restores.Load(), reads.Load(), recordData(kc, name)[groupRestoreFailuresKey])
			}
		})
	}
}
