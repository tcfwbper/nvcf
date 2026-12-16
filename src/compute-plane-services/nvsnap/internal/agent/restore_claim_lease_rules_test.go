// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The lease as another node's agent sees it (restore_claim.go), from the
// review of caadf4167 (rev4187p): a reader times a lease value on its own
// clock, the running attempt stops before its lease can look expired, a
// pod being deleted is never marked, and a record in use is never retired.

import (
	"context"
	"errors"
	"fmt"
	"maps"
	goruntime "runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// otherAgent is the agent of another node on the same API: it runs no
// attempt and has seen no lease yet.
func otherAgent(f *publishFixture) *criuAutoRestorer { return &criuAutoRestorer{a: f.c.a} }

// sweepAs runs the claim sweep on pod name as agent c, past its throttle,
// on a node that runs no pod of the fixture.
func sweepAs(t *testing.T, c *criuAutoRestorer, f *publishFixture, name string) {
	t.Helper()
	p := trackedPod(t, f.kc, name)
	node := c.a.config.NodeName
	c.a.config.NodeName = "another-node"
	defer func() { c.a.config.NodeName = node }()
	c.claimSweptAt.Delete(p.UID)
	c.considerRestoringClaim(context.Background(), p)
}

// gracefulDelete makes a delete of pod name what the API server does for
// a pod with a grace period: the pod stays, same UID, with a
// DeletionTimestamp. It returns the count of such deletes.
func gracefulDelete(t *testing.T, f *publishFixture, name string) *int {
	t.Helper()
	n := 0
	f.kc.PrependReactor("delete", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		d := act.(k8stesting.DeleteAction)
		if d.GetName() != name {
			return false, nil, nil
		}
		o, err := f.kc.Tracker().Get(podsGVR, d.GetNamespace(), name)
		if err != nil {
			return false, nil, nil
		}
		p := o.(*corev1.Pod).DeepCopy()
		if pc := d.GetDeleteOptions().Preconditions; pc != nil && pc.ResourceVersion != nil && *pc.ResourceVersion != p.ResourceVersion {
			return true, nil, apierrors.NewConflict(corev1.Resource("pods"), name, errors.New("Precondition failed: ResourceVersion"))
		}
		n++
		now := metav1.Now()
		p.DeletionTimestamp = &now
		p.ResourceVersion += "d"
		_ = f.kc.Tracker().Update(podsGVR, p, d.GetNamespace())
		return true, nil, nil
	})
	return &n
}

func captureLogs(f *publishFixture) *strings.Builder {
	var logs strings.Builder
	lg := logrus.New()
	lg.SetOutput(&logs)
	f.c.a.log = lg
	return &logs
}

// While the attempt runs and renews its lease, the follower's own agent
// keeps the restoring pod.
func TestRestoreClaim_AnotherNodesSweepKeepsALiveAttemptsRestoringPod(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	dels := gracefulDelete(t, f, "kimi-1")
	other := otherAgent(f)
	swept := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		token := attemptToken(groupData(t, f.kc)[groupAttemptKey(f.leader)])
		if got := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]; got != claimRestoring+" "+token {
			t.Errorf("follower claim %q, want this attempt's restoring claim", got)
		}
		sweepAs(t, other, f, "kimi-1")
		swept = true
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	if !swept {
		t.Fatal("the restore never ran: the case proves nothing")
	}
	if *dels != 0 {
		t.Errorf("the follower's agent deleted the restoring pod of a live attempt (deletes=%d)", *dels)
	}
}

// P2 (rev4187p). No renewal lands for a TTL while the attempt runs: the
// follower's agent, which saw the lease unchanged for the TTL, deletes the
// restoring pod. The attempt has stopped by then (its last renewal is
// older than the TTL less the margin): it marks nothing, publishes no
// route and is never observed restored.
func TestRestoreClaim_ALapsedLeaseIsNeverObservedRestoredOnATerminatingRank(t *testing.T) {
	shortLease(t, time.Hour, 30*time.Millisecond) // no renewal lands within the TTL
	f := newPublishFixture(t, nil, nil)
	dels := gracefulDelete(t, f, "kimi-1")
	logs := captureLogs(f)
	other := otherAgent(f)
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		sweepAs(t, other, f, "kimi-1") // sees the lease: live
		time.Sleep(2 * claimLeaseTTL)
		sweepAs(t, other, f, "kimi-1") // the same value a TTL on: expired
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	p := trackedPod(t, f.kc, "kimi-1")
	if *dels == 0 {
		t.Fatal("the follower's agent did not delete the pod of a lapsed lease: the case below proves nothing")
	}
	if strings.Contains(logs.String(), "outcome=restored") {
		t.Errorf("observed restored with rank kimi-1 deleted mid-restore (terminating %v, mark %q, record restoredPods %q)",
			p.DeletionTimestamp != nil, p.Annotations[webhook.CRIURestoredAnnotation], groupData(t, f.kc)[groupRestoredPodsKey])
	}
	if p.Annotations[webhook.CRIURestoredAnnotation] != "" {
		t.Errorf("mark %q on a rank being deleted", p.Annotations[webhook.CRIURestoredAnnotation])
	}
	if slices.Contains(f.routesLeft(t), "kimi-1") {
		t.Error("a route left for a rank being deleted")
	}
}

// The running attempt checks its own renewals: with none landing for the
// TTL less the margin, it publishes nothing more and is not restored,
// whether or not any reader acted.
func TestRestoreClaim_AnAttemptWhoseLeaseLapsedStops(t *testing.T) {
	shortLease(t, time.Hour, 40*time.Millisecond)
	f := newPublishFixture(t, nil, nil)
	logs := captureLogs(f)
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		time.Sleep(claimLeaseTTL)
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	if strings.Contains(logs.String(), "outcome=restored") {
		t.Error("observed restored although its lease lapsed")
	}
	if !strings.Contains(logs.String(), errLeaseLapsed.Error()) {
		t.Errorf("the attempt did not end on its lapsed lease:\n%s", logs.String())
	}
}

// A renewing attempt is never stopped by its own lease check.
func TestRestoreClaim_ARenewedLeaseNeverStopsTheAttempt(t *testing.T) {
	shortLease(t, 5*time.Millisecond, 200*time.Millisecond)
	f := newPublishFixture(t, nil, nil)
	logs := captureLogs(f)
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		time.Sleep(3 * claimLeaseTTL)
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	if !strings.Contains(logs.String(), "outcome=restored") {
		t.Errorf("a restore whose lease was renewed was not restored:\n%s", logs.String())
	}
}

// No clock skew: a lease is judged by when this agent saw its value
// change, never by the time the value names. A value naming a time long
// past is live when first seen; a value naming a time ahead of this
// agent's clock is expired once seen unchanged for the TTL; a renewal
// (a new value) is live again. pruneLeases follows the same rule.
func TestRestoreClaim_ALeaseIsJudgedByWhenItWasSeenNotByTheTimeItNames(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	const tok = "fn/kimi-0@2026-12-12T00:00:00Z#a"
	setClaim(t, f.kc, "kimi-1", claimRestoring+" "+tok)
	live := func() bool {
		t.Helper()
		ok, err := f.c.claimLive(ctx, trackedPod(t, f.kc, "kimi-1"), tok)
		if err != nil {
			t.Fatal(err)
		}
		return ok
	}
	setLease(t, f.kc, tok, time.Now().Add(-24*time.Hour)) // a writer whose clock is a day behind
	if !live() {
		t.Error("a lease first seen now was taken as expired by the time it names")
	}
	setLease(t, f.kc, tok, time.Now().Add(24*time.Hour)) // a writer a day ahead
	seenUnchanged(t, f, tok, 2*claimLeaseTTL)
	if live() {
		t.Error("a lease seen unchanged for two TTLs was taken as live by the time it names")
	}
	setLease(t, f.kc, tok, time.Now().Add(24*time.Hour).Add(time.Second)) // renewed
	if !live() {
		t.Error("a renewed lease was not live")
	}
	d := map[string]string{leaseKey("x"): time.Now().Add(-24 * time.Hour).Format(time.RFC3339Nano), leaseKey("y"): "ahead"}
	f.c.leaseSeen.Store("k1\x00"+leaseKey("y"), leaseSighting{v: "ahead", at: time.Now().Add(-2 * claimLeaseTTL)})
	f.c.pruneLeases("k1", d)
	if _, ok := d[leaseKey("x")]; !ok {
		t.Error("pruned a lease first seen now")
	}
	if _, ok := d[leaseKey("y")]; ok {
		t.Error("kept a lease seen unchanged for two TTLs")
	}
}

// P3 (rev4187p). The group record goes while the attempt runs: its lease
// goes with it, so its claims are not live (one rule: the lease), and the
// attempt, which can no longer tell whether it is current, is never
// observed restored.
func TestRestoreClaim_ARecordGoneMidRestoreEndsTheAttempt(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	gracefulDelete(t, f, "kimi-1")
	logs := captureLogs(f)
	gone := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		if err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Delete(context.Background(), criuGroupConfigMapName("k1"), metav1.DeleteOptions{}); err != nil {
			t.Fatal(err)
		}
		gone = true
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	if !gone {
		t.Fatal("the record was never deleted: the case proves nothing")
	}
	if strings.Contains(logs.String(), "outcome=restored") {
		t.Error("observed restored although its record and lease went mid-restore")
	}
	if len(f.marks) != 0 {
		t.Errorf("marks %v: a restore whose record went mid-restore marked pods restored", f.marks)
	}
}

// With no record and no lease, a claim is not live: a restoring pod is
// deleted, a pod only claimed released.
func TestRestoreClaim_WithNoRecordAClaimIsNotLive(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	tok := newAttemptHead(f.leader)
	if err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Delete(context.Background(), criuGroupConfigMapName("k1"), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	setClaim(t, f.kc, "kimi-1", claimRestoring+" "+tok)
	sweepAs(t, otherAgent(f), f, "kimi-1")
	if f.deletes["kimi-1"] == 0 {
		t.Error("a restoring pod of an attempt with no record was kept")
	}
	setClaim(t, f.kc, "kimi-0", claimChosen+" "+tok)
	sweepAs(t, otherAgent(f), f, "kimi-0")
	if v, ok := trackedPod(t, f.kc, "kimi-0").Annotations[restoreClaimAnnotation]; ok {
		t.Errorf("claim %q: a pod only claimed, with no record, was not released", v)
	}
	if f.deletes["kimi-0"] != 0 {
		t.Error("a pod only claimed was deleted")
	}
}

// P2 (rev4187q). With no group record the attempt still has a lease, on
// the key's attempt record. Its agent restarts between the marks: the
// leader is marked, the follower on node B is still restoring. B's own
// agent (it sees only B's pods) sees the lease unchanged for a TTL and
// deletes the follower.
func TestRestoreClaim_NoRecordRestartBetweenTheMarksIsEndedByTheFollowersAgent(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	ctx := context.Background()
	if err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Delete(ctx, criuGroupConfigMapName("k1"), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	ok, tok, err := f.c.beginAttemptToken(ctx, "k1", f.leader)
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	rec, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, attemptRecordName("k1"), metav1.GetOptions{})
	if err != nil || rec.Data[leaseKey(tok)] == "" || attemptToken(rec.Data[groupAttemptKey(f.leader)]) != tok {
		t.Fatalf("no attempt record with the attempt's entry and lease: %v %v", err, rec)
	}
	l := trackedPod(t, f.kc, "kimi-0")
	l.Annotations[webhook.CRIURestoredAnnotation] = time.Now().UTC().Format(time.RFC3339)
	if err := f.kc.Tracker().Update(podsGVR, l, "fn"); err != nil {
		t.Fatal(err)
	}
	setClaim(t, f.kc, "kimi-1", claimRestoring+" "+tok)
	b := otherAgent(f) // node B's agent; the restarted agent runs no attempt
	sweepAs(t, b, f, "kimi-1")
	if f.deletes["kimi-1"] != 0 {
		t.Fatal("deleted on the lease's first sighting")
	}
	b.leaseSeen.Store(attemptRecordName("k1")+"\x00"+leaseKey(tok), leaseSighting{v: rec.Data[leaseKey(tok)], at: time.Now().Add(-2 * claimLeaseTTL)})
	sweepAs(t, b, f, "kimi-1")
	if f.deletes["kimi-1"] == 0 {
		t.Error("the follower of an attempt a restart cut short, with no group record, was kept")
	}
}

// The reviewer's form of it: no record of any kind; the follower's agent
// deletes the follower at once.
func TestRestoreClaim_NoRecordAtAllRestartBetweenTheMarksIsEnded(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	tok := newAttemptHead(f.leader)
	if err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Delete(context.Background(), criuGroupConfigMapName("k1"), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	l := trackedPod(t, f.kc, "kimi-0")
	l.Annotations[webhook.CRIURestoredAnnotation] = time.Now().UTC().Format(time.RFC3339)
	delete(l.Annotations, restoreClaimAnnotation)
	if err := f.kc.Tracker().Update(podsGVR, l, "fn"); err != nil {
		t.Fatal(err)
	}
	setClaim(t, f.kc, "kimi-1", claimRestoring+" "+tok)
	sweepAsOwnAgent(t, f, "kimi-0")
	sweepAsOwnAgent(t, f, "kimi-1")
	if f.deletes["kimi-1"] == 0 {
		t.Errorf("deletes=%v: the follower of an attempt cut short between the marks, with no record, was kept", f.deletes)
	}
}

// Every attempt has its entry and lease: with no group record, or one the
// leader may not act under, on the key's attempt record, which its end
// retires.
func TestRestoreClaim_AnAttemptWithNoGroupRecordHasALeaseAndItsRecordIsRetired(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	if err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Delete(ctx, criuGroupConfigMapName("k1"), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	var during map[string]string
	f.kc.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		rec := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
		if rec.Name == attemptRecordName("k1") {
			if rec.Labels[attemptRecordLabel] != "true" || rec.Labels["app.kubernetes.io/managed-by"] != "" {
				t.Errorf("attempt record labels %v: it must not read as a group record", rec.Labels)
			}
			during = maps.Clone(rec.Data)
		}
		return false, nil, nil
	})
	f.run(t)
	tok := attemptToken(during[groupAttemptKey(f.leader)])
	if tok == "" || during[leaseKey(tok)] == "" {
		t.Fatalf("attempt record %v: no entry and lease", during)
	}
	if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, attemptRecordName("k1"), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("the attempt record outlived its attempt: %v", err)
	}
}

// The record sweep retires an attempt record whose leases are no longer
// live (its attempt died with its agent), and keeps one with a live lease.
func TestRetireAttemptRecords_RetiresOnlyRecordsWithoutALiveLease(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	mk := func(key, lease string) {
		t.Helper()
		cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: attemptRecordName(key), Namespace: "nvsnap-system",
			Labels: map[string]string{attemptRecordLabel: "true"}}, Data: map[string]string{leaseKey("t-" + key): lease}}
		if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Create(ctx, cm, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	mk("dead", "v1")
	mk("live", "v2")
	f.c.leaseSeen.Store(attemptRecordName("dead")+"\x00"+leaseKey("t-dead"), leaseSighting{v: "v1", at: time.Now().Add(-2 * claimLeaseTTL)})
	f.c.retireAttemptRecords(ctx)
	if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, attemptRecordName("dead"), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("an attempt record with only an expired lease was kept: %v", err)
	}
	if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, attemptRecordName("live"), metav1.GetOptions{}); err != nil {
		t.Errorf("an attempt record with a live lease was retired: %v", err)
	}
}

// P4 (rev4187p). Idle retirement takes a record a restore runs under as in
// use: a complete record last captured eight days ago, with a fresh
// attempt and lease, is kept.
func TestRetireIdleRecords_ARecordARestoreRunsUnderIsInUse(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	ok, token, err := f.c.beginAttemptToken(ctx, "k1", f.leader)
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	cm, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	cm.Data["state"] = criuGroupStateComplete
	cm.Data["startedAt"] = time.Now().Add(-8 * 24 * time.Hour).UTC().Format(time.RFC3339)
	cm.CreationTimestamp = metav1.NewTime(time.Now().Add(-9 * 24 * time.Hour))
	if cm, err = f.kc.CoreV1().ConfigMaps("nvsnap-system").Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if cm.Data[leaseKey(token)] == "" {
		t.Fatal("no lease: the case proves nothing")
	}
	f.c.a.retireIdleRecords(ctx, []corev1.ConfigMap{*cm}, time.Now())
	if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{}); apierrors.IsNotFound(err) {
		t.Error("a record with a live attempt (entry and fresh lease) was retired as idle")
	}
}

// recordLastUse counts a lease renewal and an attempt's start as use, and
// both age: a record whose last attempt and lease are older than
// idleRecordAge is idle again.
func TestRecordLastUse_CountsAttemptsAndLeases(t *testing.T) {
	old := time.Now().Add(-9 * 24 * time.Hour).UTC()
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{CreationTimestamp: metav1.NewTime(old)}, Data: map[string]string{
		"startedAt": old.Format(time.RFC3339),
	}}
	if got := recordLastUse(cm); !got.Equal(old.Truncate(time.Second)) && !got.Equal(old) {
		t.Fatalf("lastUse %v, want the creation %v", got, old)
	}
	lease := time.Now().Add(-time.Minute).UTC()
	cm.Data[leaseKey("t")] = lease.Format(time.RFC3339Nano) + "#ab"
	if got := recordLastUse(cm); !got.Equal(lease) {
		t.Errorf("lastUse %v, want the lease renewal %v", got, lease)
	}
	delete(cm.Data, leaseKey("t"))
	start := time.Now().Add(-time.Hour).UTC().Truncate(time.Second)
	cm.Data[groupAttemptPrefix+"x"] = "fn/u@" + start.Format(time.RFC3339) + "#n;u,v"
	if got := recordLastUse(cm); !got.Equal(start) {
		t.Errorf("lastUse %v, want the attempt's start %v", got, start)
	}
}

// P5 (rev4187p). The ended claim of a marked rank, written with the
// resourceVersion of endGroup's List, meets a conflict (a status write in
// between): it is read again and written, so a delete that then fails
// leaves the rank an exit.
func TestRestoreClaim_TheEndedClaimIsWrittenAgainAfterAConflict(t *testing.T) {
	setDeleteRetry(t, time.Millisecond, 2*time.Millisecond, 10*time.Millisecond)
	var f *publishFixture
	f = newPublishFixture(t, nil, func(n int) {
		if n == 2 {
			f.supersede(t, false)
		}
	})
	f.kc.PrependReactor("delete", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.DeleteAction).GetName() == "kimi-1" {
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		return false, nil, nil
	})
	conflicts := 0
	f.kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if p := act.(k8stesting.PatchAction); p.GetName() == "kimi-1" && strings.Contains(string(p.GetPatch()), endedTokenTag) && conflicts == 0 {
			conflicts++
			return true, nil, apierrors.NewConflict(corev1.Resource("pods"), "kimi-1", errors.New("the object has been modified"))
		}
		return false, nil, nil
	})
	uidDeleteKube(f.kc)
	f.run(t)
	p := trackedPod(t, f.kc, "kimi-1")
	if conflicts == 0 || p.Annotations[webhook.CRIURestoredAnnotation] == "" {
		t.Fatalf("conflicts=%d mark=%q: the case below proves nothing", conflicts, p.Annotations[webhook.CRIURestoredAnnotation])
	}
	if phase, token := podClaim(p); phase != claimRestoring || !strings.Contains(token, endedTokenTag) {
		t.Errorf("claim %q after a conflict on the ended-claim write and a failed delete: the marked restored rank has no exit", p.Annotations[restoreClaimAnnotation])
	}
}

// endedRun runs an attempt superseded after its marks, whose delete of
// kimi-1 fails, with change applied to kimi-1 on the first conflict of its
// ended-claim write. It returns kimi-1 after the run.
func endedRun(t *testing.T, change func(p *corev1.Pod)) *corev1.Pod {
	t.Helper()
	setDeleteRetry(t, time.Millisecond, 2*time.Millisecond, 10*time.Millisecond)
	var f *publishFixture
	f = newPublishFixture(t, nil, func(n int) {
		if n == 2 {
			f.supersede(t, false)
		}
	})
	f.kc.PrependReactor("delete", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.DeleteAction).GetName() == "kimi-1" {
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		return false, nil, nil
	})
	conflicts := 0
	f.kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if p := act.(k8stesting.PatchAction); p.GetName() == "kimi-1" && strings.Contains(string(p.GetPatch()), endedTokenTag) && conflicts == 0 {
			conflicts++
			cur := trackedPod(t, f.kc, "kimi-1")
			change(cur)
			cur.ResourceVersion += "c"
			if err := f.kc.Tracker().Update(podsGVR, cur, "fn"); err != nil {
				t.Fatal(err)
			}
			return true, nil, apierrors.NewConflict(corev1.Resource("pods"), "kimi-1", errors.New("the object has been modified"))
		}
		return false, nil, nil
	})
	uidDeleteKube(f.kc)
	f.run(t)
	if conflicts == 0 {
		t.Fatal("no ended-claim write: the case proves nothing")
	}
	return trackedPod(t, f.kc, "kimi-1")
}

// The ended claim, read again after a conflict, is not written over a
// claim the pod got since (that claim has its own exit), nor on a pod
// being deleted since.
func TestRestoreClaim_TheEndedClaimLeavesAPodChangedSince(t *testing.T) {
	const other = claimChosen + " fn/other@2026-12-12T00:00:00Z#o"
	p := endedRun(t, func(p *corev1.Pod) { p.Annotations[restoreClaimAnnotation] = other })
	if got := p.Annotations[restoreClaimAnnotation]; got != other {
		t.Errorf("claim %q: the ended claim was written over a claim the pod got since", got)
	}
	p = endedRun(t, func(p *corev1.Pod) {
		now := metav1.Now()
		p.DeletionTimestamp = &now
	})
	if _, token := podClaim(p); strings.Contains(token, endedTokenTag) {
		t.Errorf("claim %q written on a pod being deleted since", p.Annotations[restoreClaimAnnotation])
	}
}

// A pod being deleted is never marked restored: markRestoredConfirmed
// reports it not marked, and writes nothing.
func TestMarkRestoredConfirmed_APodBeingDeletedIsNotMarked(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	p := trackedPod(t, f.kc, "kimi-1")
	now := metav1.Now()
	p.DeletionTimestamp = &now
	if err := f.kc.Tracker().Update(podsGVR, p, "fn"); err != nil {
		t.Fatal(err)
	}
	err := f.c.a.markRestoredConfirmed(context.Background(), "fn", "kimi-1", p.UID, time.Now(), logrus.NewEntry(logrus.New()))
	if !errors.Is(err, errRankNotMarked) {
		t.Errorf("err = %v, want errRankNotMarked", err)
	}
	if v := trackedPod(t, f.kc, "kimi-1").Annotations[webhook.CRIURestoredAnnotation]; v != "" {
		t.Errorf("mark %q written on a pod being deleted", v)
	}
}

// A pod whose delete starts between markRestoredConfirmed's read and its
// write is not marked either: the pod as written is being deleted.
func TestMarkRestoredConfirmed_APodDeletedDuringTheMarkIsNotMarked(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	p := trackedPod(t, f.kc, "kimi-1")
	f.kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.PatchAction).GetName() == "kimi-1" {
			cur := trackedPod(t, f.kc, "kimi-1")
			if cur.DeletionTimestamp == nil {
				now := metav1.Now()
				cur.DeletionTimestamp = &now
				if err := f.kc.Tracker().Update(podsGVR, cur, "fn"); err != nil {
					t.Fatal(err)
				}
			}
		}
		return false, nil, nil
	})
	err := f.c.a.markRestoredConfirmed(context.Background(), "fn", "kimi-1", p.UID, time.Now(), logrus.NewEntry(logrus.New()))
	if trackedPod(t, f.kc, "kimi-1").DeletionTimestamp == nil {
		t.Fatal("the delete never started: the case proves nothing")
	}
	if !errors.Is(err, errRankNotMarked) {
		t.Errorf("err = %v, want errRankNotMarked: a pod being deleted was reported marked", err)
	}
	if c := trackedPod(t, f.kc, "kimi-1"); restoredConditionTrue(c) {
		t.Error("the restored condition was set on a pod being deleted")
	}
}

// slowRecordWrites makes every write of group record k1 land, then answer
// after delay; it returns a snapshot of the times the writes landed.
func slowRecordWrites(t *testing.T, f *publishFixture, delay time.Duration) func() []time.Time {
	t.Helper()
	var mu sync.Mutex
	var landed []time.Time
	cms := corev1.SchemeGroupVersion.WithResource("configmaps")
	f.kc.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		u := act.(k8stesting.UpdateAction)
		if u.GetObject().(metav1.Object).GetName() != criuGroupConfigMapName("k1") {
			return false, nil, nil
		}
		if err := f.kc.Tracker().Update(cms, u.GetObject(), u.GetNamespace()); err != nil {
			return true, nil, err
		}
		mu.Lock()
		landed = append(landed, time.Now())
		mu.Unlock()
		time.Sleep(delay)
		return true, u.GetObject(), nil
	})
	return func() []time.Time {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(landed)
	}
}

// A renewal, and the first lease write, are timed from before the write
// is sent, not from when its answer comes: a reader may have seen the
// value since it landed.
func TestRestoreClaim_ALeaseWriteIsTimedFromBeforeItIsSent(t *testing.T) {
	shortLease(t, 5*time.Millisecond, time.Hour)
	f := newPublishFixture(t, nil, nil)
	landed := slowRecordWrites(t, f, 40*time.Millisecond)
	ok, token, err := f.c.beginAttemptToken(context.Background(), "k1", f.leader)
	if err != nil || !ok || len(landed()) != 1 {
		t.Fatalf("beginAttemptToken = %v, %v; writes %d", ok, err, len(landed()))
	}
	at := func() time.Time {
		o, _ := f.c.leaseRenewed.Load(f.leader.UID)
		return o.(leaseRenewal).at
	}
	if first := landed()[0]; at().After(first) {
		t.Errorf("first lease timed %v after it landed", at().Sub(first))
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { defer close(done); f.c.renewLease(ctx, "k1", f.leader, token, logrus.NewEntry(logrus.New())) }()
	deadline := time.Now().Add(5 * time.Second)
	for len(landed()) < 3 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	cancel()
	<-done
	if w := landed(); len(w) < 2 || at().After(w[len(w)-1]) {
		t.Errorf("renewal timed after the write landed (writes %d)", len(w))
	}
}

// A lapse is final: the attempt's renewal stops without writing, and a
// renewal recorded later does not revive the token.
func TestRestoreClaim_ALapsedLeaseIsNeverRenewedAgain(t *testing.T) {
	shortLease(t, 5*time.Millisecond, time.Second)
	f := newPublishFixture(t, nil, nil)
	ok, token, err := f.c.beginAttemptToken(context.Background(), "k1", f.leader)
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	f.c.leaseRenewed.Store(f.leader.UID, leaseRenewal{token: token, at: time.Now().Add(-claimLeaseTTL)})
	before := groupData(t, f.kc)[leaseKey(token)]
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	f.c.renewLease(ctx, "k1", f.leader, token, logrus.NewEntry(logrus.New()))
	if ctx.Err() != nil {
		t.Fatal("the renewal of a lapsed lease never stopped")
	}
	if got := groupData(t, f.kc)[leaseKey(token)]; got != before {
		t.Errorf("lease %q renewed to %q after it lapsed", before, got)
	}
	f.c.renewed(f.leader.UID, token, time.Now())
	if !f.c.leaseLapsed(f.leader.UID) {
		t.Error("a later renewal revived a lapsed token")
	}
}

// The attempt's end waits for a renewal in flight: no lease is written
// after the attempt drops it, and no renewal is recorded after it. The
// renewal is held at its write until after the restore returned.
func TestRestoreClaim_NoRenewalLandsAfterTheAttemptEnds(t *testing.T) {
	shortLease(t, 2*time.Millisecond, time.Hour)
	f := newPublishFixture(t, nil, nil)
	var hold atomicBool
	entered, release, landed := make(chan struct{}), make(chan struct{}), make(chan struct{})
	var once sync.Once
	cms := corev1.SchemeGroupVersion.WithResource("configmaps")
	f.kc.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		u := act.(k8stesting.UpdateAction)
		if !hold.get() || u.GetObject().(metav1.Object).GetName() != criuGroupConfigMapName("k1") ||
			!slices.ContainsFunc(mapKeys(u.GetObject().(*corev1.ConfigMap).Data), func(k string) bool { return strings.HasPrefix(k, claimLeasePrefix) }) {
			return false, nil, nil
		}
		first := false
		once.Do(func() { first = true })
		if !first {
			return false, nil, nil
		}
		close(entered)
		<-release
		err := f.kc.Tracker().Update(cms, u.GetObject(), u.GetNamespace())
		close(landed)
		if err != nil {
			return true, nil, err
		}
		return true, u.GetObject(), nil
	})
	var token string
	ran := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran = true
		token = attemptToken(groupData(t, f.kc)[groupAttemptKey(f.leader)])
		hold.set(true)
		select {
		case <-entered: // a renewal is at its write
		case <-time.After(5 * time.Second):
			t.Error("no renewal reached its write")
		}
		return &GroupRestoreResult{}, nil
	}
	stop, stopped := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(stopped)
		select {
		case <-entered:
		case <-stop: // the test ended without a renewal at its write
			return
		}
		// After the restore returned: its end either waits for this
		// write (joined) or has already dropped the lease.
		time.Sleep(50 * time.Millisecond)
		close(release)
	}()
	t.Cleanup(func() { close(stop); <-stopped })
	f.run(t)
	if !ran {
		t.Fatal("the restore never ran: the case proves nothing")
	}
	select {
	case <-landed:
	case <-time.After(5 * time.Second):
		t.Fatal("the held renewal never landed")
	}
	if v, ok := groupData(t, f.kc)[leaseKey(token)]; ok {
		t.Errorf("lease %q written after the attempt ended", v)
	}
	if _, ok := f.c.leaseRenewed.Load(f.leader.UID); ok {
		t.Error("a renewal recorded after the attempt ended")
	}
}

type atomicBool struct {
	mu sync.Mutex
	v  bool
}

func (b *atomicBool) set(v bool) { b.mu.Lock(); b.v = v; b.mu.Unlock() }
func (b *atomicBool) get() bool  { b.mu.Lock(); defer b.mu.Unlock(); return b.v }

func mapKeys(d map[string]string) []string {
	ks := make([]string, 0, len(d))
	for k := range d {
		ks = append(ks, k)
	}
	return ks
}

// Q2 (rev4187q). attemptStillCurrent checks the lapse after its record
// read too: the read may take groupRecordRetry.total, far past the margin.
func TestRestoreClaim_AttemptStillCurrentChecksTheLapseAfterItsRead(t *testing.T) {
	shortLease(t, time.Hour, 200*time.Millisecond) // lapse bound 150 ms
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	ok, token, err := f.c.beginAttemptToken(ctx, "k1", f.leader)
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	f.kc.PrependReactor("get", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		time.Sleep(300 * time.Millisecond) // a slow (or retried) record read
		return false, nil, nil
	})
	err = f.c.attemptStillCurrent(ctx, "k1", f.leader, token)
	if !f.c.leaseLapsed(f.leader.UID) {
		t.Fatal("not lapsed after the read: the case proves nothing")
	}
	if !errors.Is(err, errLeaseLapsed) {
		t.Errorf("attemptStillCurrent = %v after a read that outlasted the lease TTL: the attempt publishes past its own lapse bound", err)
	}
}

// Q3 (rev4187q). An attempt's end forgets only its own renewal: a next
// attempt of the same leader that began meanwhile keeps its own, and so
// its lapse check.
func TestRestoreClaim_AnEndingAttemptKeepsTheNextAttemptsRenewal(t *testing.T) {
	shortLease(t, time.Hour, 100*time.Millisecond)
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	ok, token, err := f.c.beginAttemptToken(ctx, "k1", f.leader) // attempt #2 begins
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	// Attempt #1's deferred end, same leader, after #2 began.
	f.c.forgetRenewal(f.leader.UID, "fn/kimi-0@2026-12-12T00:00:00Z#attempt1")
	// #2's renewals fail from now on.
	f.kc.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewServiceUnavailable("down")
	})
	time.Sleep(2 * claimLeaseTTL) // any reader has expired #2's lease by now
	if err := f.c.attemptStillCurrent(ctx, "k1", f.leader, token); !errors.Is(err, errLeaseLapsed) {
		t.Errorf("attemptStillCurrent = %v two TTLs after #2's only lease write: #2's own-lapse check is off", err)
	}
}

// Q4 (rev4187q). A sighting goes only once its lease or record is seen
// gone: a dead lease whose value is still current stays dead.
func TestRestoreClaim_ADeadLeaseStaysDeadWhileItsValueIsCurrent(t *testing.T) {
	c := &criuAutoRestorer{}
	c.leaseSeen.Store("k1\x00dead", leaseSighting{v: "v-dead", at: time.Now().Add(-11 * claimLeaseTTL)})
	if c.leaseLive("k1", "dead", "v-dead") {
		t.Fatal("control: a lease seen unchanged for 11 TTLs is live")
	}
	c.leaseLive("k2", "other", "v-other") // other sightings prune nothing
	if c.leaseLive("k1", "dead", "v-dead") {
		t.Error("a lease seen unchanged for 11 TTLs is live again after an unrelated sighting pruned it")
	}
}

// Sanity: a normal run marks the leader (kimi-0) before the follower, so
// "leader marked, follower restoring" is the state an agent restart
// between the marks leaves.
func TestRestoreGroup_LeaderIsMarkedFirst(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	f.run(t)
	if len(f.marks) < 2 || f.marks[0] != "kimi-0" {
		t.Fatalf("marks %v: the leader is not marked first", f.marks)
	}
}

// Q1 (rev4187q). No record at all: the driver's agent restarts after it
// marked the leader and before it marked the follower on another node.
// The leader holds no claim, so the driver's own agent has nothing to
// sweep; the follower's own agent must end the follower, since a claim
// with no record has no live lease (one rule, no judging by the driver).
func TestRestoreClaim_NoRecordRestartBetweenTheMarksDeletesTheFollower(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	tok := newAttemptHead(f.leader)
	if err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Delete(context.Background(), criuGroupConfigMapName("k1"), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	l := trackedPod(t, f.kc, "kimi-0")
	l.Annotations[webhook.CRIURestoredAnnotation] = time.Now().UTC().Format(time.RFC3339)
	delete(l.Annotations, restoreClaimAnnotation)
	if err := f.kc.Tracker().Update(podsGVR, l, "fn"); err != nil {
		t.Fatal(err)
	}
	setClaim(t, f.kc, "kimi-1", claimRestoring+" "+tok)
	// The restarted agent of the driver's node, then the follower's agent,
	// sweep once each.
	sweepAsOwnAgent(t, f, "kimi-0")
	sweepAsOwnAgent(t, f, "kimi-1")
	if f.deletes["kimi-1"] == 0 {
		t.Errorf("deletes=%v: with no record, the follower of an attempt an agent restart cut short between the marks is kept", f.deletes)
	}
}

// An attempt whose leader may not act under the group record that is
// there (groupRecordRefusal) still has its entry and lease, on the key's
// attempt record, and writes nothing on the group record.
func TestRestoreClaim_AnAttemptRefusedTheGroupRecordHasALeaseOnItsAttemptRecord(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	leader := f.leader.DeepCopy()
	delete(leader.Annotations, cacheURIAnnotation)
	leader.Annotations[webhook.CRIURestoreAnnotation] = "a-checkpoint-the-record-does-not-list"
	if why, err := f.c.groupRecordRefusal(ctx, leader, "k1"); why == "" || err != nil {
		t.Fatalf("groupRecordRefusal = %q, %v: the leader is not refused", why, err)
	}
	ok, token, err := f.c.beginAttemptToken(ctx, "k1", leader)
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	rec, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, attemptRecordName("k1"), metav1.GetOptions{})
	if err != nil || rec.Data[leaseKey(token)] == "" || attemptToken(rec.Data[groupAttemptKey(leader)]) != token {
		t.Fatalf("attempt record %v, %v: no entry and lease of the refused attempt", rec, err)
	}
	grp, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, written := grp.Data[leaseKey(token)]; written {
		t.Errorf("a refused attempt wrote its lease on the group record it may not act under")
	}
}

// An ending attempt leaves its key's attempt record to another attempt
// whose lease in it is live, and retires it once none is.
func TestRetireAttemptRecord_KeepsARecordAnotherAttemptHoldsALiveLeaseIn(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: attemptRecordName("k2"), Namespace: "nvsnap-system",
		Labels: map[string]string{attemptRecordLabel: "true"}}, Data: map[string]string{leaseKey("t-other"): "v1"}}
	if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Create(ctx, cm, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	log := logrus.NewEntry(logrus.New())
	f.c.retireAttemptRecord(ctx, "k2", log)
	if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, attemptRecordName("k2"), metav1.GetOptions{}); err != nil {
		t.Fatalf("an attempt record holding another attempt's live lease was retired: %v", err)
	}
	f.c.leaseSeen.Store(attemptRecordName("k2")+"\x00"+leaseKey("t-other"), leaseSighting{v: "v1", at: time.Now().Add(-2 * claimLeaseTTL)})
	f.c.retireAttemptRecord(ctx, "k2", log)
	if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, attemptRecordName("k2"), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("an attempt record with only an expired lease was kept: %v", err)
	}
}

// A claim read with no record forgets this agent's sightings of that
// key's leases: they are never seen again, and would stay for good.
func TestRestoreClaim_NoRecordForgetsTheKeysSightings(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	tok := newAttemptHead(f.leader)
	f.c.leaseSeen.Store(criuGroupConfigMapName("k1")+"\x00"+leaseKey(tok), leaseSighting{v: "v1", at: time.Now()})
	f.c.leaseSeen.Store(attemptRecordName("k1")+"\x00"+leaseKey(tok), leaseSighting{v: "v1", at: time.Now()})
	f.c.leaseSeen.Store(criuGroupConfigMapName("k9")+"\x00"+leaseKey(tok), leaseSighting{v: "v1", at: time.Now()})
	if err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Delete(ctx, criuGroupConfigMapName("k1"), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	if live, err := f.c.claimLive(ctx, trackedPod(t, f.kc, "kimi-1"), tok); live || err != nil {
		t.Fatalf("claimLive = %v, %v with no record", live, err)
	}
	for _, rec := range []string{criuGroupConfigMapName("k1"), attemptRecordName("k1")} {
		if _, kept := f.c.leaseSeen.Load(rec + "\x00" + leaseKey(tok)); kept {
			t.Errorf("a sighting of a lease on %s, gone, was kept", rec)
		}
	}
	if _, kept := f.c.leaseSeen.Load(criuGroupConfigMapName("k9") + "\x00" + leaseKey(tok)); !kept {
		t.Error("a sighting of another key's lease was dropped")
	}
}

// A record (group and attempt) gone before the attempt records its ranks,
// or between its two checks before the restore, ends the attempt before
// the restore runs: no record is not live, NotFound included.
func TestRestoreClaim_ARecordGoneBeforeTheRestoreRunsNothing(t *testing.T) {
	for _, at := range []int{1, 2} {
		t.Run(fmt.Sprintf("call %d", at), func(t *testing.T) {
			f := newPublishFixture(t, nil, nil)
			uidDeleteKube(f.kc)
			ran := false
			restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
				ran = true
				return &GroupRestoreResult{}, nil
			}
			saved := restoreSharedReason
			t.Cleanup(func() { restoreSharedReason = saved })
			calls, gone := 0, false
			restoreSharedReason = func(*criuAutoRestorer, context.Context, *corev1.Pod, string) (string, error) {
				// Call 1: after beginAttempt, before the ranks are
				// recorded. Call 2: after the first check, before the last.
				if calls++; calls == at {
					for _, n := range []string{criuGroupConfigMapName("k1"), attemptRecordName("k1")} {
						err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Delete(context.Background(), n, metav1.DeleteOptions{})
						gone = gone || err == nil
					}
				}
				return "", nil
			}
			f.run(t)
			if !gone || calls < at {
				t.Fatalf("calls=%d gone=%v: the record was never deleted where the case needs it", calls, gone)
			}
			if ran {
				t.Error("an attempt whose record went before the restore ran the restore")
			}
			if len(f.marks) != 0 || len(f.creates) != 0 {
				t.Errorf("marks=%v creates=%v: it published", f.marks, f.creates)
			}
			if at == 1 && len(f.deletes) != 0 {
				// Nothing chosen or claimed yet: the leader's next event
				// tries again.
				t.Errorf("deletes=%v: an attempt that could not record its ranks deleted pods", f.deletes)
			}
		})
	}
}

// A record gone at the last check before the restore (the second
// attemptStillCurrent read) ends the attempt there: NotFound is not
// current either.
func TestRestoreClaim_ARecordGoneAtTheLastCheckRunsNothing(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	ran := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran = true
		return &GroupRestoreResult{}, nil
	}
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	checks, gone := 0, false
	f.kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.GetAction).GetName() != criuGroupConfigMapName("k1") || !calledFrom("attemptStillCurrent") {
			return false, nil, nil
		}
		if checks++; checks == 2 {
			for _, n := range []string{criuGroupConfigMapName("k1"), attemptRecordName("k1")} {
				gone = f.kc.Tracker().Delete(gvr, "nvsnap-system", n) == nil || gone
			}
		}
		return false, nil, nil
	})
	f.run(t)
	if !gone {
		t.Fatalf("checks=%d: the record was never deleted at the last check", checks)
	}
	if ran || len(f.marks) != 0 {
		t.Errorf("ran=%v marks=%v: an attempt whose record went at its last check restored", ran, f.marks)
	}
}

// calledFrom reports whether a function whose name ends in fn is on the
// caller's stack.
func calledFrom(fn string) bool {
	pcs := make([]uintptr, 64)
	frames := goruntime.CallersFrames(pcs[:goruntime.Callers(2, pcs)])
	for {
		fr, more := frames.Next()
		if strings.HasSuffix(fr.Function, "."+fn) {
			return true
		}
		if !more {
			return false
		}
	}
}

// Retiring an attempt record forgets only its own leases' sightings: an
// expired lease on a group record of the same key stays expired.
func TestRetireAttemptRecords_KeepsTheGroupRecordsSightings(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: attemptRecordName("k1"), Namespace: "nvsnap-system",
		Labels: map[string]string{attemptRecordLabel: "true"}}, Data: map[string]string{leaseKey("t-attempt"): "v1"}}
	if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Create(ctx, cm, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-2 * claimLeaseTTL)
	f.c.leaseSeen.Store(attemptRecordName("k1")+"\x00"+leaseKey("t-attempt"), leaseSighting{v: "v1", at: old})
	f.c.leaseSeen.Store(criuGroupConfigMapName("k1")+"\x00"+leaseKey("t-group"), leaseSighting{v: "g1", at: old})
	f.c.retireAttemptRecords(ctx)
	if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, attemptRecordName("k1"), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Fatalf("the attempt record with only an expired lease was kept: %v", err)
	}
	if _, kept := f.c.leaseSeen.Load(attemptRecordName("k1") + "\x00" + leaseKey("t-attempt")); kept {
		t.Error("the retired record's sighting was kept")
	}
	if f.c.leaseLive(criuGroupConfigMapName("k1"), leaseKey("t-group"), "g1") {
		t.Error("an expired lease on the group record of the same key is live again after the attempt record was retired")
	}
}

// rev4187r P3-2. An attempt refused the group record that is there
// writes its entry and lease on the attempt record (beginAttemptToken);
// every reader and writer after it (claimLive, renewLease,
// attemptStillCurrent, dropLease) finds them there (leaseRecordOf): the
// lease is seen live, and the attempt's end drops it.
func TestRestoreClaim_ARefusedAttemptsLeaseIsSeenWhereItWasWritten(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	leader := f.leader.DeepCopy()
	delete(leader.Annotations, cacheURIAnnotation)
	leader.Annotations[webhook.CRIURestoreAnnotation] = "a-checkpoint-the-record-does-not-list"
	ok, token, err := f.c.beginAttemptToken(ctx, "k1", leader)
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	p := trackedPod(t, f.kc, "kimi-1")
	p.Annotations[restoreClaimAnnotation] = claimRestoring + " " + token
	if live, err := otherAgent(f).claimLive(ctx, p, token); !live || err != nil {
		t.Errorf("claimLive = %v, %v for an attempt whose lease was just written (on its attempt record)", live, err)
	}
	log := logrus.NewEntry(logrus.New())
	f.c.dropLease(ctx, "k1", token, log)
	rec, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, attemptRecordName("k1"), metav1.GetOptions{})
	if err == nil && rec.Data[leaseKey(token)] != "" {
		t.Errorf("dropLease left the ended attempt's lease on its attempt record (it updated the group record)")
	}
}

// rev4187r P3-4 (rev4187t P3-1). The sighting of a lease its record no
// longer holds, as read, goes at once: no write is needed for that.
func TestRestoreClaim_SightingsOfPrunedLeasesGo(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	lk := leaseKey("t-gone")
	f.c.leaseLive("k1", lk, "v1")
	d := map[string]string{} // the lease was dropped by its attempt
	f.c.pruneLeases("k1", d)
	n := 0
	f.c.leaseSeen.Range(func(_, _ any) bool { n++; return true })
	if n != 0 {
		t.Errorf("%d sightings kept for leases no record holds any more", n)
	}
}

// A lease pruned by the write being prepared is still in the record until
// that write lands: its sighting stays until then (forgetSightings), or
// it would be live again for a TTL should the write fail.
func TestRestoreClaim_ALeasePrunedNowIsForgottenOnlyOnceItsWriteLands(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	lk := leaseKey("t-stale")
	id := "k1\x00" + lk
	f.c.leaseSeen.Store(id, leaseSighting{v: "v1", at: time.Now().Add(-2 * claimLeaseTTL)})
	d := map[string]string{lk: "v1"}
	gone := f.c.pruneLeases("k1", d)
	if _, held := d[lk]; held {
		t.Fatal("a lease seen unchanged for two TTLs was not pruned")
	}
	if _, ok := f.c.leaseSeen.Load(id); !ok {
		t.Error("the sighting of a lease pruned by a write not yet landed went before the write")
	}
	if !slices.Contains(gone, id) {
		t.Errorf("gone = %v, want %q to forget once the write lands", gone, id)
	}
	f.c.forgetSightings(gone)
	if _, ok := f.c.leaseSeen.Load(id); ok {
		t.Error("the sighting stayed after its write landed")
	}
}

// rev4187r P3-3. A running attempt whose entry and lease are gone from
// its record (taken over by a new capture, takeGroupRecord replacing its
// data) is not current to itself either (attemptHeld), as it is not live
// to every other agent.
func TestRestoreClaim_AnAttemptWhoseEntryIsGoneIsNotCurrent(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	ok, token, err := f.c.beginAttemptToken(ctx, "k1", f.leader)
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	cms := f.kc.CoreV1().ConfigMaps("nvsnap-system")
	rec, err := cms.Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	delete(rec.Data, groupAttemptKey(f.leader))
	delete(rec.Data, leaseKey(token))
	if _, err := cms.Update(ctx, rec, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	p := trackedPod(t, f.kc, "kimi-1")
	if live, _ := otherAgent(f).claimLive(ctx, p, token); live {
		t.Fatal("precondition: another agent should see the attempt as not live")
	}
	if err := f.c.attemptStillCurrent(ctx, "k1", f.leader, token); err == nil {
		t.Error("attemptStillCurrent = nil for an attempt whose entry and lease are gone, which every other agent takes as not live")
	}
}

// An attempt whose entry its record still holds, but whose lease was
// pruned, is found on that record (leaseRecordOf by entry too): it is not
// taken as superseded by the group record that never held it.
func TestRestoreClaim_AnAttemptIsFoundByItsEntryToo(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	leader := f.leader.DeepCopy()
	delete(leader.Annotations, cacheURIAnnotation)
	leader.Annotations[webhook.CRIURestoreAnnotation] = "a-checkpoint-the-record-does-not-list"
	ok, token, err := f.c.beginAttemptToken(ctx, "k1", leader)
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	cms := f.kc.CoreV1().ConfigMaps("nvsnap-system")
	rec, err := cms.Get(ctx, attemptRecordName("k1"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	delete(rec.Data, leaseKey(token))
	if _, err := cms.Update(ctx, rec, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := f.c.attemptStillCurrent(ctx, "k1", leader, token); err != nil {
		t.Errorf("attemptStillCurrent = %v for an attempt its attempt record still names", err)
	}
}

// dropLease drops the sighting of the lease it removes.
func TestRestoreClaim_DropLeaseForgetsItsSighting(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	ok, token, err := f.c.beginAttemptToken(ctx, "k1", f.leader)
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	id := criuGroupConfigMapName("k1") + "\x00" + leaseKey(token)
	f.c.leaseSeen.Store(id, leaseSighting{v: "v", at: time.Now()})
	f.c.dropLease(ctx, "k1", token, logrus.NewEntry(logrus.New()))
	if _, kept := f.c.leaseSeen.Load(id); kept {
		t.Error("the sighting of a dropped lease was kept")
	}
}

// An attempt's begin on the attempt record prunes that record's dead
// leases, judged by their sightings on that record.
func TestRestoreClaim_BeginOnTheAttemptRecordPrunesItsDeadLeases(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	cms := f.kc.CoreV1().ConfigMaps("nvsnap-system")
	if err := cms.Delete(ctx, criuGroupConfigMapName("k1"), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	dead := leaseKey("t-dead")
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: attemptRecordName("k1"), Namespace: "nvsnap-system",
		Labels: map[string]string{attemptRecordLabel: "true"}}, Data: map[string]string{dead: "v1"}}
	if _, err := cms.Create(ctx, cm, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	f.c.leaseSeen.Store(attemptRecordName("k1")+"\x00"+dead, leaseSighting{v: "v1", at: time.Now().Add(-2 * claimLeaseTTL)})
	if ok, _, err := f.c.beginAttemptToken(ctx, "k1", f.leader); err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	rec, err := cms.Get(ctx, attemptRecordName("k1"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, kept := rec.Data[dead]; kept {
		t.Error("a dead lease on the attempt record was kept by the begin that wrote there")
	}
}

// An entry wiped (a new capture took the record over) before the attempt
// records its ranks ends it there: nothing chosen, nothing deleted.
func TestRestoreClaim_AnEntryWipedBeforeTheRanksEndsTheAttempt(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	ran := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran = true
		return &GroupRestoreResult{}, nil
	}
	saved := restoreSharedReason
	t.Cleanup(func() { restoreSharedReason = saved })
	calls, wiped := 0, false
	restoreSharedReason = func(*criuAutoRestorer, context.Context, *corev1.Pod, string) (string, error) {
		if calls++; calls == 1 {
			wiped = wipeEntry(t, f)
		}
		return "", nil
	}
	f.run(t)
	if !wiped {
		t.Fatal("the entry was never wiped: the case proves nothing")
	}
	if ran || len(f.deletes) != 0 || len(f.marks) != 0 {
		t.Errorf("ran=%v deletes=%v marks=%v: an attempt whose entry was wiped before its ranks went on", ran, f.deletes, f.marks)
	}
}

// An entry wiped after the last mark's check, at the restored write, is
// not declared restored.
func TestRestoreClaim_AnEntryWipedAtTheRestoredWriteIsNotRestored(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	logs := captureLogs(f)
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	wiped := false
	f.kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if wiped || act.(k8stesting.GetAction).GetName() != criuGroupConfigMapName("k1") || len(f.marks) < 2 ||
			calledFrom("attemptStillCurrent") || calledFrom("renewLease") || !calledFrom("updateRecordOnce") {
			return false, nil, nil
		}
		o, err := f.kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
		if err != nil {
			t.Error(err)
			return false, nil, nil
		}
		cm := o.(*corev1.ConfigMap).DeepCopy()
		delete(cm.Data, groupAttemptKey(f.leader))
		wiped = f.kc.Tracker().Update(gvr, cm, "nvsnap-system") == nil
		return false, nil, nil
	})
	f.run(t)
	if !wiped {
		t.Fatal("the entry was never wiped at the restored write: the case proves nothing")
	}
	if strings.Contains(logs.String(), "outcome=restored") {
		t.Error("observed restored onto a record whose entry was wiped")
	}
}

// wipeEntry removes the fixture leader's attempt entry from group record
// k1 through the tracker (safe inside a hook), reporting whether it did.
func wipeEntry(t *testing.T, f *publishFixture) bool {
	t.Helper()
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	o, err := f.kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
	if err != nil {
		t.Error(err)
		return false
	}
	cm := o.(*corev1.ConfigMap).DeepCopy()
	if _, ok := cm.Data[groupAttemptKey(f.leader)]; !ok {
		return false
	}
	delete(cm.Data, groupAttemptKey(f.leader))
	return f.kc.Tracker().Update(gvr, cm, "nvsnap-system") == nil
}

// A prune whose write fails keeps the sighting of the lease it would have
// removed: the lease is still on the record, and stays expired.
func TestRestoreClaim_AFailedPruneKeepsTheSighting(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	cms := f.kc.CoreV1().ConfigMaps("nvsnap-system")
	rec, err := cms.Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	dead := leaseKey("t-dead")
	rec.Data[dead] = "v1"
	if _, err := cms.Update(ctx, rec, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	id := criuGroupConfigMapName("k1") + "\x00" + dead
	f.c.leaseSeen.Store(id, leaseSighting{v: "v1", at: time.Now().Add(-2 * claimLeaseTTL)})
	f.kc.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewBadRequest("refused")
	})
	if _, _, err := f.c.beginAttemptToken(ctx, "k1", f.leader); err == nil {
		t.Fatal("the begin's write did not fail: the case proves nothing")
	}
	if f.c.leaseLive(criuGroupConfigMapName("k1"), dead, "v1") {
		t.Error("an expired lease still on its record is live again after a prune whose write failed")
	}
}

// putDeadLease puts lease t-dead on group record k1 with an expired
// sighting, returning the sighting's id.
func putDeadLease(t *testing.T, f *publishFixture) string {
	t.Helper()
	ctx := context.Background()
	cms := f.kc.CoreV1().ConfigMaps("nvsnap-system")
	rec, err := cms.Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	rec.Data[leaseKey("t-dead")] = "v1"
	if _, err := cms.Update(ctx, rec, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	id := criuGroupConfigMapName("k1") + "\x00" + leaseKey("t-dead")
	f.c.leaseSeen.Store(id, leaseSighting{v: "v1", at: time.Now().Add(-2 * claimLeaseTTL)})
	return id
}

// A begin and a renewal whose prune landed forget the pruned lease's
// sighting.
func TestRestoreClaim_ALandedPruneForgetsTheSighting(t *testing.T) {
	t.Run("begin", func(t *testing.T) {
		f := newPublishFixture(t, nil, nil)
		id := putDeadLease(t, f)
		if ok, _, err := f.c.beginAttemptToken(context.Background(), "k1", f.leader); err != nil || !ok {
			t.Fatalf("beginAttemptToken = %v, %v", ok, err)
		}
		if _, kept := f.c.leaseSeen.Load(id); kept {
			t.Error("the sighting of a lease the begin pruned was kept")
		}
	})
	t.Run("renewal", func(t *testing.T) {
		shortLease(t, 20*time.Millisecond, time.Hour)
		f := newPublishFixture(t, nil, nil)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		ok, token, err := f.c.beginAttemptToken(ctx, "k1", f.leader)
		if err != nil || !ok {
			t.Fatalf("beginAttemptToken = %v, %v", ok, err)
		}
		id := putDeadLease(t, f)
		done := make(chan struct{})
		go func() {
			defer close(done)
			f.c.renewLease(ctx, "k1", f.leader, token, logrus.NewEntry(logrus.New()))
		}()
		deadline := time.Now().Add(5 * time.Second)
		for {
			if _, kept := f.c.leaseSeen.Load(id); !kept {
				break
			}
			if time.Now().After(deadline) {
				t.Error("the sighting of a lease a renewal pruned was kept")
				break
			}
			time.Sleep(10 * time.Millisecond)
		}
		cancel()
		<-done
	})
}

// A drop whose write fails keeps the sighting: the lease is still there.
func TestRestoreClaim_AFailedDropKeepsTheSighting(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	ok, token, err := f.c.beginAttemptToken(ctx, "k1", f.leader)
	if err != nil || !ok {
		t.Fatalf("beginAttemptToken = %v, %v", ok, err)
	}
	id := criuGroupConfigMapName("k1") + "\x00" + leaseKey(token)
	f.c.leaseSeen.Store(id, leaseSighting{v: "v", at: time.Now().Add(-2 * claimLeaseTTL)})
	f.kc.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewBadRequest("refused")
	})
	f.c.dropLease(ctx, "k1", token, logrus.NewEntry(logrus.New()))
	if _, kept := f.c.leaseSeen.Load(id); !kept {
		t.Error("the sighting of a lease whose drop failed was forgotten: the lease, still there, is live again")
	}
}
