// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The two-phase pod claim (restore_claim.go, pass 19): whether a pod is a
// placeholder is told from the pod itself. A pod a restore runs or ran
// into carries a restoring claim: never a restore target, and deleted by
// UID once its attempt is not current. A pod only chosen is released, not
// deleted, when its attempt ends.

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

var podsGVR = corev1.SchemeGroupVersion.WithResource("pods")

func trackedPod(t *testing.T, kc *k8sfake.Clientset, name string) *corev1.Pod {
	t.Helper()
	o, err := kc.Tracker().Get(podsGVR, "fn", name)
	if err != nil {
		t.Fatal(err)
	}
	return o.(*corev1.Pod).DeepCopy()
}

// setClaim writes pod name's claim straight to the tracker ("" removes
// it), with a fresh resourceVersion.
func setClaim(t *testing.T, kc *k8sfake.Clientset, name, value string) {
	t.Helper()
	p := trackedPod(t, kc, name)
	if value == "" {
		delete(p.Annotations, restoreClaimAnnotation)
	} else {
		p.Annotations[restoreClaimAnnotation] = value
	}
	p.ResourceVersion += "x"
	if err := kc.Tracker().Update(podsGVR, p, "fn"); err != nil {
		t.Fatal(err)
	}
}

// rvPatchKube refuses a pod patch whose body names a resourceVersion
// other than the pod's (Conflict), as the API server does, and gives
// every pod it lets through a new resourceVersion. The fake tracker keeps
// neither.
func rvPatchKube(t *testing.T, kc *k8sfake.Clientset) {
	t.Helper()
	for _, n := range []string{"kimi-0", "kimi-1"} {
		p := trackedPod(t, kc, n)
		p.ResourceVersion = "1"
		if err := kc.Tracker().Update(podsGVR, p, "fn"); err != nil {
			t.Fatal(err)
		}
	}
	kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		pa := act.(k8stesting.PatchAction)
		var body struct {
			Metadata struct {
				ResourceVersion string             `json:"resourceVersion"`
				Annotations     map[string]*string `json:"annotations"`
			} `json:"metadata"`
		}
		o, err := kc.Tracker().Get(podsGVR, pa.GetNamespace(), pa.GetName())
		if err != nil || json.Unmarshal(pa.GetPatch(), &body) != nil {
			return false, nil, nil
		}
		cur := o.(*corev1.Pod).DeepCopy()
		if body.Metadata.ResourceVersion != "" && body.Metadata.ResourceVersion != cur.ResourceVersion {
			return true, nil, apierrors.NewConflict(corev1.Resource("pods"), pa.GetName(), errors.New("the object has been modified"))
		}
		if cur.Annotations == nil {
			cur.Annotations = map[string]string{}
		}
		for k, v := range body.Metadata.Annotations {
			if v == nil {
				delete(cur.Annotations, k)
			} else {
				cur.Annotations[k] = *v
			}
		}
		cur.ResourceVersion += "x"
		if err := kc.Tracker().Update(podsGVR, cur, pa.GetNamespace()); err != nil {
			return true, nil, err
		}
		return true, cur, nil
	})
}

// setLease writes the lease of token's attempt on group record k1, as
// renewed at.
func setLease(t *testing.T, kc *k8sfake.Clientset, token string, at time.Time) {
	t.Helper()
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	o, err := kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
	if err != nil {
		t.Fatal(err)
	}
	cm := o.(*corev1.ConfigMap).DeepCopy()
	cm.Data[leaseKey(token)] = at.UTC().Format(time.RFC3339Nano) + "#t"
	if err := kc.Tracker().Update(gvr, cm, "nvsnap-system"); err != nil {
		t.Fatal(err)
	}
}

// staleLease gives token's attempt a lease on record k1 that agent f.c
// has seen unchanged for two TTLs: expired as f.c sees it (leaseLive),
// whatever time the value names.
func staleLease(t *testing.T, f *publishFixture, token string) {
	t.Helper()
	setLease(t, f.kc, token, time.Now())
	seenUnchanged(t, f, token, 2*claimLeaseTTL)
}

// seenUnchanged has agent f.c have first read token's current lease value
// on record k1 ago.
func seenUnchanged(t *testing.T, f *publishFixture, token string, ago time.Duration) {
	t.Helper()
	v := groupData(t, f.kc)[leaseKey(token)]
	if v == "" {
		t.Fatal("no lease to have seen")
	}
	f.c.leaseSeen.Store(criuGroupConfigMapName("k1")+"\x00"+leaseKey(token), leaseSighting{v: v, at: time.Now().Add(-ago)})
}

// sweep runs the claim sweep on pod name past its throttle.
func sweep(t *testing.T, f *publishFixture, name string) {
	t.Helper()
	p := trackedPod(t, f.kc, name)
	f.c.claimSweptAt.Delete(p.UID)
	f.c.considerRestoringClaim(context.Background(), p)
}

// A restore runs only into ranks that each carry its restoring claim,
// under the token its attempt entry holds; a success replaces every claim
// with the restored mark.
func TestRestoreClaim_RanksAreRestoringWhenTheRestoreRunsAndMarkedAfter(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ran := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran = true
		token := attemptToken(groupData(t, f.kc)[groupAttemptKey(f.leader)])
		for _, n := range []string{"kimi-0", "kimi-1"} {
			if got := trackedPod(t, f.kc, n).Annotations[restoreClaimAnnotation]; got != claimRestoring+" "+token {
				t.Errorf("%s: claim %q when the restore runs, want %q", n, got, claimRestoring+" "+token)
			}
		}
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	if !ran {
		t.Fatal("the restore never ran")
	}
	for _, n := range []string{"kimi-0", "kimi-1"} {
		p := trackedPod(t, f.kc, n)
		if p.Annotations[webhook.CRIURestoredAnnotation] == "" {
			t.Errorf("%s: not marked restored", n)
		}
		if v, ok := p.Annotations[restoreClaimAnnotation]; ok {
			t.Errorf("%s: claim %q left beside the restored mark", n, v)
		}
	}
}

// A pod changed between the attempt's choice and its restoring claim
// (another attempt claimed it) is a conflict: the restore never runs.
func TestRestoreClaim_ARankChangedSinceItWasChosenStopsTheRestore(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	rvPatchKube(t, f.kc)
	ran := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran = true
		return &GroupRestoreResult{}, nil
	}
	saved := groupDriverCheck
	t.Cleanup(func() { groupDriverCheck = saved })
	groupDriverCheck = func(*criuAutoRestorer, context.Context, string, []*corev1.Pod) string {
		setLease(t, f.kc, "fn/other@2026-12-12T00:00:00Z#1", time.Now())
		setClaim(t, f.kc, "kimi-1", claimChosen+" fn/other@2026-12-12T00:00:00Z#1")
		return ""
	}
	f.run(t)
	if ran {
		t.Error("restored into a rank another attempt claimed after this one chose it")
	}
	if got := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]; got != claimChosen+" fn/other@2026-12-12T00:00:00Z#1" {
		t.Errorf("kimi-1 claim %q: the other attempt's claim was overwritten", got)
	}
}

// A rank whose status the kubelet wrote between the choice and the
// restoring claim (a conflict, no claim change) is read again and claimed:
// the restore runs.
func TestRestoreClaim_AStatusWriteBetweenTheClaimsIsReadAgain(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	rvPatchKube(t, f.kc)
	ran := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran = true
		return &GroupRestoreResult{}, nil
	}
	saved := groupDriverCheck
	t.Cleanup(func() { groupDriverCheck = saved })
	groupDriverCheck = func(*criuAutoRestorer, context.Context, string, []*corev1.Pod) string {
		p := trackedPod(t, f.kc, "kimi-1")
		setClaim(t, f.kc, "kimi-1", p.Annotations[restoreClaimAnnotation])
		return ""
	}
	f.run(t)
	if !ran {
		t.Error("a status write between the claims stopped the restore")
	}
}

// P1-1. Superseded during the leader's mark: the newer attempt lists the
// pods and records the follower (restored by this attempt, not marked) as
// its rank. The follower carries this attempt's restoring claim: never a
// target for the newer attempt, and deleted by UID by this attempt's end
// whoever lists it.
func TestRestoreClaim_SupersededEndsAnUnmarkedRestoredRankTheNewAttemptListed(t *testing.T) {
	var f *publishFixture
	f = newPublishFixture(t, nil, func(n int) {
		if n == 1 {
			b := f.supersede(t, false)
			recordNewerAttempt(t, f.kc, f.leader, b.UID, b.UID, trackedPod(t, f.kc, "kimi-1").UID)
		}
	})
	uidDeleteKube(f.kc)
	f.run(t)
	if left := restoreTargetsLeft(t, f); len(left) != 0 {
		t.Errorf("%v: runs the superseded restore's engine, undeleted: a restore target (marks=%v deletes=%v)", left, f.marks, f.deletes)
	}
	if f.deletes["kimi-1"] == 0 {
		t.Errorf("deletes=%v: the follower the superseded restore restored into was not deleted", f.deletes)
	}
	if f.deletes["kimi-0b"] != 0 {
		t.Errorf("deletes=%v: the newer leader was deleted", f.deletes)
	}
}

// P2-1. Superseded before it restored anything: its ranks are plain
// placeholders, the newer attempt's to choose. Its end deletes none and
// releases its claims.
func TestRestoreClaim_SupersededBeforeTheRestoreReleasesItsPlaceholders(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	saved := groupDriverCheck
	t.Cleanup(func() { groupDriverCheck = saved })
	groupDriverCheck = func(*criuAutoRestorer, context.Context, string, []*corev1.Pod) string {
		f.supersede(t, false)
		return "the node runs another driver"
	}
	f.run(t)
	if f.deletes["kimi-1"] != 0 {
		t.Errorf("deletes=%v: a restore superseded before it restored anything deleted a plain placeholder", f.deletes)
	}
	for _, n := range []string{"kimi-0", "kimi-1"} {
		if v, ok := trackedPod(t, f.kc, n).Annotations[restoreClaimAnnotation]; ok {
			t.Errorf("%s: claim %q not released", n, v)
		}
	}
}

// P2-1, raced: the newer attempt claims a placeholder between the ended
// attempt's read of it and its release. The newer claim stays, and the
// placeholder is not deleted.
func TestRestoreClaim_SupersededBeforeTheRestoreLeavesAPlaceholderTheNewAttemptClaims(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	rvPatchKube(t, f.kc)
	saved := groupDriverCheck
	t.Cleanup(func() { groupDriverCheck = saved })
	superseded := false
	groupDriverCheck = func(*criuAutoRestorer, context.Context, string, []*corev1.Pod) string {
		f.supersede(t, false)
		superseded = true
		return "the node runs another driver"
	}
	newer := claimChosen + " fn/b-kimi-0@2026-12-12T00:00:00Z#b"
	raced := false
	f.kc.PrependReactor("get", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if superseded && !raced && act.(k8stesting.GetAction).GetName() == "kimi-1" {
			raced = true
			o, _ := f.kc.Tracker().Get(podsGVR, "fn", "kimi-1")
			read := o.(*corev1.Pod).DeepCopy()
			setClaim(t, f.kc, "kimi-1", newer)
			return true, read, nil
		}
		return false, nil, nil
	})
	f.run(t)
	if !raced {
		t.Fatal("the release never read the placeholder")
	}
	if f.deletes["kimi-1"] != 0 {
		t.Errorf("deletes=%v: the ended attempt deleted a placeholder the newer attempt claims", f.deletes)
	}
	if got := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]; got != newer {
		t.Errorf("kimi-1 claim %q, want the newer attempt's %q", got, newer)
	}
}

// A superseded end deletes only its own attempts' restoring pods: a
// placeholder the newer attempt now restores into is the newer attempt's.
func TestRestoreClaim_SupersededEndSparesAPodTheNewAttemptRestoresInto(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	saved := groupDriverCheck
	t.Cleanup(func() { groupDriverCheck = saved })
	newer := claimRestoring + " fn/b-kimi-0@2026-12-12T00:00:00Z#b"
	groupDriverCheck = func(*criuAutoRestorer, context.Context, string, []*corev1.Pod) string {
		f.supersede(t, false)
		setClaim(t, f.kc, "kimi-1", newer)
		return "the node runs another driver"
	}
	f.run(t)
	if f.deletes["kimi-1"] != 0 {
		t.Errorf("deletes=%v: the superseded restore deleted a pod the newer attempt restores into", f.deletes)
	}
	if got := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]; got != newer {
		t.Errorf("kimi-1 claim %q, want the newer attempt's %q", got, newer)
	}
}

// P3-1. The fenced record write cannot be made after the last check, and
// another attempt took over: the restore is not observed restored.
func TestRestoreClaim_UnwritableRecordAfterTheLastCheckIsNotObservedRestored(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	var logs strings.Builder
	lg := logrus.New()
	lg.SetOutput(&logs)
	f.c.a.log = lg
	reads, failing := 0, false
	f.kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if len(f.marks) < 2 || act.(k8stesting.GetAction).GetName() != criuGroupConfigMapName("k1") {
			return false, nil, nil
		}
		if failing {
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		if reads++; reads == 2 {
			failing = true
			f.supersede(t, false)
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		return false, nil, nil
	})
	f.run(t)
	if !failing {
		t.Fatal("never reached the record write")
	}
	if strings.Contains(logs.String(), "outcome=restored") {
		t.Errorf("observed restored though the fenced record write was never made and another attempt took over")
	}
}

// P2-2. Superseded during the leader's mark, and every pod List of the
// end fails: the follower keeps its restoring claim, so it is no target,
// and its own next event (the sweep) deletes it by UID.
func TestRestoreClaim_SupersededEndWithAFailedPodListIsEndedByTheSweep(t *testing.T) {
	var f *publishFixture
	listsFail := false
	f = newPublishFixture(t, nil, func(n int) {
		if n == 1 {
			f.supersede(t, false)
			listsFail = true
		}
	})
	f.kc.PrependReactor("list", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		if listsFail {
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		return false, nil, nil
	})
	uidDeleteKube(f.kc)
	f.run(t)
	if left := restoreTargetsLeft(t, f); len(left) != 0 {
		t.Errorf("%v: runs the superseded restore's engine and is a restore target (deletes=%v)", left, f.deletes)
	}
	if f.deletes["kimi-1"] != 0 {
		t.Fatalf("deletes=%v: the end deleted with no list", f.deletes)
	}
	listsFail = false
	f.c.considerRestoringClaim(context.Background(), trackedPod(t, f.kc, "kimi-1"))
	if f.deletes["kimi-1"] == 0 {
		t.Errorf("deletes=%v: the sweep left the superseded restore's follower", f.deletes)
	}
}

// P2-2: the end retries a failed pod List within a bound: one failure
// does not leave the follower to the sweep.
func TestRestoreClaim_SupersededEndRetriesAFailedPodList(t *testing.T) {
	var f *publishFixture
	failures := 0
	f = newPublishFixture(t, nil, func(n int) {
		if n == 1 {
			f.supersede(t, false)
			failures = 1
		}
	})
	f.kc.PrependReactor("list", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		if failures > 0 {
			failures--
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		return false, nil, nil
	})
	uidDeleteKube(f.kc)
	f.run(t)
	if f.deletes["kimi-1"] == 0 {
		t.Errorf("deletes=%v: one failed List left the superseded restore's follower", f.deletes)
	}
}

// A pod mid-restore is never a restore target, whoever's the claim; a
// pod only chosen still is (its attempt may have ended).
func TestRestoreClaim_ARestoringPodIsNeverARestoreTarget(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	p := trackedPod(t, f.kc, "kimi-1")
	if _, _, ready := criuRestoreTarget(p); !ready {
		t.Fatal("the unclaimed placeholder is not a target: the cases below prove nothing")
	}
	p.Annotations[restoreClaimAnnotation] = claimChosen + " fn/x@t#1"
	if _, _, ready := criuRestoreTarget(p); !ready {
		t.Error("a chosen (not restoring) placeholder is not a target")
	}
	p.Annotations[restoreClaimAnnotation] = claimRestoring + " fn/x@t#1"
	if _, _, ready := criuRestoreTarget(p); ready {
		t.Error("a restoring pod is a restore target")
	}
}

// The sweep keeps a claim of an attempt this agent runs now or whose
// lease is fresh; it deletes a restoring pod, and releases a chosen one,
// whose attempt's lease expired, is gone, or was never written. It asks
// again for one pod at most once per claimSweepEvery.
func TestRestoreClaim_TheSweepEndsOnlyClaimsWhoseAttemptIsNotLive(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	ctx := context.Background()
	head := newAttemptHead(f.leader)
	setClaim(t, f.kc, "kimi-1", claimRestoring+" "+head)

	f.c.runningTokens.Store(head, struct{}{})
	sweep(t, f, "kimi-1")
	if f.deletes["kimi-1"] != 0 {
		t.Fatalf("deletes=%v: a pod of an attempt this agent runs was deleted", f.deletes)
	}
	f.c.runningTokens.Delete(head)
	f.c.considerRestoringClaim(ctx, trackedPod(t, f.kc, "kimi-1"))
	if f.deletes["kimi-1"] != 0 {
		t.Fatalf("deletes=%v: asked again within claimSweepEvery", f.deletes)
	}
	setLease(t, f.kc, head, time.Now().Add(-claimLeaseTTL/2))
	sweep(t, f, "kimi-1")
	if f.deletes["kimi-1"] != 0 {
		t.Fatalf("deletes=%v: a pod of an attempt whose lease is fresh was deleted", f.deletes)
	}
	staleLease(t, f, head)
	setClaim(t, f.kc, "kimi-1", claimChosen+" "+head)
	sweep(t, f, "kimi-1")
	if f.deletes["kimi-1"] != 0 {
		t.Fatalf("deletes=%v: a placeholder only chosen by an attempt no longer live was deleted", f.deletes)
	}
	if v, ok := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]; ok {
		t.Fatalf("claim %q: a placeholder chosen by an attempt no longer live was not released", v)
	}
	setClaim(t, f.kc, "kimi-1", claimRestoring+" "+head)
	sweep(t, f, "kimi-1")
	if f.deletes["kimi-1"] == 0 {
		t.Errorf("deletes=%v: a pod restored into by an attempt whose lease expired was left", f.deletes)
	}
}

// unclaim releases only its own chosen claim: never a restoring one, nor
// another attempt's, nor a replacement's.
func TestRestoreClaim_UnclaimReleasesOnlyItsOwnChosenClaim(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	const mine = "fn/kimi-0@2026-12-12T00:00:00Z#a"
	for _, tc := range []struct {
		claim string
		gone  bool
	}{
		{claim: claimChosen + " " + mine, gone: true},
		{claim: claimRestoring + " " + mine},
		{claim: claimChosen + " fn/other@2026-12-12T00:00:00Z#b"},
	} {
		setClaim(t, f.kc, "kimi-1", tc.claim)
		if err := f.c.unclaim(ctx, trackedPod(t, f.kc, "kimi-1"), mine); err != nil {
			t.Fatal(err)
		}
		_, has := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]
		if has == tc.gone {
			t.Errorf("claim %q: released=%v, want %v", tc.claim, !has, tc.gone)
		}
	}
	setClaim(t, f.kc, "kimi-1", claimChosen+" "+mine)
	stale := trackedPod(t, f.kc, "kimi-1")
	stale.UID = types.UID("replaced")
	if err := f.c.unclaim(ctx, stale, mine); err != nil {
		t.Fatal(err)
	}
	if _, has := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]; !has {
		t.Error("released the claim of a pod that is not the one chosen")
	}
}

// claimRanks never takes over another attempt's restoring claim, nor
// claims a pod replaced since it was chosen, and marks restoring only a
// rank still chosen under its token.
func TestRestoreClaim_ClaimRanksRefusesWhatIsNotItsToClaim(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidPatchKube(f.kc)
	setLease(t, f.kc, "fn/live@t#c", time.Now())
	ctx := context.Background()
	const mine = "fn/kimi-0@2026-12-12T00:00:00Z#a"
	for _, tc := range []struct {
		name, was, phase string
		replaced, ok     bool
	}{
		{name: "choose a free pod", phase: claimChosen, ok: true},
		{name: "choose a pod another ended attempt chose", was: claimChosen + " fn/x@t#b", phase: claimChosen, ok: true},
		{name: "choose a pod another live attempt chose", was: claimChosen + " fn/live@t#c", phase: claimChosen},
		{name: "choose a pod another attempt restores into", was: claimRestoring + " fn/x@t#b", phase: claimChosen},
		{name: "choose a replaced pod", phase: claimChosen, replaced: true},
		{name: "restore into its chosen pod", was: claimChosen + " " + mine, phase: claimRestoring, ok: true},
		{name: "restore into a pod another attempt chose since", was: claimChosen + " fn/x@t#b", phase: claimRestoring},
		{name: "restore into an unclaimed pod", phase: claimRestoring},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setClaim(t, f.kc, "kimi-1", tc.was)
			p := trackedPod(t, f.kc, "kimi-1")
			if tc.replaced {
				p.UID = "replaced"
			}
			err := f.c.claimRanks(ctx, []*corev1.Pod{p}, tc.phase, mine)
			got := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]
			if tc.ok != (err == nil) {
				t.Fatalf("err=%v, want ok=%v", err, tc.ok)
			}
			if tc.ok && got != tc.phase+" "+mine {
				t.Errorf("claim %q, want %q", got, tc.phase+" "+mine)
			}
			if !tc.ok && got != tc.was {
				t.Errorf("claim %q changed from %q", got, tc.was)
			}
		})
	}
}
