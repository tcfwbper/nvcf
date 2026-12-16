// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The claim rules of pass 20 (restore_claim.go), from the review of
// cccca506e (rev4187n): restoring means a restore started in the pod and
// nothing else, and liveness is the attempt's lease.

import (
	"context"
	"errors"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// sweepAsOwnAgent runs considerRestoringClaim on pod name as its own
// node's agent, past the throttle.
func sweepAsOwnAgent(t *testing.T, f *publishFixture, name string) {
	t.Helper()
	f.c.a.config.NodeName = trackedPod(t, f.kc, name).Spec.NodeName
	sweep(t, f, name)
}

// Address collision: the restore refuses before anything is
// restored (replaceColliding: "nothing has been restored"), replaces only
// the colliding rank, and has "the same leader drive it again once the
// replacements run". But every rank already carries the attempt's
// restoring claim: the leader is no longer a restore leader
// (criuGroupRestoreLeader), and once the attempt returns the sweep deletes
// the leader (and then the other ranks), into which no restore ran.
func TestRestoreClaim_AnAddressCollisionReleasesTheClaims(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		return nil, &addressCollision{Pods: []string{"fn/kimi-1"}}
	}
	synctest.Test(t, func(t *testing.T) {
		f.run(t)
		// The retry may already be asleep waiting for the replacement
		// when run cancels it. Advance the virtual clock by one poll
		// so it observes cancellation and finishes dropping its lease.
		time.Sleep(groupPlaceholderPoll)
		synctest.Wait()
	})
	if f.deletes["kimi-1"] == 0 {
		t.Fatalf("deletes=%v: the colliding rank was not replaced", f.deletes)
	}
	if _, _, ok := criuGroupRestoreLeader(trackedPod(t, f.kc, "kimi-0")); !ok {
		t.Errorf("after an address collision (nothing restored) the leader is no longer a restore leader: claim %q; the documented re-drive never happens",
			trackedPod(t, f.kc, "kimi-0").Annotations[restoreClaimAnnotation])
	}
	sweepAsOwnAgent(t, f, "kimi-0")
	if f.deletes["kimi-0"] != 0 {
		t.Errorf("deletes=%v: the sweep deleted the leader, into which no restore ran (address collision before the restore)", f.deletes)
	}
}

// Identity refusal after the restoring claim (identityBeforeRestore
// runs after claimRestoring). The instance already runs its workload
// (podRunsWorkload), and the refusal is an error that may pass, so
// identityRefused keeps the pods and hands the refusal to "the restore's
// next event". The restoring claims stay: the leader is never driven
// again, and the sweep deletes pods into which no restore ran and that
// identityRefused decided to keep.
func TestRestoreClaim_AnIdentityRefusalReleasesTheClaims(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	saved := podRunsWorkload
	t.Cleanup(func() { podRunsWorkload = saved })
	podRunsWorkload = func(context.Context, *Agent, *corev1.Pod, string) (bool, bool, error) { return true, true, nil }
	ran := false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran = true
		return &GroupRestoreResult{}, nil
	}
	// The record stops being a usable capture once the ranks are chosen
	// (the identity read refuses it: identityRefusedError).
	f.kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if strings.Contains(string(act.(k8stesting.PatchAction).GetPatch()), claimChosen+" ") {
			gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
			o, err := f.kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
			if err == nil {
				cm := o.(*corev1.ConfigMap).DeepCopy()
				cm.Data["state"] = "capturing"
				_ = f.kc.Tracker().Update(gvr, cm, "nvsnap-system")
			}
		}
		return false, nil, nil
	})
	f.run(t)
	if ran {
		t.Fatal("the restore ran: the identity refusal was not reached")
	}
	for _, n := range []string{"kimi-0", "kimi-1"} {
		if v, ok := trackedPod(t, f.kc, n).Annotations[restoreClaimAnnotation]; ok {
			t.Errorf("%s: claim %q left after an identity refusal before the restore", n, v)
		}
	}
	if _, _, ok := criuGroupRestoreLeader(trackedPod(t, f.kc, "kimi-0")); !ok {
		t.Errorf("identity refusal handed the restore to the leader's next event, but the leader carries a restoring claim and never drives again")
	}
	sweepAsOwnAgent(t, f, "kimi-0")
	if f.deletes["kimi-0"] != 0 {
		t.Errorf("deletes=%v: the sweep deleted a pod into which no restore ran, which the identity refusal kept", f.deletes)
	}
}

// The same for a pod the identity refusal started cold in place: it
// keeps its restoring claim, and the sweep deletes a running cold workload.
func TestRestoreClaim_TheSweepNeverDeletesAPodStartedCold(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	head := newAttemptHead(f.leader)
	for _, n := range []string{"kimi-0", "kimi-1"} {
		setClaim(t, f.kc, n, claimRestoring+" "+head)
		p := trackedPod(t, f.kc, n)
		p.Annotations[webhook.ColdStartedAnnotation] = "2026-12-12T00:00:00Z" // coldStartInPlace's mark; it leaves the claim
		if err := f.kc.Tracker().Update(podsGVR, p, "fn"); err != nil {
			t.Fatal(err)
		}
	}
	sweepAsOwnAgent(t, f, "kimi-0")
	if f.deletes["kimi-0"] != 0 {
		t.Errorf("deletes=%v: the sweep deleted a pod started cold in place (no restore ran into it)", f.deletes)
	}
}

// A stale cached event: the sweep acts on the informer's object
// without reading the claim again. The attempt finished and its mark
// replaced the claim, but a lagging event still shows "restoring": the
// leader's own agent no longer runs the token, so it deletes the restored
// leader (the UID precondition matches: same pod).
func TestRestoreClaim_TheSweepReadsThePodAgain(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	head := newAttemptHead(f.leader)
	stale := trackedPod(t, f.kc, "kimi-0")
	stale.Annotations[restoreClaimAnnotation] = claimRestoring + " " + head
	// Live: restored and marked, no claim.
	live := trackedPod(t, f.kc, "kimi-0")
	live.Annotations[webhook.CRIURestoredAnnotation] = "2026-12-12T00:00:00Z"
	if err := f.kc.Tracker().Update(podsGVR, live, "fn"); err != nil {
		t.Fatal(err)
	}
	f.c.a.config.NodeName = stale.Spec.NodeName
	f.c.considerRestoringClaim(context.Background(), stale)
	if f.deletes["kimi-0"] != 0 {
		t.Errorf("deletes=%v: the sweep deleted a restored, marked leader from a stale event (its claim is gone on the live pod)", f.deletes)
	}
}

// A placeholder left "claimed" by a dead attempt of another
// leader (a replaced leader whose agent crashed after the claim) is never
// released, and a current end of the instance's new leader spares it
// ("a pod another attempt claimed is that attempt's") although that
// attempt is gone.
func TestRestoreClaim_TheCurrentEndDeletesAPodClaimedByADeadAttempt(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	setClaim(t, f.kc, "kimi-1", claimChosen+" fn/dead-leader-uid@2026-12-12T00:00:00Z#dead")
	f.c.failGroup(context.Background(), f.leader, "k1", false, errors.New("placeholders not running"), logrus.NewEntry(logrus.New()))
	if f.deletes["kimi-0"] == 0 {
		t.Fatalf("deletes=%v: the current end deleted nothing", f.deletes)
	}
	if f.deletes["kimi-1"] == 0 {
		t.Errorf("deletes=%v: kimi-1, claimed only by a dead attempt, was spared by the current end", f.deletes)
	}
}

// The driver's agent restarts between the leader's mark and the
// follower's (marks run in rank order, leader first). The leader is marked
// restored (its claim gone): nothing on the leader's node sweeps. The
// follower, on another node, still carries the cut-short attempt's
// restoring claim; its driver (the leader) is there, not being deleted,
// on another node, and the record still names the token: "current" for
// ever. The follower runs the abandoned attempt's engine, unmarked, and is
// never deleted (I2, third clause), and the record never gets the restore.
func TestRestoreClaim_ARestartBetweenTheMarksIsEndedByTheLease(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	head := newAttemptHead(f.leader)
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	o, err := f.kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
	if err != nil {
		t.Fatal(err)
	}
	cm := o.(*corev1.ConfigMap).DeepCopy()
	cm.Data[groupAttemptKey(f.leader)] = head + ";" + string(f.leader.UID) + "," + string(trackedPod(t, f.kc, "kimi-1").UID)
	if err := f.kc.Tracker().Update(gvr, cm, "nvsnap-system"); err != nil {
		t.Fatal(err)
	}
	// Leader marked (claim replaced by the mark); follower still restoring.
	l := trackedPod(t, f.kc, "kimi-0")
	l.Annotations[webhook.CRIURestoredAnnotation] = "2026-12-12T00:00:00Z"
	if err := f.kc.Tracker().Update(podsGVR, l, "fn"); err != nil {
		t.Fatal(err)
	}
	setClaim(t, f.kc, "kimi-1", claimRestoring+" "+head)
	// The new agent on the leader's node, then the follower's agent, many times.
	staleLease(t, f, head) // no agent renews it
	sweepAsOwnAgent(t, f, "kimi-0")
	sweepAsOwnAgent(t, f, "kimi-1")
	if f.deletes["kimi-1"] == 0 {
		t.Errorf("deletes=%v: the follower runs the engine of an attempt a restart cut short, unmarked, and nothing ever deletes it", f.deletes)
	}
}

// Taken over between A's rank record and A's "claimed" writes: B (the
// current attempt) has claimed kimi-1. A's claimChosen overwrites B's
// claimed claim (it refuses only a restoring one) although A is no longer
// current; B's restoring write then fails and B, the current attempt,
// ends itself (a stall counted, its leader deleted).
func TestRestoreClaim_AStaleAttemptNeverTakesALiveAttemptsClaim(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	rvPatchKube(t, f.kc)
	bToken := "fn/b-kimi-0@2026-12-12T00:00:00Z#b"
	done := false
	f.kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		pa := act.(k8stesting.PatchAction)
		if !done && pa.GetName() == "kimi-0" && strings.Contains(string(pa.GetPatch()), claimChosen+" ") {
			done = true
			f.supersede(t, false)
			setLease(t, f.kc, bToken, time.Now())
			p := trackedPod(t, f.kc, "kimi-1")
			p.Annotations[restoreClaimAnnotation] = claimChosen + " " + bToken
			p.ResourceVersion += "b"
			if err := f.kc.Tracker().Update(podsGVR, p, "fn"); err != nil {
				t.Fatal(err)
			}
		}
		return false, nil, nil
	})
	f.run(t)
	if !done {
		t.Fatal("hook never ran")
	}
	if got := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]; got != claimChosen+" "+bToken {
		t.Errorf("kimi-1 claim %q: a superseded attempt overwrote the current attempt's claim", got)
	}
}

// Superseded while it claims its ranks (B takes the instance over after
// A's last "claimed" write lands): A holds every rank but is no longer
// the instance's attempt. It goes no further (no driver check, no restore)
// and releases what it claimed.
func TestRestoreClaim_AnAttemptSupersededWhileItClaimsGoesNoFurther(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	rvPatchKube(t, f.kc)
	ran, checked, done := false, false, false
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran = true
		return &GroupRestoreResult{}, nil
	}
	saved := groupDriverCheck
	t.Cleanup(func() { groupDriverCheck = saved })
	groupDriverCheck = func(*criuAutoRestorer, context.Context, string, []*corev1.Pod) string {
		checked = true
		return ""
	}
	f.kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		pa := act.(k8stesting.PatchAction)
		if !done && pa.GetName() == "kimi-1" && strings.Contains(string(pa.GetPatch()), claimChosen+" ") {
			done = true
			f.supersede(t, false)
			setLease(t, f.kc, "fn/b-kimi-0@2026-12-12T00:00:00Z#b", time.Now())
		}
		return false, nil, nil
	})
	f.run(t)
	if !done {
		t.Fatal("hook never ran")
	}
	if checked || ran {
		t.Errorf("driver check %v, restore %v: a superseded attempt went on past its claims", checked, ran)
	}
	if got := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]; got != "" {
		t.Errorf("kimi-1 claim %q: a superseded attempt kept its claim", got)
	}
}
