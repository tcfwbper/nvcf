// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// An attempt's lease (restore_claim.go): written with its entry, renewed
// while it runs however long its restore takes, dropped when it ends or
// is superseded; and the source rule that every exit before the restore
// releases the claims.

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

func shortLease(t *testing.T, renew, ttl time.Duration) {
	t.Helper()
	r, l := claimLeaseRenew, claimLeaseTTL
	t.Cleanup(func() { claimLeaseRenew, claimLeaseTTL = r, l })
	claimLeaseRenew, claimLeaseTTL = renew, ttl
}

// A restore that takes several TTLs keeps its lease fresh, seen from the
// record as another agent reads it; the lease is gone once it returns.
func TestRestoreClaim_TheLeaseIsRenewedWhileTheRestoreRunsAndDroppedAfter(t *testing.T) {
	shortLease(t, 20*time.Millisecond, 120*time.Millisecond)
	f := newPublishFixture(t, nil, nil)
	var token string
	fresh := 0
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		token = attemptToken(groupData(t, f.kc)[groupAttemptKey(f.leader)])
		remote := &criuAutoRestorer{a: f.c.a} // another node's agent
		for i := 0; i < 6; i++ {
			time.Sleep(claimLeaseTTL / 2)
			if remote.leaseLive("k1", leaseKey(token), groupData(t, f.kc)[leaseKey(token)]) {
				fresh++
			}
		}
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	if fresh != 6 {
		t.Errorf("lease fresh at %d of 6 reads over 3 TTLs of restore", fresh)
	}
	if v, ok := groupData(t, f.kc)[leaseKey(token)]; ok {
		t.Errorf("lease %q left after the attempt returned", v)
	}
}

// A superseded attempt's renewal drops its lease and stops: its claims are
// not live from then on, without waiting for the TTL.
func TestRestoreClaim_ASupersededAttemptDropsItsLease(t *testing.T) {
	shortLease(t, 10*time.Millisecond, time.Hour)
	f := newPublishFixture(t, nil, nil)
	ok, token, err := f.c.beginAttemptToken(context.Background(), "k1", f.leader)
	if err != nil || !ok || groupData(t, f.kc)[leaseKey(token)] == "" {
		t.Fatalf("beginAttemptToken = %v, %v; lease %q", ok, err, groupData(t, f.kc)[leaseKey(token)])
	}
	recordNewerAttempt(t, f.kc, f.leader, "b-kimi-0")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	f.c.renewLease(ctx, "k1", f.leader, token, logrus.NewEntry(logrus.New()))
	if ctx.Err() != nil {
		t.Fatal("the renewal of a superseded attempt never stopped")
	}
	if v, ok := groupData(t, f.kc)[leaseKey(token)]; ok {
		t.Errorf("lease %q of a superseded attempt kept", v)
	}
}

// A new attempt that takes the instance over drops the old attempt's
// lease in the same write, and prunes expired ones.
func TestRestoreClaim_TakingTheInstanceOverDropsTheOldLease(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	_, old, err := f.c.beginAttemptToken(ctx, "k1", f.leader)
	if err != nil {
		t.Fatal(err)
	}
	staleLease(t, f, "fn/gone@t#x")
	_, head, err := f.c.beginAttemptToken(ctx, "k1", f.leader) // its own, again
	if err != nil {
		t.Fatal(err)
	}
	d := groupData(t, f.kc)
	if _, ok := d[leaseKey(old)]; ok {
		t.Error("the earlier attempt's lease was kept")
	}
	if _, ok := d[leaseKey("fn/gone@t#x")]; ok {
		t.Error("an expired lease was kept")
	}
	if d[leaseKey(head)] == "" {
		t.Error("the new attempt has no lease")
	}
}

// A rank this attempt marked restored has no claim; when its delete fails
// at the attempt's end, a restoring claim no attempt runs under is left on
// it, so the sweep deletes it later.
func TestRestoreClaim_AMarkedRankWhoseDeleteFailsIsLeftToTheSweep(t *testing.T) {
	setDeleteRetry(t, time.Millisecond, 2*time.Millisecond, 10*time.Millisecond)
	var f *publishFixture
	failing := true
	f = newPublishFixture(t, nil, func(n int) {
		if n == 2 {
			f.supersede(t, false)
		}
	})
	f.kc.PrependReactor("delete", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if failing && act.(k8stesting.DeleteAction).GetName() == "kimi-1" {
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		return false, nil, nil
	})
	uidDeleteKube(f.kc)
	f.run(t)
	p := trackedPod(t, f.kc, "kimi-1")
	if p.Annotations[webhook.CRIURestoredAnnotation] == "" {
		t.Fatal("the follower was not marked: the case below proves nothing")
	}
	phase, token := podClaim(p)
	if phase != claimRestoring || !strings.Contains(token, endedTokenTag) {
		t.Fatalf("claim %q: a marked rank whose delete failed has no exit", p.Annotations[restoreClaimAnnotation])
	}
	failing = false
	before := f.deletes["kimi-1"]
	sweep(t, f, "kimi-1")
	if f.deletes["kimi-1"] == before {
		t.Errorf("deletes=%v: the sweep left a marked rank of an ended attempt", f.deletes)
	}
}

// unclaim reads again on a conflict (a status write) and releases the
// claim that is still its own.
func TestRestoreClaim_UnclaimRetriesAConflict(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	const mine = "fn/kimi-0@2026-12-12T00:00:00Z#a"
	setClaim(t, f.kc, "kimi-1", claimChosen+" "+mine)
	conflicts := 0
	f.kc.PrependReactor("patch", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		if conflicts < 2 {
			conflicts++
			return true, nil, apierrors.NewConflict(corev1.Resource("pods"), "kimi-1", errors.New("the object has been modified"))
		}
		return false, nil, nil
	})
	if err := f.c.unclaim(context.Background(), trackedPod(t, f.kc, "kimi-1"), mine); err != nil {
		t.Fatal(err)
	}
	if v, ok := trackedPod(t, f.kc, "kimi-1").Annotations[restoreClaimAnnotation]; ok {
		t.Errorf("claim %q kept after %d conflicts", v, conflicts)
	}
}

// The source rule: in restoreGroup, the release of the claims is deferred
// before the claimed write, the restoring write comes after the last check
// before the restore (identityBeforeRestore), and restoreStarted is set
// only right after it, just before restoreInstance.
func TestRestoreGroup_EveryExitBeforeTheRestoreReleasesTheClaims(t *testing.T) {
	b, err := os.ReadFile("criu_group.go")
	if err != nil {
		t.Fatal(err)
	}
	src := string(b)
	i := strings.Index(src, "func (c *criuAutoRestorer) restoreGroup(")
	if i < 0 {
		t.Fatal("restoreGroup not found")
	}
	body := src[i:]
	body = body[:strings.Index(body, "\n}\n")]
	at := func(s string) int {
		t.Helper()
		if strings.Count(body, s) != 1 {
			t.Fatalf("%q appears %d times in restoreGroup, want once", s, strings.Count(body, s))
		}
		return strings.Index(body, s)
	}
	release := at("c.releaseClaims(context.WithoutCancel(ctx), ranks, token, log)\n\t\t}\n\t}()")
	chosen := at("c.claimRanks(ctx, ranks, claimChosen, token)")
	identity := at("c.identityBeforeRestore(")
	restoring := at("c.claimRanks(ctx, ranks, claimRestoring, token)")
	started := at("restoreStarted = true")
	run := at("restoreInstance(a, rctx, req, log)")
	if !(release < chosen && chosen < identity && identity < restoring && restoring < started && started < run) {
		t.Fatalf("order: release %d, claimed %d, identity %d, restoring %d, started %d, restore %d", release, chosen, identity, restoring, started, run)
	}
	if between := body[started:run]; strings.Contains(between, "return") || strings.Count(between, "\n") > 2 {
		t.Errorf("code between restoreStarted and restoreInstance: %q", between)
	}
	if strings.Count(body, "restoreStarted = ") != 1 {
		t.Error("restoreStarted set more than once")
	}
}

// The sweep's delete is bound to the pod as it read it: a pod written
// between that read and the delete (its restore marked it) is not
// deleted.
func TestRestoreClaim_TheSweepDeleteIsBoundToItsRead(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	head := newAttemptHead(f.leader)
	setClaim(t, f.kc, "kimi-1", claimRestoring+" "+head)
	f.kc.PrependReactor("delete", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		d := act.(k8stesting.DeleteAction)
		pc := d.GetDeleteOptions().Preconditions
		o, err := f.kc.Tracker().Get(podsGVR, d.GetNamespace(), d.GetName())
		if err != nil || pc == nil || pc.ResourceVersion == nil {
			return false, nil, nil
		}
		if o.(*corev1.Pod).ResourceVersion != *pc.ResourceVersion {
			return true, nil, apierrors.NewConflict(corev1.Resource("pods"), d.GetName(), errors.New("Precondition failed: ResourceVersion"))
		}
		return false, nil, nil
	})
	read := false
	f.kc.PrependReactor("get", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if read || act.(k8stesting.GetAction).GetName() != "kimi-1" {
			return false, nil, nil
		}
		read = true
		o, _ := f.kc.Tracker().Get(podsGVR, "fn", "kimi-1")
		snap := o.(*corev1.Pod).DeepCopy()
		marked := snap.DeepCopy()
		delete(marked.Annotations, restoreClaimAnnotation)
		marked.Annotations[webhook.CRIURestoredAnnotation] = "2026-12-12T00:00:00Z"
		marked.ResourceVersion += "m"
		_ = f.kc.Tracker().Update(podsGVR, marked, "fn")
		return true, snap, nil
	})
	sweep(t, f, "kimi-1")
	if !read {
		t.Fatal("the sweep never read the pod")
	}
	if _, err := f.kc.Tracker().Get(podsGVR, "fn", "kimi-1"); err != nil {
		t.Errorf("a pod marked restored after the sweep's read was deleted (%v)", err)
	}
}
