// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// markedWithClaim marks leader restored with attempt token's restoring
// claim kept: a rank whose claim release, after its commit, failed.
func markedWithClaim(t *testing.T, kc *k8sfake.Clientset, leader *corev1.Pod, token string) *corev1.Pod {
	t.Helper()
	ctx := context.Background()
	p, err := kc.CoreV1().Pods(leader.Namespace).Get(ctx, leader.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	p.Annotations[restoreClaimAnnotation] = claimRestoring + " " + token
	p.Annotations[webhook.CRIURestoredAnnotation] = "c0"
	p, err = kc.CoreV1().Pods(p.Namespace).Update(ctx, p, metav1.UpdateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// sweepAsAnotherAgent runs the claim sweep on pod p as an agent that runs
// no attempt, every lease seen to expire.
func sweepAsAnotherAgent(t *testing.T, c *criuAutoRestorer, kc *k8sfake.Clientset, p *corev1.Pod) {
	t.Helper()
	saved := claimLeaseTTL
	claimLeaseTTL = time.Millisecond
	defer func() { claimLeaseTTL = saved }()
	other := &criuAutoRestorer{a: c.a}
	for i := 0; i < 3; i++ {
		other.claimSweptAt.Range(func(k, _ any) bool { other.claimSweptAt.Delete(k); return true })
		if cur, err := kc.CoreV1().Pods(p.Namespace).Get(context.Background(), p.Name, metav1.GetOptions{}); err == nil {
			other.considerRestoringClaim(context.Background(), cur)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// Review of 2de5a983d, F1: every path that deletes a record that can hold
// a commit entry keeps one that holds a recent entry. The attempt's own
// end (retireAttemptRecord) retired its attempt record with the entry,
// and the sweep then deleted the committed rank whose claim release had
// failed; the records' retirement (retireRecord) would do the same to a
// group record.
func TestRestoreClaim_EveryRetirementKeepsARecentCommit(t *testing.T) {
	ctx := context.Background()
	t.Run("the attempt's end", func(t *testing.T) {
		c, kc, leader, token, home := homedOnItsAttemptRecord(t)
		if err := c.commitGroupRestore(ctx, "k1", leader, token); err != nil {
			t.Fatal(err)
		}
		p := markedWithClaim(t, kc, leader, token)
		c.retireAttemptRecord(ctx, "k1", logrus.NewEntry(logrus.New()))
		if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, home, metav1.GetOptions{}); err != nil {
			t.Errorf("the attempt record holding a recent commit was retired: %v", err)
		}
		sweepAsAnotherAgent(t, c, kc, p)
		after, err := kc.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{})
		if err != nil {
			t.Fatalf("the committed rank was deleted by the sweep: %v", err)
		}
		if after.DeletionTimestamp != nil || after.Annotations[restoreClaimAnnotation] != "" || after.Annotations[webhook.CRIURestoredAnnotation] == "" {
			t.Errorf("the committed rank after the sweep: deleting=%v claim %q restored %q; want restored, its claim released",
				after.DeletionTimestamp != nil, after.Annotations[restoreClaimAnnotation], after.Annotations[webhook.CRIURestoredAnnotation])
		}
	})
	t.Run("the records' retirement", func(t *testing.T) {
		c, kc, _ := groupFixture(t)
		setRecord(t, kc, map[string]string{committedKey("t"): time.Now().UTC().Format(time.RFC3339)})
		r, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		if c.a.retireRecord(ctx, r, "idle", nil) {
			t.Error("a group record holding a recent commit was retired")
		}
		if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, r.Name, metav1.GetOptions{}); err != nil {
			t.Errorf("the group record is gone: %v", err)
		}
		setRecord(t, kc, map[string]string{committedKey("t"): time.Now().Add(-2 * committedKeep).UTC().Format(time.RFC3339)})
		r, _ = kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
		if !c.a.retireRecord(ctx, r, "idle", nil) {
			t.Error("a group record whose commit expired was kept")
		}
	})
}

// Review of 2de5a983d, F2: the commit and the sweep's delete of a marked
// rank exclude each other through the attempt's home record. The commit's
// compare-and-swap is retried while the API fails it; another agent's
// sweep, seeing the attempt's lease expire, settles the attempt on that
// record before it deletes, which the commit then finds. Never both a
// commit and a deleted rank: either the commit refuses (and its restore
// is undone) and the rank goes, or the sweep cannot settle and leaves the
// rank to a commit that lands.
func TestRestorePublish_TheCommitAndTheSweepExcludeEachOther(t *testing.T) {
	for name, onlyTheCommit := range map[string]bool{"every write of the record fails": false, "only the commit's writes fail": true} {
		t.Run(name, func(t *testing.T) {
			c, kc, leader := groupFixture(t)
			ctx := context.Background()
			token := newAttemptHead(leader)
			setRecord(t, kc, map[string]string{groupAttemptKey(leader): token, leaseKey(token): leaseValue()})
			c.begun.Store(token, attemptBegun{home: criuGroupConfigMapName("k1")})
			p := markedWithClaim(t, kc, leader, token)
			saved := groupRecordRetry
			groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = 50*time.Millisecond, 50*time.Millisecond, 10*time.Second
			t.Cleanup(func() { groupRecordRetry = saved })
			var failing atomic.Bool
			failing.Store(true)
			firstHit := make(chan struct{})
			var once sync.Once
			kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
				if a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap).Name != criuGroupConfigMapName("k1") || !failing.Load() {
					return false, nil, nil
				}
				if !onStack("commitGroupRestore") {
					if onlyTheCommit {
						return false, nil, nil
					}
					// The sweep's settling: refused at once, so the sweep
					// cannot settle and leaves the rank.
					return true, nil, apierrors.NewForbidden(corev1.Resource("configmaps"), criuGroupConfigMapName("k1"), errors.New("injected"))
				}
				once.Do(func() { close(firstHit) })
				return true, nil, apierrors.NewInternalError(errors.New("injected"))
			})
			done := make(chan error, 1)
			go func() { done <- c.commitGroupRestore(ctx, "k1", leader, token) }()
			<-firstHit
			sweepAsAnotherAgent(t, c, kc, p)
			failing.Store(false)
			err := <-done
			_, gerr := kc.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{})
			if err == nil && apierrors.IsNotFound(gerr) {
				t.Fatal("the commit landed, but the sweep deleted the marked rank")
			}
			if onlyTheCommit && (err == nil || !apierrors.IsNotFound(gerr)) {
				t.Errorf("the sweep settled the attempt first: commit err=%v, rank get err=%v; want the commit refused and the rank deleted", err, gerr)
			}
			if !onlyTheCommit && (err != nil || gerr != nil) {
				t.Errorf("the sweep could not settle the attempt: commit err=%v, rank get err=%v; want the commit landed and the rank kept", err, gerr)
			}
		})
	}
}

// Review of 2de5a983d, F2: a commit whose lease lapsed refuses in its
// compare-and-swap: another agent may already be ending its ranks.
func TestRestorePublish_ACommitRefusesOnceItsLeaseLapsed(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	token := newAttemptHead(leader)
	setRecord(t, kc, map[string]string{groupAttemptKey(leader): token, leaseKey(token): leaseValue()})
	c.begun.Store(token, attemptBegun{home: criuGroupConfigMapName("k1")})
	c.leaseRenewed.Store(leader.UID, leaseRenewal{token: token, at: time.Now().Add(-claimLeaseTTL)})
	if err := c.commitGroupRestore(ctx, "k1", leader, token); !errors.Is(err, errLeaseLapsed) {
		t.Errorf("commit with a lapsed lease: %v, want %v", err, errLeaseLapsed)
	}
	if d := recordData(kc, criuGroupConfigMapName("k1")); d[committedKey(token)] != "" {
		t.Errorf("a commit refused for its lapsed lease left its entry: %v", d)
	}
}

// A sweep settles an attempt (its entry removed), and a new attempt of
// the same leader then writes its own: the first attempt's commit, still
// retried, finds an entry of its driver that is not its own, and is
// refused. Its token, not only its driver, owns the commit.
func TestRestorePublish_ACommitRefusesAnotherAttemptOfItsLeader(t *testing.T) {
	c, kc, leader := groupFixture(t)
	token := newAttemptHead(leader)
	setRecord(t, kc, map[string]string{groupAttemptKey(leader): newAttemptHead(leader)})
	c.begun.Store(token, attemptBegun{home: criuGroupConfigMapName("k1")})
	if err := c.commitGroupRestore(context.Background(), "k1", leader, token); !errors.Is(err, errAttemptSuperseded) {
		t.Errorf("commit over another attempt of its leader: %v, want %v", err, errAttemptSuperseded)
	}
	if d := recordData(kc, criuGroupConfigMapName("k1")); d[committedKey(token)] != "" {
		t.Errorf("a refused commit left its entry: %v", d)
	}
}

// A commit that lands between the settling's read and its
// compare-and-swap is found in the compare-and-swap: committed, and the
// attempt's entry kept.
func TestRestoreClaim_SettlingFindsACommitThatLandsMeanwhile(t *testing.T) {
	c, kc, leader := groupFixture(t)
	token := newAttemptHead(leader)
	setRecord(t, kc, map[string]string{groupAttemptKey(leader): token})
	apiPreconditions(kc)
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	var once sync.Once
	kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap).Name != criuGroupConfigMapName("k1") {
			return false, nil, nil
		}
		once.Do(func() {
			o, _ := kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
			x := o.(*corev1.ConfigMap).DeepCopy()
			x.Data[committedKey(token)] = time.Now().UTC().Format(time.RFC3339)
			x.ResourceVersion = "committed"
			_ = kc.Tracker().Update(gvr, x, "nvsnap-system")
		})
		return false, nil, nil
	})
	apiPreconditions(kc)
	committed, err := c.settleAttempt(context.Background(), "k1", token)
	if err != nil || !committed {
		t.Errorf("settled = %v, %v; want committed", committed, err)
	}
	if d := recordData(kc, criuGroupConfigMapName("k1")); attemptToken(d[groupAttemptKey(leader)]) != token {
		t.Errorf("settling a commit that landed removed its attempt's entry: %v", d)
	}
}
