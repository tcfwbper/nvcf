// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"
)

// A group's restored state is one fact, its commit (commitGroupRestore).
// A rank's mark is a step of the publication: until the commit lands the
// rank keeps its restoring claim, the sweep's handle on it when the undo
// cannot end it. External review of b7e292534 (P1): the leader's mark
// removed its claim; the follower's mark failed, and the rollback could
// not list the pods, so it deleted nothing; once the API answered, the
// sweep ended the follower, but the leader stayed marked restored with no
// claim and no route, never a restore target and never ended.
//
// Every pair of (a rank's mark fails, a rollback read fails): the
// restore is not observed restored, and once the API answers, a fresh
// agent's sweep (considerRestoringClaim) ends every rank it restored
// into, so each can be replaced; none is left marked restored.
func TestRestorePublish_AFailedMarkAndAFailedRollbackStrandNoRank(t *testing.T) {
	base := runGroupSweep(t, 0, faultError)
	var marks []int
	for i := range base.writes {
		if base.marks[i+1] {
			marks = append(marks, i+1)
		}
	}
	if len(marks) != 2 {
		t.Fatalf("the unfaulted run marked %v of writes %v; want both ranks' marks", marks, base.writes)
	}
	reads := map[string]func(k8stesting.Action) bool{
		"pod list": func(a k8stesting.Action) bool { return a.GetVerb() == "list" && a.GetResource().Resource == "pods" },
		"pod list and get": func(a k8stesting.Action) bool {
			return (a.GetVerb() == "list" || a.GetVerb() == "get") && a.GetResource().Resource == "pods"
		},
		"record get": func(a k8stesting.Action) bool {
			return a.GetVerb() == "get" && a.GetResource().Resource == "configmaps"
		},
	}
	for mi, at := range marks {
		for rn, fail := range reads {
			t.Run(fmt.Sprintf("rank %d mark fails, %s fails", mi, rn), func(t *testing.T) {
				r := runGroupSweepWith(t, at, faultError, groupFaults{failReads: fail})
				if observedRestored(r.logs) || r.committed {
					t.Fatalf("observed restored=%v committed=%v although a mark failed", observedRestored(r.logs), r.committed)
				}
				recoverAsAFreshAgent(t, r)
				for n, uid := range r.ranks {
					there, marked, deleting := podState(r.f.kc, "fn", n, uid)
					if there && !deleting {
						p := trackedPod(t, r.f.kc, n)
						t.Errorf("rank %s is left running (marked=%v, claim %q): it can never be replaced", n, marked, p.Annotations[restoreClaimAnnotation])
					}
				}
				if routes := routesOwnedBy(t, r.dyn, "fn", r.ranks["kimi-0"], r.ranks["kimi-1"]); len(routes) != 0 {
					t.Errorf("routes %v left", routes)
				}
			})
		}
	}
}

// recoverAsAFreshAgent runs the claim sweep as an agent that starts once
// the API answers again: every rank's claim is judged on its own events
// (considerRestoringClaim), its attempt's lease seen to lapse.
func recoverAsAFreshAgent(t *testing.T, r groupSweepRun) {
	t.Helper()
	r.apiBack()
	saved := claimLeaseTTL
	claimLeaseTTL = time.Millisecond
	t.Cleanup(func() { claimLeaseTTL = saved })
	c := &criuAutoRestorer{a: r.f.c.a}
	for round := 0; round < 3; round++ {
		c.claimSweptAt.Range(func(k, _ any) bool { c.claimSweptAt.Delete(k); return true })
		for n := range r.ranks {
			p, err := r.f.kc.CoreV1().Pods("fn").Get(context.Background(), n, metav1.GetOptions{})
			if err != nil {
				continue
			}
			c.considerRestoringClaim(context.Background(), p)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// failingReads answers the reads fail matches with a server error while
// on() holds: the API failing the rollback's reads.
func failingReads(fail func(k8stesting.Action) bool, on func() bool) k8stesting.ReactionFunc {
	return func(a k8stesting.Action) (bool, runtime.Object, error) {
		if fail != nil && on() && fail(a) {
			return true, nil, apierrors.NewInternalError(errors.New("injected: the read fails"))
		}
		return false, nil, nil
	}
}

// A committed restore whose claim release fails (after the commit, so
// bookkeeping) stays restored: once its attempt is not live, the sweep
// finds its commit entry (attemptCommitted) and releases the claim; it
// never deletes a rank of a restore that committed. On either home: the
// group record, or the attempt record, which the attempt's own end
// retires (retireAttemptRecord) unless it holds a recent commit (review
// of 2de5a983d, F1).
func TestRestorePublish_ACommittedRankWhoseClaimReleaseFailedIsReleasedNotDeleted(t *testing.T) {
	for _, homed := range []bool{false, true} {
		t.Run(map[bool]string{false: "homed on the group record", true: "homed on the attempt record"}[homed], func(t *testing.T) {
			committedRankReleaseFails(t, homed)
		})
	}
}

func committedRankReleaseFails(t *testing.T, homed bool) {
	base := runGroupSweepWith(t, 0, faultError, groupFaults{homed: homed})
	// The first rank write after the commit (the record's update after
	// the last mark): its claim's release.
	release, lastMark, commit := 0, 0, 0
	for i, w := range base.writes {
		switch {
		case base.marks[i+1]:
			lastMark = i + 1
		case lastMark != 0 && commit == 0 && w.verb == "update" && w.resource == "configmaps":
			commit = i + 1
		case commit != 0 && release == 0 && w.verb == "patch" && w.resource == "pods" && w.sub == "":
			release = i + 1
		}
	}
	if release == 0 {
		t.Fatalf("the unfaulted run released no claim after its marks: %v", base.writes)
	}
	r := runGroupSweepWith(t, release, faultError, groupFaults{homed: homed})
	if !observedRestored(r.logs) {
		t.Fatalf("a failed claim release (%v) after the commit undid the restore", r.hit)
	}
	stuck := 0
	for n := range r.ranks {
		if phase, _ := podClaim(trackedPod(t, r.f.kc, n)); phase != "" {
			stuck++
		}
	}
	if stuck == 0 {
		t.Fatal("every claim was released: the case below proves nothing")
	}
	recoverAsAFreshAgent(t, r)
	for n, uid := range r.ranks {
		there, marked, deleting := podState(r.f.kc, "fn", n, uid)
		if !there {
			t.Errorf("committed rank %s was deleted by the sweep", n)
			continue
		}
		p := trackedPod(t, r.f.kc, n)
		if !marked || deleting || r.f.deletes[n] != 0 || p.Annotations[restoreClaimAnnotation] != "" {
			t.Errorf("committed rank %s after the sweep: marked=%v deleting=%v deletes=%d claim %q; want restored, its claim released", n, marked, deleting, r.f.deletes[n], p.Annotations[restoreClaimAnnotation])
		}
	}
	if routes := routesOwnedBy(t, r.dyn, "fn", r.ranks["kimi-0"], r.ranks["kimi-1"]); len(routes) < 2 {
		t.Errorf("routes %v; want every rank's", routes)
	}
}

// A commit entry is kept committedKeep, and an attempt record holding a
// recent one is not retired: the sweep reads it.
func TestCommitEntries_KeptForTheSweep(t *testing.T) {
	now := time.Now()
	d := map[string]string{
		committedKey("old"): now.Add(-2 * committedKeep).UTC().Format(time.RFC3339),
		committedKey("new"): now.Add(-time.Minute).UTC().Format(time.RFC3339),
		committedKey("bad"): "not a time",
		"attempt.x":         "kept",
	}
	if !holdsRecentCommit(d, now) {
		t.Error("a commit a minute old is not recent")
	}
	pruneCommitted(d, now, nil)
	if _, ok := d[committedKey("new")]; !ok || len(d) != 2 {
		t.Errorf("pruned to %v; want the recent commit and the other entry", d)
	}
	if holdsRecentCommit(map[string]string{committedKey("old"): now.Add(-2 * committedKeep).UTC().Format(time.RFC3339)}, now) {
		t.Error("an expired commit is recent")
	}
	f := newPublishFixture(t, nil, nil)
	for name, data := range map[string]map[string]string{
		"nvsnap-criu-attempt-recent":  {committedKey("t"): now.UTC().Format(time.RFC3339)},
		"nvsnap-criu-attempt-expired": {committedKey("t"): now.Add(-2 * committedKeep).UTC().Format(time.RFC3339)},
	} {
		cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: f.c.a.criuFailedNamespace(), Labels: map[string]string{attemptRecordLabel: "true"}}, Data: data}
		if _, err := f.kc.CoreV1().ConfigMaps(cm.Namespace).Create(context.Background(), cm, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	f.c.retireAttemptRecords(context.Background())
	if _, err := f.kc.CoreV1().ConfigMaps(f.c.a.criuFailedNamespace()).Get(context.Background(), "nvsnap-criu-attempt-recent", metav1.GetOptions{}); err != nil {
		t.Errorf("an attempt record with a recent commit was retired: %v", err)
	}
	if _, err := f.kc.CoreV1().ConfigMaps(f.c.a.criuFailedNamespace()).Get(context.Background(), "nvsnap-criu-attempt-expired", metav1.GetOptions{}); err == nil {
		t.Error("an attempt record whose commit expired was kept")
	}
}

// The commit prunes expired commit entries from its record and keeps
// recent ones: the entries of a busy group stay bounded.
func TestCommitEntries_TheCommitPrunesExpiredEntries(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	now := time.Now()
	setRecord(t, f.kc, map[string]string{
		committedKey("old"):    now.Add(-2 * committedKeep).UTC().Format(time.RFC3339),
		committedKey("recent"): now.Add(-time.Minute).UTC().Format(time.RFC3339),
	})
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	d := recordData(f.kc, criuGroupConfigMapName("k1"))
	if _, ok := d[committedKey("old")]; ok {
		t.Errorf("the commit kept an expired entry: %v", d)
	}
	if _, ok := d[committedKey("recent")]; !ok {
		t.Errorf("the commit pruned a recent entry: %v", d)
	}
	n := 0
	for k := range d {
		if strings.HasPrefix(k, committedPrefix) {
			n++
		}
	}
	if n != 2 {
		t.Errorf("commit entries after the commit: %d, want the recent one and this attempt's: %v", n, d)
	}
}

// The commit can land without an answer, or the write naming the
// restored ranks can fail. The next agent needs both the decision and
// the exact ordered watch list. A later capture or restore owns its own
// verification, even when the previous commit is still on the record.
func TestRestorePublish_TheSweepRecoversMissingVerification(t *testing.T) {
	for _, homed := range []bool{false, true} {
		gf := groupFaults{homed: homed, verifying: true}
		base := runGroupSweepWith(t, 0, faultError, gf)
		want := base.after[groupRestoredPodsKey]
		commit, naming, mark := 0, 0, false
		for i, w := range base.writes {
			if base.marks[i+1] {
				mark = true
			} else if mark && w.verb == "update" && w.resource == "configmaps" {
				if commit == 0 {
					commit = i + 1
				} else if naming == 0 && isGroupRecordWrite(w) {
					naming = i + 1
				}
			}
		}
		if want == "" || commit == 0 || naming == 0 {
			t.Fatalf("missing reference publication: %v, %v, %s", base.writes, base.after, base.logs)
		}
		for _, scenario := range []string{"lost commit reply", "naming failed", "recovery failed", "new capture", "new restore", "taken over", "other namespace", "other attempt's watch", "other checkpoint's watch"} {
			t.Run(fmt.Sprintf("separate home=%v/%s", homed, scenario), func(t *testing.T) {
				fault := gf
				fault.failReads = func(a k8stesting.Action) bool {
					return a.GetVerb() == "get" && a.GetResource().Resource == "configmaps"
				}
				at, kind := commit, faultLanded401
				if scenario == "naming failed" {
					at, kind, fault.failReads = naming, faultError, nil
				}
				r := runGroupSweepWith(t, at, kind, fault)
				if !r.committed || r.hit == nil || r.after[groupRestoredPodsKey] != "" {
					t.Fatalf("fault did not hide the restored list after committing: %v, %s", r.after, r.logs)
				}
				r.apiBack()
				kc := r.f.kc
				expected := want
				switch scenario {
				case "new capture":
					setRecord(t, kc, map[string]string{"checkpoint.0": "replacement-0", "checkpoint.1": "replacement-1"})
					expected = ""
				case "new restore":
					expected = "newer/engine"
					setRecord(t, kc, map[string]string{groupRestoredPodsKey: expected})
				case "other namespace":
					setRecord(t, kc, map[string]string{"sourceNamespace": "other"})
					expected = ""
				case "taken over":
					setRecord(t, kc, map[string]string{groupAttemptKey(r.f.leader): "fn/takeover@2026-12-14T12:00:00Z#1"})
					expected = ""
				case "other attempt's watch", "other checkpoint's watch":
					cms := kc.CoreV1().ConfigMaps("nvsnap-system")
					watch, err := cms.Get(t.Context(), restoredWatchName(r.f.leader.UID), metav1.GetOptions{})
					if err != nil {
						t.Fatal(err)
					}
					if scenario == "other attempt's watch" {
						watch.Data["attempt"] = "different"
					} else {
						watch.Data["checkpoint"] = "different"
					}
					if _, err := cms.Update(t.Context(), watch, metav1.UpdateOptions{}); err != nil {
						t.Fatal(err)
					}
					expected = ""
				case "recovery failed":
					fail := true
					kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
						cm := a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
						if fail && cm.Data[groupRestoredPodsKey] != "" {
							return true, nil, apierrors.NewServiceUnavailable("recovery unavailable")
						}
						return false, nil, nil
					})
					recoverAsAFreshAgent(t, r)
					if phase, _ := podClaim(trackedPod(t, kc, "kimi-0")); phase != claimRestoring {
						t.Error("dropped the claim while the verification write was still failing")
					}
					fail = false
				}
				recoverAsAFreshAgent(t, r)
				ctx := context.Background()
				for name := range r.ranks {
					p := trackedPod(t, kc, name)
					if phase, _ := podClaim(p); phase != "" {
						t.Fatalf("claim remained on %s", name)
					}
					p.Status.Conditions = restoredPod(name, time.Time{}, time.Now().Add(-2*restoredServedFor)).Status.Conditions
					if _, err := kc.CoreV1().Pods("fn").Update(ctx, p, metav1.UpdateOptions{}); err != nil {
						t.Fatal(err)
					}
				}
				if len(r.f.routesLeft(t)) != 2 || len(r.f.deletes) != 0 {
					t.Fatal("the committed restore lost a rank or route")
				}
				c := &criuAutoRestorer{a: r.f.c.a}
				leader := trackedPod(t, kc, "kimi-0")
				ref, ok, err := c.restoredBy(ctx, leader)
				if err != nil || !ok || ref.instance != want {
					t.Fatalf("watch=%+v, %v, %v", ref, ok, err)
				}
				c.considerVerify(ctx, leader, ref)
				d := recordData(kc, criuGroupConfigMapName("k1"))
				state := criuGroupStateVerifying
				if expected == want {
					state = criuGroupStateComplete
				}
				if d[groupRestoredPodsKey] != expected || d["state"] != state {
					t.Errorf("restoredPods=%q state=%s, want %q %s", d[groupRestoredPodsKey], d["state"], expected, state)
				}
			})
		}
	}
}
