// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	goruntime "runtime"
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
)

// onStack reports whether the calling goroutine's stack names fn.
func onStack(fn string) bool {
	b := make([]byte, 1<<16)
	b = b[:goruntime.Stack(b, false)]
	return bytes.Contains(b, []byte(fn))
}

// ambiguousCommitRun is one group restore (homed on the group record)
// whose commit's outcome is not known: its update lands (lands) or not,
// and its reply is lost, the API server then not answering the commit
// for the rest of its retries. readable lets the commit's settling
// (settleAttempt) through.
type ambiguousCommitRun struct {
	f             *publishFixture
	logs          string
	before, after map[string]string
	routes        []string
	deletes       int
}

func runAmbiguousCommit(t *testing.T, lands, readable bool) ambiguousCommitRun {
	t.Helper()
	shortPublishRetries(t)
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	logs := loggedTo(f.c.a)
	setRecord(t, f.kc, map[string]string{"stalls": "2", "replacements": "1"})
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	var mu sync.Mutex
	sent := false
	unavailable := apierrors.NewServiceUnavailable("reply lost")
	f.kc.PrependReactor("*", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		mu.Lock()
		defer mu.Unlock()
		if !onStack("commitGroupRestore") || (sent && readable && onStack("settleAttempt")) {
			return false, nil, nil
		}
		switch a.GetVerb() {
		case "update":
			if !sent {
				sent = true
				if lands {
					o := a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap).DeepCopy()
					if err := f.kc.Tracker().Update(gvr, o, o.Namespace); err != nil {
						t.Errorf("land the commit: %v", err)
					}
				}
			}
			return true, nil, unavailable
		case "get":
			if sent {
				return true, nil, unavailable
			}
		}
		return false, nil, nil
	})
	run := ambiguousCommitRun{f: f}
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		run.before = recordData(f.kc, criuGroupConfigMapName("k1"))
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	if !sent {
		t.Fatal("the commit never sent its update")
	}
	run.after = recordData(f.kc, criuGroupConfigMapName("k1"))
	run.logs = logs.String()
	run.routes = f.routesLeft(t)
	run.deletes = len(f.deletes)
	return run
}

// sweepRanks runs the claim sweep on the fixture's ranks as an agent that
// runs no attempt, every lease seen to expire; it reports the ranks left
// and their claims.
func (r ambiguousCommitRun) sweepRanks(t *testing.T) map[string]string {
	t.Helper()
	saved := claimLeaseTTL
	claimLeaseTTL = time.Millisecond
	defer func() { claimLeaseTTL = saved }()
	other := &criuAutoRestorer{a: r.f.c.a}
	for round := 0; round < 3; round++ {
		other.claimSweptAt.Range(func(k, _ any) bool { other.claimSweptAt.Delete(k); return true })
		for _, n := range []string{"kimi-0", "kimi-1"} {
			if p, err := r.f.kc.CoreV1().Pods("fn").Get(context.Background(), n, metav1.GetOptions{}); err == nil {
				other.considerRestoringClaim(context.Background(), p)
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	left := map[string]string{}
	for _, n := range []string{"kimi-0", "kimi-1"} {
		if p, err := r.f.kc.CoreV1().Pods("fn").Get(context.Background(), n, metav1.GetOptions{}); err == nil && p.DeletionTimestamp == nil {
			left[n] = p.Annotations[restoreClaimAnnotation]
		}
	}
	return left
}

// rev4187 review R2, and the review of 2de5a983d (F3). A commit whose
// outcome is not known is settled on its home record (settleAttempt):
// its entry there, it is committed; not there, the attempt's entry goes
// in the same compare-and-swap, so the commit can never land after, and
// the restore is undone. One that cannot be settled is never undone: its
// ranks keep their restoring claims, and the sweep settles it the same
// way once the attempt is not live.
func TestRestorePublish_AnAmbiguousCommitIsSettledOnItsRecord(t *testing.T) {
	t.Run("landed, settled", func(t *testing.T) {
		r := runAmbiguousCommit(t, true, true)
		if !observedRestored(r.logs) {
			t.Fatalf("a commit that landed was not observed restored: %s", r.logs)
		}
		if len(r.routes) == 0 || r.deletes != 0 {
			t.Errorf("a committed restore was undone: routes %v, %d rank deletes", r.routes, r.deletes)
		}
		if r.after[groupRestoredPodsKey] == "" || r.after[groupRestoresKey] == "" {
			t.Errorf("a committed restore's bookkeeping did not name its pods and history: %v", r.after)
		}
	})
	t.Run("not landed, settled", func(t *testing.T) {
		r := runAmbiguousCommit(t, false, true)
		if observedRestored(r.logs) {
			t.Fatal("observed restored although its commit did not land")
		}
		if len(r.routes) != 0 || r.deletes == 0 {
			t.Errorf("not undone: routes left %v, %d rank deletes", r.routes, r.deletes)
		}
		for k := range r.after {
			if strings.HasPrefix(k, committedPrefix) {
				t.Errorf("a commit judged not landed left a commit entry %s: %v", k, r.after)
			}
		}
		// The failed restore counts as one more stall; nothing is cleared.
		if r.after["stalls"] != "3" || r.after["replacements"] != "1" {
			t.Errorf("an undone restore's counters: stalls=%q replacements=%q, want 3 (2 and its own) and 1", r.after["stalls"], r.after["replacements"])
		}
	})
	t.Run("landed, not settled", func(t *testing.T) {
		r := runAmbiguousCommit(t, true, false)
		if observedRestored(r.logs) {
			t.Fatal("observed restored although its commit could not be read back")
		}
		if len(r.routes) == 0 || r.deletes != 0 {
			t.Fatalf("an unsettled restore was undone: routes %v, %d rank deletes", r.routes, r.deletes)
		}
		left := r.sweepRanks(t)
		if len(left) != 2 || left["kimi-0"] != "" || left["kimi-1"] != "" {
			t.Errorf("after the sweep: ranks and claims %v; want both ranks, their claims released (the commit landed)", left)
		}
		if routes := r.f.routesLeft(t); len(routes) == 0 {
			t.Error("a restore whose commit landed lost its routes")
		}
	})
	t.Run("not landed, not settled", func(t *testing.T) {
		r := runAmbiguousCommit(t, false, false)
		if observedRestored(r.logs) {
			t.Fatal("observed restored although its commit did not land")
		}
		if r.deletes != 0 {
			t.Fatalf("an unsettled restore was undone: %d rank deletes", r.deletes)
		}
		if left := r.sweepRanks(t); len(left) != 0 {
			t.Errorf("after the sweep: ranks and claims %v; want every rank ended (the commit did not land)", left)
		}
		if routes := r.f.routesLeft(t); len(routes) != 0 {
			t.Errorf("routes %v left", routes)
		}
	})
}
