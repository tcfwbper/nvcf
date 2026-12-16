package agent

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// A Complete whose registration write keeps failing never removes
// registrations itself: they may be another driver's, of a completed,
// serving session. Undoing a Complete is the rollback's: the session ends
// cold first (EndRestored refuses a completed one), then its pods, and
// with them the registrations they own, are deleted. Review R5-1: removed
// the serving registrations on fe2f28269.
func TestNSRestoreAFailedCompleteNeverRemovesRegistrations(t *testing.T) {
	old := registrationRetry
	registrationRetry.total, registrationRetry.first, registrationRetry.most = 300*time.Millisecond, 10*time.Millisecond, 20*time.Millisecond
	defer func() { registrationRetry = old }()
	b := newCrossBed(t)
	view, ph, _ := b.collisionBed(t, "10.1.0.6")
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	ctx := context.Background()
	yes := func(context.Context) (bool, error) { return true, nil }
	if err := (&nsRestoreEngine{n: n, log: quietEntry()}).Complete(ctx, view, ph, time.Time{}, yes); err != nil {
		t.Fatalf("first Complete: %v", err)
	}
	api := b.a.dynClient.Resource(dynamoWorkerMetadata).Namespace("a")
	l, _ := api.List(ctx, metav1.ListOptions{})
	before := len(l.Items)
	b.a.dynClient.(*dynamicfake.FakeDynamicClient).PrependReactor("update", "*", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewTooManyRequests("slow down", 1)
	})
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Complete(ctx, view, ph, time.Time{}, yes)
	l, _ = api.List(ctx, metav1.ListOptions{})
	if before == 0 || len(l.Items) != before || err == nil {
		t.Fatalf("registrations %d before, %d after a second Complete whose writes failed (err %v)", before, len(l.Items), err)
	}
}

// A Complete whose engine did not run the restore marks the pods with
// the session's restored time, not now: a container restart since the
// session became restored is then seen as one after the restore.
func TestNSRestoreCompleteMarksWithTheSessionsRestoredTime(t *testing.T) {
	ctx := context.Background()
	p0 := gatedPlaceholder("p0", false)
	p0.Namespace = "fn"
	p0.Annotations[nscapture.SlotAnnotation] = "0"
	kc := k8sfake.NewSimpleClientset(p0)
	e := &nsRestoreEngine{n: &nsCapture{a: &Agent{kubeClient: kc, log: logrus.New()}}, log: quietEntry()}
	at := time.Date(2026, 12, 1, 10, 0, 0, 0, time.UTC)
	if err := e.Complete(ctx, nscapture.Record{Key: nscapture.RecordKeyPrefix + "t", Slots: make([]nscapture.Slot, 1)}, []*corev1.Pod{p0}, at, func(context.Context) (bool, error) { return true, nil }); err != nil {
		t.Fatal(err)
	}
	got, _ := kc.CoreV1().Pods("fn").Get(ctx, "p0", metav1.GetOptions{})
	if v := got.Annotations[webhook.CRIURestoredAnnotation]; v != at.Format(time.RFC3339) {
		t.Fatalf("mark %q, want the session's restored time %s", v, at.Format(time.RFC3339))
	}
}

// A rank replaced after the restore ran is not marked, and Complete fails
// (the driver rolls the session back): it never completes with a rank
// that has no restored mark.
func TestNSRestoreCompleteFailsOnARankReplacedSinceTheRestore(t *testing.T) {
	ctx := context.Background()
	p0 := gatedPlaceholder("p0", false)
	p0.Namespace = "fn"
	p0.Annotations[nscapture.SlotAnnotation] = "0"
	kc := k8sfake.NewSimpleClientset(p0)
	uidPatchKube(kc)
	restored := p0.DeepCopy()
	restored.UID = "the-restored-pod"
	e := &nsRestoreEngine{n: &nsCapture{a: &Agent{kubeClient: kc, log: logrus.New()}}, log: quietEntry()}
	err := e.Complete(ctx, nscapture.Record{Key: nscapture.RecordKeyPrefix + "t", Slots: make([]nscapture.Slot, 1)}, []*corev1.Pod{restored}, time.Now(), func(context.Context) (bool, error) { return true, nil })
	if !errors.Is(err, errRankNotMarked) {
		t.Fatalf("Complete = %v, want errRankNotMarked for a replaced rank", err)
	}
	got, _ := kc.CoreV1().Pods("fn").Get(ctx, "p0", metav1.GetOptions{})
	if v := got.Annotations[webhook.CRIURestoredAnnotation]; v != "" {
		t.Errorf("the replacement was marked restored (%q)", v)
	}
}

// Complete checks the session before its first registration write: lost
// by then, no registration is written (writeRestoredRegistrationsWhile
// gets Complete's own check).
func TestNSRestoreCompleteChecksTheSessionBeforeTheRegistrations(t *testing.T) {
	b := newCrossBed(t)
	view, ph, _ := b.collisionBed(t, "10.1.0.6")
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	ctx := context.Background()
	reads := 0
	// The first read, at the start, and the second, before the batch,
	// say yes; the one before the first registration says no.
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Complete(ctx, view, ph, time.Time{}, func(context.Context) (bool, error) {
		reads++
		return reads <= 2, nil
	})
	l, _ := b.a.dynClient.Resource(dynamoWorkerMetadata).Namespace("a").List(ctx, metav1.ListOptions{})
	if !errors.Is(err, errLostSession) || len(l.Items) != 0 {
		t.Fatalf("err %v (reads %d); %d registrations written after the session was lost", err, reads, len(l.Items))
	}
}

// A restore session no placeholder drives any more (no record names it,
// no pod is left to run a driver) ends cold past its bound at the agents'
// periodic sweep; one within its bound is left alone. Review R5 P3-b.
func TestSweepEndsStrandedRestoreSessions(t *testing.T) {
	b := newAbandonBed(t, "GB300-stranded-session")
	ctx := context.Background()
	now := time.Now()
	b.n.sessions.Now = func() time.Time { return now.Add(-2 * time.Hour) }
	if err := b.n.sessions.Reset(ctx, "sr-stranded", "no-record", bedClaim); err != nil {
		t.Fatal(err)
	}
	b.n.sessions.Now = nil
	if err := b.n.sessions.Reset(ctx, "sr-fresh", "no-record-2", bedClaim); err != nil {
		t.Fatal(err)
	}
	b.c.resolveAbandonedVerifies(ctx, now)
	if s, err := b.n.sessions.Get(ctx, "sr-stranded"); err != nil || s.State != nscapture.SessionCold {
		t.Fatalf("a stranded session past its bound was not ended: %+v %v", s, err)
	}
	if s, err := b.n.sessions.Get(ctx, "sr-fresh"); err != nil || s.State != nscapture.SessionPending {
		t.Fatalf("a session within its bound was ended: %+v %v", s, err)
	}
}

// A driver that stops right after its completedAt write landed has
// already put the restored pods on the record: the driver records them
// before it completes the session, and a completed session is not driven
// again. Three recovery drives then change nothing, the record holds the
// pods' UIDs, and verification of the capture is not orphaned. External
// review pass 15 (P2): on fe8b6d4bb the pods were recorded after the
// completion, by the completing driver only, and were lost with it.
func TestNSRestoreADriverThatStopsAfterCompletionLeavesThePodsRecorded(t *testing.T) {
	b := newCrossBed(t)
	view, ph, _ := b.collisionBed(t, "10.1.0.6")
	ctx := context.Background()
	key, claim := view.Key, "claim-x"
	cms := b.kc.CoreV1().ConfigMaps(b.a.criuFailedNamespace())
	cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	cm.Data[nsClaimKey], cm.Data["startedAt"] = claim, time.Now().Add(-time.Hour).UTC().Format(time.RFC3339)
	if _, err := cms.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	s := &nscapture.Sessions{Client: b.kc, Namespace: b.a.criuFailedNamespace(), Config: nscapture.DefaultConfig()}
	if err := s.Reset(ctx, "a", key, claim); err != nil {
		t.Fatal(err)
	}
	sess, err := s.Get(ctx, "a")
	if err != nil {
		t.Fatal(err)
	}
	uids := make([]string, len(ph))
	for i, p := range ph {
		p.Annotations[nscapture.SessionIDAnnotation] = nscapture.SessionID(sess)
		if _, err := b.kc.CoreV1().Pods("a").Update(ctx, p, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		uids[i] = string(p.UID)
	}
	if moved, err := s.BeginRestore(ctx, "a", sess, "stopped"); !moved || err != nil {
		t.Fatalf("begin %v %v", moved, err)
	}
	mine := *sess
	mine.State, mine.Restorer, mine.Restored = nscapture.SessionRestoring, "stopped", uids
	if moved, err := s.EndRestore(ctx, "a", &mine, nscapture.SessionRestored, ""); !moved || err != nil {
		t.Fatalf("end %v %v", moved, err)
	}
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig(), sessions: s}
	d := &nscapture.RestoreDriver{Sessions: s, Engine: &nsRestoreEngine{n: n, log: quietEntry()}, Poll: time.Millisecond,
		Pods: func(ctx context.Context, ns string) ([]corev1.Pod, error) {
			l, err := b.kc.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{})
			if err != nil {
				return nil, err
			}
			return l.Items, nil
		}}
	stopped := errors.New("the driver stopped after its completion landed")
	died := false
	b.kc.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, _ := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		if died || cm == nil || cm.Name != nscapture.SessionName("a") || cm.Data["completedAt"] == "" {
			return false, nil, nil
		}
		died = true
		if err := b.kc.Tracker().Update(act.GetResource(), cm, act.GetNamespace()); err != nil {
			t.Errorf("land the completion: %v", err)
		}
		panic(stopped)
	})
	func() {
		defer func() {
			if r := recover(); r != nil && r != stopped {
				panic(r)
			}
		}()
		out, detail, err := d.Drive(ctx, "a", view)
		t.Fatalf("the driver did not reach its completion: %s %q %v", out, detail, err)
	}()
	for i := 0; i < 3; i++ {
		if out, detail, err := d.Drive(ctx, "a", view); err != nil || out != nscapture.OutcomeElsewhere {
			t.Fatalf("recovery %d: %s %q %v", i, out, detail, err)
		}
	}
	rd, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, u := range uids {
		if !strings.Contains(rd.Data[groupRestoredPodsKey], u+"/") {
			t.Errorf("restored pod %s is not on the record: %q", u, rd.Data[groupRestoredPodsKey])
		}
	}
	final, err := s.Get(ctx, "a")
	if err != nil || final.CompletedAt.IsZero() {
		t.Fatalf("session %+v %v: not completed", final, err)
	}
	if why := verifyOrphaned(rd.Data, key, final, s.ExpiredWhy(final), time.Now().Add(2*verifyOrphanAfter)); why != "" {
		t.Fatalf("verification is orphaned: %s", why)
	}
}

// Any driver may record a restore, the pods in any order: the record
// gets the pods in slot order and, once it served (RecordServed), one
// history entry, its leader slot 0's pod, however many times it is
// recorded. Recording the pods alone writes no history: a restore that
// never serves is not one the record was restored by.
func TestNSRestoreRecordRestoredIsTheSameFromAnyDriver(t *testing.T) {
	b := newCrossBed(t)
	view, ph, _ := b.collisionBed(t, "10.1.0.6")
	ctx := context.Background()
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	e := &nsRestoreEngine{n: n, log: quietEntry()}
	yes := func(context.Context) (bool, error) { return true, nil }
	for _, order := range [][]*corev1.Pod{{ph[2], ph[0], ph[1]}, ph, {ph[1], ph[2], ph[0]}} {
		if err := e.RecordRestored(ctx, view, order, yes); err != nil {
			t.Fatal(err)
		}
	}
	cm, err := b.kc.CoreV1().ConfigMaps(b.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(view.Key), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if h := cm.Data[groupRestoresKey]; h != "" {
		t.Fatalf("history %q before the restore served", h)
	}
	for _, order := range [][]*corev1.Pod{{ph[2], ph[0], ph[1]}, ph, {ph[1], ph[2], ph[0]}} {
		if err := e.RecordServed(ctx, view, order, time.Minute, yes); err != nil {
			t.Fatal(err)
		}
	}
	cm, err = b.kc.CoreV1().ConfigMaps(b.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(view.Key), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var want []string
	for _, p := range ph {
		want = append(want, string(p.UID)+"/main")
	}
	if got := cm.Data[groupRestoredPodsKey]; got != strings.Join(want, ",") {
		t.Fatalf("restored pods %q, want slot order %q", got, strings.Join(want, ","))
	}
	if h := strings.Fields(cm.Data[groupRestoresKey]); len(h) != 1 || !strings.HasSuffix(h[0], "="+string(ph[0].UID)) {
		t.Fatalf("history %q: want one entry, led by slot 0's pod %s", cm.Data[groupRestoresKey], ph[0].UID)
	}
}

// The history write is fenced on the session (owns): one no longer the
// restore's to write for (lost), or unreadable, writes no history.
func TestNSRestoreRecordServedWritesNothingOnceTheSessionIsLost(t *testing.T) {
	for _, tc := range []struct {
		name string
		owns func(context.Context) (bool, error)
		err  bool
	}{
		{"lost", func(context.Context) (bool, error) { return false, nil }, false},
		{"unreadable", func(context.Context) (bool, error) { return false, errors.New("timeout") }, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newCrossBed(t)
			view, ph, _ := b.collisionBed(t, "10.1.0.6")
			ctx := context.Background()
			e := &nsRestoreEngine{n: &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}, log: quietEntry()}
			if err := e.RecordServed(ctx, view, ph, time.Minute, tc.owns); (err != nil) != tc.err {
				t.Fatalf("err %v, want an error: %v", err, tc.err)
			}
			cm, err := b.kc.CoreV1().ConfigMaps(b.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(view.Key), metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if h := cm.Data[groupRestoresKey]; h != "" {
				t.Fatalf("history %q written for a session that is not the restore's", h)
			}
		})
	}
}

// A rollback's Unregister removes the registrations Complete wrote while
// the pods still exist, before any garbage collection; one whose session
// is no longer the rollback's (owns says no) removes nothing. Round-6
// review.
func TestNSRestoreUnregisterRemovesTheRegistrationsBeforeThePodsGo(t *testing.T) {
	for _, owned := range []bool{true, false} {
		t.Run(map[bool]string{true: "cold, the rollback's", false: "not the rollback's"}[owned], func(t *testing.T) {
			b := newCrossBed(t)
			view, ph, _ := b.collisionBed(t, "10.1.0.6")
			ctx := context.Background()
			e := &nsRestoreEngine{n: &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}, log: quietEntry()}
			if err := e.Complete(ctx, view, ph, time.Time{}, func(context.Context) (bool, error) { return true, nil }); err != nil {
				t.Fatal(err)
			}
			api := b.a.dynClient.Resource(dynamoWorkerMetadata).Namespace("a")
			l, _ := api.List(ctx, metav1.ListOptions{})
			before := len(l.Items)
			if err := e.Unregister(ctx, ph, func(context.Context) (bool, error) { return owned, nil }); err != nil {
				t.Fatal(err)
			}
			l, _ = api.List(ctx, metav1.ListOptions{})
			pods, _ := b.kc.CoreV1().Pods("a").List(ctx, metav1.ListOptions{})
			want := 0
			if !owned {
				want = before
			}
			if before == 0 || len(l.Items) != want || len(pods.Items) != len(ph) {
				t.Fatalf("registrations %d before, %d after (want %d); pods %d of %d", before, len(l.Items), want, len(pods.Items), len(ph))
			}
		})
	}
}
