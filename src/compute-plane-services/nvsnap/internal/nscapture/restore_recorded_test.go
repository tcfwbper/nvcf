package nscapture

import (
	"context"
	"errors"
	"slices"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"
)

// errDiedAfterCompletion stands for the driver's process ending right
// after its completedAt write landed.
var errDiedAfterCompletion = errors.New("the driver died after its completion landed")

// The restored pods are on the record before the session is completed:
// a driver that dies right after its completedAt write landed has
// already recorded them, so verification has the UIDs it watches. A
// completed session is not driven again (the recovery drives that
// follow change nothing), so nothing else would record them. External
// review pass 15 (P2): on fe8b6d4bb the record write came after
// MarkCompleted, from the completing driver only, and was lost.
func TestADriverThatDiesAfterCompletionHasRecordedTheRestoredPods(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	died := false
	b.kc.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, _ := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		if died || cm == nil || cm.Name != SessionName(ns) || cm.Data[completedKey] == "" {
			return false, nil, nil
		}
		died = true
		if err := b.kc.Tracker().Update(act.GetResource(), cm, act.GetNamespace()); err != nil {
			t.Errorf("land the completion: %v", err)
		}
		panic(errDiedAfterCompletion)
	})
	func() {
		defer func() {
			if r := recover(); r != nil && r != errDiedAfterCompletion {
				panic(r)
			}
		}()
		_, _, _ = d.Drive(context.Background(), ns, b.rec)
	}()
	if !died {
		t.Fatal("the completion was never written: the test proves nothing")
	}
	if s := seenSession(t, b, ns); s.State != SessionRestored || s.CompletedAt.IsZero() {
		t.Fatalf("session %s completed %v", s.State, s.CompletedAt)
	}
	// Three recovery drives (agent resyncs) after the death.
	for i := 0; i < 3; i++ {
		if out, detail, err := d.Drive(context.Background(), ns, b.rec); err != nil || out != OutcomeElsewhere {
			t.Fatalf("recovery %d: %s %q %v", i, out, detail, err)
		}
	}
	want := slotUIDs(*pods)
	got := slices.Clone(eng.recordedUIDs)
	slices.Sort(got)
	slices.Sort(want)
	if eng.recorded == 0 || !slices.Equal(got, want) {
		t.Fatalf("the restored pods are not on the record: recorded %d times, UIDs %v, want %v", eng.recorded, eng.recordedUIDs, want)
	}
}

// A record write that fails leaves the session restored and not
// completed: completedAt is never set over pods the record does not hold.
// The next driver records and completes it.
func TestDriveNeverCompletesWhenThePodsCannotBeRecorded(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	eng.recordErr = errors.New("record write refused")
	if out, _, err := d.Drive(context.Background(), ns, b.rec); err == nil || out != "" {
		t.Fatalf("%s %v; want an error", out, err)
	}
	if s := seenSession(t, b, ns); s.State != SessionRestored || !s.CompletedAt.IsZero() {
		t.Fatalf("session %s completed %v; want restored, not completed", s.State, s.CompletedAt)
	}
	eng.recordErr = nil
	if out, detail, err := d.Drive(context.Background(), ns, b.rec); err != nil || out != OutcomeRestored || eng.recorded != 1 {
		t.Fatalf("next driver: %s %q %v; recorded %d", out, detail, err, eng.recorded)
	}
	if s := seenSession(t, b, ns); s.CompletedAt.IsZero() {
		t.Fatal("the next driver did not complete the session")
	}
}

// The restoring driver's finish, when another driver completed the
// session between this driver's move to restored and its read-back, does
// nothing: no Complete, no mark, no record, no rollback. Its fence is
// "restored and not completed" (RestoredUncompleted), as every fence on
// the completion path. Round-6 review, mutant M3 (finish fenced on
// SessionRestored) survived on fe8b6d4bb.
func TestFinishLeavesASessionAnotherDriverCompletedAlone(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	landed := false
	b.kc.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, _ := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		if landed || cm == nil || cm.Name != SessionName(ns) || cm.Data["state"] != SessionRestored || cm.Data[completedKey] != "" {
			return false, nil, nil
		}
		// This driver's move to restored lands, and another driver's
		// completion right after it, before the read-back.
		landed = true
		done := cm.DeepCopy()
		done.Data[completedKey] = b.s.now().UTC().Format("2006-01-02T15:04:05.999999999Z07:00")
		if err := b.kc.Tracker().Update(act.GetResource(), done, act.GetNamespace()); err != nil {
			return true, nil, err
		}
		return true, done, nil
	})
	out, detail, err := d.Drive(context.Background(), ns, b.rec)
	if !landed {
		t.Fatal("the session never moved to restored: the test proves nothing")
	}
	_, deletes := eng.counts()
	if err != nil || out != OutcomeElsewhere || eng.completeCalls != 0 || eng.recorded != 0 || deletes != 0 || len(eng.unregistered) != 0 {
		t.Fatalf("%s %q %v; Complete called %d times, recorded %d, deleted %d, unregistered %v", out, detail, err, eng.completeCalls, eng.recorded, deletes, eng.unregistered)
	}
	if s := seenSession(t, b, ns); s.State != SessionRestored || s.CompletedAt.IsZero() {
		t.Fatalf("session %s completed %v", s.State, s.CompletedAt)
	}
}

// A rollback removes its pods' registrations after its session ended
// cold and before it deletes the pods: traffic stops at once, not at
// garbage collection. A rollback refused because another driver completed
// the session removes nothing. Round-6 review.
func TestRollbackUnregistersAfterTheSessionEndedColdBeforeTheDeletes(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	var events []string
	eng.events = &events
	eng.completeErr = errors.New("mark pod restored: forbidden")
	sessionAtUnregister := ""
	eng.onUnregister = func() { sessionAtUnregister = seenSession(t, b, ns).State }
	out, detail, err := d.Drive(ctx, ns, b.rec)
	if err != nil || out != OutcomeCold {
		t.Fatalf("%s %q %v", out, detail, err)
	}
	if len(eng.unregistered) != len(*pods) || len(events) == 0 || events[0] != "unregister" || sessionAtUnregister != SessionCold {
		t.Fatalf("unregistered %v, events %v, session at the removal %q; want every pod unregistered first, the session cold", eng.unregistered, events, sessionAtUnregister)
	}
	if n := slices.Index(events, "delete"); n < 1 {
		t.Fatalf("events %v: no delete after the removal", events)
	}
}
