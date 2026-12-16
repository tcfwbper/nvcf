package nscapture

import (
	"context"
	"errors"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"
)

// A restore goes into the record's history (RecordServed) only once its
// session is completed: a restore that never served (its pods could not
// be made to serve, its pods could not be recorded, or its completion
// could not be written) leaves no history entry, and the one that
// completes the session writes it once. Round-7 review (P3): the history
// was written with the restored pods, before the completion, so a restore
// that then ended cold still counted as a use of the record.
func TestTheHistoryIsWrittenOnlyOnceTheSessionIsCompleted(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	for _, tc := range []struct {
		name string
		// fail makes the first drive fail before its completion lands;
		// it returns what lifts the failure.
		fail func(b *sessionBed, eng *fakeRestorer) func()
		// recovers: a second drive completes the session.
		recovers bool
	}{
		{"served", func(*sessionBed, *fakeRestorer) func() { return nil }, false},
		{"pods cannot serve: cold", func(_ *sessionBed, eng *fakeRestorer) func() {
			eng.completeErr = errors.New("mark pod restored: forbidden")
			return nil
		}, false},
		{"pods not recorded", func(_ *sessionBed, eng *fakeRestorer) func() {
			eng.recordErr = errors.New("record write refused")
			return func() { eng.recordErr = nil }
		}, true},
		{"completion not written", func(b *sessionBed, _ *fakeRestorer) func() {
			refusing := true
			b.kc.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
				cm, _ := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
				if !refusing || cm == nil || cm.Name != SessionName(ns) || cm.Data[completedKey] == "" {
					return false, nil, nil
				}
				return true, nil, errors.New("completion write refused")
			})
			return func() { refusing = false }
		}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b, d, eng, pods := driverBed(t)
			admitAll(t, b, ns, pods)
			lift := tc.fail(b, eng)
			out, detail, err := d.Drive(ctx, ns, b.rec)
			s := seenSession(t, b, ns)
			if tc.name == "served" {
				if err != nil || out != OutcomeRestored || s.CompletedAt.IsZero() || eng.served != 1 {
					t.Fatalf("%s %q %v; completed %v, history written %d times; want 1", out, detail, err, s.CompletedAt, eng.served)
				}
				return
			}
			if !s.CompletedAt.IsZero() || eng.served != 0 {
				t.Fatalf("%s %q %v; session %s completed %v, history written %d times; want none before a completion", out, detail, err, s.State, s.CompletedAt, eng.served)
			}
			if !tc.recovers {
				return
			}
			lift()
			if out, detail, err := d.Drive(ctx, ns, b.rec); err != nil || out != OutcomeRestored || eng.served != 1 {
				t.Fatalf("next driver: %s %q %v; history written %d times, want 1", out, detail, err, eng.served)
			}
		})
	}
}

// RestoredCompleted holds only for a restored session that is completed;
// RestoredUncompleted only for one that is not. A history write fenced on
// RestoredCompleted lands only once the restore serves.
func TestRestoredCompletedIsOnlyACompletedSession(t *testing.T) {
	mine := &Session{State: SessionRestored, Restorer: "a"}
	done := *mine
	done.CompletedAt = mine.DecidedAt.Add(1)
	for _, tc := range []struct {
		cur        *Session
		completed  bool
		uncomplete bool
	}{
		{mine, false, true},
		{&done, true, false},
		{&Session{State: SessionCold, Restorer: "a"}, false, false},
		{nil, false, false},
	} {
		if got := owned(tc.cur, mine, RestoredCompleted); got != tc.completed {
			t.Errorf("%+v: RestoredCompleted %v, want %v", tc.cur, got, tc.completed)
		}
		if got := owned(tc.cur, mine, RestoredUncompleted); got != tc.uncomplete {
			t.Errorf("%+v: RestoredUncompleted %v, want %v", tc.cur, got, tc.uncomplete)
		}
	}
}
