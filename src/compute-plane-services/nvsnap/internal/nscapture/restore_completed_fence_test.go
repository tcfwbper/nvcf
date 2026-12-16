package nscapture

import (
	"context"
	"fmt"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"
)

// A second driver that read the session restored and uncompleted loses
// its ownership once the first driver completed the session: Complete's
// owns is "restored and not completed", so none of its writes
// (registrations, marks) lands on a completed, serving session. Review
// R5-1: this passed its owns check on fe2f28269.
type ownsAfterCompletion struct {
	*fakeRestorer
	inside func()
	after  []bool
}

func (e *ownsAfterCompletion) Complete(ctx context.Context, rec Record, ph []*corev1.Pod, at time.Time, owns func(context.Context) (bool, error)) error {
	e.inside()
	ok, err := owns(ctx)
	e.after = append(e.after, ok && err == nil)
	return e.fakeRestorer.Complete(ctx, rec, ph, at, owns)
}

func TestAnotherDriversCompletionEndsThisDriversOwnership(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	eng.completeErr = errTransientForProbe
	_, _, _ = d.Drive(context.Background(), ns, b.rec)
	eng.completeErr = nil
	a := &RestoreDriver{Sessions: b.s, Engine: eng, Poll: time.Millisecond, Pods: d.Pods}
	be := &ownsAfterCompletion{fakeRestorer: &fakeRestorer{}, inside: func() {
		if out, detail, err := a.Drive(context.Background(), ns, b.rec); out != OutcomeRestored {
			t.Fatalf("driver A: %s %q %v", out, detail, err)
		}
	}}
	bd := &RestoreDriver{Sessions: b.s, Engine: be, Poll: time.Millisecond, Pods: d.Pods}
	_, _, _ = bd.Drive(context.Background(), ns, b.rec)
	s, _ := b.s.Get(context.Background(), ns)
	if len(be.after) != 1 || be.after[0] || s.CompletedAt.IsZero() || s.State != SessionRestored {
		t.Fatalf("driver B's owns after A completed: %v; session %s completedAt %v", be.after, s.State, s.CompletedAt)
	}
}

var errTransientForProbe = ErrTransient

// A session nothing drives any more (restored and never completed, its
// pods gone; or pending or restoring with no placeholder left) is ended
// cold past its bound by the per-record sweep (ExpireStranded), so every
// state has a bounded exit without a pod to drive it. A completed session,
// and one within its bound, is left.
func TestExpireStrandedEndsSessionsPastTheirBound(t *testing.T) {
	ctx := context.Background()
	b, _, _, pods := driverBed(t)
	admitAll(t, b, "sr-stranded", pods)
	restoredUncompleted(t, b, "sr-stranded", *pods)
	done := []corev1.Pod{}
	admitAll(t, b, "sr-done", &done)
	restoredUncompleted(t, b, "sr-done", done)
	if moved, err := b.s.MarkCompleted(ctx, "sr-done", seenSession(t, b, "sr-done")); !moved || err != nil {
		t.Fatalf("complete %v %v", moved, err)
	}
	b.kc.ClearActions()
	if n, err := b.s.ExpireStranded(ctx); n != 0 || err != nil {
		t.Fatalf("within the bound: ended %d, %v", n, err)
	}
	// One list, nothing more: a sweep reads or writes no session within
	// its bound.
	if acts := b.kc.Actions(); len(acts) != 1 || acts[0].GetVerb() != "list" {
		t.Fatalf("within the bound the sweep made %d calls: %v", len(acts), acts)
	}
	b.advance(b.s.Config.RestoreWait + time.Minute)
	if n, err := b.s.ExpireStranded(ctx); n != 1 || err != nil {
		t.Fatalf("past the bound: ended %d, %v", n, err)
	}
	if s := seenSession(t, b, "sr-stranded"); s.State != SessionCold {
		t.Fatalf("stranded session %s", s.State)
	}
	if s := seenSession(t, b, "sr-done"); s.State != SessionRestored || s.CompletedAt.IsZero() {
		t.Fatalf("completed session %s completed %v", s.State, s.CompletedAt)
	}
}

// A driver that enters complete already past the session's bound runs no
// Complete and changes nothing: the session ends cold by its bound.
func TestCompletePastTheBoundDoesNothing(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	restoredUncompleted(t, b, ns, *pods)
	sess := seenSession(t, b, ns)
	b.advance(b.s.Config.RestoreWait + time.Minute)
	var ph []*corev1.Pod
	for i := range *pods {
		ph = append(ph, &(*pods)[i])
	}
	out, _, err := d.complete(ctx, ns, b.rec, sess, ph, 0)
	if _, deletes := eng.counts(); err == nil || out != "" || eng.completed != 0 || deletes != 0 || seenSession(t, b, ns).State != SessionRestored {
		t.Fatalf("%s %v; completed %d, deleted %d", out, err, eng.completed, deletes)
	}
}

// An owns read whose own deadline passed (the caller's context alive) is
// read again, not taken for a definite answer.
func TestOwnsRetryingReadsAgainPastItsOwnDeadline(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	b, d, _, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	sess := seenSession(t, b, ns)
	failed := false
	b.kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if failed || act.(k8stesting.GetAction).GetName() != SessionName(ns) {
			return false, nil, nil
		}
		failed = true
		return true, nil, fmt.Errorf("get session: %w", context.DeadlineExceeded)
	})
	ok, err := d.ownsRetrying(ns, sess, SessionPending)(ctx)
	if !failed || !ok || err != nil {
		t.Fatalf("failed %v: owns %v %v", failed, ok, err)
	}
}
