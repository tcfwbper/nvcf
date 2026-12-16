package nscapture

import (
	"context"
	"errors"
	"slices"
	"strconv"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
)

// orderEngine records the slots of the pods each Complete was given, in
// the order given, and can run a hook inside Complete.
type orderEngine struct {
	*fakeRestorer
	slots  [][]string
	inside func() error
}

func (e *orderEngine) Complete(ctx context.Context, rec Record, ph []*corev1.Pod, at time.Time, owns func(context.Context) (bool, error)) error {
	var s []string
	for _, p := range ph {
		s = append(s, p.Annotations[SlotAnnotation])
	}
	e.slots = append(e.slots, s)
	if e.inside != nil {
		if err := e.inside(); err != nil {
			return err
		}
	}
	return e.fakeRestorer.Complete(ctx, rec, ph, at, owns)
}

// leaveRestoredUncompleted drives ns to restored, its Complete failing
// with a 429: the session stays restored, not completed.
func leaveRestoredUncompleted(t *testing.T, b *sessionBed, d *RestoreDriver, eng *fakeRestorer, ns string) {
	t.Helper()
	eng.completeErr = apierrors.NewTooManyRequests("slow down", 1)
	_, _, _ = d.Drive(context.Background(), ns, b.rec)
	eng.completeErr = nil
	s, _ := b.s.Get(context.Background(), ns)
	if s.State != SessionRestored || !s.CompletedAt.IsZero() {
		t.Fatalf("fixture: session %s completed %v", s.State, s.CompletedAt)
	}
}

// A second driver completing a restored session (Drive's SessionRestored
// branch) passes Complete its pods in slot order, whatever the pod list's
// order: the agent's Complete reads them by slot index (rec.GPU[i],
// rec.Registrations[i]). Review R4-1: exit 1 on 05150c1c5.
func TestASecondDriverCompletesInSlotOrder(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	leaveRestoredUncompleted(t, b, d, eng, ns)
	oe := &orderEngine{fakeRestorer: eng}
	od := &RestoreDriver{Sessions: b.s, Engine: oe, Poll: time.Millisecond,
		Pods: func(context.Context, string) ([]corev1.Pod, error) {
			out := slices.Clone(*pods) // the API server lists by name
			slices.Reverse(out)
			return out, nil
		}}
	out, detail, err := od.Drive(context.Background(), ns, b.rec)
	if len(oe.slots) != 1 {
		t.Fatalf("Complete calls %v (%s %q %v)", oe.slots, out, detail, err)
	}
	for i, s := range oe.slots[0] {
		if s != strconv.Itoa(i) {
			t.Errorf("Complete got slots %v (want 0..%d in order): registrations by slot index go to the wrong pods", oe.slots[0], len(b.rec.Slots)-1)
			break
		}
	}
}

// Driver B starts Complete on a restored, uncompleted session; meanwhile
// driver A completes it (MarkCompleted lands). B's Complete then fails
// for a reason that does not pass: B deletes nothing, and the completed
// session stays restored (EndRestored refuses a completed session, and
// runs before any delete). Review R4-2: exit 1 on 05150c1c5.
func TestAFailedCompleteNeverEndsACompletedSession(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	leaveRestoredUncompleted(t, b, d, eng, ns)
	a := &RestoreDriver{Sessions: b.s, Engine: eng, Poll: time.Millisecond, Pods: d.Pods}
	be := &orderEngine{fakeRestorer: &fakeRestorer{}, inside: func() error {
		out, detail, err := a.Drive(context.Background(), ns, b.rec)
		if out != OutcomeRestored {
			t.Fatalf("driver A: %s %q %v", out, detail, err)
		}
		return errors.New("registrations: DynamoWorkerMetadata exists and is not the placeholder's")
	}}
	bd := &RestoreDriver{Sessions: b.s, Engine: be, Poll: time.Millisecond, Pods: d.Pods}
	out, detail, err := bd.Drive(context.Background(), ns, b.rec)
	s, _ := b.s.Get(context.Background(), ns)
	_, deletes := be.counts()
	if !s.CompletedAt.IsZero() && (s.State == SessionCold || deletes > 0) || s.State == SessionCold && deletes > 0 {
		t.Errorf("driver B %s %q %v; session %s (completedAt %v), %d serving pods deleted", out, detail, err, s.State, s.CompletedAt, deletes)
	}
}
