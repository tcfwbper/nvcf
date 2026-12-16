package nscapture

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"syscall"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	k8stesting "k8s.io/client-go/testing"
)

// Review probes, kept as regression tests.

// F2 (stale success writes marks after it lost the namespace).
// The attempt's session is ended cold (past its bound) by another driver
// while its Engine.Restore still runs; the restore then marks its pods
// restored (agent markRestored has no session check, only a UID bind).
// Nothing then disposes of those pods: the stale driver returns
// "restored" without touching them, and every later driver's
// deletePlaceholders skips Restored pods. The namespace is cold by
// decision, with restored pods serving in it.
func TestProbeStaleSuccessLeavesRestoredPodsInAColdSession(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	eng.done = map[string]bool{}
	eng.onRestore = func() {
		if ok, err := b.s.FlipCold(context.Background(), ns, "the restore started 71m ago, past its bound 1h10m0s: its driver stopped"); err != nil || !ok {
			t.Fatalf("flip: %v %v", ok, err)
		}
		for _, p := range *pods { // markRestored of the stale attempt lands
			eng.done[p.Name] = true
		}
	}
	out, detail, err := d.Drive(context.Background(), ns, b.rec)
	t.Logf("stale driver: %s %q %v", out, detail, err)
	od := &RestoreDriver{Sessions: b.s, Engine: eng, Poll: time.Millisecond, Pods: d.Pods}
	out2, detail2, err2 := od.Drive(context.Background(), ns, b.rec)
	t.Logf("next driver: %s %q %v", out2, detail2, err2)
	s, _ := b.s.Get(context.Background(), ns)
	_, deletes := eng.counts()
	if s.State == SessionCold && deletes == 0 {
		t.Errorf("PROBE F2: session %s, %d placeholders restored and left serving, %d deleted", s.State, len(*pods), deletes)
	}
}

// F3 (driver side): any error from Engine.Restore that is not a
// ReplacePlaceholders ends the session cold for good, a throttled read
// included (the agent's Engine.Restore returns its pre-restore API read
// errors as is: restoreRefusal, the Services list, registrations).
func TestProbeOne429InEngineRestoreEndsTheSessionCold(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	eng.errs = []error{apierrors.NewTooManyRequests("slow down", 1)}
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	restores, deletes := eng.counts()
	if out == OutcomeCold {
		t.Errorf("PROBE F3: one 429 inside the restore: %s %q %v; %d restores, %d placeholders deleted", out, detail, err, restores, deletes)
	}
}

// A session reset since admission claimed a slot in it is not ended cold
// by that admission (FlipColdIn): the newer session decides for itself.
func TestFlipColdInEndsOnlyTheSessionItNames(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	b, _, _, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	older := (*pods)[0].Annotations[SessionIDAnnotation]
	if older == "" {
		t.Fatal("fixture: the placeholder has no session id")
	}
	if err := b.s.Reset(ctx, ns, b.rec.Key, "claim-newer"); err != nil {
		t.Fatal(err)
	}
	if flipped, err := b.s.FlipColdIn(ctx, ns, older, "a placeholder could not be prepared"); err != nil || flipped {
		t.Fatalf("flipped %v %v: an older session's admission ended the newer one", flipped, err)
	}
	cur, _ := b.s.Get(ctx, ns)
	if cur.State != SessionPending {
		t.Fatalf("newer session %s", cur.State)
	}
	if flipped, err := b.s.FlipColdIn(ctx, ns, SessionID(cur), "a placeholder could not be prepared"); err != nil || !flipped {
		t.Fatalf("flipped %v %v: its own admission must end it", flipped, err)
	}
}

// A decision taken on a view of one session (FlipColdSeen) never ends a
// session reset since, in the same state.
func TestFlipColdSeenEndsOnlyTheSessionItSaw(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	b, _, _, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	seen := seenSession(t, b, ns)
	if err := b.s.Reset(ctx, ns, b.rec.Key, "claim-newer"); err != nil {
		t.Fatal(err)
	}
	if flipped, err := b.s.FlipColdSeen(ctx, ns, seen, "decided on the older session", false); err != nil || flipped {
		t.Fatalf("flipped %v %v", flipped, err)
	}
	if cur, _ := b.s.Get(ctx, ns); cur.State != SessionPending || cur.Claim != "claim-newer" {
		t.Fatalf("newer session %s %q", cur.State, cur.Claim)
	}
}

// Placeholders an earlier session of the record admitted, still live,
// hold no slot of the current one: admission gives the current session's
// pods every slot, and its driver restores into those only.
func TestAnEarlierSessionsPlaceholdersHoldNothing(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	var earlier []corev1.Pod
	for _, p := range *pods {
		q := *p.DeepCopy()
		q.Name, q.UID = "earlier-"+q.Name, types.UID("earlier-"+string(q.UID))
		earlier = append(earlier, q)
	}
	if err := b.s.Reset(ctx, ns, b.rec.Key, "claim-newer"); err != nil {
		t.Fatal(err)
	}
	*pods = earlier
	admitAll(t, b, ns, pods) // fails here when earlier pods hold the slots
	out, detail, err := d.Drive(ctx, ns, b.rec)
	if err != nil || out != OutcomeRestored || len(eng.restored) != 1 {
		t.Fatalf("%s %q %v; restores %v", out, detail, err, eng.restored)
	}
	for _, name := range eng.restored[0] {
		if strings.HasPrefix(name, "earlier-") {
			t.Fatalf("restored into an earlier session's placeholder: %v", eng.restored[0])
		}
	}
}

// A restore that ran but whose pods cannot be made to serve (Complete
// fails) ends the session cold and deletes its pods, restored ones too.
func TestDriveCompleteFailureEndsColdAndDeletesItsPods(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	eng.done = map[string]bool{(*pods)[0].Name: true} // one mark landed
	eng.completeErr = errors.New("mark pod restored: forbidden")
	out, detail, err := d.Drive(context.Background(), ns, b.rec)
	_, deletes := eng.counts()
	s, _ := b.s.Get(context.Background(), ns)
	if err != nil || out != OutcomeCold || s.State != SessionCold || deletes != len(*pods) || eng.recorded != 0 {
		t.Fatalf("%s %q %v; session %s, %d of %d deleted, recorded %d", out, detail, err, s.State, deletes, len(*pods), eng.recorded)
	}
}

func TestTransientAPIError(t *testing.T) {
	gr := schema.GroupResource{Resource: "configmaps"}
	for _, tc := range []struct {
		err  error
		want bool
	}{
		{apierrors.NewTooManyRequests("slow down", 1), true},
		{apierrors.NewServiceUnavailable("etcd"), true},
		{apierrors.NewInternalError(errors.New("boom")), true},
		{apierrors.NewServerTimeout(gr, "get", 1), true},
		{apierrors.NewTimeoutError("slow", 1), true},
		{fmt.Errorf("the record: %w", apierrors.NewTooManyRequests("slow down", 1)), true},
		{fmt.Errorf("read: %w", syscall.ECONNRESET), true},
		{apierrors.NewNotFound(gr, "x"), false},
		{apierrors.NewForbidden(gr, "x", errors.New("no")), false},
		{apierrors.NewConflict(gr, "x", errors.New("no")), false},
		{context.DeadlineExceeded, false},
		{context.Canceled, false},
		{errors.New("the restore failed"), false},
		{nil, false},
	} {
		if got := TransientAPIError(tc.err); got != tc.want {
			t.Errorf("TransientAPIError(%v) = %v, want %v", tc.err, got, tc.want)
		}
	}
}

// A Complete that fails for good, whose session then cannot be ended
// cold, deletes nothing yet (the session is ended first, so a completion
// by another driver is never rolled back): it returns an error, the
// session stays restored, and past its bound the next driver ends it cold
// and deletes every pod of it, the restored one too.
func TestDriveCompleteFailureWhenTheSessionWriteFailsEndsColdPastItsBound(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	eng.done = map[string]bool{(*pods)[0].Name: true}
	eng.completeErr = errors.New("mark pod restored: forbidden")
	failing, fail := false, true
	b.kc.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, _ := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		if cm != nil && cm.Data["state"] == SessionRestored {
			failing = true // restored: the next state write fails
			return false, nil, nil
		}
		if fail && failing && cm != nil && cm.Data["state"] == SessionCold {
			return true, nil, apierrors.NewServiceUnavailable("etcd")
		}
		return false, nil, nil
	})
	out, detail, err := d.Drive(context.Background(), ns, b.rec)
	if _, deletes := eng.counts(); err == nil || out != "" || deletes != 0 || seenSession(t, b, ns).State != SessionRestored {
		t.Fatalf("%s %q %v; %d deleted", out, detail, err, deletes)
	}
	fail = false
	b.advance(b.s.Config.RestoreWait + time.Minute)
	out, detail, err = d.Drive(context.Background(), ns, b.rec)
	if _, deletes := eng.counts(); err != nil || out != OutcomeCold || deletes != len(*pods) {
		t.Fatalf("past its bound: %s %q %v; %d of %d deleted", out, detail, err, deletes, len(*pods))
	}
}

// MarkCompleted is fenced: only the attempt that holds the restored
// session marks it, once; an earlier attempt or a session still
// restoring is not marked.
func TestMarkCompletedIsTheRestorersOnly(t *testing.T) {
	ctx := context.Background()
	const ns = "sr-new"
	b, _, _, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	sess := seenSession(t, b, ns)
	if moved, err := b.s.BeginRestore(ctx, ns, sess, "mine"); !moved || err != nil {
		t.Fatalf("begin %v %v", moved, err)
	}
	mine := *sess
	mine.State, mine.Restorer = SessionRestoring, "mine"
	if moved, err := b.s.MarkCompleted(ctx, ns, &mine); moved || err != nil {
		t.Fatalf("a restoring session was marked completed: %v %v", moved, err)
	}
	if moved, err := b.s.EndRestore(ctx, ns, &mine, SessionRestored, ""); !moved || err != nil {
		t.Fatalf("end %v %v", moved, err)
	}
	done, other := mine, mine
	done.State, other.State, other.Restorer = SessionRestored, SessionRestored, "earlier"
	if moved, err := b.s.MarkCompleted(ctx, ns, &other); moved || err != nil {
		t.Fatalf("another attempt marked the session completed: %v %v", moved, err)
	}
	if moved, err := b.s.MarkCompleted(ctx, ns, &done); !moved || err != nil {
		t.Fatalf("its own attempt: %v %v", moved, err)
	}
	if moved, err := b.s.MarkCompleted(ctx, ns, &done); moved || err != nil {
		t.Fatalf("marked twice: %v %v", moved, err)
	}
}

// failRestoredGets fails, once, the n-th Get of ns's session made once it
// is restored, with a 429.
func failRestoredGets(b *sessionBed, ns string, n int) *bool {
	fired := new(bool)
	seen := 0
	b.kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		g := act.(k8stesting.GetAction)
		if g.GetName() != SessionName(ns) || *fired {
			return false, nil, nil
		}
		o, err := b.kc.Tracker().Get(schema.GroupVersionResource{Version: "v1", Resource: "configmaps"}, g.GetNamespace(), g.GetName())
		if err != nil || o.(*corev1.ConfigMap).Data["state"] != SessionRestored {
			return false, nil, nil
		}
		if seen++; seen == n {
			*fired = true
			return true, nil, apierrors.NewTooManyRequests("slow down", 1)
		}
		return false, nil, nil
	})
	return fired
}

// One 429 on any session read after EndRestore (the n-th) neither strands
// the restore (restored, never completed) nor tears it down: it ends
// restored and completed, its pods kept.
func TestOneSessionReadAfterEndRestoreNeitherStrandsNorTearsDown(t *testing.T) {
	for n := 1; n <= 4; n++ {
		t.Run(fmt.Sprintf("read=%d", n), func(t *testing.T) {
			const ns = "sr-new"
			b, d, eng, pods := driverBed(t)
			admitAll(t, b, ns, pods)
			fired := failRestoredGets(b, ns, n)
			out, detail, err := d.Drive(context.Background(), ns, b.rec)
			s, _ := b.s.Get(context.Background(), ns)
			_, deletes := eng.counts()
			if !*fired || err != nil || out != OutcomeRestored || s.State != SessionRestored || s.CompletedAt.IsZero() || deletes != 0 || eng.recorded != 1 {
				t.Fatalf("fired %v: %s %q %v; session %s completed %v; %d deleted, %d recorded", *fired, out, detail, err, s.State, s.CompletedAt, deletes, eng.recorded)
			}
		})
	}
}

// restoringBy moves ns's session to restoring for restorer and returns it
// as that attempt holds it.
func restoringBy(t *testing.T, b *sessionBed, ns, restorer string) Session {
	t.Helper()
	sess := seenSession(t, b, ns)
	if moved, err := b.s.BeginRestore(context.Background(), ns, sess, restorer); !moved || err != nil {
		t.Fatalf("begin %v %v", moved, err)
	}
	mine := *sess
	mine.State, mine.Restorer = SessionRestoring, restorer
	return mine
}

// Every session write of an attempt is fenced on the attempt: another
// restorer, or the same restorer in another session, moves nothing.
func TestSessionWritesAreTheAttemptsOnly(t *testing.T) {
	ctx := context.Background()
	const ns = "sr-new"
	others := func(mine Session) map[string]Session {
		byRestorer, bySession := mine, mine
		byRestorer.Restorer = "other"
		bySession.CreatedAt = bySession.CreatedAt.Add(-time.Hour)
		return map[string]Session{"another restorer": byRestorer, "another session": bySession}
	}
	t.Run("EndRestore", func(t *testing.T) {
		b, _, _, pods := driverBed(t)
		admitAll(t, b, ns, pods)
		mine := restoringBy(t, b, ns, "mine")
		for name, o := range others(mine) {
			if moved, err := b.s.EndRestore(ctx, ns, &o, SessionCold, "stale"); moved || err != nil {
				t.Fatalf("%s: moved %v %v", name, moved, err)
			}
		}
		if s := seenSession(t, b, ns); s.State != SessionRestoring {
			t.Fatalf("session %s", s.State)
		}
	})
	t.Run("EndRestored", func(t *testing.T) {
		b, _, _, pods := driverBed(t)
		admitAll(t, b, ns, pods)
		mine := restoringBy(t, b, ns, "mine")
		if moved, err := b.s.EndRestore(ctx, ns, &mine, SessionRestored, ""); !moved || err != nil {
			t.Fatalf("end %v %v", moved, err)
		}
		mine.State = SessionRestored
		for name, o := range others(mine) {
			if moved, err := b.s.EndRestored(ctx, ns, &o, "stale"); moved || err != nil {
				t.Fatalf("%s: moved %v %v", name, moved, err)
			}
		}
		if s := seenSession(t, b, ns); s.State != SessionRestored {
			t.Fatalf("session %s", s.State)
		}
	})
	t.Run("MembersDeletedOwned", func(t *testing.T) {
		b, _, _, pods := driverBed(t)
		admitAll(t, b, ns, pods)
		mine := restoringBy(t, b, ns, "mine")
		for name, o := range others(mine) {
			if err := b.s.MembersDeletedOwned(ctx, ns, &o, SessionRestoring); err != nil {
				t.Fatalf("%s: %v", name, err)
			}
		}
		if s := seenSession(t, b, ns); !s.MembersDeletedAt.IsZero() {
			t.Fatalf("a stale attempt recorded a deletion at %v", s.MembersDeletedAt)
		}
	})
	t.Run("back to pending clears the restorer", func(t *testing.T) {
		b, _, _, pods := driverBed(t)
		admitAll(t, b, ns, pods)
		mine := restoringBy(t, b, ns, "mine")
		if moved, err := b.s.EndRestore(ctx, ns, &mine, SessionPending, ""); !moved || err != nil {
			t.Fatalf("end %v %v", moved, err)
		}
		if s := seenSession(t, b, ns); s.State != SessionPending || s.Restorer != "" {
			t.Fatalf("session %s restorer %q: an attempt that never ran still holds it", s.State, s.Restorer)
		}
	})
}

// A cold session's driver deletes only that session's placeholders, never
// one admitted under another session of the record.
func TestDeletePlaceholdersIsTheSessionsOnly(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	other := *(*pods)[0].DeepCopy()
	other.Name, other.UID = "other-session", "uid-other-session"
	other.Annotations[SessionIDAnnotation] = "another/claim@2020-01-01T00:00:00Z"
	*pods = append(*pods, other)
	if moved, err := b.s.Mark(context.Background(), ns, SessionPending, SessionCold); !moved || err != nil {
		t.Fatalf("mark %v %v", moved, err)
	}
	out, _, err := d.Drive(context.Background(), ns, b.rec)
	if err != nil || out != OutcomeCold || len(eng.deleted) != len(*pods)-1 {
		t.Fatalf("%s %v deleted %v", out, err, eng.deleted)
	}
	for _, n := range eng.deleted {
		if n == other.Name {
			t.Fatalf("deleted another session's placeholder: %v", eng.deleted)
		}
	}
}

// A slot is claimed only in the session its held slots were read for: a
// session opened again between the read and the claim gets no claim from
// the earlier read.
func TestAdmitClaimsOnlyInTheSessionItRead(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	b, _, _, _ := driverBed(t)
	if err := b.s.Reset(ctx, ns, b.rec.Key, "claim-first"); err != nil {
		t.Fatal(err)
	}
	gets, reset := 0, false
	b.kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.GetAction).GetName() != SessionName(ns) || reset {
			return false, nil, nil
		}
		if gets++; gets == 2 {
			reset = true
			// Opened again: a new claim, no slot claimed yet (as Reset
			// leaves it), written straight to the store.
			gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
			o, err := b.kc.Tracker().Get(gvr, b.s.Namespace, SessionName(ns))
			if err != nil {
				t.Fatal(err)
			}
			cm := o.(*corev1.ConfigMap).DeepCopy()
			for k := range cm.Data {
				if strings.HasPrefix(k, "claim.") || strings.HasPrefix(k, "claimPod.") {
					delete(cm.Data, k)
				}
			}
			cm.Data[claimKey] = "claim-newer"
			if err := b.kc.Tracker().Update(gvr, cm, b.s.Namespace); err != nil {
				t.Fatal(err)
			}
		}
		return false, nil, nil
	})
	p := shapes[0].pods(ns, "9")[0]
	_, _ = b.s.Admit(ctx, submitted(p, ns), b.rec, nil)
	if !reset {
		t.Fatal("fixture: the session was never opened again mid-admission")
	}
	cm, err := b.kc.CoreV1().ConfigMaps(b.s.Namespace).Get(ctx, SessionName(ns), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if cm.Data[claimKey] != "claim-newer" {
		t.Fatalf("fixture: session claim %q", cm.Data[claimKey])
	}
	for k := range cm.Data {
		if strings.HasPrefix(k, "claim.") {
			t.Fatalf("the newer session got a slot claimed from the earlier session's read: %v", cm.Data)
		}
	}
}

// A driver that completes a restored session another attempt restored
// completes only that attempt's cohort: the exact pods restored, by UID.
// One missing, replaced, or none recorded ends the session cold, and the
// session's pods are deleted; nothing is marked.
func TestRecoveryCompletesOnlyTheRestoredCohort(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(pods *[]corev1.Pod) []string // returns the recorded cohort
	}{
		{"one missing", func(pods *[]corev1.Pod) []string {
			cohort := slotUIDs(*pods)
			*pods = (*pods)[1:]
			return cohort
		}},
		{"one replaced", func(pods *[]corev1.Pod) []string {
			cohort := slotUIDs(*pods)
			(*pods)[0].UID = "uid-replacement"
			return cohort
		}},
		{"none recorded", func(pods *[]corev1.Pod) []string { return nil }},
		{"an extra live pod in a slot", func(pods *[]corev1.Pod) []string {
			cohort := slotUIDs(*pods)
			extra := *(*pods)[0].DeepCopy()
			extra.Name, extra.UID = "extra", "uid-extra"
			*pods = append(*pods, extra)
			return cohort
		}},
		{"recorded out of slot order", func(pods *[]corev1.Pod) []string {
			cohort := slotUIDs(*pods)
			cohort[0], cohort[1] = cohort[1], cohort[0]
			return cohort
		}},
		// A slot recorded with no UID matches no pod, not one whose UID
		// is unset too.
		{"one slot's UID empty", func(pods *[]corev1.Pod) []string {
			for i := range *pods {
				if (*pods)[i].Annotations[SlotAnnotation] == "0" {
					(*pods)[i].UID = ""
				}
			}
			return slotUIDs(*pods)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const ns = "sr-new"
			b, d, eng, pods := driverBed(t)
			admitAll(t, b, ns, pods)
			restoredUncompletedAs(t, b, ns, tc.change(pods))
			out, detail, err := d.Drive(context.Background(), ns, b.rec)
			s, _ := b.s.Get(context.Background(), ns)
			if err != nil || out != OutcomeCold || s.State != SessionCold || eng.completed != 0 || len(eng.deleted) != len(*pods) {
				t.Fatalf("%s %q %v; session %s; completed %d, deleted %v", out, detail, err, s.State, eng.completed, eng.deleted)
			}
		})
	}
}

// A Complete that fails for good after another driver completed the
// session deletes nothing and leaves the session restored and completed.
func TestRollbackLeavesACompletedSessionAlone(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	restoredUncompleted(t, b, ns, *pods)
	sess := seenSession(t, b, ns)
	if moved, err := b.s.MarkCompleted(ctx, ns, sess); !moved || err != nil {
		t.Fatalf("the other driver's completion: %v %v", moved, err)
	}
	eng.completeErr = errors.New("mark pod restored: forbidden")
	var ph []*corev1.Pod
	for i := range *pods {
		ph = append(ph, &(*pods)[i])
	}
	out, detail, err := d.complete(ctx, ns, b.rec, sess, ph, 0)
	s := seenSession(t, b, ns)
	if err != nil || out != OutcomeElsewhere || len(eng.deleted) != 0 || len(eng.unregistered) != 0 || s.State != SessionRestored || s.CompletedAt.IsZero() {
		t.Fatalf("%s %q %v; deleted %v, unregistered %v; session %s completed %v", out, detail, err, eng.deleted, eng.unregistered, s.State, s.CompletedAt)
	}
}

// A completion that comes past the session's bound is refused: the
// session ends cold instead (ExpiredWhy), as a late FlipColdSeen would.
func TestMarkCompletedRefusesAnExpiredSession(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	b, _, _, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	restoredUncompleted(t, b, ns, *pods)
	sess := seenSession(t, b, ns)
	b.advance(b.s.Config.RestoreWait + time.Minute)
	if moved, err := b.s.MarkCompleted(ctx, ns, sess); moved || err != nil {
		t.Fatalf("an expired session was completed: %v %v", moved, err)
	}
}
