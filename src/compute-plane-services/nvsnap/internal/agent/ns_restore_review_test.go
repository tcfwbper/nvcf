package agent

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// Review probe, kept as a regression test.

// F3 (agent side): one 429 on the record read inside
// nsRestoreEngine.Restore (restoreRefusal -> nsRestoreRefusal) is
// returned as a plain error, which the driver ends cold (coldMine).
func TestProbeOne429OnTheRecordReadFailsTheRestore(t *testing.T) {
	b := newCrossBed(t)
	view, ph, _ := b.collisionBed(t, "10.1.0.6")
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	name := criuGroupConfigMapName(view.Key)
	throttled := false
	b.kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if g, ok := act.(k8stesting.GetAction); ok && g.GetName() == name && !throttled {
			throttled = true
			return true, nil, apierrors.NewTooManyRequests("slow down", 1)
		}
		return false, nil, nil
	})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(ctx, view, ph)
	var rp *nscapture.ReplacePlaceholders
	if throttled && err != nil && !errors.As(err, &rp) {
		t.Errorf("PROBE F3: one 429 on the record read fails the namespace restore (the driver ends it cold): %v", err)
	}
}

// A placeholder the driver deletes (nsRestoreEngine.Delete) is deleted
// bound to its UID: a pod of the same name that replaced it since is a
// newer pod, never deleted for the older one. The fake API server here
// enforces the delete's UID precondition, as a real one does.
func TestNSRestoreDeleteIsBoundToTheUID(t *testing.T) {
	ctx := context.Background()
	kc := fake.NewSimpleClientset(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "ph-0", UID: "uid-newer"}})
	kc.PrependReactor("delete", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		da := act.(k8stesting.DeleteActionImpl)
		cur, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("pods"), da.Namespace, da.Name)
		if err != nil {
			return false, nil, nil
		}
		if pre := da.DeleteOptions.Preconditions; pre != nil && pre.UID != nil && *pre.UID != cur.(*corev1.Pod).UID {
			return true, nil, apierrors.NewConflict(schema.GroupResource{Resource: "pods"}, da.Name, errors.New("the UID precondition failed"))
		}
		return false, nil, nil
	})
	a := &Agent{kubeClient: kc, log: logrus.New()}
	e := &nsRestoreEngine{n: &nsCapture{a: a}, log: quietEntry()}
	older := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "ph-0", UID: "uid-older"}}
	if err := e.Delete(ctx, older); err != nil {
		t.Fatalf("delete: %v", err)
	}
	if left := remainingPods(t, kc); len(left) != 1 {
		t.Fatalf("pods left %v: the older placeholder's delete removed the newer pod of its name", left)
	}
}

// A restored mark does not keep a pod: the driver asks the engine to
// delete only the pods of a session that is not (or no longer) completed,
// and a marked pod of it serves nothing.
func TestNSRestoreDeleteDeletesARestoredPod(t *testing.T) {
	ctx := context.Background()
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "ph-0", UID: "u",
		Annotations: map[string]string{webhook.CRIURestoredAnnotation: "ck"}}}
	kc := fake.NewSimpleClientset(pod)
	e := &nsRestoreEngine{n: &nsCapture{a: &Agent{kubeClient: kc, log: logrus.New()}}, log: quietEntry()}
	if err := e.Delete(ctx, pod); err != nil {
		t.Fatalf("delete: %v", err)
	}
	if left := remainingPods(t, kc); len(left) != 0 {
		t.Fatalf("pods left %v: a restored pod of an uncompleted session was kept", left)
	}
}

// Complete writes nothing, registration or mark, once the session is no
// longer its attempt's: each write is preceded by owns.
func TestNSRestoreCompleteWritesNothingOnceItLostTheSession(t *testing.T) {
	ctx := context.Background()
	pod := gatedPlaceholder("p", false)
	pod.Namespace = "fn"
	kc := fake.NewSimpleClientset(pod)
	a := &Agent{kubeClient: kc, log: logrus.New()}
	e := &nsRestoreEngine{n: &nsCapture{a: a}, log: quietEntry()}
	err := e.Complete(ctx, nscapture.Record{}, []*corev1.Pod{pod}, time.Time{}, func(context.Context) (bool, error) { return false, nil })
	if !errors.Is(err, errLostSession) {
		t.Fatalf("complete: %v", err)
	}
	for _, act := range kc.Actions() {
		if act.GetVerb() != "get" && act.GetVerb() != "list" {
			t.Fatalf("a write after the session was lost: %s %s", act.GetVerb(), act.GetResource().Resource)
		}
	}
}

// Each restored mark is preceded by its own owns read: once the session
// is lost partway, the pods after are not marked.
func TestNSRestoreCompleteChecksTheSessionBeforeEachMark(t *testing.T) {
	ctx := context.Background()
	p0, p1 := gatedPlaceholder("p0", false), gatedPlaceholder("p1", false)
	p0.Namespace, p1.Namespace = "fn", "fn"
	p1.UID = "uid-p1"
	p0.Annotations[nscapture.SlotAnnotation], p1.Annotations[nscapture.SlotAnnotation] = "0", "1"
	kc := fake.NewSimpleClientset(p0, p1)
	e := &nsRestoreEngine{n: &nsCapture{a: &Agent{kubeClient: kc, log: logrus.New()}}, log: quietEntry()}
	reads := 0
	// Two reads before the registrations, one before each mark: the
	// session is lost after the first mark.
	err := e.Complete(ctx, nscapture.Record{Key: nscapture.RecordKeyPrefix + "t", Slots: make([]nscapture.Slot, 2)}, []*corev1.Pod{p0, p1}, time.Time{}, func(context.Context) (bool, error) {
		reads++
		return reads <= 3, nil
	})
	if !errors.Is(err, errLostSession) {
		t.Fatalf("complete: %v (reads %d)", err, reads)
	}
	got0, _ := kc.CoreV1().Pods("fn").Get(ctx, "p0", metav1.GetOptions{})
	got1, _ := kc.CoreV1().Pods("fn").Get(ctx, "p1", metav1.GetOptions{})
	if got0.Annotations[webhook.CRIURestoredAnnotation] == "" || got1.Annotations[webhook.CRIURestoredAnnotation] != "" {
		t.Fatalf("marks: p0 %q, p1 %q; want p0 only", got0.Annotations[webhook.CRIURestoredAnnotation], got1.Annotations[webhook.CRIURestoredAnnotation])
	}
}

// An error of a restore that ran is never taken for one the driver tries
// again, whatever API error it holds.
func TestRestoreRanIsNotTransient(t *testing.T) {
	inner := fmt.Errorf("member 0: %w", apierrors.NewTooManyRequests("slow down", 1))
	if !nscapture.TransientAPIError(inner) {
		t.Fatal("fixture: the inner error must read as transient")
	}
	if nscapture.TransientAPIError(&restoreRan{msg: inner.Error()}) {
		t.Fatal("a restore that ran reads as one that may be tried again")
	}
}

// A placeholder is acted on only for its own session: an unmarked one of
// another session is deleted (it holds no slot of the current one); a
// marked one of another session is left serving; a marked one whose own
// session ended cold is deleted.
func TestConsiderPlaceholderActsOnlyOnItsOwnSession(t *testing.T) {
	for _, tc := range []struct {
		name    string
		marked  bool
		ownID   bool
		cold    bool
		deleted bool
	}{
		{"unmarked, another session", false, false, false, true},
		{"unmarked, its own pending session", false, true, false, false},
		{"marked, another session", true, false, false, false},
		{"marked, another session, cold", true, false, true, false},
		{"marked, its own session, cold", true, true, true, true},
		{"marked, its own pending session", true, true, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			const ns, key = "sr-own", "ns2-own"
			kc := fake.NewSimpleClientset()
			a := newTestAgent(t, t.TempDir())
			a.kubeClient = kc
			a.config.NodeName = "elsewhere" // not driven here
			n := a.namespaceCapture()
			if _, err := n.sessions.Begin(ctx, ns, key); err != nil {
				t.Fatal(err)
			}
			sess, _ := n.sessions.Get(ctx, ns)
			id := "ns2-own/other@2020-01-01T00:00:00Z"
			if tc.ownID {
				id = nscapture.SessionID(sess)
			}
			if tc.cold {
				if _, err := n.sessions.FlipCold(ctx, ns, "test"); err != nil {
					t.Fatal(err)
				}
			}
			ph := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "w-0", Namespace: ns, UID: "u-w-0",
				Annotations: map[string]string{nscapture.SessionAnnotation: key, nscapture.SlotAnnotation: "0", nscapture.SessionIDAnnotation: id}},
				Spec: corev1.PodSpec{NodeName: "node-1"}}
			if tc.marked {
				ph.Annotations[webhook.CRIURestoredAnnotation] = "ck-0"
			}
			if _, err := kc.CoreV1().Pods(ns).Create(ctx, ph, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			n.considerPlaceholder(ctx, ph)
			_, err := kc.CoreV1().Pods(ns).Get(ctx, "w-0", metav1.GetOptions{})
			if gone := apierrors.IsNotFound(err); gone != tc.deleted {
				t.Fatalf("deleted %v, want %v (%v)", gone, tc.deleted, err)
			}
		})
	}
}

// A deadline of one call inside the checks before a restore may pass; the
// restore's own context ending does not.
func TestCallDeadlineIsTransientOnlyWhileTheCallerLives(t *testing.T) {
	call := fmt.Errorf("claim instance: %w", context.DeadlineExceeded)
	if !nscapture.TransientAPIError(callDeadlineTransient(context.Background(), call)) {
		t.Fatal("a per-call deadline under a live context is not transient")
	}
	ctx, cancel := context.WithTimeout(context.Background(), -time.Second)
	defer cancel()
	if nscapture.TransientAPIError(callDeadlineTransient(ctx, call)) {
		t.Fatal("a deadline of the restore's own context reads as transient")
	}
	if nscapture.TransientAPIError(callDeadlineTransient(context.Background(), errors.New("refused"))) {
		t.Fatal("a refusal reads as transient")
	}
}

// A group restore that fails before any member restore started (a
// throttled target pod read) is an error that may pass: nothing was
// restored, and the driver tries again within the session's wait. One
// after a member restore started never is (restoreRan).
func TestGroupRestoreFailureBeforeAnyRestoreMayPass(t *testing.T) {
	kc := fake.NewSimpleClientset()
	kc.PrependReactor("get", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewTooManyRequests("slow down", 1)
	})
	a := &Agent{kubeClient: kc, log: logrus.New()}
	req := GroupRestoreRequest{Members: []GroupRestoreMember{{CheckpointID: "ck-0", PlaceholderNamespace: "fn", PlaceholderPodName: "p0"}}, minMembers: 1}
	_, err := a.groupRestore(context.Background(), req, quietEntry())
	if err == nil {
		t.Fatal("no error")
	}
	if got := nsRestoreError(err); !nscapture.TransientAPIError(got) {
		t.Fatalf("a throttled read before any restore reads as a restore that ran: %v", got)
	}
	if got := nsRestoreError(errors.New("member 0: restore failed")); nscapture.TransientAPIError(got) {
		t.Fatalf("a failure of a restore that ran reads as transient: %v", got)
	}
}

// Each restored registration is preceded by its own session check: once
// the session is lost partway, the registrations after are not written.
func TestRestoredRegistrationsCheckTheSessionBeforeEachWrite(t *testing.T) {
	ctx := context.Background()
	dyn := fakeDyn()
	a := &Agent{dynClient: dyn, kubeClient: fake.NewSimpleClientset(), log: logrus.New()}
	p0, p1 := containerModeRank("b", "w0", "u0", "10.0.1.4"), containerModeRank("b", "w1", "u1", "10.0.1.5")
	regs := []pendingRegistration{{pod: p0, name: "w0", controller: true, spec: workerSpec("10.0.1.4")}, {pod: p1, name: "w1", controller: true, spec: workerSpec("10.0.1.5")}}
	checks := 0
	err := a.writeRestoredRegistrationsWhile(ctx, regs, func() error {
		if checks++; checks > 1 {
			return errLostSession
		}
		return nil
	})
	if !errors.Is(err, errLostSession) {
		t.Fatalf("write: %v", err)
	}
	if _, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "w0", metav1.GetOptions{}); err != nil {
		t.Fatalf("the first registration, written while the session was the attempt's: %v", err)
	}
	if _, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "w1", metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Fatalf("a registration written after the session was lost (err %v)", err)
	}
}
