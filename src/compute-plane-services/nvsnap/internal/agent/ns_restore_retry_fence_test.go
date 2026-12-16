package agent

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// A registration write retried after a transient error checks the
// session again before the retry: once it is lost, the retry is not made
// and nothing is written for the lost session. Its error is the loss.
// CodeRabbit on 4160c95dd (kube_discovery.go:331): the retries ran on
// unchecked.
func TestRestoredRegistrationRetriesCheckTheSessionFirst(t *testing.T) {
	old := registrationRetry
	registrationRetry.total, registrationRetry.first, registrationRetry.most = 2*time.Second, 10*time.Millisecond, 20*time.Millisecond
	defer func() { registrationRetry = old }()
	ctx := context.Background()
	dyn := fakeDyn()
	creates := 0
	dyn.PrependReactor("create", "*", func(k8stesting.Action) (bool, runtime.Object, error) {
		if creates++; creates == 1 {
			return true, nil, apierrors.NewTooManyRequests("slow down", 1)
		}
		return false, nil, nil
	})
	a := &Agent{dynClient: dyn, kubeClient: fake.NewSimpleClientset(), log: logrus.New()}
	p0 := containerModeRank("b", "w0", "u0", "10.0.1.4")
	regs := []pendingRegistration{{pod: p0, name: "w0", controller: true, spec: workerSpec("10.0.1.4")}}
	checks := 0
	err := a.writeRestoredRegistrationsWhile(ctx, regs, func() error {
		if checks++; checks > 1 {
			return errLostSession
		}
		return nil
	})
	if !errors.Is(err, errLostSession) || creates != 1 {
		t.Fatalf("err %v after %d creates; want the loss after the one throttled create", err, creates)
	}
	if _, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "w0", metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Fatalf("a registration written after the session was lost (err %v)", err)
	}
}

// A capture record gone before the restored pods are recorded is a
// failed write, not a success: the driver does not complete the session
// (a completed session's pods are on the record), and its bound ends it
// cold. A lost session still writes nothing and is no error. CodeRabbit
// on 4160c95dd (ns_capture.go:2032).
func TestNSRestoreRecordGoneIsAFailedWrite(t *testing.T) {
	b := newAbandonBed(t, "GB300-record-gone")
	key := b.key()
	e := &nsRestoreEngine{n: b.n, log: quietEntry()}
	yes := func(context.Context) (bool, error) { return true, nil }
	if err := e.recordRestoredPods(context.Background(), key, "ck-0", []string{"u0/main"}, yes); err == nil {
		t.Fatal("no error for a record that does not exist")
	}
}

// A pre-restore fetch that failed with an error that may pass stays one
// that may pass when the other fetches were cancelled because of it: a
// sibling's cancellation says nothing of its own. The caller's own
// cancellation is never one that may pass. CodeRabbit on 4160c95dd
// (gpushare_group_restore.go:228).
func TestPreRestoreFetchErrorKeepsItsCause(t *testing.T) {
	throttled := apierrors.NewTooManyRequests("slow down", 1)
	sibling := errors.New("fn/p1: checkpoint ck-1: " + context.Canceled.Error())
	sibling = errors.Join(sibling, context.Canceled)
	alive := context.Background()
	if err := (&errBeforeRestore{err: fetchFailure(alive, []error{throttled, sibling})}); !nscapture.TransientAPIError(nsRestoreError(err)) {
		t.Fatalf("a throttled fetch with a cancelled sibling is not one that may pass: %v", err)
	}
	gone, cancel := context.WithCancel(context.Background())
	cancel()
	if err := (&errBeforeRestore{err: fetchFailure(gone, []error{throttled, sibling})}); nscapture.TransientAPIError(nsRestoreError(err)) {
		t.Fatalf("a fetch cancelled by the caller reads as one that may pass: %v", err)
	}
	if err := fetchFailure(alive, []error{nil, nil}); err != nil {
		t.Fatalf("no failure: %v", err)
	}
}
