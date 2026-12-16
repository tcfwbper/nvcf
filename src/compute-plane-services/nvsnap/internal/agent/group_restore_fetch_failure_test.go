package agent

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"testing"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// groupRestore end to end: one member's pre-restore fetch is throttled
// (its node read answers 429), and the other's is cancelled because of it.
// The group restore's error may pass, so the namespace restore is tried
// again rather than started cold. Round-7 review: the wiring of
// fetchFailure in groupRestore had no test (mutant F2 survived).
func TestGroupRestoreThrottledFetchWithACancelledSiblingMayPass(t *testing.T) {
	h := newGroupRestoreHarness(t, groupCkpts())
	kc := groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	kc.PrependReactor("get", "nodes", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.(k8stesting.GetAction).GetName() == "node-new-0" {
			return true, nil, apierrors.NewTooManyRequests("slow down", 1)
		}
		return false, nil, nil
	})
	// The other member's fetch waits until it is cancelled.
	orig := h.srv.Config.Handler
	h.srv.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/v1/checkpoints/c1/") {
			<-r.Context().Done()
			return
		}
		orig.ServeHTTP(w, r)
	})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	_, err := h.a.groupRestore(ctx, groupRestoreReq(), quietFabricLog())
	if err == nil {
		t.Fatal("no error")
	}
	if !errors.Is(err, context.Canceled) && !strings.Contains(err.Error(), "slow down") {
		t.Fatalf("not the throttled fetch: %v", err)
	}
	if !nscapture.TransientAPIError(nsRestoreError(err)) {
		t.Fatalf("a throttled fetch with a cancelled sibling cannot pass: %v", err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 0 {
		t.Errorf("%d members restored; none may start", len(h.requests))
	}
}

// A member's own error that cannot pass decides, whatever another member's
// error is: the namespace does not wait on a retry that cannot help. Its
// message still names every failure. Round-7 review: this rested on how
// errors.Join answers errors.Is and errors.As.
func TestFetchFailureAnOwnErrorThatCannotPassWins(t *testing.T) {
	throttled := apierrors.NewTooManyRequests("slow down", 1)
	missing := errors.New("fn/p1: checkpoint ck-1: no such checkpoint")
	for _, errs := range [][]error{{throttled, missing}, {missing, throttled}, {missing, context.Canceled, throttled}} {
		err := fetchFailure(context.Background(), errs)
		if nscapture.TransientAPIError(nsRestoreError(&errBeforeRestore{err: err})) {
			t.Errorf("%v: reads as one that may pass", errs)
		}
		if !strings.Contains(err.Error(), "no such checkpoint") || !strings.Contains(err.Error(), "slow down") {
			t.Errorf("%v: the message does not name every failure: %v", errs, err)
		}
	}
	if err := fetchFailure(context.Background(), []error{throttled, nil}); !nscapture.TransientAPIError(nsRestoreError(&errBeforeRestore{err: err})) {
		t.Errorf("one throttled fetch alone cannot pass: %v", err)
	}
}
