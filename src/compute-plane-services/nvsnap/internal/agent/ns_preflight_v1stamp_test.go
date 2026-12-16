package agent

import (
	"context"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// R6 is narrow: a member stamped with a v1 fallback reason (the
// configuration's group record failed, or the drivers keep CRIU out)
// does not change namespace capture. Preflight answers exactly as it does
// for the same member unstamped, as before the cachedir fallback for v2.
func TestNSPreflightIgnoresV1FallbackReasons(t *testing.T) {
	a, _ := fallbackAgent(t)
	preflight := func(reason string) *nscapture.Refusal {
		e := &nsEngine{n: &nsCapture{a: a}, log: quietEntry(), containers: map[string]string{}}
		pod := enginePod(0)
		pod.Spec.Containers[0].Env = append(pod.Spec.Containers[0].Env, corev1.EnvVar{Name: "LD_PRELOAD", Value: webhook.GPUShareLibPath})
		if reason != "" {
			pod.Annotations[webhook.FallbackReasonAnnotation] = reason
		}
		return e.Preflight(context.Background(), &nscapture.Plan{Members: []nscapture.Member{{Pod: pod, GPU: true}}})
	}
	// The fake cluster has no agents, so the unstamped member is refused
	// later in Preflight (agents unsettled); a stamped member must reach
	// the same refusal, not stop at its stamp.
	want := preflight("")
	if want == nil || strings.Contains(want.Detail, webhook.FallbackReasonAnnotation) {
		t.Fatalf("the unstamped member: %+v", want)
	}
	for _, reason := range []string{"failed", "restore-failed", "gpushare-failed", "driver"} {
		if got := preflight(reason); got == nil || got.Reason != want.Reason || got.Detail != want.Detail {
			t.Errorf("reason %s: Preflight answered %+v, unstamped %+v", reason, got, want)
		}
	}
}
