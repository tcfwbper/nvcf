// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// The v1 fallback lookup is pinned: for each record shape, the same
// answer from the same API calls, in the same order, as before cold v2 GPU
// pods got the cachedir. A cold v2 pod's seed lookup must add nothing to
// this path.
func TestCRIUFallbackForPinned(t *testing.T) {
	a, cs := fallbackAgent(t)
	own := fnKey(t, a)
	gen := strings.Repeat("a", 64)
	ctx := context.Background()
	for _, r := range []corev1.ConfigMap{
		record(criuGroupConfigMapName(own), map[string]string{"state": "alias", "alias": "inst"}),
		record(criuGroupConfigMapName("inst"), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle}),
		record(cachedirRecordName(own), map[string]string{"rank.0": "complete", "bytes.0": "42", "gen.0": gen, "format.0": cachedirFormat, "rank.1": "capturing", "rank.2": "oversize"}),
	} {
		if _, err := cs.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	// The record's naming runs once, in the background: claimed here so
	// it adds no calls under count.
	claimRecordName(criuGroupConfigMapName(own), time.Now())
	other := criuGroupKey("cache://other", fnScope(t, a))
	claimRecordName(criuGroupConfigMapName(other), time.Now())
	a.criuFallbackFor(ctx, "fn", "cache://cfg", 0, "") // warms the driver view
	calls := func() string {
		acts := cs.Actions()
		out := make([]string, 0, len(acts))
		for _, act := range acts {
			s := act.GetVerb() + " " + act.GetResource().Resource
			if g, ok := act.(k8stesting.GetAction); ok {
				s += " " + strings.ReplaceAll(strings.ReplaceAll(g.GetName(), own, "OWN"), other, "OTHER")
			}
			out = append(out, s)
		}
		return strings.Join(out, ", ")
	}
	for _, tc := range []struct {
		name, uri string
		ordinal   int
		want      webhook.CRIUFallback
		ok        bool
		calls     string
	}{
		{"complete rank", "cache://cfg", 0, webhook.CRIUFallback{Reason: "failed", Capture: webhook.FallbackCaptureID(own, 0), Generation: gen}, true,
			"get namespaces fn, get configmaps nvsnap-criu-group-OWN, get configmaps nvsnap-criu-group-inst, get configmaps nvsnap-cachedir-OWN"},
		{"capturing rank", "cache://cfg", 1, webhook.CRIUFallback{Reason: "failed"}, true,
			"get namespaces fn, get configmaps nvsnap-criu-group-OWN, get configmaps nvsnap-criu-group-inst, get configmaps nvsnap-cachedir-OWN"},
		{"oversize rank", "cache://cfg", 2, webhook.CRIUFallback{Reason: "failed"}, true,
			"get namespaces fn, get configmaps nvsnap-criu-group-OWN, get configmaps nvsnap-criu-group-inst, get configmaps nvsnap-cachedir-OWN"},
		{"no group record", "cache://other", 0, webhook.CRIUFallback{}, false,
			"get namespaces fn, get configmaps nvsnap-criu-group-OTHER"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cs.ClearActions()
			got, ok := a.criuFallbackFor(ctx, "fn", tc.uri, tc.ordinal, "")
			if got != tc.want || ok != tc.ok {
				t.Errorf("got %+v %v, want %+v %v", got, ok, tc.want, tc.ok)
			}
			if c := calls(); c != tc.calls {
				t.Errorf("calls\n got: %s\nwant: %s", c, tc.calls)
			}
		})
	}
}
