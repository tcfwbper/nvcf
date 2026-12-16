// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// External review of 13c2799fb (P2): writer A's claim answer is delayed
// until the claim is stale; writer B of the same node claims the rank,
// captures it and completes it. A then resumes. A withdraws nothing: it
// judges its claim under the directory lock before any withdrawal, and
// B's marker, manifest and tree stay.
func TestCachedirStaleWriterLeavesTheWinnersCapture(t *testing.T) {
	a, _ := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	now := time.Now()
	first := mustClaimRank(t, c, ctx, "k", 0, now.Add(-2*cachedirCaptureStale))
	second := mustClaimRank(t, c, ctx, "k", 0, now)
	id := webhook.FallbackCaptureID("k", 0)
	held := func(token string) func() error {
		return func() error { return c.cachedirClaimHeld(ctx, "k", 0, token) }
	}
	srcB := cacheTree(t)
	plant(t, filepath.Join(srcB, "cache", "torchinductor", "b.py"), "B")
	man, err := a.writeCachedirCapture(srcB, srcB, id, held(second))
	if err != nil {
		t.Fatalf("B's capture: %v", err)
	}
	if err := a.publishCachedirOf(id, man.Gen); err != nil {
		t.Fatal(err)
	}
	if out, err := c.endCachedirRank(ctx, "k", 0, second, man.Bytes, man.Gen, true); err != nil || out != cachedirLanded {
		t.Fatalf("B's complete: %v %v", out, err)
	}
	srcA := cacheTree(t)
	plant(t, filepath.Join(srcA, "cache", "torchinductor", "a.py"), "A")
	if _, err := a.writeCachedirCapture(srcA, srcA, id, held(first)); err == nil {
		t.Error("A wrote under a claim taken over")
	}
	assertPublishedWhole(t, a, id)
	if b, err := os.ReadFile(filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree, "cache", "torchinductor", "b.py")); err != nil || string(b) != "B" {
		t.Errorf("B's capture: %q %v", b, err)
	}
}

// The fallback capture wires the claim check: a claim taken over after
// it landed (A's answer delayed past the stale limit) withdraws nothing
// of the capture in the directory.
func TestCachedirFallbackCaptureChecksItsClaimBeforeItWithdraws(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	defer func(h func(string)) { afterCachedirClaim = h }(afterCachedirClaim)
	cachedirWarmup, cachedirSettle = 0, 0
	pod := hostilePod(t, nil, func(vol string) { plant(t, filepath.Join(vol, "cache", "torchinductor", "a.py"), "A") })
	fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	key := fnKey(t, a)
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	if _, err := cms.Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	servePod(t, a, pod)
	// B's capture, published in the directory.
	id := webhook.FallbackCaptureID(key, 1)
	srcB := cacheTree(t)
	man, err := a.writeCachedirCapture(srcB, srcB, id, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.publishCachedirOf(id, man.Gen); err != nil {
		t.Fatal(err)
	}
	afterCachedirClaim = func(string) { // B takes the claim over
		rec, err := cms.Get(ctx, cachedirRecordName(key), metav1.GetOptions{})
		if err != nil {
			t.Error(err)
			return
		}
		rec.Data["claim.1"] = "b-token"
		if _, err := cms.Update(ctx, rec, metav1.UpdateOptions{}); err != nil {
			t.Error(err)
		}
	}
	if _, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err == nil {
		t.Error("A captured under a claim taken over")
	}
	assertPublishedWhole(t, a, id)
}

// Sweep, fault c on the claim check's read: a record that cannot be read
// (500) is errCachedirRetry, and the writer withdraws nothing.
func TestCachedirClaimCheckUnreadableWithdrawsNothing(t *testing.T) {
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	token := mustClaimRank(t, c, ctx, "k", 0, time.Now())
	id := webhook.FallbackCaptureID("k", 0)
	src := cacheTree(t)
	man, err := a.writeCachedirCapture(src, src, id, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.publishCachedirOf(id, man.Gen); err != nil {
		t.Fatal(err)
	}
	reads := 0
	cs.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.GetAction).GetName() != cachedirRecordName("k") {
			return false, nil, nil
		}
		reads++
		return true, nil, apierrors.NewInternalError(errors.New("injected"))
	})
	for range 50 {
		_, err := a.writeCachedirCapture(src, src, id, func() error { return c.cachedirClaimHeld(ctx, "k", 0, token) })
		if !errors.Is(err, errCachedirRetry) {
			t.Fatalf("an unreadable record: %v, want errCachedirRetry", err)
		}
	}
	if reads != 50 {
		t.Errorf("50 writes read the record %d times, want 50 (one each)", reads)
	}
	assertPublishedWhole(t, a, id)
}
