// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// External review of 6cc251d25 (P2): a stale retry deleted a new claim.
// Pod A's release is committed and its answer lost (500); before A reads
// the record again, pod B on the same node claims the rank with a token
// of its own. A's retry must leave B's claim: the release judges the
// claim by A's token, not by the node (fixed by 44bdfbdbf).
func TestCachedirStaleReleaseRetryLeavesANewClaimOfTheSameNode(t *testing.T) {
	fastRecordWrites(t)
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	tokA := mustClaimRank(t, c, ctx, "k", 0, time.Now())
	lost := false
	cs.PrependReactor("*", "configmaps", recordWrites("k", func(cm *corev1.ConfigMap) (bool, runtime.Object, error) {
		if lost || cm.Data["rank.0"] != "" {
			return false, nil, nil
		}
		lost = true
		// A's release is committed ...
		if err := cs.Tracker().Update(configMapsGVR, cm.DeepCopy(), a.criuFailedNamespace()); err != nil {
			t.Fatalf("commit: %v", err)
		}
		// ... B of the same node claims the rank before A reads again ...
		b := cm.DeepCopy()
		b.Data["rank.0"], b.Data["node.0"], b.Data["startedAt.0"], b.Data["claim.0"] = cachedirCapturing, a.config.NodeName, time.Now().UTC().Format(time.RFC3339), "b-claim"
		if err := cs.Tracker().Update(configMapsGVR, b, a.criuFailedNamespace()); err != nil {
			t.Fatalf("B's claim: %v", err)
		}
		// ... and A's answer is lost.
		return true, nil, apierrors.NewServerTimeout(configMapsGVR.GroupResource(), "update", 2)
	}))
	out, err := c.endCachedirRank(ctx, "k", 0, tokA, 0, "", false)
	if !lost {
		t.Fatal("the release was never written")
	}
	d := getRecord(t, a, cachedirRecordName("k"))
	if d["claim.0"] != "b-claim" || d["rank.0"] != cachedirCapturing || d["node.0"] != a.config.NodeName {
		t.Fatalf("A's retry changed B's claim: %v (A's release: %v %v)", d, out, err)
	}
	if out == cachedirUnknown {
		t.Errorf("A's release is not settled: %v", err)
	}
}

// External review of 6cc251d25 (P2): a rank recorded complete with no
// generation (a record written before generations) was neither seeded
// nor ever captured again. It is recapturable: the capture claims it,
// records its generation and marks it.
func TestCachedirGenerationlessCompleteRankIsRecaptured(t *testing.T) {
	fastRecordWrites(t)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	cachedirWarmup, cachedirSettle = 0, 0
	a, cs, c, pod, key, id := captureAt(t)
	old := record(cachedirRecordName(key), map[string]string{"rank.1": cachedirComplete, "node.1": "n1", "format.1": cachedirFormat, "bytes.1": "5"})
	if err := cs.Tracker().Create(configMapsGVR, &old, a.criuFailedNamespace()); err != nil {
		t.Fatal(err)
	}
	if again, err := c.captureFallbackRank(context.Background(), pod); again || err != nil {
		t.Fatalf("capture of a generationless complete rank: again=%v err=%v", again, err)
	}
	assertCaptured(t, a, key, id)
}

// External review of 6cc251d25 (regression test): the ready marker of a
// whole capture, the generation the record names, is replaced by an
// empty legacy file. The helper seeds only a marker naming the
// generation, so the fetch a pod's event asks for repairs the marker,
// rather than taking the capture for ready.
func TestCachedirEmptyLegacyMarkerIsRepaired(t *testing.T) {
	fastRecordWrites(t)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	cachedirWarmup, cachedirSettle = 0, 0
	a, _, c, pod, key, id := captureAt(t)
	if again, err := c.captureFallbackRank(context.Background(), pod); again || err != nil {
		t.Fatalf("capture: again=%v err=%v", again, err)
	}
	assertCaptured(t, a, key, id)
	gen := getRecord(t, a, cachedirRecordName(key))["gen.1"]
	if err := os.WriteFile(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	pod = pod.DeepCopy()
	pod.UID += "-follower"
	pod.Annotations[webhook.FallbackCaptureAnnotation] = id
	c.considerFallbackFetch(context.Background(), pod)
	deadline := time.Now().Add(10 * time.Second)
	for markedGen(t, a, id) != gen && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if m := markedGen(t, a, id); m != gen {
		t.Errorf("the marker reads %q, want the recorded generation %.12q", m, gen)
	}
}

// A process that starts and exits during the rank claim can leave an
// otherwise ordinary file behind. Preserve the stable compiler output.
func TestFallbackExitedChild(t *testing.T) {
	defer func(h func(string)) { afterCachedirClaim = h }(afterCachedirClaim)
	a, _, c, pod, _, id := captureAt(t)
	src, err := cachedirSource(pod)
	if err != nil {
		t.Fatal(err)
	}
	const dir = "cache/torchinductor"
	plant(t, filepath.Join(src, dir, "stable"), "compiled")
	plant(t, filepath.Join(src, dir, "rewrite"), "public")
	fired := false
	afterCachedirClaim = func(string) {
		fired = true
		time.Sleep(10 * time.Millisecond)
		plant(t, filepath.Join(src, dir, "new"), "secret")
		plant(t, filepath.Join(src, dir, "rewrite"), "secret")
	}
	if again, err := c.captureFallbackRank(context.Background(), pod); err != nil || again || !fired {
		t.Fatalf("fired=%v again=%v err=%v", fired, again, err)
	}
	staged := filepath.Join(a.config.CheckpointDir, id, "tree", dir)
	if b, err := os.ReadFile(filepath.Join(staged, "stable")); err != nil || string(b) != "compiled" {
		t.Errorf("lost stable compile output: %v", err)
	}
	for _, rel := range []string{"new", "rewrite"} {
		if _, err := os.Lstat(filepath.Join(staged, rel)); !os.IsNotExist(err) {
			t.Errorf("published %s, err=%v", rel, err)
		}
	}
}
