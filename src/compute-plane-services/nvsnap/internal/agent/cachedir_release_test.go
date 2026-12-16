// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// brokenCapture writes capture id under dir whole by its manifest's
// account but not as it lists (a file shorter than listed), and returns
// its generation.
func brokenCapture(t *testing.T, a *Agent, id string) string {
	t.Helper()
	dir := filepath.Join(a.config.CheckpointDir, id)
	plant(t, filepath.Join(dir, webhook.FallbackCaptureTree, "cache", "torchinductor", "k.py"), "ab")
	man := cachedirManifest{Format: cachedirFormat, Files: []cachedirFile{{Path: "cache/torchinductor/k.py", Size: 5}}, Bytes: 5, At: time.Now().UTC()}
	b, _ := json.Marshal(man)
	plant(t, filepath.Join(dir, cachedirManifestFile), string(b))
	gen, err := cachedirGeneration(dir)
	if err != nil {
		t.Fatal(err)
	}
	return gen
}

// A rank recorded complete whose capture fails the check on read (held
// on this node, or served from it) is released for a recapture; one
// recorded of another generation (a recapture since) is kept.
func TestCachedirUnusableCaptureReleasesItsRank(t *testing.T) {
	a, _ := fallbackAgent(t, corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: cachedirRecordName("k")}})
	ctx := context.Background()
	held, served, other := webhook.FallbackCaptureID("k", 0), webhook.FallbackCaptureID("k", 1), webhook.FallbackCaptureID("k", 2)
	gens := map[string]string{held: brokenCapture(t, a, held), served: brokenCapture(t, a, served), other: brokenCapture(t, a, other)}
	c := &criuAutoRestorer{a: a}
	for i, id := range []string{held, served, other} {
		tok := mustClaimRank(t, c, ctx, "k", i, time.Now())
		gen := gens[id]
		if id == other {
			gen = "a-later-recapture"
		}
		if _, err := c.endCachedirRank(ctx, "k", i, tok, 5, gen, true); err != nil {
			t.Fatal(err)
		}
	}
	_ = a.fetchCachedirCapture(ctx, held) // no source: fails, after the check
	if serves, _ := a.cachedirServed(served, true); serves != nil {
		t.Fatal("an unusable capture is served")
	}
	_ = a.fetchCachedirCapture(ctx, other)
	d := getRecord(t, a, cachedirRecordName("k"))
	for _, n := range []string{"0", "1"} {
		if d["rank."+n] != "" || d["gen."+n] != "" || d["node."+n] != "" {
			t.Errorf("rank %s of an unusable capture is still recorded: %v", n, d)
		}
	}
	if d["rank.2"] != cachedirComplete || d["gen.2"] != "a-later-recapture" {
		t.Errorf("a rank recorded of another generation was released: %v", d)
	}
	mustClaimRank(t, c, ctx, "k", 0, time.Now())
}

// An unusable capture read before its rank is recorded complete (a peer
// read between publication and endCachedirRank) releases nothing then,
// and is released on a read once the rank is complete.
func TestCachedirUnusableCaptureReadEarlyIsReleasedLater(t *testing.T) {
	a, _ := fallbackAgent(t, corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: cachedirRecordName("e")}})
	ctx := context.Background()
	id := webhook.FallbackCaptureID("e", 0)
	gen := brokenCapture(t, a, id)
	c := &criuAutoRestorer{a: a}
	tok := mustClaimRank(t, c, ctx, "e", 0, time.Now())
	if serves, _ := a.cachedirServed(id, true); serves != nil {
		t.Fatal("an unusable capture is served")
	}
	if d := getRecord(t, a, cachedirRecordName("e")); d["rank.0"] != cachedirCapturing {
		t.Fatalf("a rank still capturing changed: %v", d)
	}
	if _, err := c.endCachedirRank(ctx, "e", 0, tok, 5, gen, true); err != nil {
		t.Fatal(err)
	}
	if serves, _ := a.cachedirServed(id, true); serves != nil {
		t.Fatal("an unusable capture is served")
	}
	if d := getRecord(t, a, cachedirRecordName("e")); d["rank.0"] != "" {
		t.Errorf("the rank of an unusable capture read early is still recorded: %v", d)
	}
}

// A release names the generation the check judged: a capture of another
// generation recorded complete is kept.
func TestCachedirInvalidateReleasesOnlyTheJudgedGeneration(t *testing.T) {
	a, _ := fallbackAgent(t, corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: cachedirRecordName("j")}})
	ctx := context.Background()
	id := webhook.FallbackCaptureID("j", 0)
	c := &criuAutoRestorer{a: a}
	tok := mustClaimRank(t, c, ctx, "j", 0, time.Now())
	if _, err := c.endCachedirRank(ctx, "j", 0, tok, 5, "g2", true); err != nil {
		t.Fatal(err)
	}
	a.invalidateCachedirCapture(id, "g1", fmt.Errorf("judged unusable"))
	a.invalidateCachedirCapture(id, "", fmt.Errorf("no generation"))
	if d := getRecord(t, a, cachedirRecordName("j")); d["rank.0"] != cachedirComplete || d["gen.0"] != "g2" {
		t.Errorf("another generation's rank was released: %v", d)
	}
	a.invalidateCachedirCapture(id, "g2", fmt.Errorf("judged unusable"))
	if d := getRecord(t, a, cachedirRecordName("j")); d["rank.0"] != "" {
		t.Errorf("the judged generation's rank is kept: %v", d)
	}
	// A rank recorded complete with no generation is matched by none.
	tok = mustClaimRank(t, c, ctx, "j", 0, time.Now())
	if _, err := c.endCachedirRank(ctx, "j", 0, tok, 5, "", true); err != nil {
		t.Fatal(err)
	}
	a.invalidateCachedirCapture(id, "g1", fmt.Errorf("judged unusable"))
	if d := getRecord(t, a, cachedirRecordName("j")); d["rank.0"] != cachedirComplete {
		t.Errorf("a rank recorded with no generation was released: %v", d)
	}
}

func TestParseFallbackCaptureID(t *testing.T) {
	for _, tc := range []struct {
		id  string
		key string
		n   int
		ok  bool
	}{
		{webhook.FallbackCaptureID("a-b-c", 12), "a-b-c", 12, true},
		{webhook.FallbackCaptureID("k", 0), "k", 0, true},
		{"cachedir-k", "", 0, false},
		{"cachedir--1", "", 0, false},
		{"other-k-1", "", 0, false},
		{"cachedir-k-x", "", 0, false},
		{"cachedir-k-01", "", 0, false},
	} {
		key, n, ok := parseFallbackCaptureID(tc.id)
		if key != tc.key || n != tc.n || ok != tc.ok {
			t.Errorf("%s: %q %d %v", tc.id, key, n, ok)
		}
	}
}

// A fetched capture that is whole by its manifest's account and still
// fails the check releases its rank too.
func TestCachedirFetchedUnusableCaptureReleasesItsRank(t *testing.T) {
	a, _ := fallbackAgent(t, corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: cachedirRecordName("f")}})
	ctx := context.Background()
	id := webhook.FallbackCaptureID("f", 0)
	staging := newTestAgent(t, t.TempDir()) // a scratch place to build the staged copy
	gen := brokenCapture(t, staging, id)
	c := &criuAutoRestorer{a: a}
	tok := mustClaimRank(t, c, ctx, "f", 0, time.Now())
	if _, err := c.endCachedirRank(ctx, "f", 0, tok, 5, gen, true); err != nil {
		t.Fatal(err)
	}
	if err := a.installStagedCachedir(id, filepath.Join(staging.config.CheckpointDir, id), genOf(t, filepath.Join(staging.config.CheckpointDir, id)), recordNames(genOf(t, filepath.Join(staging.config.CheckpointDir, id)))); err == nil {
		t.Fatal("an unusable fetched capture was installed")
	}
	if d := getRecord(t, a, cachedirRecordName("f")); d["rank.0"] != "" {
		t.Errorf("the rank of an unusable fetched capture is still recorded: %v", d)
	}
}

// The capture reads the cachedir's root only when a container mounts it
// whole: one the pod mounts only at subPaths is not read.
func TestCachedirSourceNeedsAWholeMount(t *testing.T) {
	vol := webhook.CacheDirVolumeName
	for _, tc := range []struct {
		name   string
		mounts [][]corev1.VolumeMount // by container
		ok     bool
	}{
		{"whole, with the webhook's subdir views", [][]corev1.VolumeMount{{{Name: vol, MountPath: "/opt/nvsnap"}, {Name: vol, MountPath: "/opt/nvsnap/cache", SubPath: "cache"}}}, true},
		{"only a subtree", [][]corev1.VolumeMount{{{Name: vol, MountPath: "/opt/nvsnap", SubPath: "project/a"}}}, false},
		{"a subtree beside a whole mount elsewhere", [][]corev1.VolumeMount{{{Name: vol, MountPath: "/opt/nvsnap", SubPath: "project/a"}, {Name: vol, MountPath: "/c"}}}, false},
		{"the engine's subtree and a sidecar's whole mount", [][]corev1.VolumeMount{{{Name: vol, MountPath: "/opt/nvsnap", SubPath: "project/a"}}, {{Name: vol, MountPath: "/scratch"}}}, false},
		{"a subPathExpr", [][]corev1.VolumeMount{{{Name: vol, MountPath: "/opt/nvsnap"}, {Name: vol, MountPath: "/opt/nvsnap/x", SubPathExpr: "$(X)"}}}, false},
		{"a subPathExpr over a whole mount", [][]corev1.VolumeMount{{{Name: vol, MountPath: "/opt/nvsnap"}, {Name: vol, MountPath: "/opt/nvsnap", SubPathExpr: "$(X)"}}}, false},
		// What the container sees under the whole mount is not the
		// volume's tree: the capture would hold what it never read.
		{"its builds subtree over cache", [][]corev1.VolumeMount{{{Name: vol, MountPath: "/opt/nvsnap"}, {Name: vol, MountPath: "/opt/nvsnap/cache", SubPath: "builds"}}}, false},
		{"another volume under it", [][]corev1.VolumeMount{{{Name: vol, MountPath: "/opt/nvsnap"}, {Name: "models", MountPath: "/opt/nvsnap/cache/hf"}}}, false},
		{"another volume under a sidecar's whole mount", [][]corev1.VolumeMount{{{Name: vol, MountPath: "/opt/nvsnap"}}, {{Name: vol, MountPath: "/c"}, {Name: "x", MountPath: "/c/cache"}}}, false},
		{"another volume beside it", [][]corev1.VolumeMount{{{Name: vol, MountPath: "/opt/nvsnap"}, {Name: "models", MountPath: "/opt/models"}}}, true},
	} {
		pod := enginePod(0)
		pod.Spec.Volumes = []corev1.Volume{{Name: vol, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}
		base := pod.Spec.Containers[0]
		pod.Spec.Containers = nil
		for i, ms := range tc.mounts {
			c := base
			c.Name = fmt.Sprintf("c%d", i)
			c.VolumeMounts = ms
			pod.Spec.Containers = append(pod.Spec.Containers, c)
		}
		if _, err := cachedirSource(pod); (err == nil) != tc.ok {
			t.Errorf("%s: %v, want ok %v", tc.name, err, tc.ok)
		}
	}
}

// mustClaimRank claims a rank and returns its claim token.
func mustClaimRank(t *testing.T, c *criuAutoRestorer, ctx context.Context, key string, ordinal int, now time.Time) string {
	t.Helper()
	tok, err := c.claimCachedirRank(ctx, key, ordinal, now)
	if err != nil || tok == "" {
		t.Fatalf("claim %s/%d: %q %v", key, ordinal, tok, err)
	}
	return tok
}
