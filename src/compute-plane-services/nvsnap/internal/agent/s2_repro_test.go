// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// Review P2: a compile cache whose root is a link to another compiler's
// cache. The helper's seed refuses such a manifest whole, so the agent
// must not record or mark ready a capture of it: nothing is left in the
// capture's directory, no ready marker is written, and no peer is served
// it.
func TestS2bCaptureRefusesASymlinkedCompileCacheRoot(t *testing.T) {
	a := newTestAgent(t, t.TempDir())
	src := cacheTree(t)
	ti := filepath.Join(src, "cache", "torchinductor")
	if err := os.RemoveAll(ti); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(".triton/cache", ti); err != nil {
		t.Fatal(err)
	}
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.captureCachedir(src, src, id, nil); err == nil {
		t.Error("a capture the seed refuses was taken")
	}
	if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err == nil {
		t.Error("a capture the seed refuses was marked ready")
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	if _, err := os.Stat(filepath.Join(dir, cachedirManifestFile)); err == nil {
		t.Error("a capture the seed refuses kept its manifest")
	}
	if serves, _ := a.cachedirServed(id, true); serves != nil {
		t.Error("a capture the seed refuses is served to peers")
	}
}

// The same capture through the capturer's whole path: the refusal comes
// before the record, so the rank never names the refused capture's
// generation, and a pod admitted after gets none.
func TestS2bRefusedCaptureIsNeverRecorded(t *testing.T) {
	a, _ := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	pod := fallbackCapturePod(t)
	servePod(t, a, pod)
	src, err := cachedirSource(pod)
	if err != nil {
		t.Fatal(err)
	}
	ti := filepath.Join(src, "cache", "torchinductor")
	if err := os.RemoveAll(ti); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(".triton/cache", ti); err != nil {
		t.Fatal(err)
	}
	defer func(g func(string) error) { beforeCachedirRecord = g }(beforeCachedirRecord)
	beforeCachedirRecord = func(string) error {
		t.Error("a capture the seed refuses reached its record")
		return context.Canceled
	}
	_, _ = c.captureFallbackRank(context.Background(), pod)
	key := fnKey(t, a)
	if gen := getRecord(t, a, cachedirRecordName(key))["gen.1"]; gen != "" {
		t.Errorf("the record names %q for a capture the seed refuses", gen)
	}
	if got := markedGen(t, a, webhook.FallbackCaptureID(key, 1)); got != "" {
		t.Errorf("a capture the seed refuses is marked %q", got)
	}
}
