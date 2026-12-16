// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Regression tests for the review of f0fa672d9 (its missing-tests table),
// written against what that head already has, so they run there too.

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/mux"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// baseCapture writes capture id under dir as the base agent wrote it: a
// compile cache holding, besides real artifacts, a two-byte file whose
// name only shares the old seed's staging prefix.
func baseCapture(t *testing.T, dir, id string) {
	t.Helper()
	files := map[string]string{
		"cache/torchinductor/fx/k.py":                   "kernel",
		"cache/torchinductor/.nvsnap-seed-legacy-index": "ix",
	}
	man := cachedirManifest{Format: cachedirFormat, Links: map[string]string{}, Node: "base", At: time.Now().UTC(),
		Dirs: []string{"cache", "cache/torchinductor", "cache/torchinductor/fx"}}
	for p, body := range files {
		plant(t, filepath.Join(dir, id, webhook.FallbackCaptureTree, filepath.FromSlash(p)), body)
		man.Files = append(man.Files, cachedirFile{Path: p, Size: int64(len(body))})
		man.Bytes += int64(len(body))
	}
	b, _ := json.Marshal(man)
	plant(t, filepath.Join(dir, id, cachedirManifestFile), string(b))
}

// Row 6. A capture the base agent wrote, with an engine file whose name
// shares the old staging prefix, stays usable after the upgrade: the node
// holding it publishes it, and a node fetching it from that one receives
// it whole.
func TestReviewBaseCaptureWithAStagingPrefixedFileStaysUsable(t *testing.T) {
	id := webhook.FallbackCaptureID("k", 0)
	holder := newTestAgent(t, t.TempDir())
	baseCapture(t, holder.config.CheckpointDir, id)
	if _, err := validCachedirCapture(filepath.Join(holder.config.CheckpointDir, id)); err != nil {
		t.Fatalf("the base capture is not usable after the upgrade: %v", err)
	}
	if err := holder.fetchCachedirCapture(context.Background(), id); err != nil {
		t.Fatalf("the node holding it cannot publish it: %v", err)
	}
	assertPublishedWhole(t, holder, id)

	router := mux.NewRouter()
	router.HandleFunc("/v1/checkpoints/{id}/manifest", holder.checkpointManifestHandler).Methods("GET")
	router.HandleFunc("/v1/checkpoints/{id}/file", holder.readCheckpointFileHandler).Methods("GET")
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	catalogURL, _ := fakeCatalog(t, []map[string]string{{"node_name": "holder", "agent_url": srv.URL}})
	receiver, dir := receiverAgent(t, catalogURL)
	if err := receiver.fetchCachedirCapture(context.Background(), id); err != nil {
		t.Fatalf("a receiver cannot fetch it: %v", err)
	}
	assertPublishedWhole(t, receiver, id)
	if b, err := os.ReadFile(filepath.Join(dir, id, webhook.FallbackCaptureTree, "cache", "torchinductor", ".nvsnap-seed-legacy-index")); err != nil || string(b) != "ix" {
		t.Errorf("the engine's file was not carried: %q %v", b, err)
	}
}

// Row 7. Fetching and retiring one capture fifty times leaves no entry
// of the process's per-directory caches for a directory that is gone.
func TestReviewFetchAndRetireLeavesNoCacheEntries(t *testing.T) {
	id := webhook.FallbackCaptureID("k", 0)
	catalogURL, _ := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": cachedirPeer(t, id)}})
	a, dir := receiverAgent(t, catalogURL)
	for i := 0; i < 50; i++ {
		if err := a.fetchCachedirCapture(context.Background(), id); err != nil {
			t.Fatalf("fetch %d: %v", i, err)
		}
		// Served once, as a peer would be asked for it.
		if serves, _ := a.cachedirServed(id, false); serves == nil {
			t.Fatalf("fetch %d: the capture is not served", i)
		}
		if ok, err := a.retireCachedirCapture(id, nil); err != nil || !ok {
			t.Fatalf("retire %d: %v %v", i, ok, err)
		}
	}
	var left []string
	for _, m := range []*sync.Map{&cachedirGenerations, &cachedirServeSets} {
		m.Range(func(k, _ any) bool {
			if p, _ := k.(string); strings.HasPrefix(p, dir+string(filepath.Separator)) {
				if _, err := os.Stat(p); err != nil {
					left = append(left, p)
				}
			}
			return true
		})
	}
	if len(left) != 0 {
		t.Errorf("%d entries kept for directories that are gone, e.g. %s", len(left), left[0])
	}
}
