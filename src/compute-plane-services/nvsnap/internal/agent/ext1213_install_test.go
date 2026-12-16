// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// The external review of 63c0ec0e4 (an older download destroys a completed
// recapture). A fetch downloads generation A and reads the record, which
// still names A. Right after that read, A is released and this node
// recaptures the rank as B, recorded complete. The install must never
// replace B, complete and named by the record, with A: it is decided under
// the writer's lock on the record as read there. The node ends holding B,
// marked B, as the record names.
func TestCachedirOlderDownloadNeverReplacesACompletedRecapture(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	cachedirWarmup, cachedirSettle = 0, 0
	pod := hostilePod(t, nil, func(string) {})
	fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	key := fnKey(t, a)
	id := webhook.FallbackCaptureID(key, 1)
	peer := cachedirPeerVia(t, id, nil)
	catalogURL, _ := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": peer}})
	a.config.CatalogURL, a.config.NodeIP, a.config.ListenAddr = catalogURL, "10.0.0.99", ":8081"
	a.peerURLCheck = func(context.Context, string, string) string { return "" }
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	servePod(t, a, pod)
	pm, err := getPeerManifest(ctx, peer, id)
	if err != nil {
		t.Fatal(err)
	}
	genA := pm.Generation
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	rec := record(cachedirRecordName(key), map[string]string{"rank.1": cachedirComplete, "format.1": cachedirFormat, "gen.1": genA, "node.1": "node-A"})
	if _, err := cms.Create(ctx, &rec, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	// Right after the read that decides the install: A is released and B
	// is captured. A recapture that must wait for the installer's lock
	// waits; the installer goes on after a second.
	captured := make(chan error, 1)
	paused := false
	defer func(f func(string)) { cachedirInstallRecordRead = f }(cachedirInstallRecordRead)
	cachedirInstallRecordRead = func(string) {
		if paused {
			return
		}
		paused = true
		if released, err := a.releaseCachedirRank(ctx, id, genA); err != nil || !released {
			t.Errorf("release A: %v %v", released, err)
		}
		go func() {
			again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod)
			if err == nil && again {
				err = context.DeadlineExceeded
			}
			captured <- err
		}()
		select {
		case err := <-captured:
			captured <- err
		case <-time.After(time.Second):
		}
	}
	ferr := a.fetchCachedirCapture(ctx, id)
	if !paused {
		t.Fatalf("the install never read the record (fetch: %v)", ferr)
	}
	select {
	case err := <-captured:
		if err != nil {
			t.Fatalf("recapture: %v", err)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("the recapture never ended")
	}
	genB := getRecord(t, a, cachedirRecordName(key))["gen.1"]
	if genB == "" || genB == genA {
		t.Fatalf("the record names %.12q after the recapture (A %.12s)", genB, genA)
	}
	held, err := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id))
	if err != nil || held != genB {
		t.Errorf("the node holds %.12q (%v); the record names B %.12s (A %.12s): the download replaced the recapture", held, err, genB, genA)
	}
	if m := markedGen(t, a, id); m != genB {
		t.Errorf("marked %.12q; the record names B %.12s", m, genB)
	}
	assertPublishedWhole(t, a, id)
}

// recordNames is a record read that names gen: an install that models a
// fetch whose read under the lock named what it installs.
func recordNames(gen string) func() (string, error) {
	return func() (string, error) { return gen, nil }
}

// An install whose record, read under the lock, no longer names the
// download (released, or another node's newer capture this node does not
// hold) installs nothing: the directory does not get the download and
// nothing is marked.
func TestCachedirInstallRefusesADownloadTheRecordNoLongerNames(t *testing.T) {
	for name, now := range map[string]string{"released": "", "another generation": "0123456789abcdef"} {
		t.Run(name, func(t *testing.T) {
			a := bundleAgent(t)
			id := webhook.FallbackCaptureID("k", 0)
			other := bundleAgent(t)
			other.config.NodeName = "other"
			src := cacheTree(t)
			if _, err := other.writeCachedirCapture(src, src, id, nil); err != nil {
				t.Fatal(err)
			}
			staged := filepath.Join(other.config.CheckpointDir, id)
			if err := a.installStagedCachedir(id, staged, genOf(t, staged), recordNames(now)); err == nil {
				t.Fatal("installed a download the record no longer names")
			}
			if gen, err := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id)); err == nil {
				t.Errorf("the directory holds generation %.12s, the record names %q", gen, now)
			}
			if m := markedGen(t, a, id); m != "" {
				t.Errorf("marked %.12s, a download the record no longer names", m)
			}
		})
	}
}
