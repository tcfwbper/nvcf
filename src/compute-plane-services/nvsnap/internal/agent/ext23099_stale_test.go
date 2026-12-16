// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"path/filepath"
	"testing"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// The review of 23099bf47 (P2-1): a stale read between ensureCachedirLocal's
// record GET and the lock taken in publishHeldCachedir. The GET names A;
// before the lock, A is released and this node recaptures, records and
// marks B. The held path decides on the record read again under the lock:
// B, which the record names and the node holds whole, keeps its marker,
// whether a peer still serves A or none does.
func TestCachedirStaleRecordReadKeepsTheRecordedMarker(t *testing.T) {
	for _, peerUp := range []bool{true, false} {
		t.Run(map[bool]string{true: "peerHoldsA", false: "noPeer"}[peerUp], func(t *testing.T) {
			defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
			defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
			cachedirWarmup, cachedirSettle = 0, 0
			pod := hostilePod(t, nil, func(string) {})
			fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
			a, cs := fallbackAgent(t)
			ctx := context.Background()
			key := fnKey(t, a)
			id := webhook.FallbackCaptureID(key, 1)
			peer := cachedirPeerVia(t, id, nil)
			peers := []map[string]string{{"node_name": "node-A", "agent_url": peer}}
			if !peerUp {
				peers = nil
			}
			catalogURL, _ := fakeCatalog(t, peers)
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
			stale, err := cms.Get(ctx, cachedirRecordName(key), metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			// The GET of ensureCachedirLocal is served here (it names A); what
			// follows in this test happens between that GET and the lock.
			if released, err := a.releaseCachedirRank(ctx, id, genA); err != nil || !released {
				t.Fatalf("release A: %v %v", released, err)
			}
			if again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err != nil || again {
				t.Fatalf("recapture: %v %v", again, err)
			}
			genB := getRecord(t, a, cachedirRecordName(key))["gen.1"]
			if m := markedGen(t, a, id); genB == "" || m != genB {
				t.Fatalf("before: marked %.12q, record %.12q", m, genB)
			}
			served := false
			cs.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
				if !served && act.(k8stesting.GetAction).GetName() == cachedirRecordName(key) {
					served = true
					return true, stale.DeepCopy(), nil
				}
				return false, nil, nil
			})
			ferr := a.fetchCachedirCapture(ctx, id)
			rnow := getRecord(t, a, cachedirRecordName(key))
			m := markedGen(t, a, id)
			held, _ := cachedirGeneration(a.config.CheckpointDir + "/" + id)
			t.Logf("fetch err=%v; record gen.1=%.12s node.1=%s; node holds %.12s; marked %.12q (A %.12s B %.12s)", ferr, rnow["gen.1"], rnow["node.1"], held, m, genA, genB)
			serves, isCD := a.cachedirServed(id, true)
			t.Logf("peer serving after: serves-set=%v cachedir=%v", serves != nil, isCD)
			if serves == nil || !isCD {
				t.Errorf("this node no longer serves B: %v %v", serves != nil, isCD)
			}
			if m != genB {
				t.Errorf("the record names B %.12s and the node holds B, but its marker is %.12q after a fetch that read A before its lock", genB, m)
			}
		})
	}
}

// The held path, its stale read naming another generation than the one
// held: the record read again under the lock decides. It names the one
// held: published. It names none: the marker goes. It cannot be read:
// the marker is left as it is, and the fetch fails.
func TestCachedirHeldPathDecidesOnTheRecordReadUnderTheLock(t *testing.T) {
	cases := map[string]struct {
		recorded   func(held string) func() (string, error)
		done, kept bool
	}{
		"names the held one": {func(h string) func() (string, error) { return recordNames(h) }, true, true},
		"names none": {func(string) func() (string, error) {
			return func() (string, error) { return "", errNoRecordedGeneration }
		}, false, false},
		"unreadable": {func(string) func() (string, error) {
			return func() (string, error) { return "", errors.New("the API server is away") }
		}, false, true},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			a := newTestAgent(t, t.TempDir())
			id := webhook.FallbackCaptureID("k", 0)
			if _, err := a.captureCachedir(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
				t.Fatal(err)
			}
			held := genOf(t, filepath.Join(a.config.CheckpointDir, id))
			if m := markedGen(t, a, id); m != held {
				t.Fatalf("marked %q before, holds %q", m, held)
			}
			done, err := a.publishHeldCachedir(id, "0123456789abcdef", c.recorded(held))
			if done != c.done || (err != nil) != (name == "unreadable") {
				t.Errorf("done %v, err %v", done, err)
			}
			if m := markedGen(t, a, id); (m == held) != c.kept {
				t.Errorf("marked %q after, held %q: want kept %v", m, held, c.kept)
			}
		})
	}
}
