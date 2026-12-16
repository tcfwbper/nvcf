// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// peerOf serves a's checkpoints as a peer agent does.
func peerOf(t *testing.T, a *Agent) string {
	t.Helper()
	router := mux.NewRouter()
	router.HandleFunc("/v1/checkpoints/{id}/manifest", a.checkpointManifestHandler).Methods("GET")
	router.HandleFunc("/v1/checkpoints/{id}/file", a.readCheckpointFileHandler).Methods("GET")
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	return srv.URL
}

// recordedReceiver is a fetching agent whose rank record of capture key
// "k" names generation gen complete: the record a fetch is pinned to.
func recordedReceiver(t *testing.T, catalogURL, gen string) *Agent {
	t.Helper()
	log := logrus.New()
	log.SetOutput(io.Discard)
	a := &Agent{log: log}
	a.config.CheckpointDir = t.TempDir()
	a.config.CatalogURL = catalogURL
	a.config.NodeName, a.config.NodeIP, a.config.ListenAddr = "receiver-node", "10.0.0.99", ":8081"
	a.peerURLCheck = func(context.Context, string, string) string { return "" }
	cs := fake.NewClientset()
	rec := record(cachedirRecordName("k"), map[string]string{"rank.0": cachedirComplete, "format.0": cachedirFormat, "gen.0": gen, "node.0": "node-B"})
	rec.Namespace = a.criuFailedNamespace()
	if _, err := cs.CoreV1().ConfigMaps(rec.Namespace).Create(context.Background(), &rec, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	a.kubeClient = cs
	return a
}

// Review P2: the source recaptured generation B and recorded it; another
// peer still holds the valid, superseded generation A. A fresh receiver
// whose record names B never brings A nor marks it ready; with A
// recorded, the same peer serves it.
func TestS3FetchBringsOnlyTheRecordedGeneration(t *testing.T) {
	id := webhook.FallbackCaptureID("k", 0)
	holderA := newTestAgent(t, t.TempDir())
	if _, err := holderA.captureCachedir(genTree(t, "codeA", "kernelA"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	genA, err := cachedirGeneration(filepath.Join(holderA.config.CheckpointDir, id))
	if err != nil {
		t.Fatal(err)
	}
	sourceB := newTestAgent(t, t.TempDir())
	if _, err := sourceB.captureCachedir(genTree(t, "codeB", "kernelB"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	genB, err := cachedirGeneration(filepath.Join(sourceB.config.CheckpointDir, id))
	if err != nil || genA == genB {
		t.Fatalf("two generations: %q %q %v", genA, genB, err)
	}
	catalogURL, _ := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": peerOf(t, holderA)}})

	a := recordedReceiver(t, catalogURL, genB)
	_ = a.fetchCachedirCapture(context.Background(), id)
	if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err == nil {
		t.Error("generation A was marked ready though the record names B")
	}
	if b, err := os.ReadFile(filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree, "cache", "torchinductor", "a.py")); err == nil {
		t.Errorf("the superseded module was installed: %q", b)
	}

	ok := recordedReceiver(t, catalogURL, genA)
	if err := ok.fetchCachedirCapture(context.Background(), id); err != nil {
		t.Fatalf("the recorded generation: %v", err)
	}
	if b, _ := os.ReadFile(filepath.Join(ok.config.CheckpointDir, id, webhook.FallbackCaptureTree, "cache", "torchinductor", "a.py")); string(b) != "codeA" {
		t.Errorf("the recorded generation's module reads %q", b)
	}
}

// A peer serves a capture's listing only of the generation asked for.
func TestS3PeerListsOnlyTheGenerationAskedFor(t *testing.T) {
	a := newTestAgent(t, t.TempDir())
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.captureCachedir(genTree(t, "codeA", "kernelA"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	gen, err := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id))
	if err != nil {
		t.Fatal(err)
	}
	get := func(want string) int {
		req := mux.SetURLVars(httptest.NewRequestWithContext(context.Background(), http.MethodGet,
			"/v1/checkpoints/"+id+"/manifest?"+cachedirGenerationParam+"="+want, http.NoBody), map[string]string{"id": id})
		rec := httptest.NewRecorder()
		a.checkpointManifestHandler(rec, req)
		return rec.Code
	}
	if code := get(gen); code != http.StatusOK {
		t.Errorf("its own generation: %d", code)
	}
	if code := get("0123"); code != http.StatusConflict {
		t.Errorf("another generation: %d, want 409", code)
	}
}

// A peer that serves whatever generation it holds, the generation asked
// for ignored (an agent of an older build, or a faulty one): the fetched
// capture is checked to be of the recorded generation before it is
// installed, so a superseded one is never installed, marked or served on.
func TestS3FetchRefusesAPeerThatIgnoresTheGeneration(t *testing.T) {
	id := webhook.FallbackCaptureID("k", 0)
	holderA := newTestAgent(t, t.TempDir())
	if _, err := holderA.captureCachedir(genTree(t, "codeA", "kernelA"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	genA, err := cachedirGeneration(filepath.Join(holderA.config.CheckpointDir, id))
	if err != nil {
		t.Fatal(err)
	}
	router := mux.NewRouter()
	router.Use(func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			q := r.URL.Query()
			q.Del(cachedirGenerationParam)
			r.URL.RawQuery = q.Encode()
			next.ServeHTTP(w, r)
		})
	})
	router.HandleFunc("/v1/checkpoints/{id}/manifest", holderA.checkpointManifestHandler).Methods("GET")
	router.HandleFunc("/v1/checkpoints/{id}/file", holderA.readCheckpointFileHandler).Methods("GET")
	srv := httptest.NewServer(router)
	t.Cleanup(srv.Close)
	catalogURL, _ := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": srv.URL}})

	genB := "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	a := recordedReceiver(t, catalogURL, genB)
	if err := a.fetchCachedirCapture(context.Background(), id); err == nil {
		t.Error("a fetch of another generation than the record names succeeded")
	}
	if got, _ := readCachedirMarker(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); got != "" {
		t.Errorf("marked %q though the record names B (A is %q)", got, genA)
	}
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, id, cachedirManifestFile)); err == nil {
		t.Error("the superseded generation was installed")
	}
}
