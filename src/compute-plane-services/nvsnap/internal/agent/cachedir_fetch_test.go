// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/mux"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// cachedirPeer serves capture id, written from cacheTree on an agent of
// its own, as a peer agent does; it returns the peer's URL.
func cachedirPeer(t *testing.T, id string) string {
	t.Helper()
	return cachedirPeerVia(t, id, nil)
}

// cachedirPeerVia is cachedirPeer with each request passed through mw.
func cachedirPeerVia(t *testing.T, id string, mw func(http.Handler) http.Handler) string {
	t.Helper()
	src := newTestAgent(t, t.TempDir())
	if _, err := src.captureCachedir(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	router := mux.NewRouter()
	router.HandleFunc("/v1/checkpoints/{id}/manifest", src.checkpointManifestHandler).Methods("GET")
	router.HandleFunc("/v1/checkpoints/{id}/file", src.readCheckpointFileHandler).Methods("GET")
	var h http.Handler = router
	if mw != nil {
		h = mw(router)
	}
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return srv.URL
}

// stagingEntries lists what the cachedir fetches staged under a's
// checkpoint directory.
func stagingEntries(t *testing.T, a *Agent) []string {
	t.Helper()
	ents, err := os.ReadDir(filepath.Join(a.config.CheckpointDir, cachedirStagingDirName))
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, e := range ents {
		out = append(out, e.Name())
	}
	return out
}

// A fetch lands in its own staging directory and is moved into the
// capture's directory whole: what an earlier, failed actor left there
// (no manifest, a file of its own) is replaced, the capture is marked
// ready, and the staging directory is gone.
func TestCachedirFetchInstallsTheStagedCaptureWhole(t *testing.T) {
	id := webhook.FallbackCaptureID("k", 0)
	catalogURL, peerAdds := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": cachedirPeer(t, id)}})
	a, dir := receiverAgent(t, catalogURL)
	plant(t, filepath.Join(dir, id, webhook.FallbackCaptureTree, "cache", "torchinductor", "stale.py"), "left")
	if err := a.fetchCachedirCapture(context.Background(), id); err != nil {
		t.Fatal(err)
	}
	assertPublishedWhole(t, a, id)
	if _, err := os.Stat(filepath.Join(dir, id, webhook.FallbackCaptureTree, "cache", "torchinductor", "stale.py")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a file the manifest does not list is in the published capture: %v", err)
	}
	if got := stagingEntries(t, a); len(got) != 0 {
		t.Errorf("staging left behind: %v", got)
	}
	if *peerAdds == 0 {
		t.Error("the node did not register as a source of the capture")
	}
	// A second fetch finds it whole here and fetches nothing.
	if err := a.EnsureLocal(context.Background(), id); err != nil {
		t.Fatal(err)
	}
	assertPublishedWhole(t, a, id)
}

// A capture this node holds whole, unmarked (its writer stopped between
// the manifest and the marker), is marked by the next fetch, from what
// is here: no source is asked.
func TestCachedirFetchPublishesAWholeUnmarkedCapture(t *testing.T) {
	a := bundleAgent(t)
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.writeCachedirCapture(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	if err := a.fetchCachedirCapture(context.Background(), id); err != nil {
		t.Fatal(err)
	}
	assertPublishedWhole(t, a, id)
}

// A ready marker of a capture that is not whole is withdrawn by a fetch,
// even one that fails; the directory's files are left for the installer
// or the reaper.
func TestCachedirFetchWithdrawsTheMarkerOfABrokenCapture(t *testing.T) {
	a := bundleAgent(t)
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.writeCachedirCapture(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	if err := a.markCachedirReady(id); err != nil {
		t.Fatal(err)
	}
	kept := filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree, "cache", ".triton", "cache", "k.so")
	if err := os.Remove(filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree, "cache", "torchinductor", "a.py")); err != nil {
		t.Fatal(err)
	}
	if err := a.fetchCachedirCapture(context.Background(), id); err == nil {
		t.Fatal("a fetch with no source succeeded")
	}
	if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a broken capture keeps its ready marker: %v", err)
	}
	if _, err := os.Stat(kept); err != nil {
		t.Errorf("the failed fetch removed a file of the directory: %v", err)
	}
}

// The generic fetch never writes a cachedir capture into the checkpoint
// directory: only through staging.
func TestEnsureLocalInRefusesACachedirCaptureInPlace(t *testing.T) {
	a := bundleAgent(t)
	id := webhook.FallbackCaptureID("k", 0)
	plant(t, filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree, "x"), "theirs")
	if err := a.ensureLocalIn(context.Background(), a.config.CheckpointDir, id, true); err == nil {
		t.Fatal("fetched a cachedir capture into the checkpoint directory")
	}
	if b, err := os.ReadFile(filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree, "x")); err != nil || string(b) != "theirs" {
		t.Errorf("the refused fetch changed the directory: %q %v", b, err)
	}
}

// A staging directory a fetch of this agent owns stays; one no fetch
// owns goes once older than cachedirStagingStale.
func TestCachedirStagingSweep(t *testing.T) {
	a := bundleAgent(t)
	root := filepath.Join(a.config.CheckpointDir, cachedirStagingDirName)
	owned, abandoned, young := filepath.Join(root, "a.1"), filepath.Join(root, "a.2"), filepath.Join(root, "a.3")
	for _, d := range []string{owned, abandoned, young} {
		plant(t, filepath.Join(d, "f"), "x")
	}
	old := time.Now().Add(-2 * cachedirStagingStale)
	for _, d := range []string{owned, abandoned} {
		if err := os.Chtimes(d, old, old); err != nil {
			t.Fatal(err)
		}
	}
	cachedirStagingOwned.Store(owned, struct{}{})
	defer cachedirStagingOwned.Delete(owned)
	// What the process keeps of a swept directory goes with it.
	cachedirGenerations.Store(filepath.Join(abandoned, "cachedir-k-0"), cachedirGen{})
	cachedirServeSets.Store(filepath.Join(abandoned, "cachedir-k-0"), cachedirServeSet{})
	a.sweepCachedirStaging(time.Now())
	for _, m := range []*sync.Map{&cachedirGenerations, &cachedirServeSets} {
		if _, kept := m.Load(filepath.Join(abandoned, "cachedir-k-0")); kept {
			t.Error("an entry of a swept staging directory was kept")
		}
	}
	for d, want := range map[string]bool{owned: true, abandoned: false, young: true} {
		if _, err := os.Stat(d); (err == nil) != want {
			t.Errorf("%s: present %v, want %v", filepath.Base(d), err == nil, want)
		}
	}
}

// Retirement takes the marker first and is judged again under the lock:
// a capture that is no longer retirable stays, marker and all.
func TestRetireCachedirCaptureUnderItsLock(t *testing.T) {
	a := bundleAgent(t)
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.captureCachedir(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	if retired, err := a.retireCachedirCapture(id, func() bool { return false }); err != nil || retired {
		t.Fatalf("retired %v, %v; want kept", retired, err)
	}
	assertPublishedWhole(t, a, id)
	if retired, err := a.retireCachedirCapture(id, nil); err != nil || !retired {
		t.Fatalf("retired %v, %v", retired, err)
	}
	for _, p := range []string{filepath.Join(a.config.CheckpointDir, id), a.cachedirReadyDir(id)} {
		if _, err := os.Stat(p); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("%s stays: %v", p, err)
		}
	}
	if _, err := a.retireCachedirCapture("not-a-capture", nil); err == nil {
		t.Error("retired a checkpoint that is not a cachedir capture")
	}
}

// A fetch that succeeds while this node's writer makes its final check
// of the same capture waits for the writer, and keeps what it published:
// the fetched copy is not moved over the writer's files.
func TestConcurrentSafeCachedirSuccessfulFetchDuringRecaptureWaitsForTheWriter(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	defer func(h func(string)) { onCachedirStateEntry = h }(onCachedirStateEntry)
	cachedirWarmup, cachedirSettle = 0, 0
	pod := hostilePod(t, nil, func(string) {})
	fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	key := fnKey(t, a)
	id := webhook.FallbackCaptureID(key, 1)
	// Another node holds a capture of the same ID with other files.
	catalogURL, _ := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": cachedirPeer(t, id)}})
	a.config.CatalogURL, a.config.NodeIP, a.config.ListenAddr = catalogURL, "10.0.0.99", ":8081"
	a.peerURLCheck = func(context.Context, string, string) string { return "" }
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	servePod(t, a, pod)
	src, err := cachedirSource(pod)
	if err != nil {
		t.Fatal(err)
	}
	passes := 0
	fetched := make(chan error, 1)
	onCachedirStateEntry = func(p string) {
		if p != src {
			return
		}
		if passes++; passes != 2 {
			return
		}
		go func() { fetched <- a.fetchCachedirCapture(ctx, id) }()
		select {
		case err := <-fetched:
			fetched <- err
		case <-time.After(2 * time.Second):
		}
	}
	if again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err != nil || again {
		t.Fatalf("capture: %v, again %v", err, again)
	}
	// While the rank is being captured its record names no complete
	// generation: that fetch brings nothing, or the writer's capture.
	select {
	case err := <-fetched:
		t.Logf("the fetch during the capture: %v", err)
	case <-time.After(30 * time.Second):
		t.Fatal("the fetch never ended")
	}
	// Once recorded, a fetch publishes the writer's capture.
	if err := a.fetchCachedirCapture(ctx, id); err != nil {
		t.Errorf("a fetch after the capture: %v", err)
	}
	assertPublishedWhole(t, a, id)
	man, err := readCachedirManifest(filepath.Join(a.config.CheckpointDir, id))
	if err != nil || man.Node != a.config.NodeName {
		t.Errorf("the published capture is not the writer's: %+v, %v", man, err)
	}
}

// An install finding the capture whole in its directory keeps it and
// drops the staged copy.
func TestCachedirInstallKeepsAWholeCapture(t *testing.T) {
	a := bundleAgent(t)
	a.config.NodeName = "writer"
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.captureCachedir(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	other := bundleAgent(t)
	other.config.NodeName = "other"
	src := cacheTree(t)
	plant(t, filepath.Join(src, "cache", "torchinductor", "more.py"), "more")
	if _, err := other.writeCachedirCapture(src, src, id, nil); err != nil {
		t.Fatal(err)
	}
	// The record names the writer's capture, the one the directory holds.
	if err := a.installStagedCachedir(id, filepath.Join(other.config.CheckpointDir, id), genOf(t, filepath.Join(a.config.CheckpointDir, id)), recordNames(genOf(t, filepath.Join(a.config.CheckpointDir, id)))); err != nil {
		t.Fatal(err)
	}
	assertPublishedWhole(t, a, id)
	if man, err := readCachedirManifest(filepath.Join(a.config.CheckpointDir, id)); err != nil || man.Node != "writer" {
		t.Errorf("the whole capture was replaced: %+v, %v", man, err)
	}
}

// A fetched capture that cannot be installed leaves this node
// unregistered: the catalog lists a node as a source only once the
// capture is published here.
func TestCachedirFetchRegistersOnlyAfterInstall(t *testing.T) {
	id := webhook.FallbackCaptureID("k", 0)
	catalogURL, peerAdds := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": cachedirPeer(t, id)}})
	a, dir := receiverAgent(t, catalogURL)
	// The capture's directory cannot be made: the install fails.
	plant(t, filepath.Join(dir, id), "not a directory")
	if err := a.fetchCachedirCapture(context.Background(), id); err == nil {
		t.Fatal("installed into a directory that cannot exist")
	}
	if n := atomic.LoadInt32(peerAdds); n != 0 {
		t.Errorf("registered as a source %d times with nothing published", n)
	}
	if got := stagingEntries(t, a); len(got) != 0 {
		t.Errorf("staging left behind: %v", got)
	}
}

// A fetch whose download is under way when this node's writer publishes
// the same capture keeps the writer's: the download completes into
// staging, and the install finds the capture whole and drops its copy.
func TestConcurrentSafeCachedirDownloadFinishingAfterTheWriterKeepsTheWritersCapture(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	cachedirWarmup, cachedirSettle = 0, 0
	pod := hostilePod(t, nil, func(string) {})
	fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
	a, _ := fallbackAgent(t)
	ctx, cancel := context.WithCancel(context.Background())
	key := fnKey(t, a)
	id := webhook.FallbackCaptureID(key, 1)
	// The peer holds the first file request until the writer has published.
	reached, release := make(chan struct{}), make(chan struct{})
	unblock := sync.OnceFunc(func() { close(release) })
	var once sync.Once
	peer := cachedirPeerVia(t, id, func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.HasSuffix(r.URL.Path, "/file") {
				once.Do(func() { close(reached) })
				<-release
			}
			next.ServeHTTP(w, r)
		})
	})
	catalogURL, peerAdds := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": peer}})
	a.config.CatalogURL, a.config.NodeIP, a.config.ListenAddr = catalogURL, "10.0.0.99", ":8081"
	a.peerURLCheck = func(context.Context, string, string) string { return "" }
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	servePod(t, a, pod)
	// The rank is recorded complete of the peer's generation: that is
	// what the fetch is pinned to.
	pm, err := getPeerManifest(ctx, peer, id)
	if err != nil {
		t.Fatal(err)
	}
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	rec := record(cachedirRecordName(key), map[string]string{"rank.1": cachedirComplete, "format.1": cachedirFormat, "gen.1": pm.Generation, "node.1": "node-A"})
	if _, err := cms.Create(ctx, &rec, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	fetched, done := make(chan error, 1), make(chan struct{})
	go func() { defer close(done); fetched <- a.fetchCachedirCapture(ctx, id) }()
	// Registered after the servers, so it runs before they close: no
	// request stays blocked and the fetch has ended on every exit.
	t.Cleanup(func() {
		unblock()
		cancel()
		select {
		case <-done:
		case <-time.After(30 * time.Second):
			t.Error("the fetch did not end after cancel")
		}
	})
	select {
	case <-reached:
	case err := <-fetched:
		t.Fatalf("the fetch ended before its download: %v", err)
	case <-time.After(30 * time.Second):
		t.Fatal("the download never started")
	}
	// The peer's capture is found unusable and released; this node
	// recaptures the rank while the download is in flight.
	if released, err := a.releaseCachedirRank(ctx, id, pm.Generation); err != nil || !released {
		t.Fatalf("release: %v %v", released, err)
	}
	if again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err != nil || again {
		t.Fatalf("capture: %v, again %v", err, again)
	}
	unblock()
	select {
	case err := <-fetched:
		if err != nil {
			t.Errorf("the fetch: %v", err)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("the fetch never ended")
	}
	assertPublishedWhole(t, a, id)
	if man, err := readCachedirManifest(filepath.Join(a.config.CheckpointDir, id)); err != nil || man.Node != a.config.NodeName {
		t.Errorf("the published capture is not the writer's: %+v, %v", man, err)
	}
	if n := atomic.LoadInt32(peerAdds); n == 0 {
		t.Error("the node did not register as a source once the capture was published")
	}
	if got := stagingEntries(t, a); len(got) != 0 {
		t.Errorf("staging left behind: %v", got)
	}
}

// A cachedir capture is fetched from the peers only: a copy in the shared
// store cannot be pinned to one generation, so it is never used, even
// when no peer has the capture.
func TestCachedirFetchNeverCopiesFromTheSharedStore(t *testing.T) {
	id := webhook.FallbackCaptureID("k", 0)
	catalogURL, peerAdds := fakeCatalog(t, nil)
	a, dir := receiverAgent(t, catalogURL)
	src := newTestAgent(t, t.TempDir())
	if _, err := src.captureCachedir(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	store := t.TempDir()
	if err := parallelCopyTree(context.Background(), filepath.Join(src.config.CheckpointDir, id), filepath.Join(store, id), 1); err != nil {
		t.Fatal(err)
	}
	// The FSStore lists a checkpoint by its inventory.
	plant(t, filepath.Join(store, id, "inventory.img"), "x")
	a.fsStore = newFSStore(store, a.log)
	if err := a.fetchCachedirCapture(context.Background(), id); err == nil {
		t.Fatal("fetched a cachedir capture with no peer")
	}
	if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err == nil {
		t.Error("marked ready a capture copied from the shared store")
	}
	if _, err := os.Stat(filepath.Join(dir, id, cachedirManifestFile)); err == nil {
		t.Error("installed a capture copied from the shared store")
	}
	if n := atomic.LoadInt32(peerAdds); n != 0 {
		t.Errorf("registered as a source %d times with nothing published", n)
	}
	if got := stagingEntries(t, a); len(got) != 0 {
		t.Errorf("staging left behind: %v", got)
	}
}

// A capture published again keeps its marker as it is: a seeding pod
// takes a marker written again for another capture and starts cold.
func TestCachedirPublishKeepsAMarkerThatIsThere(t *testing.T) {
	a := newTestAgent(t, t.TempDir())
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.captureCachedir(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	marker := filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)
	old := time.Now().Add(-time.Hour).Truncate(time.Second)
	if err := os.Chtimes(marker, old, old); err != nil {
		t.Fatal(err)
	}
	before, _ := os.Stat(marker)
	if done, err := a.publishHeldCachedir(id, genOf(t, filepath.Join(a.config.CheckpointDir, id)), recordNames(genOf(t, filepath.Join(a.config.CheckpointDir, id)))); !done || err != nil {
		t.Fatalf("publish again: %v, %v", done, err)
	}
	after, err := os.Stat(marker)
	if err != nil || !os.SameFile(before, after) || !after.ModTime().Equal(old) {
		t.Errorf("the marker was written again: %v -> %v (%v)", before.ModTime(), after, err)
	}
}

// A capture the writer cannot publish is removed: it is the writer's own,
// and nothing else names it.
func TestCachedirCaptureThatCannotBePublishedIsRemoved(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root writes into a read-only directory")
	}
	a := newTestAgent(t, t.TempDir())
	id := webhook.FallbackCaptureID("k", 0)
	// The ready directory takes no marker: the write succeeds, the
	// publish fails.
	ready := a.cachedirReadyDir(id)
	if err := os.MkdirAll(ready, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(ready, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(ready, 0o755) })
	if _, err := a.captureCachedir(cacheTree(t), "/opt/nvsnap", id, nil); err == nil {
		t.Fatal("published a capture with no ready marker")
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	for _, p := range []string{cachedirManifestFile, webhook.FallbackCaptureTree} {
		if _, err := os.Lstat(filepath.Join(dir, p)); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("%s kept after a failed publish: %v", p, err)
		}
	}
}

// An install waits for the capture's directory lock: no writer or retirer
// holding it sees the directory change under it.
func TestConcurrentSafeCachedirInstallWaitsForTheDirectoryLock(t *testing.T) {
	id := webhook.FallbackCaptureID("k", 0)
	src := newTestAgent(t, t.TempDir())
	if _, err := src.captureCachedir(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	a := newTestAgent(t, t.TempDir())
	dir := filepath.Join(a.config.CheckpointDir, id)
	unlock := lockCachedirDir(id)
	installed := make(chan error, 1)
	go func() {
		installed <- a.installStagedCachedir(id, filepath.Join(src.config.CheckpointDir, id), genOf(t, filepath.Join(src.config.CheckpointDir, id)), recordNames(genOf(t, filepath.Join(src.config.CheckpointDir, id))))
	}()
	select {
	case err := <-installed:
		unlock()
		t.Fatalf("installed while the directory lock was held: %v", err)
	case <-time.After(200 * time.Millisecond):
	}
	if _, err := os.Lstat(filepath.Join(dir, cachedirManifestFile)); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("the directory changed under the lock: %v", err)
	}
	unlock()
	select {
	case err := <-installed:
		if err != nil {
			t.Fatalf("install: %v", err)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("the install never ended")
	}
	assertPublishedWhole(t, a, id)
}

// Retirement withdraws the marker before it touches the capture: a pod
// never sees a marker naming a capture that is being removed.
func TestCachedirRetireWithdrawsTheMarkerFirst(t *testing.T) {
	defer func(f func(string)) { beforeCachedirRetireRemove = f }(beforeCachedirRetireRemove)
	a := newTestAgent(t, t.TempDir())
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.captureCachedir(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	called := false
	beforeCachedirRetireRemove = func(got string) {
		called = got == id
		if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("the marker is there while the capture is removed: %v", err)
		}
		if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, id, cachedirManifestFile)); err != nil {
			t.Errorf("the capture was touched before the marker was withdrawn: %v", err)
		}
	}
	if ok, err := a.retireCachedirCapture(id, nil); !ok || err != nil {
		t.Fatalf("retire: %v, %v", ok, err)
	}
	if !called {
		t.Error("retirement did not reach the removal")
	}
}

// A cachedir capture is small: its fetch asks the peers before the shared
// store and the L2 volume.
func TestCachedirFetchAsksThePeersFirst(t *testing.T) {
	id := webhook.FallbackCaptureID("k", 0)
	var files int32
	peer := cachedirPeerVia(t, id, func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.HasSuffix(r.URL.Path, "/file") {
				atomic.AddInt32(&files, 1)
			}
			next.ServeHTTP(w, r)
		})
	})
	catalogURL, _ := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": peer}})
	a, _ := receiverAgent(t, catalogURL)
	// The shared store holds the capture too.
	src := newTestAgent(t, t.TempDir())
	if _, err := src.captureCachedir(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	store := t.TempDir()
	if err := parallelCopyTree(context.Background(), filepath.Join(src.config.CheckpointDir, id), filepath.Join(store, id), 1); err != nil {
		t.Fatal(err)
	}
	plant(t, filepath.Join(store, id, "inventory.img"), "x")
	a.fsStore = newFSStore(store, a.log)
	if err := a.fetchCachedirCapture(context.Background(), id); err != nil {
		t.Fatal(err)
	}
	if n := atomic.LoadInt32(&files); n == 0 {
		t.Error("the fetch did not ask the peers first")
	}
	assertPublishedWhole(t, a, id)
}

// genTree is cacheTree with the module and the kernel given; a second
// generation of the same sizes differs from the first in content only.
func genTree(t *testing.T, module, kernel string) string {
	t.Helper()
	src := cacheTree(t)
	for p, body := range map[string]string{"cache/torchinductor/a.py": module, "cache/.triton/cache/k.so": kernel} {
		if err := os.WriteFile(filepath.Join(src, p), []byte(body), 0o640); err != nil {
			t.Fatal(err)
		}
	}
	return src
}

// A peer that recaptures between the files of a fetch never gives the
// receiver a capture of two generations: the fetch is pinned to the
// generation its manifest named, and a file of another one is refused.
// Generation A's manifest and module are served, the peer recaptures,
// and generation B's kernel (of A's size) is asked for.
func TestCachedirFetchAcrossAPeerRecaptureIsOneGeneration(t *testing.T) {
	id := webhook.FallbackCaptureID("k", 0)
	src := newTestAgent(t, t.TempDir())
	if _, err := src.captureCachedir(genTree(t, "codeA", "kernelA"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	genB := genTree(t, "codeB", "kernelB")
	served := make(chan string, 16)
	var once sync.Once
	router := mux.NewRouter()
	router.HandleFunc("/v1/checkpoints/{id}/manifest", src.checkpointManifestHandler).Methods("GET")
	router.HandleFunc("/v1/checkpoints/{id}/file", src.readCheckpointFileHandler).Methods("GET")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p := r.URL.Query().Get("path")
		if strings.HasSuffix(r.URL.Path, "/file") && strings.HasSuffix(p, "k.so") {
			// A's manifest and module go first; then the peer
			// recaptures, and the kernel asked for is B's.
			seen := map[string]bool{}
			for timeout := time.After(10 * time.Second); !(seen["a.py"] && seen[cachedirManifestFile]); {
				select {
				case s := <-served:
					seen[s] = true
				case <-timeout:
					t.Error("the module and the manifest were never asked for before the kernel")
					seen["a.py"], seen[cachedirManifestFile] = true, true
				}
			}
			once.Do(func() {
				if _, err := src.captureCachedir(genB, genB, id, nil); err != nil {
					t.Errorf("recapture: %v", err)
				}
			})
		}
		router.ServeHTTP(w, r)
		if strings.HasSuffix(r.URL.Path, "/file") && !strings.HasSuffix(p, "k.so") {
			served <- filepath.Base(p)
		}
	}))
	t.Cleanup(srv.Close)
	catalogURL, _ := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": srv.URL}})
	a, dir := receiverAgent(t, catalogURL)
	err := a.fetchCachedirCapture(context.Background(), id)
	marker := filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)
	if _, serr := os.Stat(marker); serr != nil {
		if err == nil {
			t.Error("the fetch reported success with no ready marker")
		}
		return // refused: nothing was published
	}
	// Published: it must be one generation, whole.
	got := map[string]string{}
	for _, f := range []string{"cache/torchinductor/a.py", "cache/.triton/cache/k.so"} {
		b, rerr := os.ReadFile(filepath.Join(dir, id, webhook.FallbackCaptureTree, f))
		if rerr != nil {
			t.Fatalf("%s of a published capture: %v", f, rerr)
		}
		got[f] = string(b)
	}
	if a, k := got["cache/torchinductor/a.py"], got["cache/.triton/cache/k.so"]; a[len(a)-1] != k[len(k)-1] {
		t.Errorf("a published capture mixes two generations: module %q, kernel %q", a, k)
	}
}

// A peer serves a cachedir capture's file only of the generation asked
// for: none, or another one, is refused with 409. Its listing names the
// generation it lists.
func TestCachedirPeerServesOnlyTheGenerationAskedFor(t *testing.T) {
	a := newTestAgent(t, t.TempDir())
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.captureCachedir(genTree(t, "codeA", "kernelA"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	genA, err := cachedirGeneration(dir)
	if err != nil {
		t.Fatal(err)
	}
	if code, body := peerGet(a.checkpointManifestHandler, id, ""); code != http.StatusOK || !strings.Contains(body, `"generation":"`+genA+`"`) {
		t.Fatalf("the listing does not name its generation: %d %s", code, body)
	}
	kernel := filepath.Join(webhook.FallbackCaptureTree, "cache", ".triton", "cache", "k.so")
	get := func(gen string) (int, string) {
		target := "/v1/checkpoints/" + id + "?path=" + url.QueryEscape(kernel)
		if gen != "" {
			target += "&" + cachedirGenerationParam + "=" + gen
		}
		req := mux.SetURLVars(httptest.NewRequestWithContext(context.Background(), http.MethodGet, target, http.NoBody), map[string]string{"id": id})
		rec := httptest.NewRecorder()
		a.readCheckpointFileHandler(rec, req)
		return rec.Code, rec.Body.String()
	}
	if code, body := get(genA); code != http.StatusOK || body != "kernelA" {
		t.Errorf("the generation asked for: %d %q", code, body)
	}
	if code, _ := get(""); code != http.StatusConflict {
		t.Errorf("no generation: %d, want 409", code)
	}
	if _, err := a.captureCachedir(genTree(t, "codeB", "kernelB"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	if code, body := get(genA); code != http.StatusConflict || strings.Contains(body, "kernel") {
		t.Errorf("a file of the generation before the recapture: %d %q, want 409", code, body)
	}
}

// A peer whose capture changes while it is listed, after it read the
// manifest its serving rule comes from, or while a file is opened,
// answers 409: neither the listing nor the file is of one generation.
func TestCachedirPeerRefusesWhatChangedUnderIt(t *testing.T) {
	for _, step := range []string{"listing", "file", "serving rule"} {
		t.Run(step, func(t *testing.T) {
			a := newTestAgent(t, t.TempDir())
			id := webhook.FallbackCaptureID("k", 0)
			if _, err := a.captureCachedir(genTree(t, "codeA", "kernelA"), "/opt/nvsnap", id, nil); err != nil {
				t.Fatal(err)
			}
			genA, err := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id))
			if err != nil {
				t.Fatal(err)
			}
			genB := genTree(t, "codeB", "kernelB")
			recapture := func(string) {
				if _, err := a.captureCachedir(genB, genB, id, nil); err != nil {
					t.Errorf("recapture: %v", err)
				}
			}
			hook := &afterCachedirListed
			switch step {
			case "file":
				hook = &afterCachedirFileOpened
			case "serving rule":
				hook = &afterCachedirServesRead
			}
			saved := *hook
			*hook = recapture
			t.Cleanup(func() { *hook = saved })
			var code int
			var body string
			if step != "file" {
				code, body = peerGet(a.checkpointManifestHandler, id, "")
			} else {
				kernel := filepath.Join(webhook.FallbackCaptureTree, "cache", ".triton", "cache", "k.so")
				target := "/v1/checkpoints/" + id + "?path=" + url.QueryEscape(kernel) + "&" + cachedirGenerationParam + "=" + genA
				req := mux.SetURLVars(httptest.NewRequestWithContext(context.Background(), http.MethodGet, target, http.NoBody), map[string]string{"id": id})
				rec := httptest.NewRecorder()
				a.readCheckpointFileHandler(rec, req)
				code, body = rec.Code, rec.Body.String()
			}
			if code != http.StatusConflict || strings.Contains(body, "kernel") || strings.Contains(body, genA) {
				t.Errorf("%s changed under the peer: %d %q, want 409", step, code, body)
			}
		})
	}
}

// The receiver keeps a cachedir capture only of the generation the
// listing named: a listing naming none, or one its manifest is not of,
// is refused, though every file is served (the peer is lied for here,
// so only the receiver's own checks stand).
func TestCachedirFetchRefusesAListingNotOfItsManifest(t *testing.T) {
	for name, listed := range map[string]string{"no generation": "", "another generation": "0123"} {
		t.Run(name, func(t *testing.T) {
			id := webhook.FallbackCaptureID("k", 0)
			src := newTestAgent(t, t.TempDir())
			if _, err := src.captureCachedir(genTree(t, "codeA", "kernelA"), "/opt/nvsnap", id, nil); err != nil {
				t.Fatal(err)
			}
			real, err := cachedirGeneration(filepath.Join(src.config.CheckpointDir, id))
			if err != nil {
				t.Fatal(err)
			}
			router := mux.NewRouter()
			router.HandleFunc("/v1/checkpoints/{id}/manifest", src.checkpointManifestHandler).Methods("GET")
			router.HandleFunc("/v1/checkpoints/{id}/file", src.readCheckpointFileHandler).Methods("GET")
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if strings.HasSuffix(r.URL.Path, "/file") {
					q := r.URL.Query()
					q.Set(cachedirGenerationParam, real)
					r.URL.RawQuery = q.Encode()
					router.ServeHTTP(w, r)
					return
				}
				rec := httptest.NewRecorder()
				router.ServeHTTP(rec, r)
				var m map[string]any
				if err := json.Unmarshal(rec.Body.Bytes(), &m); err != nil {
					t.Errorf("listing: %v", err)
				}
				if listed == "" {
					delete(m, "generation")
				} else {
					m["generation"] = listed
				}
				_ = json.NewEncoder(w).Encode(m)
			}))
			t.Cleanup(srv.Close)
			catalogURL, _ := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": srv.URL}})
			a, _ := receiverAgent(t, catalogURL)
			// The record names the real generation; the listing lies.
			a.recordedGen = func(context.Context, string) (string, error) { return real, nil }
			if err := a.fetchCachedirCapture(context.Background(), id); err == nil {
				t.Error("the fetch succeeded")
			}
			if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err == nil {
				t.Error("a ready marker was written")
			}
		})
	}
}

// Serving the files of a capture reads its manifest a bounded number of
// times, not once or twice per file: 1,024 one-byte files read at most a
// few manifests' worth.
func TestCachedirServingSmallFilesReadsTheManifestRarely(t *testing.T) {
	a := newTestAgent(t, t.TempDir())
	id := webhook.FallbackCaptureID("k", 0)
	tree := genTree(t, "codeA", "kernelA")
	var rels []string
	for i := 0; i < 1024; i++ {
		rel := fmt.Sprintf("cache/torchinductor/f%04d", i)
		if err := os.WriteFile(filepath.Join(tree, rel), []byte{byte(i)}, 0o640); err != nil {
			t.Fatal(err)
		}
		rels = append(rels, rel)
	}
	if _, err := a.captureCachedir(tree, tree, id, nil); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	gen, err := cachedirGeneration(dir)
	if err != nil {
		t.Fatal(err)
	}
	fi, err := os.Stat(filepath.Join(dir, cachedirManifestFile))
	if err != nil {
		t.Fatal(err)
	}
	var read int64
	saved := readManifestFile
	readManifestFile = func(p string) ([]byte, error) {
		b, err := saved(p)
		atomic.AddInt64(&read, int64(len(b)))
		return b, err
	}
	t.Cleanup(func() { readManifestFile = saved })
	for _, rel := range rels {
		target := "/v1/checkpoints/" + id + "?path=" + url.QueryEscape(path.Join(webhook.FallbackCaptureTree, rel)) + "&" + cachedirGenerationParam + "=" + gen
		req := mux.SetURLVars(httptest.NewRequestWithContext(context.Background(), http.MethodGet, target, http.NoBody), map[string]string{"id": id})
		rec := httptest.NewRecorder()
		a.readCheckpointFileHandler(rec, req)
		if rec.Code != http.StatusOK || rec.Body.Len() != 1 {
			t.Fatalf("%s: %d %q", rel, rec.Code, rec.Body.String())
		}
	}
	if limit := 4 * fi.Size(); read > limit {
		t.Errorf("serving 1,024 files read %d bytes of a %d-byte manifest (limit %d)", read, fi.Size(), limit)
	}
}
