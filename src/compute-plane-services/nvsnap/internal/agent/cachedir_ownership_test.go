// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// assertPublishedWhole fails t unless capture id carries a ready marker
// and its directory holds every file the manifest lists, at its size.
func assertPublishedWhole(t *testing.T, a *Agent, id string) {
	t.Helper()
	if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err != nil {
		t.Fatalf("capture %s is not marked ready: %v", id, err)
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	man, err := readCachedirManifest(dir)
	if err != nil {
		t.Fatalf("capture %s is marked ready without a manifest: %v", id, err)
	}
	if len(man.Files) == 0 {
		t.Fatalf("capture %s lists no files: %+v", id, man)
	}
	for _, f := range man.Files {
		fi, err := os.Stat(filepath.Join(dir, webhook.FallbackCaptureTree, filepath.FromSlash(f.Path)))
		if err != nil || fi.Size() != f.Size {
			t.Errorf("capture %s is marked ready, but %s (%d bytes listed) is %v, %v", id, f.Path, f.Size, fi, err)
		}
	}
	if _, err := validCachedirCapture(dir); err != nil {
		t.Errorf("capture %s is marked ready but not valid: %v", id, err)
	}
}

// A pod admitted from the capture a recapture replaces fetches the same
// capture ID on the writer's node. Its fetch fails (no tier has the
// capture) while the writer makes its final check of the tree. The
// failed fetch removes nothing of the writer's, and the writer marks the
// capture ready only with every file its manifest lists in place.
func TestConcurrentSafeCachedirFailedFetchDuringRecaptureNeverPublishesAnEmptyCapture(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	defer func(h func(string)) { onCachedirStateEntry = h }(onCachedirStateEntry)
	cachedirWarmup, cachedirSettle = 0, 0
	pod := hostilePod(t, nil, func(vol string) {
		plant(t, filepath.Join(vol, filepath.FromSlash("cache/.triton/cache/k.so")), "kernel")
	})
	fakeProcs(t, pod, []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor"})
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	key := fnKey(t, a)
	r := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle})
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	servePod(t, a, pod)
	src, err := cachedirSource(pod)
	if err != nil {
		t.Fatal(err)
	}
	id := webhook.FallbackCaptureID(key, 1)

	// The writer's second pass over the tree is its final check, after the
	// copy and before the manifest and the ready marker.
	passes := 0
	fetched := make(chan []error, 1)
	onCachedirStateEntry = func(p string) {
		if p != src {
			return
		}
		if passes++; passes != 2 {
			return
		}
		go func() {
			fetched <- []error{a.fetchCachedirCapture(ctx, id), a.EnsureLocal(ctx, id)}
		}()
		// Let the fetches run to their end, unless they wait for the writer.
		select {
		case errs := <-fetched:
			fetched <- errs
		case <-time.After(2 * time.Second):
		}
	}
	if again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err != nil || again {
		t.Fatalf("capture: %v, again %v", err, again)
	}
	if passes < 2 {
		t.Fatalf("the writer checked the tree %d times; the fetch never ran during its final check", passes)
	}
	select {
	case <-fetched:
	case <-time.After(30 * time.Second):
		t.Fatal("the fetches never ended")
	}
	assertPublishedWhole(t, a, id)
}

// The ready marker is written only for a capture whose directory holds
// every file its manifest lists, each at its listed size.
func TestCachedirReadyMarkerRequiresEveryListedFile(t *testing.T) {
	for name, damage := range map[string]func(t *testing.T, tree string){
		"a listed file is gone": func(t *testing.T, tree string) {
			if err := os.Remove(filepath.Join(tree, "cache", "torchinductor", "a.py")); err != nil {
				t.Fatal(err)
			}
		},
		"a listed file has another size": func(t *testing.T, tree string) {
			if err := os.WriteFile(filepath.Join(tree, "cache", ".triton", "cache", "k.so"), []byte("k"), 0o640); err != nil {
				t.Fatal(err)
			}
		},
		"the whole tree is gone": func(t *testing.T, tree string) {
			if err := os.RemoveAll(tree); err != nil {
				t.Fatal(err)
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			a := bundleAgent(t)
			id := webhook.FallbackCaptureID("k", 0)
			if _, err := a.writeCachedirCapture(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
				t.Fatal(err)
			}
			damage(t, filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree))
			if err := a.markCachedirReady(id); err == nil {
				t.Error("marked ready a capture that does not hold what its manifest lists")
			}
			if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("the ready marker exists, or cannot be checked: %v", err)
			}
		})
	}
	a := bundleAgent(t)
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.writeCachedirCapture(cacheTree(t), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	if err := a.markCachedirReady(id); err != nil {
		t.Fatalf("a whole capture is refused: %v", err)
	}
	assertPublishedWhole(t, a, id)
}

// A failed fetch removes nothing in the capture's directory: what is
// there is a writer's (here, a copy with no manifest yet).
func TestCachedirFailedFetchKeepsFilesItDidNotWrite(t *testing.T) {
	a := bundleAgent(t)
	id := webhook.FallbackCaptureID("k", 0)
	theirs := filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree, "cache", "torchinductor", "a.py")
	plant(t, theirs, "code")
	for _, fetch := range []func() error{
		func() error { return a.fetchCachedirCapture(context.Background(), id) },
		func() error { return a.EnsureLocal(context.Background(), id) },
	} {
		if err := fetch(); err == nil {
			t.Fatal("a fetch with no source succeeded")
		}
		if b, err := os.ReadFile(theirs); err != nil || string(b) != "code" {
			t.Fatalf("the failed fetch changed a file it did not write: %q, %v", b, err)
		}
	}
	if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("a capture no fetch brought is marked ready: %v", err)
	}
	if ents, err := os.ReadDir(filepath.Join(a.config.CheckpointDir, ".cachedir-staging")); err == nil && len(ents) > 0 {
		t.Errorf("the failed fetches left their staging: %v", ents)
	}
}

// The writer never truncates a file in place: a reader that opened the
// file before the copy reads the old file whole, the path then holds the
// whole copy, and no temporary file is left beside it.
func TestCachedirWriterReplacesAFileWhole(t *testing.T) {
	src, dstDir := t.TempDir(), t.TempDir()
	if err := os.WriteFile(filepath.Join(src, "f"), bytes.Repeat([]byte("n"), 4096), 0o644); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dstDir, "f")
	if err := os.WriteFile(dst, bytes.Repeat([]byte("o"), 8192), 0o644); err != nil {
		t.Fatal(err)
	}
	reader, err := os.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = reader.Close() }()
	root, err := os.OpenRoot(src)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = root.Close() }()
	info, err := root.Lstat("f")
	if err != nil {
		t.Fatal(err)
	}
	if n, err := copyConfinedFile(root, "f", dst, info); err != nil || n != 4096 {
		t.Fatalf("copy: %d, %v", n, err)
	}
	old, err := io.ReadAll(reader)
	if err != nil || !bytes.Equal(old, bytes.Repeat([]byte("o"), 8192)) {
		t.Errorf("a reader of the old file read %d bytes of it (%v): the file was rewritten in place", len(old), err)
	}
	if got, err := os.ReadFile(dst); err != nil || !bytes.Equal(got, bytes.Repeat([]byte("n"), 4096)) {
		t.Errorf("the path does not hold the whole copy: %d bytes, %v", len(got), err)
	}
	if fi, err := os.Stat(dst); err != nil || fi.Mode().Perm() != 0o644 {
		t.Errorf("the copy's mode: %v, %v", fi, err)
	}
	if ents, _ := os.ReadDir(dstDir); len(ents) != 1 {
		t.Errorf("left beside the copy: %v", ents)
	}
}

// The writer's temporary file takes a short name of its own: a file whose
// name is as long as the filesystem allows is copied too.
func TestCachedirWriterCopiesAFileOfTheLongestName(t *testing.T) {
	src, dstDir := t.TempDir(), t.TempDir()
	name := strings.Repeat("n", 255)
	if err := os.WriteFile(filepath.Join(src, name), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	root, err := os.OpenRoot(src)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = root.Close() }()
	info, err := root.Lstat(name)
	if err != nil {
		t.Fatal(err)
	}
	if n, err := copyConfinedFile(root, name, filepath.Join(dstDir, name), info); err != nil || n != 1 {
		t.Fatalf("copy of a 255-byte name: %d, %v", n, err)
	}
	if ents, _ := os.ReadDir(dstDir); len(ents) != 1 || ents[0].Name() != name {
		t.Errorf("the directory holds %v", ents)
	}
}

// A reader that opens a file while the writer is copying over it reads
// the old file whole: the copy is not at the path until it is complete.
func TestCachedirReaderDuringTheCopyReadsTheOldFile(t *testing.T) {
	defer func(f func(string)) { midCachedirFileCopy = f }(midCachedirFileCopy)
	src, dstDir := t.TempDir(), t.TempDir()
	if err := os.WriteFile(filepath.Join(src, "f"), bytes.Repeat([]byte("n"), 4096), 0o644); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dstDir, "f")
	old := bytes.Repeat([]byte("o"), 8192)
	if err := os.WriteFile(dst, old, 0o644); err != nil {
		t.Fatal(err)
	}
	read := false
	midCachedirFileCopy = func(p string) {
		read = true
		if got, err := os.ReadFile(p); err != nil || !bytes.Equal(got, old) {
			t.Errorf("a reader during the copy read %d bytes, not the old file (%v)", len(got), err)
		}
	}
	root, err := os.OpenRoot(src)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = root.Close() }()
	info, err := root.Lstat("f")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := copyConfinedFile(root, "f", dst, info); err != nil {
		t.Fatal(err)
	}
	if !read {
		t.Fatal("the reader never ran during the copy")
	}
}

// A capture never makes a file or directory writable by group or others,
// whatever the pod's cache had.
func TestCachedirCaptureIsNotOpenToEveryWriter(t *testing.T) {
	src, dstDir := t.TempDir(), t.TempDir()
	p := filepath.Join(src, "f")
	if err := os.WriteFile(p, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(p, 0o777); err != nil {
		t.Fatal(err)
	}
	root, err := os.OpenRoot(src)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = root.Close() }()
	info, err := root.Lstat("f")
	if err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dstDir, "f")
	if _, err := copyConfinedFile(root, "f", dst, info); err != nil {
		t.Fatal(err)
	}
	if fi, err := os.Stat(dst); err != nil || fi.Mode().Perm() != 0o755 {
		t.Errorf("the copy's mode after the write: %v, %v", fi.Mode(), err)
	}
	keepOwner(dst, info)
	dir := filepath.Join(dstDir, "d")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(src, 0o777); err != nil {
		t.Fatal(err)
	}
	dinfo, err := os.Lstat(src)
	if err != nil {
		t.Fatal(err)
	}
	keepOwner(dir, dinfo)
	for _, q := range []string{dst, dir} {
		if fi, err := os.Stat(q); err != nil || fi.Mode().Perm()&0o022 != 0 {
			t.Errorf("%s is writable by group or others: %v, %v", q, fi.Mode(), err)
		}
	}
}
