/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"golang.org/x/sys/unix"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/util/retry"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/tracing"
)

type peerCaptureGeneration struct {
	cm       *corev1.ConfigMap
	manifest checkpointstore.Manifest
	previous *checkpointstore.Manifest // local copy observed before downloading a replacement
}

func (a *Agent) readPeerCapture(ctx context.Context, hash string) (peerCaptureGeneration, error) {
	var g peerCaptureGeneration
	ns := a.criuFailedNamespace()
	cm, err := a.kubeClient.CoreV1().ConfigMaps(ns).Get(ctx, checkpointstore.CMNameFor(hash), metav1.GetOptions{})
	if err != nil {
		return g, fmt.Errorf("read capture registration: %w", err)
	}
	if cm.UID == "" || cm.ResourceVersion == "" || cm.DeletionTimestamp != nil || cm.Annotations[checkpointstore.CMRetiring] != "" ||
		cm.Annotations[checkpointstore.CMAnnotationHash] != hash || json.Unmarshal([]byte(cm.Data[checkpointstore.CMDataKey]), &g.manifest) != nil ||
		g.manifest.Hash != hash || g.manifest.CapturedAt.IsZero() || (g.manifest.CaptureMethod != "rootfs" && g.manifest.CaptureMethod != "cachedir") {
		return g, errors.New("missing or retiring filesystem capture generation")
	}
	g.cm = cm
	return g, nil
}

// A workload hash can be captured again. An earlier peer copy with the
// same directory name must never satisfy a request for the new capture.
func readPeerTree(dir string) (checkpointstore.Manifest, error) {
	var m checkpointstore.Manifest
	for _, p := range []string{dir, filepath.Join(dir, "tree")} {
		if fi, err := os.Lstat(p); err != nil || !fi.IsDir() {
			return m, errors.New("missing capture tree")
		}
	}
	path := filepath.Join(dir, "manifest.json")
	if fi, err := os.Lstat(path); err != nil || !fi.Mode().IsRegular() {
		return m, errors.New("missing capture manifest")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return m, err
	}
	err = json.Unmarshal(data, &m)
	return m, err
}

func (g peerCaptureGeneration) checkTree(dir string) error {
	m, err := readPeerTree(dir)
	if err != nil || !checkpointstore.SameFilesystemCapture(g.manifest, m) {
		return errors.New("local capture generation mismatch")
	}
	return nil
}

func (a *Agent) recheckPeerCapture(ctx context.Context, g peerCaptureGeneration) (peerCaptureGeneration, error) {
	current, err := a.readPeerCapture(ctx, g.manifest.Hash)
	if err == nil && (current.cm.UID != g.cm.UID || !checkpointstore.SameFilesystemCapture(g.manifest, current.manifest)) {
		err = errors.New("capture generation changed during download")
	}
	return current, err
}

// Register while captureFetchMu excludes retirement on
// this node. An update racing the retirement fence must retry against the
// current ConfigMap. Peer holders do not change pod scheduling affinity.
func (a *Agent) registerPeerCopy(ctx context.Context, g peerCaptureGeneration) error {
	return retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current, err := a.recheckPeerCapture(ctx, g)
		if err != nil {
			return err
		}
		node := a.config.NodeName
		if slices.Contains(checkpointstore.CaptureHolders(current.cm, current.manifest), node) {
			return nil
		}
		n, err := a.kubeClient.CoreV1().Nodes().Get(ctx, node, metav1.GetOptions{})
		if err != nil {
			return fmt.Errorf("verify local capture holder: %w", err)
		}
		if n.Name != node || n.DeletionTimestamp != nil || strings.Contains(node, ",") {
			return errors.New("invalid local capture holder")
		}
		cm := current.cm
		if others := cm.Annotations[checkpointstore.CMPeerNodes]; others != "" {
			node = others + "," + node
		}
		cm.Annotations[checkpointstore.CMPeerNodes] = node
		_, err = a.kubeClient.CoreV1().ConfigMaps(cm.Namespace).Update(ctx, cm, metav1.UpdateOptions{})
		return err
	})
}

// EnsureCaptureLocal returns a registered local copy of the live filesystem
// capture, fetching it from a verified peer when necessary.
func (a *Agent) EnsureCaptureLocal(ctx context.Context, hash string) error {
	ctx, span := tracing.Tracer().Start(ctx, "capture.ensure_local")
	defer span.End()
	span.SetAttributes(attribute.String("nvsnap.hash", hash))
	if !checkpointstore.IsHash(hash) {
		return errors.New("EnsureCaptureLocal: hash required")
	}
	cacheRoot := a.config.RootfsCapture.CacheDir
	if cacheRoot == "" {
		return errors.New("EnsureCaptureLocal: --rootfs-capture not enabled (CacheDir empty)")
	}
	if a.kubeClient == nil || a.config.RootfsCapture.CMNamespace == "" || a.config.NodeName == "" {
		return errors.New("EnsureCaptureLocal: missing Kubernetes client or agent identity")
	}

	localDir := filepath.Join(cacheRoot, hash)
	g, hit, err := a.probePeerCapture(ctx, hash, localDir)
	if err != nil || hit {
		return err
	}
	peers := checkpointstore.CaptureHolders(g.cm, g.manifest)
	log := a.log.WithFields(map[string]interface{}{
		"hash":     checkpointstore.ShortHash(hash),
		"peers":    peers,
		"self":     a.config.NodeName,
		"localDir": localDir,
	})
	log.Info("EnsureCaptureLocal: cascade starting")

	// Tier 2: try each peer node in order. Skip ourselves — we already
	// checked Tier 1 above. Resolve node IP via the K8s API.
	for _, peerNode := range peers {
		if peerNode == a.config.NodeName {
			continue
		}
		peerURL, lookupErr := a.peerAgentURL(ctx, peerNode)
		if lookupErr != nil {
			log.WithError(lookupErr).WithField("peer", peerNode).
				Warn("EnsureCaptureLocal: peer URL lookup failed; trying next")
			continue
		}
		peerLog := log.WithFields(map[string]interface{}{
			"peer_node": peerNode,
			"peer_url":  peerURL,
		})
		peerLog.Info("EnsureCaptureLocal: trying peer")
		start := time.Now()
		if fetchErr := a.fetchCaptureFromPeer(ctx, peerURL, g, localDir); fetchErr != nil {
			peerLog.WithError(fetchErr).Warn("EnsureCaptureLocal: peer fetch failed; trying next")
			continue
		}
		peerLog.WithField("elapsed", time.Since(start).String()).
			Info("EnsureCaptureLocal: peer fetch complete")
		return nil
	}

	return fmt.Errorf("all %d peers failed for capture %s",
		len(peers), checkpointstore.ShortHash(hash))
}

func (a *Agent) probePeerCapture(ctx context.Context, hash, dir string) (peerCaptureGeneration, bool, error) {
	a.captureFetchMu.RLock()
	defer a.captureFetchMu.RUnlock()
	g, err := a.readPeerCapture(ctx, hash)
	if err != nil {
		return g, false, err
	}
	if _, err = os.Lstat(dir); os.IsNotExist(err) {
		return g, false, nil
	} else if err != nil {
		return g, false, err
	}
	old, err := readPeerTree(dir)
	if err != nil {
		return g, false, err
	}
	if !checkpointstore.SameFilesystemCapture(g.manifest, old) {
		if a.localCaptures == nil || filepath.Join(a.localCaptures.Root(), hash) != dir ||
			!checkpointstore.CanRefreshFilesystemCapture(old, g.manifest) {
			return g, false, errors.New("local capture generation mismatch")
		}
		g.previous = &old
		return g, false, nil
	}
	if !slices.Contains(checkpointstore.CaptureHolders(g.cm, g.manifest), a.config.NodeName) {
		err = a.registerPeerCopy(ctx, g)
	}
	return g, true, err
}

// fetchCaptureFromPeer pulls every file under <cacheRoot>/<hash>/ on
// one peer agent. Two-step: GET /manifest, then parallel
// /file?path=<rel> for each entry. Mirrors fetchFromPeer (CRIU) but
// scoped to the rootfs cache URL space.
func (a *Agent) fetchCaptureFromPeer(ctx context.Context, peerURL string, g peerCaptureGeneration, destDir string) error {
	hash := g.manifest.Hash
	manifestURL := fmt.Sprintf("%s/v1/captures/%s/manifest", peerURL, url.PathEscape(hash))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, manifestURL, http.NoBody)
	if err != nil {
		return err
	}
	resp, err := peerHTTPClient.Do(req)
	if err != nil {
		return fmt.Errorf("manifest GET: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("manifest GET %d: %s", resp.StatusCode, body)
	}
	var m peerManifest
	if err := json.NewDecoder(resp.Body).Decode(&m); err != nil {
		return fmt.Errorf("decode manifest: %w", err)
	}

	if m.Generation != "" && m.Generation != g.manifest.CapturedAt.UTC().Format(time.RFC3339Nano) {
		return errors.New("peer listed a different capture generation")
	}
	// Never share a stage or delete the destination on failure. Concurrent
	// requests (including in the same agent) can publish while we download.
	if len(m.Files) == 0 {
		return errors.New("empty peer capture")
	}
	if mkErr := os.MkdirAll(filepath.Dir(destDir), 0o755); mkErr != nil {
		return mkErr
	}
	tmpDir, err := os.MkdirTemp(filepath.Dir(destDir), filepath.Base(destDir)+".tmp.*")
	if err != nil {
		return err
	}
	var keepStage bool
	defer func() {
		if !keepStage {
			_ = os.RemoveAll(tmpDir)
		}
	}()

	type fetchTask struct {
		path string
		size int64
	}
	tasks := make(chan fetchTask, len(m.Files))
	// Rootfs capture counters can include files excluded after the source
	// scan. The peer inventory counts exactly what it serves, manifest too.
	checkInventory := g.previous != nil || m.Generation != ""
	remaining := m.TotalSize
	for _, f := range m.Files {
		if !fs.ValidPath(f.Path) || (f.Path != "manifest.json" && !strings.HasPrefix(f.Path, "tree/")) || f.Size < 0 {
			return fmt.Errorf("invalid peer capture entry %q", f.Path)
		}
		if checkInventory {
			if f.Size > remaining {
				return errors.New("invalid peer capture size")
			}
			remaining -= f.Size
		}
		if f.Path == "manifest.json" {
			// Prove the peer has this generation before fetching its tree.
			// A concurrent refresh must not mix old files with a new manifest.
			if manifestErr := a.fetchOneCaptureFile(ctx, peerURL, hash, f.Path, f.Size, tmpDir); manifestErr != nil {
				return manifestErr
			}
			continue
		}
		tasks <- fetchTask{path: f.Path, size: f.Size}
	}
	close(tasks)
	if checkInventory && (remaining != 0 || m.FileCount != len(m.Files)) {
		return errors.New("incomplete peer capture inventory")
	}
	if mkdirErr := os.Mkdir(filepath.Join(tmpDir, "tree"), 0o755); mkdirErr != nil {
		return mkdirErr
	}
	if len(tasks) == 0 {
		return errors.New("empty peer tree")
	}
	if checkErr := g.checkTree(tmpDir); checkErr != nil {
		return checkErr
	}

	errCh := make(chan error, peerFetchConcurrency)
	var wg sync.WaitGroup
	for i := 0; i < peerFetchConcurrency; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for t := range tasks {
				if err := a.fetchOneCaptureFile(ctx, peerURL, hash, t.path, t.size, tmpDir); err != nil {
					errCh <- fmt.Errorf("file %q: %w", t.path, err)
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for e := range errCh {
		return e // first error wins
	}

	// Atomic promote: rename tmp dir into the final hash dir.
	if err := os.Chmod(tmpDir, 0o755); err != nil {
		return err
	}
	if err := g.checkTree(tmpDir); err != nil {
		return err
	}
	if g.previous != nil {
		keepStage, err = a.exchangePeerCapture(ctx, g, tmpDir, destDir)
		return err
	}
	a.captureFetchMu.RLock()
	defer a.captureFetchMu.RUnlock()
	if err := a.registerPeerCopy(ctx, g); err != nil {
		return err
	}
	if err := os.Rename(tmpDir, destDir); err != nil {
		if st, statErr := os.Lstat(destDir); statErr == nil && st.IsDir() {
			return g.checkTree(destDir)
		}
		return fmt.Errorf("promote %s -> %s: %w", tmpDir, destDir, err)
	}
	return nil
}

// A failed exchange never registers the holder. A failed registration
// reverses the exchange under the same locks. Retain the old directory
// in the stage if even the reversal fails.
func (a *Agent) exchangePeerCapture(ctx context.Context, g peerCaptureGeneration, stage, dest string) (keepStage bool, err error) {
	if !a.captureFetchMu.TryLock() {
		return false, errCaptureBusy
	}
	defer a.captureFetchMu.Unlock()
	if g.checkTree(dest) == nil { // another download won
		return false, a.registerPeerCopy(ctx, g)
	}
	swap := func() error {
		return unix.Renameat2(unix.AT_FDCWD, stage, unix.AT_FDCWD, dest, unix.RENAME_EXCHANGE)
	}
	err = a.withUnusedCapture(ctx, g.manifest.Hash, func() error {
		if _, checkErr := a.recheckPeerCapture(ctx, g); checkErr != nil {
			return checkErr
		}
		return a.localCaptures.WithStaleCapture(ctx, *g.previous, g.manifest, stage, func() error {
			if swapErr := swap(); swapErr != nil {
				return swapErr
			}
			if regErr := a.registerPeerCopy(ctx, g); regErr != nil {
				if undoErr := swap(); undoErr != nil {
					keepStage = true
					return errors.Join(regErr, fmt.Errorf("previous capture retained at %s: %w", stage, undoErr))
				}
				return regErr
			}
			return nil
		})
	})
	return keepStage, err
}

// fetchOneCaptureFile downloads a single file from
// <peerURL>/v1/captures/<hash>/file?path=<rel> into destDir/<rel>.
// Per-file timeout matches fetchOneFile (CRIU) so a slow file failover
// finishes within a single peer round.
func (a *Agent) fetchOneCaptureFile(ctx context.Context, peerURL, hash, relPath string, expectedSize int64, destDir string) error {
	fileURL := fmt.Sprintf("%s/v1/captures/%s/file?path=%s",
		peerURL, url.PathEscape(hash), url.QueryEscape(relPath))
	fileCtx, cancel := context.WithTimeout(ctx, peerFetchTimeout(expectedSize))
	defer cancel()
	req, err := http.NewRequestWithContext(fileCtx, http.MethodGet, fileURL, http.NoBody)
	if err != nil {
		return err
	}
	resp, err := peerHTTPClient.Do(req)
	if err != nil {
		return fmt.Errorf("GET: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 256))
		return fmt.Errorf("status %d: %s", resp.StatusCode, body)
	}

	dst := filepath.Join(destDir, filepath.FromSlash(relPath))
	if mkErr := os.MkdirAll(filepath.Dir(dst), 0o755); mkErr != nil {
		return mkErr
	}
	// The stage is private. A ".part" suffix could collide with a second
	// legitimate path in the same manifest.
	f, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()

	n, err := io.Copy(f, io.LimitReader(resp.Body, expectedSize+1))
	if err != nil {
		return fmt.Errorf("io.Copy: %w", err)
	}
	if n != expectedSize {
		return fmt.Errorf("size mismatch: got %d, expected %d", n, expectedSize)
	}
	if err := f.Sync(); err != nil {
		return fmt.Errorf("fsync: %w", err)
	}
	if err := f.Close(); err != nil {
		return err
	}
	return nil
}

// peerAgentURL resolves the ready agent on the selected node.
func (a *Agent) peerAgentURL(ctx context.Context, nodeName string) (string, error) {
	return a.peerResolver().BaseURL(ctx, nodeName)
}
