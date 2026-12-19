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
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/gorilla/mux"
)

// Peer endpoints for rootfs-only captures, mirroring the CRIU
// checkpoint peer endpoints (listCheckpointFilesHandler /
// readCheckpointFileHandler / checkpointManifestHandler) but
// rooted at the agent's rootfs cache directory:
//
//   /var/lib/nvsnap/cache/<hash>/        (overlay diff, hf-cache, vllm-cache, ...)
//
// The set is:
//
//   GET /v1/captures/{hash}/manifest   — flat recursive listing
//   GET /v1/captures/{hash}/file?path= — single-file fetch
//
// Each agent serves these for the captures it has materialised under
// its own CacheDir. EnsureCaptureLocal (capture_cascade.go) is the
// consumer; the in-agent webhook Mutator calls EnsureCaptureLocal
// before resolving Backend.Mount(hash, vm).

// captureManifestHandler returns a flat JSON listing of every file
// under <CacheDir>/<hash>/ with relative paths, sizes, and mtimes.
// 404 if the hash directory does not exist on this agent's filesystem.
func (a *Agent) captureManifestHandler(w http.ResponseWriter, r *http.Request) {
	a.captureFetchMu.RLock()
	unlock := sync.OnceFunc(a.captureFetchMu.RUnlock)
	defer unlock()
	hash := mux.Vars(r)["hash"]
	captureDir := a.captureDirFor(hash)
	if captureDir == "" {
		fail(w, http.StatusServiceUnavailable, codeUnavailable, report.Msg("capture cache not configured on this agent"))
		return
	}
	if _, err := os.Stat(captureDir); os.IsNotExist(err) {
		fail(w, http.StatusNotFound, codeNotFound, report.Msg("capture not found"))
		return
	}

	if a.config.inPrivateDir(captureDir) {
		fail(w, http.StatusNotFound, codeNotFound, report.Msg("capture not found"))
		return
	}
	private := a.config.privateIDs()

	type manifestFile struct {
		Path  string `json:"path"`
		Size  int64  `json:"size"`
		Mtime string `json:"mtime"`
	}
	var files []manifestFile
	var totalSize int64

	err := filepath.Walk(captureDir, func(path string, info os.FileInfo, walkErr error) error {
		// The agent clears the publication marker just after the registry
		// accepts the capture. Peers can start listing in that interval.
		if path == filepath.Join(captureDir, checkpointstore.PendingPublicationFile) {
			return nil
		}
		if walkErr != nil {
			return walkErr
		}
		if err := a.config.privateWalkDir(private, path, info); err != nil {
			return err
		}
		if info.IsDir() || !info.Mode().IsRegular() {
			return nil
		}
		rel, relErr := filepath.Rel(captureDir, path)
		if relErr != nil {
			return relErr
		}
		files = append(files, manifestFile{
			Path:  rel,
			Size:  info.Size(),
			Mtime: info.ModTime().UTC().Format("2006-01-02T15:04:05Z"),
		})
		totalSize += info.Size()
		return nil
	})
	if err != nil {
		failErr(w, http.StatusInternalServerError, err, codeInternal)
		return
	}

	// Bind the listing to this generation while exchanges are excluded.
	var generation string
	if local, readErr := readPeerTree(captureDir); readErr == nil && local.Hash == hash {
		generation = local.CapturedAt.UTC().Format(time.RFC3339Nano)
	}
	unlock()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]interface{}{
		"generation": generation,
		"hash":       hash,
		"total_size": totalSize,
		"file_count": len(files),
		"files":      files,
	})
}

// captureFileHandler serves a single file from <CacheDir>/<hash>/<path>.
// 400 on missing/invalid path, 404 on missing hash or file.
//
// The path is taken from ?path=, must be relative, must not contain "..",
// and is checked against the resolved capture root to defend against
// symlink-induced traversal.
func (a *Agent) captureFileHandler(w http.ResponseWriter, r *http.Request) {
	a.captureFetchMu.RLock()
	unlock := sync.OnceFunc(a.captureFetchMu.RUnlock)
	defer unlock()
	hash := mux.Vars(r)["hash"]
	relPath := r.URL.Query().Get("path")
	if relPath == "" {
		fail(w, http.StatusBadRequest, codeRequestInvalid, report.Msg("path parameter required"))
		return
	}

	captureDir := a.captureDirFor(hash)
	if captureDir == "" {
		fail(w, http.StatusServiceUnavailable, codeUnavailable, report.Msg("capture cache not configured on this agent"))
		return
	}
	if _, err := os.Stat(captureDir); os.IsNotExist(err) {
		fail(w, http.StatusNotFound, codeNotFound, report.Msg("capture not found"))
		return
	}

	// Resolve + boundary-check the path, following symlinks so a link
	// committed inside the capture tree can't escape it (nvsnap#92).
	targetFile, err := resolveWithinRoot(captureDir, relPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			fail(w, http.StatusNotFound, codeNotFound, report.Msg("file not found"))
		} else {
			fail(w, http.StatusBadRequest, codeRequestInvalid, report.Msg("invalid path"))
		}
		return
	}

	if a.config.inPrivateDir(targetFile) {
		fail(w, http.StatusNotFound, codeNotFound, report.Msg("file not found"))
		return
	}
	info, err := os.Stat(targetFile)
	if err != nil {
		if os.IsNotExist(err) {
			fail(w, http.StatusNotFound, codeNotFound, report.Msg("file not found"))
		} else {
			failErr(w, http.StatusInternalServerError, err, codeInternal)
		}
		return
	}
	if !info.Mode().IsRegular() {
		fail(w, http.StatusBadRequest, codeRequestInvalid, report.Msg("not a regular file"))
		return
	}

	f, err := os.Open(targetFile)
	if err != nil {
		failErr(w, http.StatusInternalServerError, err, codeInternal)
		return
	}
	defer func() { _ = f.Close() }()
	unlock() // the open file pins its contents for this response
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Content-Length", fmt.Sprintf("%d", info.Size()))
	http.ServeContent(w, r, info.Name(), info.ModTime(), f)
}

// captureDirFor returns <CacheDir>/<hash> when the rootfs-capture cache
// is configured on this agent, or "" if --rootfs-capture is off.
func (a *Agent) captureDirFor(hash string) string {
	cache := a.config.RootfsCapture.CacheDir
	if cache == "" {
		return ""
	}
	return filepath.Join(cache, hash)
}

// retireCaptureHandler only accepts an eviction fenced by the live
// registry. A stale request cannot remove another capture of this hash.
func (a *Agent) retireCaptureHandler(w http.ResponseWriter, r *http.Request) {
	hash := mux.Vars(r)["hash"]
	uid, version := r.Header.Get("X-Nvsnap-Manifest-UID"), r.Header.Get("X-Nvsnap-Manifest-Version")
	if !checkpointstore.IsHash(hash) || uid == "" || version == "" || a.localCaptures == nil || a.kubeClient == nil || a.config.NodeName == "" {
		fail(w, http.StatusBadRequest, codeRequestInvalid, report.Msg("invalid capture retirement request"))
		return
	}
	if !a.captureFetchMu.TryLock() {
		fail(w, http.StatusConflict, codeConflict, report.Msg("capture is busy or the registered generation changed"))
		return
	}
	defer a.captureFetchMu.Unlock()
	ns := a.criuFailedNamespace()
	ctx := r.Context()
	cm, err := a.kubeClient.CoreV1().ConfigMaps(ns).Get(ctx, checkpointstore.CMNameFor(hash), metav1.GetOptions{})
	var m checkpointstore.Manifest
	if err != nil || string(cm.UID) != uid || cm.ResourceVersion != version ||
		cm.Annotations[checkpointstore.CMRetiring] != "true" || cm.Annotations[checkpointstore.CMAnnotationHash] != hash ||
		json.Unmarshal([]byte(cm.Data[checkpointstore.CMDataKey]), &m) != nil || m.Hash != hash ||
		(m.CaptureMethod != "cachedir" && m.CaptureMethod != "rootfs") || !slices.Contains(checkpointstore.CaptureHolders(cm, m), a.config.NodeName) {
		fail(w, http.StatusConflict, codeConflict, report.Msg("capture is busy or the registered generation changed"))
		return
	}
	err = a.withUnusedCapture(ctx, hash, func() error {
		return a.localCaptures.RetireGeneration(ctx, hash, m.CapturedAt)
	})
	if errors.Is(err, errCaptureUsers) {
		fail(w, http.StatusServiceUnavailable, codeUnavailable, report.Msg("cannot verify active capture users"))
		return
	}
	if err != nil {
		fail(w, http.StatusConflict, codeConflict, report.Msg("capture is busy or the registered generation changed"))
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// The server leaves a cleanup record before retiring a generation whose
// holder is offline. A returning agent may still have those bytes, or a
// replacement capture may already occupy the same path.
func (a *Agent) reapDeferredRetirements(ctx context.Context) {
	node := a.config.NodeName
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	records, err := cms.List(ctx, metav1.ListOptions{LabelSelector: checkpointstore.DeferredRetirementSelector(node)})
	if err != nil {
		a.log.WithError(err).Warn("cannot list deferred capture retirements")
		return
	}
	for i := range records.Items {
		cm := &records.Items[i]
		hash, capturedAt, ok := checkpointstore.ParseDeferredRetirement(cm, node)
		if !ok || cm.UID == "" || cm.ResourceVersion == "" {
			continue
		}
		if err := a.retireOfflineCopy(ctx, hash, capturedAt); err != nil {
			a.log.WithError(err).WithField("record", cm.Name).Debug("retrying deferred capture retirement next sweep")
			continue
		}
		pre := &metav1.Preconditions{UID: &cm.UID, ResourceVersion: &cm.ResourceVersion}
		if err := cms.Delete(ctx, cm.Name, metav1.DeleteOptions{Preconditions: pre}); err != nil && !apierrors.IsNotFound(err) {
			a.log.WithError(err).WithField("record", cm.Name).Warn("cannot clear deferred capture retirement")
		}
	}
}

func (a *Agent) retireOfflineCopy(ctx context.Context, hash string, capturedAt time.Time) error {
	if !a.captureFetchMu.TryLock() {
		return errCaptureBusy
	}
	defer a.captureFetchMu.Unlock()
	// The reaper runs for the agent's lifetime. Bound the API reads
	// under captureFetchMu so a stalled API cannot block peer fetches.
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	// A replica import can preserve the source timestamp. Never remove
	// a directory that appeared after we started checking the registry.
	dir := filepath.Join(a.localCaptures.Root(), hash)
	_, statErr := os.Lstat(dir)
	if statErr != nil && !os.IsNotExist(statErr) {
		return statErr
	}
	current, err := a.readPeerCapture(ctx, hash)
	if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	if err == nil && current.manifest.CapturedAt.Equal(capturedAt) {
		// The replica may now be registered on other nodes only.
		holders := checkpointstore.CaptureHolders(current.cm, current.manifest)
		if len(holders) == 0 || slices.Contains(holders, a.config.NodeName) {
			return errCaptureBusy
		}
	}
	if os.IsNotExist(statErr) {
		return nil
	}
	if local, err := readPeerTree(dir); err == nil && local.Hash == hash && local.CapturedAt.After(capturedAt) {
		return nil
	}
	return a.withUnusedCapture(ctx, hash, func() error {
		return a.localCaptures.RetireGeneration(ctx, hash, capturedAt)
	})
}

var (
	errCaptureBusy  = errors.New("capture is busy")
	errCaptureUsers = errors.New("cannot verify active capture users")
)

// The caller holds captureFetchMu exclusively. Keep overlay preparation
// excluded until the old directory has been retired or exchanged.
func (a *Agent) withUnusedCapture(ctx context.Context, hash string, apply func() error) error {
	pods, err := a.kubeClient.CoreV1().Pods("").List(ctx, metav1.ListOptions{FieldSelector: fields.OneTermEqualSelector("spec.nodeName", a.config.NodeName).String()})
	if err != nil {
		return errCaptureUsers
	}
	dir := filepath.Join(a.localCaptures.Root(), hash)
	for i := range pods.Items {
		p := &pods.Items[i]
		// Terminating pods may still have the mount.
		for _, value := range p.Annotations {
			if value == hash {
				return errCaptureBusy
			}
		}
		for j := range p.Spec.Volumes {
			hp := p.Spec.Volumes[j].HostPath
			if hp != nil && underRoot(dir, hp.Path) {
				return errCaptureBusy
			}
		}
	}
	if a.overlay != nil {
		if !a.overlay.mu.TryLock() {
			return errCaptureBusy
		}
		defer a.overlay.mu.Unlock()
		for _, mounts := range a.overlay.mounts {
			for _, mount := range mounts {
				if mount.hash == hash || underRoot(dir, mount.lower) {
					return errCaptureBusy
				}
			}
		}
	}
	// Recovered mounts can predate this agent process and its in-memory table.
	info, err := os.ReadFile("/proc/self/mountinfo")
	if err != nil || strings.Contains(string(info), hash) {
		return errCaptureBusy
	}
	return apply()
}
