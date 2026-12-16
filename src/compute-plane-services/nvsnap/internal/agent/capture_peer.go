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
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"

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

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]interface{}{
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
