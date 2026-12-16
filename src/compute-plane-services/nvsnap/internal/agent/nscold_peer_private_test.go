// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"testing"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/fsaccess"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// Pass-17 review, finding 6 (#4140's "peer access to a 0600 file"): the
// peer API serves of a namespace cold capture only what its manifest
// lists. A private (0600) file in the capture's tree that the manifest
// does not list is never served: not by its own path, not through a path
// that climbs, and not through a listed path that is a link to it.
func TestPeerNeverServesAnUnlistedPrivateFile(t *testing.T) {
	sub := webhook.NSColdSubtrees()[0]
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}, log: logrus.New()}
	id := webhook.NSColdCapturePrefix + "private"
	dir := filepath.Join(a.config.CheckpointDir, id)
	listed, linked := path.Join(sub, "k.bin"), path.Join(sub, "link.bin")
	writeNSColdManifest(t, dir, nsColdManifestVersion, []fsaccess.Entry{
		{Path: sub, Type: fsaccess.TypeDir}, {Path: listed, Type: fsaccess.TypeFile}, {Path: linked, Type: fsaccess.TypeFile},
	})
	tree := filepath.Join(dir, webhook.FallbackCaptureTree)
	if err := os.MkdirAll(filepath.Join(tree, sub), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tree, listed), []byte("served"), 0o600); err != nil {
		t.Fatal(err)
	}
	// Private and unlisted: nothing a peer may fetch.
	secret := filepath.Join(tree, sub, "secret")
	if err := os.WriteFile(secret, []byte("private"), 0o600); err != nil {
		t.Fatal(err)
	}
	// A listed path that is a link to it.
	if err := os.Symlink("secret", filepath.Join(tree, linked)); err != nil {
		t.Fatal(err)
	}
	gen, err := cachedirGeneration(dir)
	if err != nil {
		t.Fatal(err)
	}
	get := func(rel string) (int, string) {
		r := httptest.NewRequest(http.MethodGet, "/v1/checkpoints/"+id+"/file?generation="+gen+"&path="+url.QueryEscape(rel), http.NoBody)
		r = mux.SetURLVars(r, map[string]string{"id": id})
		w := httptest.NewRecorder()
		a.readCheckpointFileHandler(w, r)
		return w.Code, w.Body.String()
	}
	if code, body := get(path.Join(webhook.FallbackCaptureTree, listed)); code != http.StatusOK || body != "served" {
		t.Fatalf("a listed file: %d %q, want it served", code, body)
	}
	for _, rel := range []string{
		path.Join(webhook.FallbackCaptureTree, sub, "secret"),
		path.Join(webhook.FallbackCaptureTree, sub, "x", "..", "secret"),
		path.Join(webhook.FallbackCaptureTree, linked),
	} {
		if code, body := get(rel); code == http.StatusOK || body == "private" {
			t.Errorf("%s: %d %q: an unlisted private file was served", rel, code, body)
		}
	}
}

// A listed directory that is a link to one the manifest does not list is
// not listed: its private files' names stay on the node.
func TestPeerNeverListsAnUnlistedDirectoryThroughALink(t *testing.T) {
	sub := webhook.NSColdSubtrees()[0]
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}, log: logrus.New()}
	id := webhook.NSColdCapturePrefix + "privdir"
	dir := filepath.Join(a.config.CheckpointDir, id)
	writeNSColdManifest(t, dir, nsColdManifestVersion, []fsaccess.Entry{
		{Path: sub, Type: fsaccess.TypeDir}, {Path: path.Join(sub, "d"), Type: fsaccess.TypeDir}, {Path: path.Join(sub, "d", "k.bin"), Type: fsaccess.TypeFile},
	})
	tree := filepath.Join(dir, webhook.FallbackCaptureTree)
	if err := os.MkdirAll(filepath.Join(tree, sub, "private"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tree, sub, "private", "token"), []byte("private"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("private", filepath.Join(tree, sub, "d")); err != nil {
		t.Fatal(err)
	}
	r := httptest.NewRequest(http.MethodGet, "/v1/checkpoints/"+id+"/files?path="+url.QueryEscape(path.Join(webhook.FallbackCaptureTree, sub, "d")), nil)
	r = mux.SetURLVars(r, map[string]string{"id": id})
	w := httptest.NewRecorder()
	a.listCheckpointFilesHandler(w, r)
	if w.Code == http.StatusOK {
		t.Errorf("listed an unlisted directory through a listed link: %s", w.Body.String())
	}
}
