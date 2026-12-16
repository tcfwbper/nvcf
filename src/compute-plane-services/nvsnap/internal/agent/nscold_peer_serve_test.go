// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"encoding/json"
	"os"
	"path"
	"path/filepath"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/fsaccess"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// writeNSColdManifest writes a namespace cold capture manifest naming entries.
func writeNSColdManifest(t *testing.T, dir string, version int, entries []fsaccess.Entry) {
	t.Helper()
	b, err := json.Marshal(nsColdManifest{Version: version, Roots: webhook.NSColdSubtrees(), Entries: entries})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, cachedirManifestFile), b, 0o600); err != nil {
		t.Fatal(err)
	}
}

// The peer API serves a namespace cold capture by its own manifest: the
// files it lists in the compile caches, and nothing else.
func TestPeerServesANamespaceColdCaptureByItsOwnManifest(t *testing.T) {
	sub := webhook.NSColdSubtrees()[0]
	in := path.Join(sub, "k.bin")
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
	id := webhook.NSColdCapturePrefix + "served"
	writeNSColdManifest(t, filepath.Join(a.config.CheckpointDir, id), nsColdManifestVersion, []fsaccess.Entry{
		{Path: sub, Type: fsaccess.TypeDir}, {Path: in, Type: fsaccess.TypeFile},
	})
	serves, cachedir := a.cachedirServed(id, true)
	if !cachedir || serves == nil {
		t.Fatalf("cachedirServed = (%v, %v), want a serve set", serves != nil, cachedir)
	}
	if !serves(cachedirManifestFile, false) || !serves(path.Join(webhook.FallbackCaptureTree, in), false) {
		t.Fatal("the manifest or a listed file is not served")
	}
	if serves(path.Join(webhook.FallbackCaptureTree, sub, "unlisted"), false) {
		t.Fatal("a file the manifest does not list is served")
	}
}

// A namespace cold capture naming a path outside the compile caches, or of
// another manifest version, is not served at all.
func TestPeerRefusesAHostileNamespaceColdCapture(t *testing.T) {
	sub := webhook.NSColdSubtrees()[0]
	for name, c := range map[string]struct {
		version int
		entries []fsaccess.Entry
	}{
		"outside": {nsColdManifestVersion, []fsaccess.Entry{{Path: ".ssh/id_rsa", Type: fsaccess.TypeFile}}},
		"escape":  {nsColdManifestVersion, []fsaccess.Entry{{Path: sub + "/../../etc/shadow", Type: fsaccess.TypeFile}}},
		"version": {nsColdManifestVersion + 1, []fsaccess.Entry{{Path: path.Join(sub, "k"), Type: fsaccess.TypeFile}}},
	} {
		t.Run(name, func(t *testing.T) {
			a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
			id := webhook.NSColdCapturePrefix + name
			writeNSColdManifest(t, filepath.Join(a.config.CheckpointDir, id), c.version, c.entries)
			if serves, cachedir := a.cachedirServed(id, true); !cachedir || serves != nil {
				t.Fatalf("cachedirServed = (%v, %v), want refused", serves != nil, cachedir)
			}
		})
	}
}
