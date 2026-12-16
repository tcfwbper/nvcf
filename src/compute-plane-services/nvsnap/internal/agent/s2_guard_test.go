// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"embed"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/siteguard"
)

// The package's sources, read by the guards.
//
//go:embed *.go
var guardSources embed.FS

func guardSites(t *testing.T, sites, preds []string) {
	t.Helper()
	files, err := siteguard.Sources(guardSources)
	if err != nil {
		t.Fatal(err)
	}
	missing, err := siteguard.Unreached(files, sites, preds)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range missing {
		t.Error(m)
	}
}

// S2a guard: the agent's capture reads a pod's cachedir only when
// Unshadowed says the engine sees the volume's own tree there.
func TestS2aGuardPodSitesCallUnshadowed(t *testing.T) {
	guardSites(t, []string{"cachedirSource"}, []string{"Unshadowed"})
}

// S2b guard: every artifact-level site of the agent judges a capture by
// CheckManifest, the helper's own check: capture before it is marked
// ready, publish, peer serve and peer receive.
func TestS2bGuardArtifactSitesCallCheckManifest(t *testing.T) {
	guardSites(t, []string{
		"copyCachedirCapture",   // capture, before it is marked ready
		"publishCachedirLocked", // publish
		"cachedirServed",        // peer serve
		"publishHeldCachedir",   // receive: a capture this node holds
		"installStagedCachedir", // receive: a fetched capture
	}, []string{"CheckManifest"})
}
