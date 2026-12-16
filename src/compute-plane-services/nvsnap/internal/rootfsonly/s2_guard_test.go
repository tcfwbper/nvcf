// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package rootfsonly

import (
	"embed"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/siteguard"
)

// The package's sources, read by the guard.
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

// S2a guard: every pod-level site of this package decides whether a
// cachedir may be captured by Unshadowed, the one rule of the pod.
func TestS2aGuardPodSitesCallUnshadowed(t *testing.T) {
	guardSites(t, []string{
		"CachedirVolume", // the rule capture and election share
		"buildSources",   // L2 capture of the cachedir
	}, []string{"Unshadowed"})
}
