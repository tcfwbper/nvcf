// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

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

// S2a guard: every pod-level site of the webhook decides by Unshadowed
// (directly, or through rootfsonly.CachedirVolume, whose own guard holds
// it to Unshadowed).
func TestS2aGuardPodSitesCallUnshadowed(t *testing.T) {
	guardSites(t, []string{
		"electionPatches", // election
		"cachedirMount",   // the decision to add a seed
	}, []string{"Unshadowed", "CachedirVolume"})
}
