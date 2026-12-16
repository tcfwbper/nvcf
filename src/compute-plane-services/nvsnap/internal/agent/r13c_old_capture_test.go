// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// External review of 13c2799fb (P2): a capture written before credential
// files were left out (6ad102c28) may list one, say a compile cache's
// .netrc. Every seed refuses such a generation, so the capture is not
// valid either: it is recaptured instead of staying ready and unusable.
func TestCachedirCaptureListingACredentialFileIsNotValid(t *testing.T) {
	a := bundleAgent(t)
	src := cacheTree(t)
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.writeCachedirCapture(src, src, id, nil); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	if _, err := validCachedirCapture(dir); err != nil {
		t.Fatalf("the capture as written: %v", err)
	}
	// The older capture: the file in its tree and in its manifest.
	plant(t, filepath.Join(dir, webhook.FallbackCaptureTree, "cache", "torchinductor", ".netrc"), hostileToken)
	p := filepath.Join(dir, cachedirManifestFile)
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	var man map[string]any
	if err := json.Unmarshal(raw, &man); err != nil {
		t.Fatal(err)
	}
	man["files"] = append(man["files"].([]any), map[string]any{"path": "cache/torchinductor/.netrc", "size": len(hostileToken)})
	man["bytes"] = man["bytes"].(float64) + float64(len(hostileToken))
	if raw, err = json.Marshal(man); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := validCachedirCapture(dir); err == nil {
		t.Error("a capture listing a credential file is valid; every seed refuses it")
	}
	if cachedirCaptureComplete(dir) {
		t.Error("a capture listing a credential file is taken as complete")
	}
}
