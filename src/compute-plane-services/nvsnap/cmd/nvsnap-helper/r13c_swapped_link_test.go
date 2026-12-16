// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// External review of 13c2799fb (P2): a sidecar replaces a newly seeded
// link with its own rebuilt module. The helper detects the swap and
// leaves the module out of the seed index, so the agent's delta scan
// captures it. (A swapped directory's subtree is a follow-up.)
func TestSeedIndexLeavesASwappedLink(t *testing.T) {
	for _, point := range []string{"copy-link"} {
		t.Run(point, func(t *testing.T) {
			defer func(f func(string, int, string)) { atWriterCheck = f }(atWriterCheck)
			src, dst := raceSet(t), filepath.Join(t.TempDir(), "cache")
			swapped, rel := false, map[string]string{"copy-link": "triton/l", "copy-dir": "triton/sub/rebuilt.so"}[point]
			atWriterCheck = func(p string, _ int, entry string) {
				if p != point || swapped || (point == "copy-link" && entry != "l") || (point == "copy-dir" && entry != "sub") {
					return
				}
				swapped = true
				at := filepath.Join(dst, filepath.FromSlash(map[string]string{"copy-link": "triton/l", "copy-dir": "triton/sub"}[point]))
				_ = os.RemoveAll(at)
				if point == "copy-dir" {
					_ = os.MkdirAll(at, 0o755)
					at = filepath.Join(at, "rebuilt.so")
				}
				if err := os.WriteFile(at, []byte("sidecar module"), 0o644); err != nil {
					t.Error(err)
				}
			}
			quiet(t, func() { seedMerge(src, dst, "rank 0", ".nvsnap-seeded", false) })
			if !swapped {
				t.Fatal("the swap never ran")
			}
			if idx := strings.Split(readOr(filepath.Join(dst, ".nvsnap-seeded")), "\n"); slices.Contains(idx, rel) {
				t.Errorf("the sidecar's %s is indexed as seeded: %q", rel, idx)
			}
		})
	}
}
