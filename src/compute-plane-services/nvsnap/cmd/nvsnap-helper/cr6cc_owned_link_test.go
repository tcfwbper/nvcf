// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// A captured link from one compile cache into another (Triton's into
// TorchInductor's) is seeded as the consumer path it names. When that
// consumer is the engine's own (a cold start's directory, not seeded),
// the link reads what the engine has at that path, as the engine's own
// link would: never the generation's copy, which the engine does not
// read. A file the engine has not made there is not read at all.
func TestGenSeedLinkIntoAnOwnedCacheReadsTheEnginesFile(t *testing.T) {
	live := t.TempDir()
	writeTree(t, live, map[string]string{ti + "/a/k.so": "captured"})
	if err := os.MkdirAll(filepath.Join(live, "cache/.triton/cache/x"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("../../../torchinductor/a/k.so", filepath.Join(live, "cache/.triton/cache/x/t.so")); err != nil {
		t.Fatal(err)
	}
	c := captureLive(t, live)
	for name, engine := range map[string]map[string]string{
		"the file differs":   {ti + "/a/k.so": "the engine's"},
		"the file is absent": {ti + "/other": "the engine's"},
	} {
		t.Run(name, func(t *testing.T) {
			dst := t.TempDir()
			writeTree(t, dst, engine)
			seedCmd(c.args(dst))
			if current(t, dst) == "" {
				t.Fatal("not seeded: the Triton cache is free")
			}
			via, own := filepath.Join(dst, "cache/.triton/cache/x/t.so"), filepath.Join(dst, ti, "a/k.so")
			got, rerr := os.ReadFile(via)
			eng, eerr := os.ReadFile(own)
			if string(got) != string(eng) || (rerr == nil) != (eerr == nil) {
				t.Errorf("through the link %q (%v); the engine's own path %q (%v)", got, rerr, eng, eerr)
			}
			if string(got) == "captured" {
				t.Error("the link reads the generation's copy, which the engine does not read")
			}
			if eerr != nil && !errors.Is(rerr, os.ErrNotExist) {
				t.Errorf("a file the engine has not made is read: %v", rerr)
			}
		})
	}
}
