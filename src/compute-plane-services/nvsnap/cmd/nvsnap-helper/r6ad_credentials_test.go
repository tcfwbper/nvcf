// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"io/fs"
	"os"
	"path/filepath"
	"testing"
)

// Re-sweep of 6ad102c28 (P1-1): a capture taken before credential files
// were left out may hold one. No seed installs it where a follower can
// read it: a merge seed leaves it out, and a generation whose manifest
// lists one is refused (its tree lacks the file).
func TestSeedNeverInstallsACredentialFile(t *testing.T) {
	creds := []string{"model/token", "cache/.netrc", ".git-credentials", ".docker/config.json", ".aws/credentials", "cache/torchinductor/.ssh/id_ed25519", "model/home/.config/gh/hosts.yml"}
	readable := func(t *testing.T, dst string) map[string]bool {
		t.Helper()
		got := map[string]bool{}
		_ = filepath.WalkDir(dst, func(p string, d fs.DirEntry, err error) error {
			if err == nil && !d.IsDir() {
				got[d.Name()] = true
				if b, rerr := os.ReadFile(p); rerr == nil && string(b) == "SECRET" {
					t.Errorf("a follower reads the credential at %s", p)
				}
			}
			return nil
		})
		return got
	}
	for _, exact := range []bool{false, true} {
		t.Run(map[bool]string{false: "merge", true: "merge-keep-owners"}[exact], func(t *testing.T) {
			src, dst := t.TempDir(), filepath.Join(t.TempDir(), "cache")
			files := map[string]string{"cache/torchinductor/k.py": "code"}
			for _, c := range creds {
				files[c] = "SECRET"
			}
			writeTree(t, src, files)
			quiet(t, func() { seedMerge(src, dst, "rank 0", ".nvsnap-seeded", exact) })
			if !readable(t, dst)["k.py"] {
				t.Error("the compile cache was not seeded")
			}
		})
	}
	for _, rel := range []string{"/.netrc", "/.kube/config"} {
		t.Run("generation"+rel, func(t *testing.T) {
			c := newCapture(t, map[string]string{ti + "/k.py": "code", ti + rel: "SECRET"}, nil)
			dst := t.TempDir()
			quiet(t, func() { seedCmd(c.args(dst)) })
			readable(t, dst)
			if got, _ := filepath.Glob(filepath.Join(dst, genRootName, genPrefix+"*", genTree)); len(got) != 0 {
				t.Errorf("a generation holding a credential file was published: %v", got)
			}
		})
	}
}
