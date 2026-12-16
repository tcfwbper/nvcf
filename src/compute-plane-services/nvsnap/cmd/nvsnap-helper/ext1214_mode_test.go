// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/sys/unix"
)

// A seed opened to every user gives each file it copies its mode through
// the copy's own descriptor: readable by any user (the restoring engine's
// user is not part of the capture's key, and the seed gives the file its
// source's owner), writable only by its owner, executable by all when
// executable by someone; a file only its owner may read keeps its mode
// (the caches write theirs readable by all; a tool writes a secret
// owner-only).
func TestSeedOpensEachFileToEveryUser(t *testing.T) {
	modes := map[string][2]os.FileMode{"hf/k.bin": {0o600, 0o600}, "triton/k.so": {0o750, 0o755}, "rw.json": {0o666, 0o644},
		"triton/k.json": {0o644, 0o644}, "triton/x": {0o700, 0o700}}
	t.Run("merge", func(t *testing.T) {
		src, dst := t.TempDir(), filepath.Join(t.TempDir(), "cache")
		writeTree(t, src, map[string]string{"hf/k.bin": "k", "triton/k.so": "kernel", "rw.json": "{}", "triton/k.json": "{}", "triton/x": "x"})
		for p, m := range modes {
			if err := os.Chmod(filepath.Join(src, p), m[0]); err != nil {
				t.Fatal(err)
			}
		}
		quiet(t, func() { seedMerge(src, dst, "rank 0", ".nvsnap-seeded", false) })
		for p, m := range modes {
			if fi, err := os.Stat(filepath.Join(dst, p)); err != nil || fi.Mode().Perm() != m[1] {
				t.Errorf("seeded %s (source %v): %v (%v), want %v", p, m[0], fi.Mode().Perm(), err, m[1])
			}
		}
	})
	t.Run("generation", func(t *testing.T) {
		c := newCapture(t, map[string]string{ti + "/hf/k.bin": "k"}, nil)
		if err := os.Chmod(filepath.Join(c.tree, ti, "hf", "k.bin"), 0o600); err != nil {
			t.Fatal(err)
		}
		dst := t.TempDir()
		quiet(t, func() { seedCmd(c.args(dst)) })
		got, _ := filepath.Glob(filepath.Join(dst, genRootName, genPrefix+"*", genTree, ti, "hf", "k.bin"))
		if len(got) != 1 {
			t.Fatalf("seeded file: %v, want one generation's", got)
		}
		if fi, err := os.Stat(got[0]); err != nil || fi.Mode().Perm() != 0o600 {
			t.Errorf("seeded file (source 0600): %v (%v), want 0600", fi.Mode().Perm(), err)
		}
	})
}

// External review of 6cc251d25 (P2): the seed's file is removed after
// its copy and another file takes its inode number; the seed never
// changes the mode of that unrelated file. Modes are given through the
// descriptor of the copy, never to an entry found by name after it.
func TestSeedLeavesTheModeOfAFileThatReusedTheInodeOfACopy(t *testing.T) {
	defer func(f func(string, int, string)) { atWriterCheck = f }(atWriterCheck)
	src, dst := t.TempDir(), filepath.Join(t.TempDir(), "cache")
	writeTree(t, src, map[string]string{"a.py": "a", "triton/k.so": "kernel", "triton/sub/m.so": "m"})
	var ino uint64
	reused := false
	other := filepath.Join(dst, "other")
	atWriterCheck = func(p string, dir int, entry string) {
		if p != "copy-file-placed" {
			return
		}
		var st unix.Stat_t
		switch entry {
		case "a.py":
			if unix.Fstatat(dir, entry, &st, unix.AT_SYMLINK_NOFOLLOW) == nil {
				ino = st.Ino
			}
		case "m.so": // the last copy: a.py is placed and counted the seed's
			_ = os.Remove(filepath.Join(dst, "a.py"))
			for i := 0; i < 64 && !reused; i++ {
				_ = os.Remove(other)
				if err := os.WriteFile(other, []byte("unrelated"), 0o600); err != nil {
					t.Error(err)
					return
				}
				_ = os.Chmod(other, 0o600)
				reused = unix.Stat(other, &st) == nil && st.Ino == ino
			}
		}
	}
	quiet(t, func() { seedMerge(src, dst, "rank 0", ".nvsnap-seeded", false) })
	if !reused {
		t.Skip("the filesystem gave the removed copy's inode to no new file")
	}
	if fi, err := os.Stat(other); err != nil || fi.Mode().Perm() != 0o600 {
		t.Errorf("the file that reused the copy's inode: %v (%v), want 0600", fi.Mode().Perm(), err)
	}
}
