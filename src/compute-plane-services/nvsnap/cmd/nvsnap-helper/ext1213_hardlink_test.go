// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// The external review of 63c0ec0e4 (an inherited permission change through
// a hard link). A sibling file on the same filesystem, mode 0600, is hard
// linked into the merge destination; the destination also holds a file
// and a directory of its own from before the seed, one of them at a path
// the seed copies. The helper never changes the mode or owner of an inode
// it did not create in this run: after the merge seed, opened to every
// user or not, the sibling, the destination's own file and its own
// directory keep their modes. What the seed copies is still the seed's.
func TestSeedMergeLeavesInodesItDidNotCreate(t *testing.T) {
	for _, exact := range []bool{false, true} {
		t.Run(fmt.Sprintf("keep-owners=%v", exact), func(t *testing.T) {
			base := t.TempDir()
			sibling := filepath.Join(base, "sibling", "secret")
			writeTree(t, filepath.Join(base, "sibling"), map[string]string{"secret": "secret"})
			dst := filepath.Join(base, "cachedir")
			writeTree(t, dst, map[string]string{"own/mine.txt": "mine", "triton/k.so": "old"})
			if err := os.Link(sibling, filepath.Join(dst, "linked")); err != nil {
				t.Fatal(err)
			}
			// At a path the seed copies over: the seed's file replaces the
			// name, never the sibling's inode.
			if err := os.Link(sibling, filepath.Join(dst, "a.py")); err != nil {
				t.Fatal(err)
			}
			for p, m := range map[string]os.FileMode{sibling: 0o600, filepath.Join(dst, "own/mine.txt"): 0o600,
				filepath.Join(dst, "own"): 0o750, filepath.Join(dst, "triton"): 0o750} {
				if err := os.Chmod(p, m); err != nil {
					t.Fatal(err)
				}
			}
			set := raceSet(t)
			quiet(t, func() { seedMerge(set, dst, "rank 0", ".nvsnap-seeded", exact) })
			for p, want := range map[string]os.FileMode{sibling: 0o600, filepath.Join(dst, "own/mine.txt"): 0o600,
				filepath.Join(dst, "own"): 0o750 | os.ModeDir, filepath.Join(dst, "triton"): 0o750 | os.ModeDir} {
				if fi, err := os.Stat(p); err != nil || fi.Mode() != want {
					t.Errorf("%s: mode %v (%v), want %v: the helper changed an inode it did not create", p, fi.Mode(), err, want)
				}
			}
			if b := readOr(sibling); b != "secret" {
				t.Errorf("the sibling reads %q", b)
			}
			if b := readOr(filepath.Join(dst, "a.py")); b != "a" {
				t.Errorf("the seed's a.py reads %q", b)
			}
			// What the seed made is still opened to every user.
			if fi, err := os.Stat(filepath.Join(dst, "a.py")); !exact && (err != nil || fi.Mode().Perm()&0o444 != 0o444) {
				t.Errorf("the seed's a.py: %v (%v), want readable by every user", fi.Mode(), err)
			}
			if fi, err := os.Stat(filepath.Join(dst, "triton/sub")); !exact && (err != nil || fi.Mode().Perm() != 0o777) {
				t.Errorf("the seed's triton/sub: %v (%v), want 0777", fi.Mode(), err)
			}
			if b := readOr(filepath.Join(dst, "triton/k.so")); b != "kernel" {
				t.Errorf("the seed's triton/k.so reads %q", b)
			}
		})
	}
}

// A generation's tree is made by the seed in this run: it is still given
// its source's mode (--keep-owners) or opened to every user, as before
// the seed changed only inodes it made.
func TestGenSeedTreeIsTheSeedsOwn(t *testing.T) {
	for _, exact := range []bool{false, true} {
		t.Run(fmt.Sprintf("keep-owners=%v", exact), func(t *testing.T) {
			c := newCapture(t, map[string]string{ti + "/a.py": "a"}, nil)
			if err := os.Chmod(c.tree, 0o750); err != nil {
				t.Fatal(err)
			}
			c.mark(t)
			dst := filepath.Join(t.TempDir(), "cachedir")
			o := c.opts(dst)
			o.exact = exact
			var reason string
			quiet(t, func() { _, reason = seedGeneration(o) })
			if reason != "" {
				t.Fatalf("not seeded: %s", reason)
			}
			trees, _ := filepath.Glob(filepath.Join(dst, genRootName, genPrefix+"*", genTree))
			if len(trees) != 1 {
				t.Fatalf("trees %v", trees)
			}
			want := os.FileMode(0o777)
			if exact {
				want = 0o750
			}
			if fi, err := os.Stat(trees[0]); err != nil || fi.Mode().Perm() != want {
				t.Errorf("the tree: %v (%v), want %v", fi.Mode().Perm(), err, want)
			}
		})
	}
}
