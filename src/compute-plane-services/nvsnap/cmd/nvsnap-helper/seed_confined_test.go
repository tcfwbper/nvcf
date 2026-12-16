// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"golang.org/x/sys/unix"
)

// outsideSentinel is a file outside every seed's destination, 0600, whose
// mode and bytes a seed must never change.
func outsideSentinel(t *testing.T) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "sentinel")
	if err := os.WriteFile(p, []byte("precious"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(p, 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func assertSentinel(t *testing.T, p string) {
	t.Helper()
	fi, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o600 || readOr(p) != "precious" {
		t.Errorf("the outside file was changed: mode %o, %q", fi.Mode().Perm(), readOr(p))
	}
}

// A writer that swaps the seed's copy for a link to an outside file before
// the rename changes nothing outside: owner, mode and times were given
// through the copy's descriptor, and the copy fails (reported with
// --keep-owners). What is at the name is the writer's, left as it is: the
// helper cannot prove at an unlink that a name is its own, so it never
// unlinks one (the external review of 63c0ec0e4), and a writer that can
// swap the helper's copy directory can write the cachedir itself.
func TestSeedMergeKeepOwnersSwappedCopyChangesNothingOutside(t *testing.T) {
	sentinel := outsideSentinel(t)
	set := t.TempDir()
	writeTree(t, set, map[string]string{"triton/k.so": "kernel"})
	if err := os.Chmod(filepath.Join(set, "triton", "k.so"), 0o755); err != nil {
		t.Fatal(err)
	}
	dst := t.TempDir()
	defer func(f func(string, int, string)) { atWriterCheck = f }(atWriterCheck)
	atWriterCheck = func(point string, tmp int, name string) {
		if point != "copy-file-temp" {
			return
		}
		_ = unix.Unlinkat(tmp, name, 0)
		if err := unix.Symlinkat(sentinel, tmp, name); err != nil {
			t.Error(err)
		}
	}
	if err := copyTree(set, dst, copyOpts{exact: true}); err == nil {
		t.Error("a copy swapped before its rename was reported copied")
	}
	assertSentinel(t, sentinel)
	if l, err := os.Readlink(filepath.Join(dst, "triton", "k.so")); err == nil && l != sentinel {
		t.Errorf("the name holds a link the writer did not make: %q", l)
	} else if err != nil && !errors.Is(err, fs.ErrNotExist) {
		if b := readOr(filepath.Join(dst, "triton", "k.so")); b != "kernel" {
			t.Errorf("the name holds neither the copy nor the writer's link: %q (%v)", b, err)
		}
	}
	assertNoCopyLeft(t, dst)
}

// The same, raced as a real writer would: a goroutine replaces every copy
// it sees, in the helper's copy directory or (as an earlier helper wrote
// them) beside its target, with a link to an outside file, while a merge
// seed with --keep-owners runs. The outside file's mode never changes, and
// every name holds the seed's file or the writer's link, never anything
// the helper changed.
func TestSeedMergeKeepOwnersRacingWriterChangesNothingOutside(t *testing.T) {
	for round := range 5 {
		sentinel := outsideSentinel(t)
		set := t.TempDir()
		files := map[string]string{}
		for i := range 40 {
			files[fmt.Sprintf("triton/k%02d.so", i)] = strings.Repeat("x", 256<<10)
		}
		writeTree(t, set, files)
		for p := range files {
			if err := os.Chmod(filepath.Join(set, p), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		dst := t.TempDir()
		var stop atomic.Bool
		var swaps atomic.Int64
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			for !stop.Load() {
				_ = filepath.WalkDir(dst, func(p string, d fs.DirEntry, err error) error {
					if err != nil || !d.Type().IsRegular() {
						return nil
					}
					inCopyDir := copyDirRE.MatchString(filepath.Base(filepath.Dir(p)))
					if inCopyDir || strings.HasPrefix(d.Name(), ".nvsnap-copy-") {
						if os.Remove(p) == nil && os.Symlink(sentinel, p) == nil {
							swaps.Add(1)
						}
					}
					return nil
				})
			}
		}()
		seedCmd([]string{"--from", set, "--to", dst, "--label", "rank 0", "--keep-owners"})
		stop.Store(true)
		wg.Wait()
		assertSentinel(t, sentinel)
		_ = filepath.WalkDir(dst, func(p string, d fs.DirEntry, err error) error {
			switch {
			case err != nil || d.IsDir() || strings.Contains(p, "/"+genRootName+"/"):
			case d.Type()&fs.ModeSymlink != 0:
				if l, _ := os.Readlink(p); l != sentinel {
					t.Errorf("round %d: %s is a link the writer did not make: %q", round, p, l)
				}
			case d.Type().IsRegular():
				if b := readOr(p); b != strings.Repeat("x", 256<<10) {
					t.Errorf("round %d: %s holds %d bytes that are not the seed's", round, p, len(b))
				}
			}
			return nil
		})
		t.Logf("round %d: %d swaps", round, swaps.Load())
	}
}

// A directory link already in the destination never redirects a copy: the
// file under it is not written, the outside file keeps its bytes and mode,
// and the copy is not counted.
func TestSeedMergeNeverCopiesThroughADirectoryLink(t *testing.T) {
	for _, exact := range []bool{false, true} {
		outside := t.TempDir()
		victim := filepath.Join(outside, "k.so")
		if err := os.WriteFile(victim, []byte("precious"), 0o600); err != nil {
			t.Fatal(err)
		}
		set := t.TempDir()
		writeTree(t, set, map[string]string{"triton/k.so": "kernel", "other/a.py": "a"})
		dst := t.TempDir()
		if err := os.Symlink(outside, filepath.Join(dst, "triton")); err != nil {
			t.Fatal(err)
		}
		n := seedMerge(set, dst, "rank 0", ".nvsnap-seeded", exact)
		assertSentinel(t, victim)
		if ents, _ := os.ReadDir(outside); len(ents) != 1 {
			t.Errorf("exact=%v: something was written outside: %v", exact, ents)
		}
		if n != 1 || readOr(filepath.Join(dst, "other", "a.py")) != "a" {
			t.Errorf("exact=%v: %d copied; want only other/a.py", exact, n)
		}
	}
}

// Opening the tree to every user never follows a link: a link in the
// destination to an outside file leaves that file's mode as it is.
func TestSeedMergeOpensNothingThroughALink(t *testing.T) {
	sentinel := outsideSentinel(t)
	set := t.TempDir()
	writeTree(t, set, map[string]string{"a.py": "a"})
	dst := t.TempDir()
	if err := os.Symlink(sentinel, filepath.Join(dst, "l")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Dir(sentinel), filepath.Join(dst, "d")); err != nil {
		t.Fatal(err)
	}
	seedMerge(set, dst, "rank 0", ".nvsnap-seeded", false)
	assertSentinel(t, sentinel)
	if fi, err := os.Stat(filepath.Dir(sentinel)); err != nil || fi.Mode().Perm() == 0o777 {
		t.Errorf("the outside directory was opened: %v %v", fi.Mode(), err)
	}
}
