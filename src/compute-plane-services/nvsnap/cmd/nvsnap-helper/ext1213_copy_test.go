// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The external review of 63c0ec0e4 (cleanup deletes a newer writer's
// file). Right after the merge helper renames a file into place, a sidecar
// atomically replaces it (writes its own file and renames it over the
// name). The helper's check finds another inode at the name; that proves
// the name is not the helper's, so the helper must not unlink it: the
// sidecar's file survives, and an exact copy is not claimed whole.
func TestCopyLeavesAFileReplacedAfterItsRename(t *testing.T) {
	for _, exact := range []bool{true, false} {
		t.Run(fmt.Sprintf("exact=%v", exact), func(t *testing.T) {
			defer func(f func(string, int, string)) { atWriterCheck = f }(atWriterCheck)
			set := raceSet(t)
			dst := filepath.Join(t.TempDir(), "pod", "cachedir")
			fired := ""
			atWriterCheck = func(p string, dir int, entry string) {
				if p != "copy-file-placed" || fired != "" {
					return
				}
				at := fmt.Sprintf("/proc/%d/fd/%d", os.Getpid(), dir)
				side := filepath.Join(at, ".sidecar-"+entry)
				if err := os.WriteFile(side, []byte("sidecar"), 0o600); err != nil {
					t.Fatal(err)
				}
				if err := os.Rename(side, filepath.Join(at, entry)); err != nil {
					t.Fatal(err)
				}
				target, err := os.Readlink(at)
				if err != nil {
					t.Fatal(err)
				}
				fired = filepath.Join(target, entry)
			}
			err := copyTree(set, dst, copyOpts{exact: exact})
			atWriterCheck = func(string, int, string) {}
			if fired == "" {
				t.Fatal("no file was placed")
			}
			if b, rerr := os.ReadFile(fired); rerr != nil || string(b) != "sidecar" {
				t.Errorf("the sidecar's file at %s is gone or changed: %q %v (copy: %v)", fired, b, rerr, err)
			}
			if exact && err == nil { // without exact, a merge copies what it can and fails no file
				t.Errorf("the copy is claimed whole though %s is the sidecar's", fired)
			}
		})
	}
}

// The same through the merge seed opened to every user, with its index:
// the sidecar's file survives, and the index, the files the agent takes
// for the seed's, does not list it.
func TestSeedMergeIndexLeavesOutAFileReplacedAfterItsRename(t *testing.T) {
	defer func(f func(string, int, string)) { atWriterCheck = f }(atWriterCheck)
	set := raceSet(t)
	dst := filepath.Join(t.TempDir(), "pod", "cachedir")
	fired := ""
	atWriterCheck = func(p string, dir int, entry string) {
		if p != "copy-file-placed" || fired != "" || entry != "a.py" {
			return
		}
		at := fmt.Sprintf("/proc/%d/fd/%d", os.Getpid(), dir)
		if err := os.WriteFile(filepath.Join(at, ".sidecar"), []byte("sidecar"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Rename(filepath.Join(at, ".sidecar"), filepath.Join(at, entry)); err != nil {
			t.Fatal(err)
		}
		fired = entry
	}
	quiet(t, func() { seedMerge(set, dst, "race", ".nvsnap-seeded", false) })
	atWriterCheck = func(string, int, string) {}
	if fired == "" {
		t.Fatal("a.py was never placed")
	}
	if b := readOr(filepath.Join(dst, "a.py")); b != "sidecar" {
		t.Errorf("the sidecar's a.py is %q", b)
	}
	index := strings.Split(readOr(filepath.Join(dst, ".nvsnap-seeded")), "\n")
	if slices.Contains(index, "a.py") {
		t.Errorf("the index lists the sidecar's a.py as the seed's: %q", index)
	}
	if !slices.Contains(index, "triton/k.so") {
		t.Errorf("the index lost the seed's own files: %q", index)
	}
}
