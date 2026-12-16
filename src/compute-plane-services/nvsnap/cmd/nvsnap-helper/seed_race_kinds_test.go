// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"golang.org/x/sys/unix"
)

// moreSwapKinds are the swaps the review of b3fc0b64b added to
// swapKinds: a relative link to the outside file and directory, a
// /proc/self/root link to each, a FIFO and a socket. Each is made at
// at (the entry's real path) by this process, with the outside file and
// directory file and dir.
var moreSwapKinds = map[string]func(at, file, dir string) error{
	"rel-link-file": func(at, file, _ string) error { return relLink(at, file) },
	"rel-link-dir":  func(at, _, dir string) error { return relLink(at, dir) },
	"proc-root-file": func(at, file, _ string) error {
		return replaceWith(at, func() error { return os.Symlink("/proc/self/root"+file, at) })
	},
	"proc-root-dir": func(at, _, dir string) error {
		return replaceWith(at, func() error { return os.Symlink("/proc/self/root"+dir, at) })
	},
	"fifo": func(at, _, _ string) error { return replaceWith(at, func() error { return unix.Mkfifo(at, 0o644) }) },
	// A socket inode, as bind(2) leaves one: mknod needs no address length.
	"socket": func(at, _, _ string) error {
		return replaceWith(at, func() error { return unix.Mknod(at, unix.S_IFSOCK|0o644, 0) })
	},
}

func replaceWith(at string, mk func() error) error {
	if err := os.RemoveAll(at); err != nil {
		return err
	}
	return mk()
}

func relLink(at, to string) error {
	rel, err := filepath.Rel(filepath.Dir(at), to)
	if err != nil {
		return err
	}
	return replaceWith(at, func() error { return os.Symlink(rel, at) })
}

// The race hooks of TestS1RaceAtEveryCheckChangesNothingOutside, with the
// review's further swaps: at every check point of the writer, for every
// seed, nothing outside the root changes, and a seed that claims its
// result has written the same tree. One pair is left out: a FIFO swapped
// in at the merge seed's index, which the test's own read of the index
// would block on (the seed itself creates the index O_EXCL and fails).
func TestS1RaceMoreSwapKindsChangeNothingOutside(t *testing.T) {
	defer func(f func(string, int, string)) { atWriterCheck = f }(atWriterCheck)
	runs := 0
	for _, point := range writerPoints {
		for _, kind := range slices.Sorted(maps.Keys(moreSwapKinds)) {
			for _, name := range []string{"merge exact", "merge open", "generation"} {
				if point == "index" && kind == "fifo" && name == "merge open" {
					continue
				}
				runs++
				t.Run(point+"/"+kind+"/"+name, func(t *testing.T) {
					out := newOutsideState(t)
					dst := filepath.Join(t.TempDir(), "pod", "cachedir")
					fired := false
					atWriterCheck = func(p string, dir int, entry string) {
						if p != point || fired {
							return
						}
						fired = true
						real, err := os.Readlink(fmt.Sprintf("/proc/%d/fd/%d", os.Getpid(), dir))
						if err != nil {
							t.Errorf("readlink: %v", err)
							return
						}
						if err := moreSwapKinds[kind](filepath.Join(real, entry), out.file, out.dir); err != nil {
							t.Errorf("swap %s at %s: %v", kind, entry, err)
						}
					}
					var claimed bool
					var wrong []string
					quiet(t, func() { claimed, wrong = raceScenarios[name](t, dst) })
					atWriterCheck = func(string, int, string) {}
					out.unchanged(t, fmt.Sprintf("swap to %s at %s", kind, point))
					if claimed && len(wrong) > 0 {
						t.Errorf("claims its result, swapped %s at %s (fired %v), but %v", kind, point, fired, wrong)
					}
				})
			}
		}
	}
	t.Logf("%d runs: %d points x %d swaps x %d seeds, less the FIFO at the merge index", runs, len(writerPoints), len(moreSwapKinds), len(raceScenarios))
}

// A copy directory swapped for another empty directory while the copy
// runs is not removed after it: the cleanup removes the directory it
// made, by identity, never whatever now has its name.
func TestS1CopyDirCleanupRemovesOnlyItsOwnDirectory(t *testing.T) {
	root := t.TempDir()
	gfd, err := unix.Open(root, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer unix.Close(gfd)
	var name string
	err = withCopyDir(gfd, func(int) error {
		ents, err := os.ReadDir(root)
		if err != nil || len(ents) != 1 {
			return fmt.Errorf("the copy directory: %v %v", ents, err)
		}
		name = ents[0].Name()
		if err := os.Rename(filepath.Join(root, name), filepath.Join(root, "moved")); err != nil {
			return err
		}
		return os.Mkdir(filepath.Join(root, name), 0o700)
	})
	if err != nil {
		t.Fatal(err)
	}
	if fi, err := os.Lstat(filepath.Join(root, name)); err != nil || !fi.IsDir() {
		t.Fatalf("the directory swapped in for %s was removed: %v", name, err)
	}
	// Without a swap the copy directory is gone after.
	if err := os.RemoveAll(filepath.Join(root, name)); err != nil {
		t.Fatal(err)
	}
	if err := os.RemoveAll(filepath.Join(root, "moved")); err != nil {
		t.Fatal(err)
	}
	if err := withCopyDir(gfd, func(int) error { return nil }); err != nil {
		t.Fatal(err)
	}
	if ents, _ := os.ReadDir(root); len(ents) != 0 {
		t.Fatalf("a copy directory stays after its copy: %v", ents)
	}
}
