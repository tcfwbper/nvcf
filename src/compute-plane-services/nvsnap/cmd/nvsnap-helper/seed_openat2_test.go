// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"errors"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	"golang.org/x/sys/unix"
)

// withOpenat2 makes openat2 fail with errno, as a kernel without it
// (ENOSYS) or a seccomp profile that denies it (ENOSYS or EPERM) does,
// and counts the calls.
func withOpenat2(t *testing.T, errno unix.Errno) *atomic.Int64 {
	t.Helper()
	calls := new(atomic.Int64)
	prev := openat2
	openat2 = func(int, string, *unix.OpenHow) (int, error) {
		calls.Add(1)
		return -1, errno
	}
	openat2Missing.Store(false)
	t.Cleanup(func() {
		openat2 = prev
		openat2Missing.Store(false)
	})
	return calls
}

// Without openat2 a generation seed still copies, links and flips: paths
// are walked one component at a time from the root, no link followed.
// openat2 is tried once.
func TestSeedWithoutOpenat2(t *testing.T) {
	for _, errno := range []unix.Errno{unix.ENOSYS, unix.EPERM} {
		t.Run(errno.Error(), func(t *testing.T) {
			calls := withOpenat2(t, errno)
			t.Run("whole", TestGenSeedKeepsAWholeCapture)
			t.Run("links", TestGenSeedLinksAndFilesFlipTogether)
			t.Run("planted links", TestGenSeedNeverWritesThroughAPlantedLink)
			if n := calls.Load(); n != 1 {
				t.Errorf("openat2 was tried %d times; want once", n)
			}
		})
	}
}

// The walk reaches what is under the root and refuses a link anywhere on
// the way, as openat2 with RESOLVE_NO_SYMLINKS does (ELOOP), and ".."
// as RESOLVE_BENEATH does (EXDEV).
func TestBeneathWalkRefusesLinks(t *testing.T) {
	withOpenat2(t, unix.ENOSYS)
	root := t.TempDir()
	outside := t.TempDir()
	writeTree(t, root, map[string]string{"d/e/f": "in"})
	writeTree(t, outside, map[string]string{"x": "out", "sub/y": "out"})
	for link, target := range map[string]string{
		"out":      outside,
		"outfile":  filepath.Join(outside, "x"),
		"d/in":     "e",
		"d/inf":    "e/f",
		"dangling": "nowhere",
	} {
		if err := os.Symlink(target, filepath.Join(root, link)); err != nil {
			t.Fatal(err)
		}
	}
	b, err := openBeneath(root)
	if err != nil {
		t.Fatal(err)
	}
	defer b.close()
	for _, tc := range []struct {
		rel   string
		flags int
		want  error
	}{
		{".", unix.O_PATH | unix.O_DIRECTORY, nil},
		{"d", unix.O_PATH | unix.O_DIRECTORY, nil},
		{"d/e", unix.O_RDONLY | unix.O_DIRECTORY | unix.O_NOFOLLOW, nil},
		{"d/e/f", unix.O_RDONLY, nil},
		{"d/e/f", unix.O_PATH, nil},
		{"d/missing", unix.O_PATH, unix.ENOENT},
		{"d/missing/x", unix.O_PATH | unix.O_DIRECTORY, unix.ENOENT},
		{"out", unix.O_PATH | unix.O_DIRECTORY, unix.ELOOP},
		{"out", unix.O_PATH, unix.ELOOP},
		{"out/sub", unix.O_PATH | unix.O_DIRECTORY, unix.ELOOP},
		{"out/sub/y", unix.O_RDONLY, unix.ELOOP},
		{"outfile", unix.O_RDONLY, unix.ELOOP},
		{"outfile", unix.O_PATH, unix.ELOOP},
		{"d/in", unix.O_PATH | unix.O_DIRECTORY, unix.ELOOP},
		{"d/in", unix.O_RDONLY | unix.O_DIRECTORY | unix.O_NOFOLLOW, unix.ELOOP},
		{"d/in/f", unix.O_RDONLY, unix.ELOOP},
		{"d/inf", unix.O_PATH, unix.ELOOP},
		{"dangling", unix.O_PATH, unix.ELOOP},
		{"..", unix.O_PATH | unix.O_DIRECTORY, unix.EXDEV},
		{"d/../..", unix.O_PATH | unix.O_DIRECTORY, unix.EXDEV},
	} {
		fd, err := b.open(tc.rel, tc.flags)
		if err == nil {
			_ = unix.Close(fd)
		}
		if tc.want == nil && err != nil || tc.want != nil && !errors.Is(err, tc.want) {
			t.Errorf("open %s (%#x): %v; want %v", tc.rel, tc.flags, err, tc.want)
		}
	}
}
