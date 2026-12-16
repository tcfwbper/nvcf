// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/sys/unix"
)

// Re-sweep of 6ad102c28 (P2-1): each directory the helper makes gets its
// final mode at the mkdirat, never by a reopen of the name after it. A
// sidecar that swaps its own private directory in just after the
// mkdirat keeps its mode. Every make-then-mode site: the consumer path
// (linkConsumer), the seed root (openRoot), a generation's directories
// (mkdirsOpen) and the generation root (openGenRoot).
func TestMadeDirectoryGetsItsModeAtTheMkdir(t *testing.T) {
	for point, run := range map[string]func(t *testing.T, root string) string{
		"consumer-dir": func(t *testing.T, root string) string {
			dfd := openDir(t, root)
			defer func() { _ = unix.Close(dfd) }()
			_ = linkConsumer(dfd, "x/y")
			return "x"
		},
		"root-dir": func(t *testing.T, root string) string {
			if fd, err := openRoot(filepath.Join(root, "seedroot"), true); err == nil {
				_ = unix.Close(fd)
			}
			return "seedroot"
		},
		"gen-dir": func(t *testing.T, root string) string {
			b := &beneath{fd: openDir(t, root)}
			defer b.close()
			_ = mkdirsOpen(b, "d")
			return "d"
		},
		"gen-root": func(t *testing.T, root string) string {
			dfd := openDir(t, root)
			defer func() { _ = unix.Close(dfd) }()
			if fd, err := openGenRoot(dfd); err == nil {
				_ = unix.Close(fd)
			}
			return genRootName
		},
	} {
		t.Run(point, func(t *testing.T) {
			defer func(f func(string, int, string)) { atWriterCheck = f }(atWriterCheck)
			root := t.TempDir()
			side := filepath.Join(t.TempDir(), "sidecar-private")
			swapped := false
			atWriterCheck = func(p string, dir int, name string) {
				if p != point || swapped {
					return
				}
				swapped = true
				// The sidecar moves the new directory away and puts its own there.
				_ = unix.Renameat(dir, name, dir, name+".moved")
				if err := os.Mkdir(side, 0o700); err != nil {
					t.Error(err)
				}
				_ = os.Chmod(side, 0o700)
				_ = os.WriteFile(filepath.Join(side, "key"), []byte("k"), 0o600)
				if err := unix.Renameat(unix.AT_FDCWD, side, dir, name); err != nil {
					t.Error(err)
				}
			}
			at := filepath.Join(root, run(t, root))
			if !swapped {
				t.Fatal("the swap never ran")
			}
			if fi, err := os.Stat(at); err != nil || fi.Mode().Perm() != 0o700 {
				t.Errorf("the sidecar's directory: %v (%v), want 0700", fi.Mode().Perm(), err)
			}
		})
	}
}

func openDir(t *testing.T, p string) int {
	t.Helper()
	fd, err := unix.Open(p, unix.O_RDONLY|unix.O_DIRECTORY, 0)
	if err != nil {
		t.Fatal(err)
	}
	return fd
}
