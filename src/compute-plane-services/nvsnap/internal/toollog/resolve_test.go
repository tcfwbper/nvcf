// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package toollog

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

// A ".." after a symlink is the kernel's, never lexical: with logs ->
// checkpoints/ck1, <base>/logs/../private is checkpoints/private. SecureDir
// makes that directory, Configure keeps it, and the bounds and the sweep
// watch the files there.
func TestResolve_DotDotAfterASymlink(t *testing.T) {
	base, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(base, "checkpoints", "ck1"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join("checkpoints", "ck1"), filepath.Join(base, "logs")); err != nil {
		t.Fatal(err)
	}
	raw := filepath.Join(base, "logs") + "/../private"
	real := filepath.Join(base, "checkpoints", "private")
	for in, want := range map[string]string{
		raw:                                 real,
		raw + "/":                           real,
		raw + "/not/made":                   filepath.Join(real, "not", "made"),
		filepath.Join(base, "logs") + "/..": filepath.Join(base, "checkpoints"),
		filepath.Join(base, "logs", "x"):    filepath.Join(base, "checkpoints", "ck1", "x"),
	} {
		if got := ResolvePath(in); got != want {
			t.Errorf("ResolvePath(%s) = %s, want %s", in, got, want)
		}
		if got := ResolveDir(in); got != want {
			t.Errorf("ResolveDir(%s) = %s, want %s", in, got, want)
		}
	}
	// The last element stays as written: a symlink there is SecureDir's to
	// refuse, not to follow.
	if got := ResolveDir(filepath.Join(base, "logs")); got != filepath.Join(base, "logs") {
		t.Errorf("ResolveDir followed the last element: %s", got)
	}
	if err := SecureDir(raw); err != nil {
		t.Fatal(err)
	}
	if fi, err := os.Stat(real); err != nil || fi.Mode().Perm() != 0o700 {
		t.Errorf("the kernel's %s: %v %v, want a 0700 directory", real, fi, err)
	}
	if _, err := os.Stat(filepath.Join(base, "private")); err == nil {
		t.Error("the lexical <base>/private was made")
	}
	t.Cleanup(Configure(raw, "n0"))
	if Root() != real {
		t.Errorf("Root %s, want %s", Root(), real)
	}
	ctx := WithRecord(context.Background(), "ck1")
	for range MaxFiles + 76 {
		WriteBytes(ctx, "step", []byte("failed\n"))
	}
	if _, files := keptTree(t, real); files > MaxFiles {
		t.Errorf("%d files in %s: the bounds did not watch it (cap %d)", files, real, MaxFiles)
	}
	if _, files := treeSize(t, filepath.Join(base, "private")); files != 0 {
		t.Errorf("%d files under the lexical <base>/private", files)
	}
}
