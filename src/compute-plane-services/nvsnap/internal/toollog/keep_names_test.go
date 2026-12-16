// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package toollog

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
)

// dirFiles is name -> content of the regular files in dir.
func dirFiles(t *testing.T, dir string) map[string]string {
	t.Helper()
	out := map[string]string{}
	ents, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range ents {
		b, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			t.Fatal(err)
		}
		out[e.Name()] = string(b)
	}
	return out
}

// A run kept twice, and two files whose names flatten to one, keep every
// file under a name of its own; a file kept again with the same content
// is the one already there, not a second copy. Nothing is dropped
// silently: what could not be kept is counted.
func TestKeepFailed_NeverDropsForAName(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(Configure(root, "n0"))
	isLog := func(n string) bool { return strings.HasSuffix(n, ".log") }
	write := func(dir, rel, body string) {
		p := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	first, second := t.TempDir(), t.TempDir()
	write(first, "dump.log", "first")
	write(second, "dump.log", "second")
	write(second, "a/b.log", "nested")
	write(second, "a_b.log", "flat")
	for _, src := range []string{first, second, second} {
		if kept, missed := KeepFailed("ckpt-1", src, isLog); len(kept) == 0 || missed != 0 {
			t.Fatalf("%s: kept %v, missed %d", src, kept, missed)
		}
	}
	got := dirFiles(t, filepath.Join(root, FailedDir, "ckpt-1"))
	var bodies []string
	for _, b := range got {
		bodies = append(bodies, b)
	}
	slices.Sort(bodies)
	if want := []string{"first", "flat", "nested", "second"}; !slices.Equal(bodies, want) {
		t.Errorf("kept %v, want one file each of %v", got, want)
	}
}

// KeepFile run again over a copy it made (an interrupted move) returns
// that copy; over a different file of that name, a new name.
func TestKeepFile_RerunFindsItsCopy(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(Configure(root, "n0"))
	src := filepath.Join(t.TempDir(), "dump.log")
	if err := os.WriteFile(src, []byte("CANARY"), 0o644); err != nil {
		t.Fatal(err)
	}
	a, err := KeepFile("run", "dump.log", src)
	if err != nil {
		t.Fatal(err)
	}
	b, err := KeepFile("run", "dump.log", src)
	if err != nil || b != a {
		t.Fatalf("rerun kept %s, %v; want %s", b, err, a)
	}
	if err := os.WriteFile(src, []byte("OTHER"), 0o644); err != nil {
		t.Fatal(err)
	}
	if c, err := KeepFile("run", "dump.log", src); err != nil || c == a {
		t.Fatalf("other content kept at %s, %v", c, err)
	}
	if n := len(dirFiles(t, filepath.Dir(a))); n != 2 {
		t.Errorf("%d files, want 2", n)
	}
	for _, bad := range []string{"", ".", "..", "a/b"} {
		if _, err := KeepFile("run", bad, src); err == nil {
			t.Errorf("name %q accepted", bad)
		}
	}
}

// SecureDir makes an existing open directory 0700 and refuses a symlink.
func TestSecureDir(t *testing.T) {
	old := syscall.Umask(0o022)
	defer syscall.Umask(old)
	dir := filepath.Join(t.TempDir(), "jobs")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := SecureDir(dir); err != nil {
		t.Fatal(err)
	}
	if fi, err := os.Stat(dir); err != nil || fi.Mode().Perm() != 0o700 {
		t.Fatalf("mode %v, %v: want 0700", fi.Mode(), err)
	}
	missing := filepath.Join(t.TempDir(), "a", "b")
	if err := SecureDir(missing); err != nil {
		t.Fatal(err)
	}
	if fi, err := os.Stat(missing); err != nil || fi.Mode().Perm() != 0o700 {
		t.Fatalf("made %v, %v: want 0700", fi.Mode(), err)
	}
	link := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(dir, link); err != nil {
		t.Fatal(err)
	}
	if err := SecureDir(link); err == nil {
		t.Error("a symlink was taken as the directory")
	}
	target := filepath.Join(t.TempDir(), "target")
	if err := os.Mkdir(target, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(target, 0o755); err != nil {
		t.Fatal(err)
	}
	slashLink := filepath.Join(t.TempDir(), "slash")
	if err := os.Symlink(target, slashLink); err != nil {
		t.Fatal(err)
	}
	if err := SecureDir(slashLink + "/"); err == nil {
		t.Error("a symlink named with a trailing slash was taken as the directory")
	}
	if fi, err := os.Stat(target); err != nil || fi.Mode().Perm() != 0o755 {
		t.Errorf("the symlink's target was changed: %v %v", fi.Mode(), err)
	}
}

// KeepFailed counts every file it could not keep: with no tool log, with
// a tool log it cannot make its run directory in, and an entry it cannot
// read.
func TestKeepFailed_CountsEveryMiss(t *testing.T) {
	src := t.TempDir()
	for _, n := range []string{"dump.log", "restore.log", "sub/x.log"} {
		if err := os.MkdirAll(filepath.Dir(filepath.Join(src, n)), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(src, n), []byte(n), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	isLog := func(n string) bool { return strings.HasSuffix(n, ".log") }
	if kept, missed := KeepFailed("run", src, isLog); len(kept) != 0 || missed != 3 {
		t.Errorf("no tool log: kept %d, missed %d, want 0 and 3", len(kept), missed)
	}
	notDir := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(notDir, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	restore := Configure(notDir, "n0")
	if kept, missed := KeepFailed("run", src, isLog); len(kept) != 0 || missed != 3 {
		t.Errorf("a tool log it cannot write: kept %d, missed %d, want 0 and 3", len(kept), missed)
	}
	restore()
	t.Cleanup(Configure(t.TempDir(), "n0"))
	if os.Geteuid() != 0 {
		if err := os.Chmod(filepath.Join(src, "sub"), 0o000); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Chmod(filepath.Join(src, "sub"), 0o700) })
		if kept, missed := KeepFailed("run", src, isLog); len(kept) != 2 || missed != 1 {
			t.Errorf("an unreadable directory: kept %d, missed %d, want 2 and 1", len(kept), missed)
		}
	}
}

// The per-run bound holds for the run directory, across KeepFailed calls
// and KeepFile; a rerun still finds its own copy in a full run.
func TestKeepFailed_RunBoundAcrossCalls(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(Configure(root, "n0"))
	batch := func(prefix string, n int) string {
		d := t.TempDir()
		for i := range n {
			if err := os.WriteFile(filepath.Join(d, fmt.Sprintf("%s%02d.log", prefix, i)), []byte(prefix+strconv.Itoa(i)), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		return d
	}
	all := func(string) bool { return true }
	a := batch("a", 20)
	if kept, missed := KeepFailed("run", a, all); len(kept) != 20 || missed != 0 {
		t.Fatalf("first call: kept %d, missed %d", len(kept), missed)
	}
	if kept, missed := KeepFailed("run", batch("b", 20), all); len(kept) != keptFiles-20 || missed != 40-keptFiles {
		t.Errorf("second call: kept %d, missed %d, want %d and %d", len(kept), missed, keptFiles-20, 40-keptFiles)
	}
	run := filepath.Join(root, FailedDir, "run")
	if n := countRegular(run); n != keptFiles {
		t.Errorf("the run holds %d files, want %d", n, keptFiles)
	}
	if _, err := KeepFile("run", "c.log", filepath.Join(batch("c", 1), "c00.log")); err == nil {
		t.Error("KeepFile added a file to a full run")
	}
	if p, err := KeepFile("run", "a00.log", filepath.Join(a, "a00.log")); err != nil || p != filepath.Join(run, "a00.log") {
		t.Errorf("a rerun in a full run: %q %v", p, err)
	}
	if n := countRegular(run); n != keptFiles {
		t.Errorf("the run holds %d files, want %d", n, keptFiles)
	}
}

// KeepBytes keeps bytes the agent read as a failed run's file: 0600, in
// the run's directory, bounded, a rerun finding its copy.
func TestKeepBytes(t *testing.T) {
	if _, err := KeepBytes("run", "k.log", []byte("x")); err != ErrNotConfigured {
		t.Fatalf("no tool log: %v", err)
	}
	root := t.TempDir()
	t.Cleanup(Configure(root, "n0"))
	p, err := KeepBytes("run", "kernel.log", []byte("xid 79"))
	if err != nil || p != filepath.Join(root, FailedDir, "run", "kernel.log") {
		t.Fatalf("%q %v", p, err)
	}
	if fi, err := os.Lstat(p); err != nil || fi.Mode().Perm() != 0o600 {
		t.Errorf("mode %v %v", fi.Mode(), err)
	}
	if q, err := KeepBytes("run", "kernel.log", []byte("xid 79")); err != nil || q != p {
		t.Errorf("a rerun: %q %v, want %q", q, err, p)
	}
	big := make([]byte, MaxBytes+100)
	q, err := KeepBytes("run", "big.log", big)
	if fi, serr := os.Stat(q); err != nil || serr != nil || fi.Size() > MaxBytes {
		t.Errorf("a big log kept as %v (%v %v): want at most MaxBytes", fi, err, serr)
	}
	if _, err := KeepBytes("../x", "a", nil); err == nil {
		t.Error("a run that is not a plain name was taken")
	}
}
