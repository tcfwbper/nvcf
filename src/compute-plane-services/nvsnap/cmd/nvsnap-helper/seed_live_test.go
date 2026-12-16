// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

// A merge seed over a file an engine has open and mapped never rewrites it
// in place: the engine keeps its old bytes (no truncation under a mapping,
// so no SIGBUS, and no torn read), and the path holds the new file.
func TestSeedMergeNeverRewritesALiveFileInPlace(t *testing.T) {
	set := t.TempDir()
	writeTree(t, set, map[string]string{"triton/launcher.so": "new"})
	srcTime := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	if err := os.Chtimes(filepath.Join(set, "triton", "launcher.so"), srcTime, srcTime); err != nil {
		t.Fatal(err)
	}
	dst := t.TempDir()
	old := strings.Repeat("A", 8192)
	writeTree(t, dst, map[string]string{"triton/launcher.so": old})
	live := filepath.Join(dst, "triton", "launcher.so")
	f, err := os.Open(live)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	m, err := unix.Mmap(int(f.Fd()), 0, len(old), unix.PROT_READ, unix.MAP_SHARED)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = unix.Munmap(m) }()

	seedMerge(set, dst, "rank 0", ".nvsnap-seeded", false)

	var st unix.Stat_t
	if err := unix.Fstat(int(f.Fd()), &st); err != nil {
		t.Fatal(err)
	}
	if st.Size != int64(len(old)) {
		t.Errorf("the file the engine maps was truncated in place to %d bytes", st.Size)
	}
	buf := make([]byte, 16)
	if n, _ := f.ReadAt(buf, 0); string(buf[:n]) != old[:16] {
		t.Errorf("the engine's open file now reads %q: rewritten in place", buf[:n])
	}
	if got := readOr(live); got != "new" {
		t.Errorf("the path reads %q, not the seed's file", got)
	}
	if fi, err := os.Stat(live); err != nil || !fi.ModTime().Equal(srcTime) {
		t.Errorf("the copy did not keep its source's mtime: %v", err)
	}
	assertNoCopyLeft(t, dst)
}

// assertNoCopyLeft fails when a copy, or a copy directory, of the seed is
// left under dst: in the generation root, or anywhere else.
func assertNoCopyLeft(t *testing.T, dst string) {
	t.Helper()
	ents, _ := os.ReadDir(filepath.Join(dst, genRootName))
	for _, e := range ents {
		if copyDirRE.MatchString(e.Name()) {
			t.Errorf("a copy directory was left: %s", e.Name())
		}
	}
}

// A copy that fails leaves the file at the path as it was and no copy
// behind: over a directory, or when its sync fails. A name near NAME_MAX
// copies (the copy's own name is short).
func TestSeedCopyFailureLeavesTheTarget(t *testing.T) {
	src := t.TempDir()
	writeTree(t, src, map[string]string{"k.bin": "new"})
	dst := t.TempDir()
	// A directory at the target: the rename over it fails.
	if err := os.MkdirAll(filepath.Join(dst, "k.bin", "x"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := copyTree(src, dst, copyOpts{strict: true}); err == nil {
		t.Error("a copy over a directory did not fail")
	}
	if fi, err := os.Stat(filepath.Join(dst, "k.bin", "x")); err != nil || !fi.IsDir() {
		t.Errorf("the target was changed: %v", err)
	}
	assertNoCopyLeft(t, dst)
	// A copy whose sync fails is not renamed into place.
	plain := t.TempDir()
	if err := os.WriteFile(filepath.Join(plain, "k.bin"), []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	syncCopy = func(int) error { return unix.EIO }
	err := copyTree(src, plain, copyOpts{strict: true})
	syncCopy = unix.Fsync
	if err == nil {
		t.Error("a copy whose sync failed did not fail")
	}
	if got := readOr(filepath.Join(plain, "k.bin")); got != "old" {
		t.Errorf("an unsynced copy was renamed into place: %q", got)
	}
	assertNoCopyLeft(t, plain)
	long := strings.Repeat("n", 250)
	lsrc, ldst := t.TempDir(), t.TempDir()
	writeTree(t, lsrc, map[string]string{long: "long"})
	if err := copyTree(lsrc, ldst, copyOpts{strict: true}); err != nil || readOr(filepath.Join(ldst, long)) != "long" {
		t.Errorf("a 250-byte name did not copy: %v", err)
	}
}

// The merge seed reports the files it copied, not every file the
// cachedir held before it.
func TestSeedMergeCountsTheFilesItCopied(t *testing.T) {
	set := t.TempDir()
	writeTree(t, set, map[string]string{"a/1": "1", "a/2": "2"})
	dst := t.TempDir()
	writeTree(t, dst, map[string]string{"own/x": "x", "own/y": "y", "own/z": "z"})
	if n := seedMerge(set, dst, "rank 0", ".nvsnap-seeded", false); n != 2 {
		t.Errorf("seeded %d files, want the 2 copied", n)
	}
	if n := seedMerge("", dst, "rank 0", ".nvsnap-seeded", false); n != 0 {
		t.Errorf("seeded %d files with no set, want 0", n)
	}
}

// A FIFO planted as a generation's source record is neither waited on nor
// trusted: the seed finishes and makes a new generation.
func TestGenSeedNeverWaitsOnAFIFOSource(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "v1"}, nil)
	dst := t.TempDir()
	seedCmd(c.args(dst))
	first := current(t, dst)
	if first == "" {
		t.Fatal("not seeded")
	}
	src := filepath.Join(dst, genRootName, first, genSource)
	if err := os.Remove(src); err != nil {
		t.Fatal(err)
	}
	if err := unix.Mkfifo(src, 0o644); err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() { seedCmd(c.args(dst)); close(done) }()
	select {
	case <-done:
	case <-time.After(20 * time.Second):
		// Unblock the open so the goroutine can end.
		if w, err := os.OpenFile(src, os.O_WRONLY|unix.O_NONBLOCK, 0); err == nil {
			_ = w.Close()
		}
		t.Fatal("the seed waited on a FIFO source record")
	}
	if cur := current(t, dst); cur == "" || cur == first {
		t.Errorf("a FIFO source record was trusted: current %q (was %q)", cur, first)
	}
}

// The capture's manifest is read only as a regular file: a FIFO is not
// waited on and a link is not read through.
func TestSeedReadCappedRefusesAFIFOAndALink(t *testing.T) {
	dir := t.TempDir()
	fifo := filepath.Join(dir, "fifo")
	if err := unix.Mkfifo(fifo, 0o644); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { _, err := readCapped(fifo, 4096); done <- err }()
	select {
	case err := <-done:
		if err == nil {
			t.Error("a FIFO was read")
		}
	case <-time.After(20 * time.Second):
		if w, err := os.OpenFile(fifo, os.O_WRONLY|unix.O_NONBLOCK, 0); err == nil {
			_ = w.Close()
		}
		t.Fatal("readCapped waited on a FIFO")
	}
	regular := filepath.Join(dir, "regular")
	if err := os.WriteFile(regular, []byte("m"), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "link")
	if err := os.Symlink(regular, link); err != nil {
		t.Fatal(err)
	}
	if b, err := readCapped(link, 4096); err == nil {
		t.Errorf("a link was read through: %q", b)
	}
}

// A copy directory a killed seed left is removed by the next seed. A file
// a seed installed keeps whatever its name: no installed name is taken for
// a copy (copies live only in the helper's own directory), so a later seed
// whose source omits it leaves it, and lists it.
func TestSeedMergeRemovesCopiesAKilledSeedLeftAndKeepsSeededFiles(t *testing.T) {
	first, second := t.TempDir(), t.TempDir()
	named := []string{".nvsnap-copy-0123456789abcdef", "triton/.nvsnap-copy-0123456789abcdef", "triton/copy-0123456789abcdef"}
	files := map[string]string{"triton/k.bin": "k"}
	for _, n := range named {
		files[n] = "seeded"
	}
	writeTree(t, first, files)
	writeTree(t, second, map[string]string{"triton/k.bin": "k2"})
	dst := t.TempDir()
	if n := seedMerge(first, dst, "rank 0", ".nvsnap-seeded", false); n != len(files) {
		t.Fatalf("first seed copied %d of %d", n, len(files))
	}
	left := filepath.Join(dst, genRootName, "copy-00000000000000aa")
	writeTree(t, left, map[string]string{"f1": "partial"})
	seedMerge(second, dst, "rank 0", ".nvsnap-seeded", false)
	if _, err := os.Lstat(left); err == nil {
		t.Error("a killed seed's copy directory was left")
	}
	idx := readOr(filepath.Join(dst, ".nvsnap-seeded"))
	for _, n := range named {
		if got := readOr(filepath.Join(dst, n)); got != "seeded" {
			t.Errorf("the seeded file %s was removed or changed: %q", n, got)
		}
		if !strings.Contains(idx, n+"\n") {
			t.Errorf("the index lacks the seeded file %s:\n%s", n, idx)
		}
	}
	if strings.Contains(idx, "copy-00000000000000aa") || strings.Contains(idx, genRootName) {
		t.Errorf("the index lists the helper's own:\n%s", idx)
	}
	assertNoCopyLeft(t, dst)
}

// A copy that fails is not counted as seeded.
func TestSeedMergeCountsOnlyTheFilesItCopied(t *testing.T) {
	set := t.TempDir()
	writeTree(t, set, map[string]string{"a/1": "1", "a/2": "2"})
	dst := t.TempDir()
	// The app left a directory where the set has a file: that copy fails.
	if err := os.MkdirAll(filepath.Join(dst, "a", "2", "inner"), 0o755); err != nil {
		t.Fatal(err)
	}
	n := seedMerge(set, dst, "rank 0", ".nvsnap-seeded", false)
	if _, err := os.Stat(filepath.Join(dst, "a", "2", "inner")); err != nil {
		t.Fatalf("the app's directory was replaced: %v", err)
	}
	if n != 1 {
		t.Errorf("seedMerge reports %d files seeded; only 1 was copied", n)
	}
}

// A link at the target is replaced, never written through.
func TestSeedCopyReplacesALinkAtTheTarget(t *testing.T) {
	src, dst, outside := t.TempDir(), t.TempDir(), t.TempDir()
	writeTree(t, src, map[string]string{"f": "new"})
	writeTree(t, outside, map[string]string{"victim": "keep"})
	if err := os.Symlink(filepath.Join(outside, "victim"), filepath.Join(dst, "f")); err != nil {
		t.Fatal(err)
	}
	if err := copyTree(src, dst, copyOpts{strict: true}); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(filepath.Join(outside, "victim")); string(b) != "keep" {
		t.Errorf("written through the link: %q", b)
	}
	if fi, err := os.Lstat(filepath.Join(dst, "f")); err != nil || fi.Mode()&os.ModeSymlink != 0 {
		t.Errorf("the link is still at the target: %v", err)
	}
}
