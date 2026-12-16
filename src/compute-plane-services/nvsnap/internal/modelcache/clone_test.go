// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package modelcache

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

// Where copy_file_range does not work between the two files, the seed
// falls back to a plain copy and still checks the file.
func TestSeedFallsBackWhenTheKernelCannotCopyRanges(t *testing.T) {
	for _, errno := range []error{unix.EXDEV, unix.ENOSYS, unix.EOPNOTSUPP, unix.EINVAL} {
		calls := 0
		saved := copyRange
		copyRange = func(int, *int64, int, *int64, int, int) (int, error) { calls++; return 0, errno }
		s := &Store{Root: t.TempDir()}
		harvest(t, s, "k1", modelTree(t))
		gen, m, _ := s.Latest("k1")
		dst := t.TempDir()
		err := Seed(gen, m, dst)
		copyRange = saved
		if err != nil || calls == 0 {
			t.Fatalf("%v: seed = %v after %d copy_file_range calls", errno, err, calls)
		}
		if b, _ := os.ReadFile(filepath.Join(dst, "m/weights/w-0001.safetensors")); !bytes.Equal(b, bytes.Repeat([]byte{7}, 3<<20)) {
			t.Fatalf("%v: the fallback wrote other bytes", errno)
		}
	}
}

// Another error from copy_file_range fails the seed (the pod downloads).
func TestSeedFailsOnACopyError(t *testing.T) {
	saved := copyRange
	t.Cleanup(func() { copyRange = saved })
	copyRange = func(int, *int64, int, *int64, int, int) (int, error) { return 0, unix.EIO }
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "k1", modelTree(t))
	gen, m, _ := s.Latest("k1")
	if err := Seed(gen, m, t.TempDir()); !errors.Is(err, unix.EIO) {
		t.Fatalf("seed = %v, want EIO", err)
	}
}

// The seed's wall time on a large sparse shard, against the copy through
// user space it replaces. Writes NVSNAP_SEED_BENCH_GB GiB per copy; off
// unless set.
func TestSeedWallTimeOnALargeSparseShard(t *testing.T) {
	gb, _ := strconv.Atoi(os.Getenv("NVSNAP_SEED_BENCH_GB"))
	if gb <= 0 {
		t.Skip("set NVSNAP_SEED_BENCH_GB to measure")
	}
	root := os.Getenv("NVSNAP_SEED_BENCH_DIR") // the filesystem to measure on
	if root == "" {
		root = t.TempDir()
	}
	dir, err := os.MkdirTemp(root, "seed-bench-")
	must(t, err)
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	src := filepath.Join(dir, "src")
	must(t, os.MkdirAll(filepath.Join(src, "m"), 0o755))
	shard := filepath.Join(src, "m/shard.safetensors")
	f, err := os.Create(shard)
	must(t, err)
	must(t, f.Truncate(int64(gb)<<30))
	_, err = f.WriteAt([]byte("header"), 0) // not all hole
	must(t, err)
	must(t, f.Close())
	s := &Store{Root: filepath.Join(dir, "cache")}
	harvest(t, s, "k1", src)
	gen, m, _ := s.Latest("k1")

	// What a seed did before: read through user space, write, hash.
	old := filepath.Join(dir, "old")
	must(t, os.MkdirAll(old, 0o755))
	start := time.Now()
	in, err := os.Open(filepath.Join(gen, TreeDir, "m/shard.safetensors"))
	must(t, err)
	out, err := os.Create(filepath.Join(old, "shard"))
	must(t, err)
	h := sha256.New()
	_, err = io.Copy(io.MultiWriter(out, h), in)
	must(t, err)
	in.Close()
	must(t, out.Close())
	userCopy := time.Since(start)
	must(t, os.RemoveAll(old))

	dst := filepath.Join(dir, "dst")
	must(t, os.MkdirAll(dst, 0o755))
	start = time.Now()
	must(t, Seed(gen, m, dst))
	seed := time.Since(start)
	var st unix.Stat_t
	must(t, unix.Stat(filepath.Join(dst, "m/shard.safetensors"), &st))
	var fs unix.Statfs_t
	must(t, unix.Statfs(dir, &fs))
	t.Logf("%d GiB sparse shard, filesystem type 0x%x: user-space copy+hash %s; seed (copy_file_range + verify) %s; seeded file allocates %d MiB",
		gb, fs.Type, userCopy.Round(time.Millisecond), seed.Round(time.Millisecond), st.Blocks*512>>20)
}

// An error closing the seeded file fails the seed, as it does for the
// plain copy: the filesystem may report a lost write only then.
func TestCloneCheckedReportsACloseError(t *testing.T) {
	saved := closeFile
	t.Cleanup(func() { closeFile = saved })
	boom := errors.New("close failed")
	closeFile = func(f *os.File) error {
		_ = saved(f)
		return boom
	}
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "k1", modelTree(t))
	gen, m, _ := s.Latest("k1")
	if err := Seed(gen, m, t.TempDir()); !errors.Is(err, boom) {
		t.Fatalf("seed with a failing close: %v, want the close error", err)
	}
}
