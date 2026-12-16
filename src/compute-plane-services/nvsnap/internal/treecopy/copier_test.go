/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package treecopy

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	"golang.org/x/sys/unix"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/cachedirlayout"
)

// mustWrite writes a regular file or fails the test.
func mustWriteRegular(t *testing.T, path, body string, mode os.FileMode) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), mode); err != nil {
		t.Fatal(err)
	}
}

// TestTreeCopier_PreservesMtime is the regression guard for the gemma
// SGLang full-kernel-recompile bug (2026-06-19): a plain copy stamps every
// file with copy-time, so ninja (sgl_kernel/tvm-ffi) sees its cached
// outputs as "modified after build" and recompiles the whole cache. The
// copier must preserve mtimes at nanosecond precision.
func TestTreeCopier_PreservesMtime(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	fp := filepath.Join(src, "k", "cuda_0.o")
	mustWriteRegular(t, fp, "obj\n", 0o644)

	// A real build time, well before the copy — sub-second precision so we
	// also catch a copier that truncates to whole seconds.
	want := unix.NsecToTimespec(int64(1_577_000_000)*1_000_000_000 + 123_456_789)
	if err := unix.UtimesNanoAt(unix.AT_FDCWD, fp, []unix.Timespec{want, want}, 0); err != nil {
		t.Fatal(err)
	}

	if _, _, err := NewCopier(nil, nil).Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}

	fi, err := os.Stat(filepath.Join(dst, "k", "cuda_0.o"))
	if err != nil {
		t.Fatal(err)
	}
	got := fi.Sys().(*syscall.Stat_t).Mtim
	if got.Sec != want.Sec || got.Nsec != want.Nsec {
		t.Errorf("dst mtime = %d.%09d, want %d.%09d (mtime not preserved → ninja recompiles)",
			got.Sec, got.Nsec, want.Sec, want.Nsec)
	}
}

func TestTreeCopier_RegularFile(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	mustWriteRegular(t, filepath.Join(src, "a", "b", "f.txt"), "hello\n", 0o644)

	c := NewCopier(nil, nil)
	bytes, files, err := c.Copy(context.Background(), src, dst)
	if err != nil {
		t.Fatal(err)
	}
	if got := mustReadFile(t, filepath.Join(dst, "a", "b", "f.txt")); got != "hello\n" {
		t.Fatalf("contents: %q", got)
	}
	if bytes != 6 {
		t.Errorf("bytes = %d, want 6", bytes)
	}
	// 1 regular + 2 dirs (a, a/b) = 3 entries
	if files != 3 {
		t.Errorf("files = %d, want 3 (1 regular + 2 dirs)", files)
	}
}

func TestTreeCopier_EmptyFile(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	mustWriteRegular(t, filepath.Join(src, "empty"), "", 0o644)
	c := NewCopier(nil, nil)
	bytes, _, err := c.Copy(context.Background(), src, dst)
	if err != nil {
		t.Fatal(err)
	}
	if bytes != 0 {
		t.Errorf("bytes = %d, want 0", bytes)
	}
	if _, err := os.Stat(filepath.Join(dst, "empty")); err != nil {
		t.Fatalf("empty file missing: %v", err)
	}
}

func TestTreeCopier_PreservesFileMode(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	mustWriteRegular(t, filepath.Join(src, "exec"), "#!/bin/sh\n", 0o755)
	mustWriteRegular(t, filepath.Join(src, "ro"), "x", 0o400)
	c := NewCopier(nil, nil)
	if _, _, err := c.Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}
	st, _ := os.Stat(filepath.Join(dst, "exec"))
	if st.Mode().Perm() != 0o755 {
		t.Errorf("exec mode = %o, want 0755", st.Mode().Perm())
	}
	st, _ = os.Stat(filepath.Join(dst, "ro"))
	if st.Mode().Perm() != 0o400 {
		t.Errorf("ro mode = %o, want 0400", st.Mode().Perm())
	}
}

func TestTreeCopier_DirectoryPreservesMode(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	if err := os.MkdirAll(filepath.Join(src, "secret"), 0o700); err != nil {
		t.Fatal(err)
	}
	mustWriteRegular(t, filepath.Join(src, "secret", "f"), "x", 0o600)
	c := NewCopier(nil, nil)
	if _, _, err := c.Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}
	st, _ := os.Stat(filepath.Join(dst, "secret"))
	if st.Mode().Perm() != 0o700 {
		t.Errorf("dir mode = %o, want 0700", st.Mode().Perm())
	}
}

func TestTreeCopier_Symlink_AbsoluteTarget(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	mustWriteRegular(t, filepath.Join(src, "real"), "x", 0o644)
	if err := os.Symlink("/abs/target", filepath.Join(src, "abslink")); err != nil {
		t.Fatal(err)
	}
	c := NewCopier(nil, nil)
	if _, _, err := c.Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}
	target, err := os.Readlink(filepath.Join(dst, "abslink"))
	if err != nil {
		t.Fatal(err)
	}
	if target != "/abs/target" {
		t.Errorf("target = %q, want /abs/target", target)
	}
}

func TestTreeCopier_Symlink_RelativeTarget(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	mustWriteRegular(t, filepath.Join(src, "real"), "x", 0o644)
	if err := os.Symlink("real", filepath.Join(src, "rellink")); err != nil {
		t.Fatal(err)
	}
	c := NewCopier(nil, nil)
	if _, _, err := c.Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}
	target, _ := os.Readlink(filepath.Join(dst, "rellink"))
	if target != "real" {
		t.Errorf("target = %q, want real", target)
	}
}

func TestTreeCopier_Symlink_BrokenTarget(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	if err := os.Symlink("/does/not/exist", filepath.Join(src, "broken")); err != nil {
		t.Fatal(err)
	}
	c := NewCopier(nil, nil)
	if _, _, err := c.Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}
	target, err := os.Readlink(filepath.Join(dst, "broken"))
	if err != nil {
		t.Fatalf("broken symlink not preserved: %v", err)
	}
	if target != "/does/not/exist" {
		t.Errorf("target = %q", target)
	}
}

func TestTreeCopier_HardlinkDeduplicatesByInode(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	a := filepath.Join(src, "a.txt")
	b := filepath.Join(src, "b.txt")
	mustWriteRegular(t, a, "shared-content", 0o644)
	if err := os.Link(a, b); err != nil {
		t.Skipf("hardlink not supported on this fs: %v", err)
	}
	c := NewCopier(nil, nil)
	bytes, _, err := c.Copy(context.Background(), src, dst)
	if err != nil {
		t.Fatal(err)
	}
	// Bytes should be content size ONCE, not twice — second occurrence
	// is hardline.
	if bytes != int64(len("shared-content")) {
		t.Errorf("bytes = %d, want %d (hardlink dedup)", bytes, len("shared-content"))
	}
	// Verify both dst files share an inode.
	statA, _ := os.Stat(filepath.Join(dst, "a.txt"))
	statB, _ := os.Stat(filepath.Join(dst, "b.txt"))
	sysA := statA.Sys().(*syscall.Stat_t)
	sysB := statB.Sys().(*syscall.Stat_t)
	if sysA.Ino != sysB.Ino {
		t.Errorf("expected hardlink (same inode); a=%d b=%d", sysA.Ino, sysB.Ino)
	}
}

func TestTreeCopier_SocketSkipped(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	mustWriteRegular(t, filepath.Join(src, "real"), "x", 0o644)
	l, err := net.Listen("unix", filepath.Join(src, "sock"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = l.Close() }()
	c := NewCopier(nil, nil)
	_, _, err = c.Copy(context.Background(), src, dst)
	if err != nil {
		t.Fatalf("walk errored on socket: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dst, "sock")); !os.IsNotExist(err) {
		t.Errorf("socket should be skipped; got: %v", err)
	}
	// Real file alongside should still copy.
	if _, err := os.Stat(filepath.Join(dst, "real")); err != nil {
		t.Errorf("regular file in same dir as socket missing: %v", err)
	}
}

func TestTreeCopier_FIFOSkipped(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	if err := unix.Mkfifo(filepath.Join(src, "pipe"), 0o644); err != nil {
		t.Skipf("mkfifo not supported: %v", err)
	}
	mustWriteRegular(t, filepath.Join(src, "real"), "x", 0o644)
	c := NewCopier(nil, nil)
	if _, _, err := c.Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dst, "pipe")); !os.IsNotExist(err) {
		t.Errorf("FIFO should be skipped; got: %v", err)
	}
}

func TestTreeCopier_DeviceFileSkipped(t *testing.T) {
	// Creating a char device requires CAP_MKNOD (typically root). Skip
	// the test gracefully on non-root environments.
	src, dst := t.TempDir(), t.TempDir()
	devPath := filepath.Join(src, "whiteout")
	// dev=0 (overlayfs whiteout convention)
	if err := unix.Mknod(devPath, syscall.S_IFCHR|0o600, 0); err != nil {
		t.Skipf("mknod not supported (need CAP_MKNOD): %v", err)
	}
	mustWriteRegular(t, filepath.Join(src, "real"), "x", 0o644)
	c := NewCopier(nil, nil)
	if _, _, err := c.Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dst, "whiteout")); !os.IsNotExist(err) {
		t.Errorf("device file (whiteout) should be skipped; got: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dst, "real")); err != nil {
		t.Errorf("regular file alongside whiteout missing: %v", err)
	}
}

func TestTreeCopier_ExcludeExactPath(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	mustWriteRegular(t, filepath.Join(src, "etc", "hostname"), "container1", 0o644)
	mustWriteRegular(t, filepath.Join(src, "etc", "hosts"), "127.0.0.1", 0o644)
	c := NewCopier([]string{"/etc/hostname"}, nil)
	if _, _, err := c.Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dst, "etc", "hostname")); !os.IsNotExist(err) {
		t.Errorf("excluded file should be missing")
	}
	if _, err := os.Stat(filepath.Join(dst, "etc", "hosts")); err != nil {
		t.Errorf("non-excluded sibling should be present: %v", err)
	}
}

func TestTreeCopier_ExcludeSubtree(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	mustWriteRegular(t, filepath.Join(src, "run", "vllm", "sock"), "x", 0o644)
	mustWriteRegular(t, filepath.Join(src, "run", "vllm", "log"), "x", 0o644)
	mustWriteRegular(t, filepath.Join(src, "tmp", "f"), "x", 0o644)
	c := NewCopier([]string{"/run"}, nil)
	if _, _, err := c.Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dst, "run")); !os.IsNotExist(err) {
		t.Errorf("excluded dir subtree should be missing")
	}
	if _, err := os.Stat(filepath.Join(dst, "tmp", "f")); err != nil {
		t.Errorf("unexcluded subtree should be present: %v", err)
	}
}

func TestTreeCopier_ENOENTMidWalkTolerated(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	// Build a tree where one dir has many files; we'll remove one of them
	// before the walker reaches it, simulating a live source pod.
	for i := range 50 {
		p := filepath.Join(src, "many", "f"+string(rune('a'+(i%26))))
		mustWriteRegular(t, p, "x", 0o644)
	}
	mustWriteRegular(t, filepath.Join(src, "real.txt"), "preserved", 0o644)
	// Remove "many" entirely between Lstat-ing the root and the walker
	// reaching it. We approximate by deleting it before Copy starts.
	if err := os.RemoveAll(filepath.Join(src, "many")); err != nil {
		t.Fatal(err)
	}
	c := NewCopier(nil, nil)
	_, _, err := c.Copy(context.Background(), src, dst)
	if err != nil {
		t.Fatalf("Copy errored on transient ENOENT: %v", err)
	}
	if got := mustReadFile(t, filepath.Join(dst, "real.txt")); got != "preserved" {
		t.Errorf("real.txt: %q", got)
	}
}

func TestTreeCopier_TrustedOverlayXattrsDropped(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	p := filepath.Join(src, "f")
	mustWriteRegular(t, p, "x", 0o644)

	// Try to set trusted.overlay.* xattr (requires CAP_SYS_ADMIN, root).
	if err := unix.Setxattr(p, "trusted.overlay.opaque", []byte("y"), 0); err != nil {
		t.Skipf("trusted.* xattr not settable here (need CAP_SYS_ADMIN): %v", err)
	}
	// And set a user.* xattr that SHOULD be preserved.
	if err := unix.Setxattr(p, "user.preserved", []byte("yes"), 0); err != nil {
		t.Skipf("user.* xattr not supported on this fs: %v", err)
	}

	c := NewCopier(nil, nil)
	if _, _, err := c.Copy(context.Background(), src, dst); err != nil {
		t.Fatal(err)
	}
	dstP := filepath.Join(dst, "f")
	// trusted.overlay.* must NOT be on dst.
	if _, err := unix.Getxattr(dstP, "trusted.overlay.opaque", nil); err == nil {
		t.Errorf("trusted.overlay.* should be dropped on destination")
	}
	// user.* SHOULD be present.
	assertXattr(t, dstP, "user.preserved", "yes")
}

func TestTreeCopier_StatsAccurate(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	mustWriteRegular(t, filepath.Join(src, "a"), strings.Repeat("a", 1000), 0o644)
	mustWriteRegular(t, filepath.Join(src, "d", "b"), strings.Repeat("b", 500), 0o644)
	c := NewCopier(nil, nil)
	bytes, files, err := c.Copy(context.Background(), src, dst)
	if err != nil {
		t.Fatal(err)
	}
	if bytes != 1500 {
		t.Errorf("bytes = %d, want 1500", bytes)
	}
	// 2 regular + 1 dir (d) = 3
	if files != 3 {
		t.Errorf("files = %d, want 3", files)
	}
}

func TestTreeCopier_SrcIsNotDirectoryErrors(t *testing.T) {
	src := t.TempDir()
	regular := filepath.Join(src, "f")
	mustWriteRegular(t, regular, "x", 0o644)
	c := NewCopier(nil, nil)
	_, _, err := c.Copy(context.Background(), regular, t.TempDir())
	if err == nil {
		t.Fatal("expected error when src is not a directory")
	}
}

func TestTreeCopier_CtxCancelStops(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	for i := range 200 {
		mustWriteRegular(t, filepath.Join(src, "many", "f"+string(rune('a'+(i%26)))), "x", 0o644)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // pre-cancelled
	c := NewCopier(nil, nil)
	_, _, err := c.Copy(ctx, src, dst)
	if err == nil {
		t.Fatal("expected ctx error")
	}
}

func mustReadFile(t *testing.T, p string) string {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read %s: %v", p, err)
	}
	return string(b)
}

// A worker's failure cancels the walk; the copy must report the failure,
// not the cancellation it caused (an L2 volume that filled up reported
// "context canceled" instead of "no space left on device").
func TestTreeCopier_ReportsTheWorkerErrorNotTheCancel(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	for i := 0; i < 3000; i++ {
		mustWriteRegular(t, filepath.Join(src, fmt.Sprintf("f%04d", i)), "x", 0o644)
	}
	// The destination of the first file is a non-empty directory: writing
	// it fails.
	mustWriteRegular(t, filepath.Join(dst, "f0000", "keep"), "y", 0o644)
	_, _, err := NewCopier(nil, nil).Copy(context.Background(), src, dst)
	if err == nil {
		t.Fatal("copy succeeded over a directory")
	}
	if errors.Is(err, context.Canceled) {
		t.Errorf("reported the cancellation, not the cause: %v", err)
	}
}

// Present the worker with the file info captured by the producer. The
// name may have changed owners, or the original inode's bytes may differ.
func TestCachedirChangedSourceAfterWalk(t *testing.T) {
	for _, change := range []string{"replace", "rewrite"} {
		t.Run(change, func(t *testing.T) {
			dir := t.TempDir()
			src, dst := filepath.Join(dir, "x"), filepath.Join(t.TempDir(), "x")
			mustWriteRegular(t, src, "public", 0o600)
			initial := time.Unix(42, 0)
			if err := os.Chtimes(src, initial, initial); err != nil {
				t.Fatal(err)
			}
			checked, err := cachedirlayout.BeforeCheck(t.Context(), dir)
			if err != nil {
				t.Fatal(err)
			}
			walked, err := os.Stat(src)
			if err != nil {
				t.Fatal(err)
			}
			if change == "replace" {
				if err = os.Rename(src, src+".old"); err != nil {
					t.Fatal(err)
				}
			}
			mustWriteRegular(t, src, "secret", 0o600)
			copier := NewCopier(nil, nil)
			copier.SetCachedir(checked, nil)
			copier.source = testSourceRoot(t, dir)
			err = copier.copyRegularTo(src, dst, "x", walked, nil)
			if (err != nil) != (change == "replace") {
				t.Errorf("replacement must fail and rewrite must be omitted, got %v", err)
			}
			if _, err := os.Lstat(dst); !errors.Is(err, os.ErrNotExist) || copier.CachedirFileCount() != 0 {
				t.Errorf("changed source retained, err=%v", err)
			}
		})
	}
}

// Dispatch logs the skipped FIFO synchronously during the walk. Plant a
// link at that point without adding test callbacks to the copier.
type linkOnSkip struct{ fifo, link string }

func (linkOnSkip) Levels() []logrus.Level { return []logrus.Level{logrus.DebugLevel} }
func (h linkOnSkip) Fire(e *logrus.Entry) error {
	if e.Data["path"] == h.fifo {
		return os.Symlink("public", h.link)
	}
	return nil
}

func TestCachedirAliasScanBeforeAndAfterCopy(t *testing.T) {
	for _, when := range []string{"before", "during"} {
		t.Run(when, func(t *testing.T) {
			src, dst := t.TempDir(), t.TempDir()
			mustWriteRegular(t, filepath.Join(src, "public"), "bytes", 0o600)
			h := linkOnSkip{filepath.Join(src, "fifo"), filepath.Join(src, ".ssh")}
			log := logrus.New()
			if when == "before" {
				if err := os.Symlink("public", h.link); err != nil {
					t.Fatal(err)
				}
			} else {
				if err := unix.Mkfifo(h.fifo, 0o600); err != nil {
					t.Fatal(err)
				}
				log.SetLevel(logrus.DebugLevel)
				log.AddHook(h)
			}
			copier := NewCopier(nil, log)
			copier.SetCachedir(nil, nil)
			if _, _, err := copier.Copy(t.Context(), src, dst); !errors.Is(err, cachedirlayout.ErrCredentialAlias) {
				t.Fatalf("alias %s copy: %v", when, err)
			}
			if when == "before" && copier.CachedirFileCount() != 0 {
				t.Error("read a source with an existing alias")
			}
			if entries, err := os.ReadDir(dst); err != nil || len(entries) != 0 {
				t.Errorf("left staged files %v: %v", entries, err)
			}
		})
	}
}

func testSourceRoot(t *testing.T, dir string) *os.Root {
	t.Helper()
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = root.Close() })
	return root
}

func assertXattr(t *testing.T, path, name, want string) {
	t.Helper()
	buf := make([]byte, len(want))
	n, err := unix.Lgetxattr(path, name, buf)
	if err != nil {
		t.Errorf("read %s from %s: %v", name, path, err)
	} else if string(buf[:n]) != want {
		t.Errorf("%s on %s: got %q, want %q", name, path, buf[:n], want)
	}
}

func setTestXattr(t *testing.T, path, value string) {
	t.Helper()
	err := unix.Setxattr(path, "user.test", []byte(value), 0)
	if errors.Is(err, unix.ENOTSUP) || errors.Is(err, unix.EPERM) {
		t.Skipf("user xattrs unavailable: %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
}

// Force a name swap without racing a worker. Using the same name for
// both paths makes the worker itself unlink and replace the source after
// opening it. Only the original descriptor still carries the attribute.
func TestCachedirXattrsFollowOpenFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "file")
	mustWriteRegular(t, path, "public", 0o600)
	setTestXattr(t, path, "original")
	walked, err := os.Lstat(path)
	if err != nil {
		t.Fatal(err)
	}
	c := NewCopier(nil, nil)
	c.SetCachedir(nil, nil)
	c.source = testSourceRoot(t, filepath.Dir(path))
	if err := c.copyRegularTo(path, path, "file", walked, nil); err != nil {
		t.Fatal(err)
	}
	if dst, err := os.Lstat(path); err != nil || os.SameFile(walked, dst) {
		t.Fatalf("source name was not replaced: %v", err)
	}
	assertXattr(t, path, "user.test", "original")
}

func TestCachedirDirectoryXattrsRejectReplacement(t *testing.T) {
	for _, replacement := range []string{"symlink", "directory"} {
		t.Run(replacement, func(t *testing.T) {
			src := filepath.Join(t.TempDir(), "dir")
			if err := os.Mkdir(src, 0o700); err != nil {
				t.Fatal(err)
			}
			walked, err := os.Lstat(src)
			if err != nil {
				t.Fatal(err)
			}
			if err = os.Rename(src, src+".old"); err != nil {
				t.Fatal(err)
			}
			other := t.TempDir()
			setTestXattr(t, other, "outside")
			if replacement == "symlink" {
				err = os.Symlink(other, src)
			} else {
				err = os.Rename(other, src)
			}
			if err != nil {
				t.Fatal(err)
			}
			dst := t.TempDir()
			root, err := os.OpenRoot(dst)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = root.Close() }()
			c := NewCopier(nil, nil)
			c.SetCachedir(nil, nil)
			c.root, c.base = root, "."
			c.source = testSourceRoot(t, filepath.Dir(src))
			if err := c.dispatch(t.Context(), nil, src, "dir", walked); err == nil {
				t.Error("accepted a replacement directory")
			}
			if _, err := unix.Lgetxattr(filepath.Join(dst, "dir"), "user.test", nil); !errors.Is(err, unix.ENODATA) && !errors.Is(err, os.ErrNotExist) {
				t.Errorf("expected no attribute from the replacement, got %v", err)
			}
		})
	}
}

func TestTreeCopierDirectoryXattrs(t *testing.T) {
	for _, mode := range []string{"normal", "cachedir"} {
		t.Run(mode, func(t *testing.T) {
			src, dst := t.TempDir(), t.TempDir()
			mustWriteRegular(t, filepath.Join(src, "dir", "file"), "data", 0o600)
			setTestXattr(t, filepath.Join(src, "dir"), "directory")
			setTestXattr(t, filepath.Join(src, "dir", "file"), "file")
			c := NewCopier(nil, nil)
			if mode == "cachedir" {
				c.SetCachedir(nil, nil)
			}
			if _, _, err := c.Copy(t.Context(), src, dst); err != nil {
				t.Fatal(err)
			}
			assertXattr(t, filepath.Join(dst, "dir"), "user.test", "directory")
			assertXattr(t, filepath.Join(dst, "dir", "file"), "user.test", "file")
		})
	}
}

// The walk has listed p's children and dispatched p by the time it logs
// the skipped FIFO. Replace p before it examines the next child. Checking
// only the child's inode would now approve an object outside the source.
type swapParentOnSkip struct {
	fifo, outside string
	err           error
	swapped       bool
}

func (*swapParentOnSkip) Levels() []logrus.Level { return []logrus.Level{logrus.DebugLevel} }

func (h *swapParentOnSkip) Fire(e *logrus.Entry) error {
	if e.Data["path"] != h.fifo {
		return nil
	}
	parent := filepath.Dir(h.fifo)
	h.err = os.Rename(parent, parent+".old")
	if h.err == nil {
		h.err = os.Symlink(h.outside, parent)
	}
	h.swapped = h.err == nil
	return h.err
}

func TestCachedirRejectsSwappedSourceParent(t *testing.T) {
	for _, kind := range []string{"directory", "file", "symlink"} {
		t.Run(kind, func(t *testing.T) {
			src, dst, outside := t.TempDir(), t.TempDir(), t.TempDir()
			parent := filepath.Join(src, "cache", "p")
			mustWriteRegular(t, filepath.Join(src, "cache", "data"), "public", 0o600)
			if err := os.Mkdir(parent, 0o700); err != nil {
				t.Fatal(err)
			}
			hook := &swapParentOnSkip{fifo: filepath.Join(parent, "a"), outside: outside}
			if err := unix.Mkfifo(hook.fifo, 0o600); err != nil {
				t.Fatal(err)
			}
			for _, dir := range []string{parent, outside} {
				child := filepath.Join(dir, "z")
				switch kind {
				case "directory":
					if err := os.Mkdir(child, 0o700); err != nil {
						t.Fatal(err)
					}
					if dir == outside {
						setTestXattr(t, child, "outside")
					}
				case "file":
					mustWriteRegular(t, child, filepath.Base(dir), 0o600)
				case "symlink":
					if err := os.Symlink(filepath.Base(dir), child); err != nil {
						t.Fatal(err)
					}
				}
			}
			logger := logrus.New()
			logger.SetLevel(logrus.DebugLevel)
			logger.AddHook(hook)
			c := NewCopier(nil, logger)
			c.SetCachedir(nil, nil)
			_, _, err := c.Copy(t.Context(), src, dst)
			if !hook.swapped {
				t.Fatalf("failed to replace parent: %v", hook.err)
			}
			if err == nil {
				t.Error("accepted the replacement parent")
			}
			if kind == "directory" {
				buf := make([]byte, 32)
				if n, getErr := unix.Lgetxattr(filepath.Join(dst, "cache", "p", "z"), "user.test", buf); getErr == nil {
					t.Errorf("staged an outside directory attribute %q", buf[:n])
				}
			}
			if entries, readErr := os.ReadDir(dst); readErr != nil || len(entries) != 0 {
				t.Errorf("failed capture left staged entries %v: %v", entries, readErr)
			}
		})
	}
}
