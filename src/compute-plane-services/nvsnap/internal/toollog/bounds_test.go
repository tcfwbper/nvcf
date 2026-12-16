// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package toollog

import (
	"bytes"
	"context"
	"io/fs"
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

// The bounds the tests hold the tool log to, spelled out so a test fails
// when a bound moves without them.
const (
	wantTotalBytes = 256 << 20
	wantFiles      = 1024
)

func TestBoundsAreTheDocumentedOnes(t *testing.T) {
	if MaxTotalBytes != wantTotalBytes || MaxFiles != wantFiles {
		t.Errorf("MaxTotalBytes=%d MaxFiles=%d, want %d %d", MaxTotalBytes, MaxFiles, wantTotalBytes, wantFiles)
	}
}

// treeStats is the files under root, their bytes and the largest.
func treeStats(t *testing.T, root string) (files int, total, largest int64) {
	t.Helper()
	_ = filepath.WalkDir(root, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if i, ierr := d.Info(); ierr == nil {
			files++
			total += i.Size()
			largest = max(largest, i.Size())
		}
		return nil
	})
	return files, total, largest
}

// 2000 failing runs, a checkpoint's and unattributed ones, some with more
// output than one file keeps: the directory stays within its file count
// and its bytes, every file within MaxBytes, and the newest log is kept.
func TestToolLog_NCyclesStayBounded(t *testing.T) {
	dir := t.TempDir()
	t.Cleanup(Configure(dir, "n"))
	big := bytes.Repeat([]byte("b"), 9<<20)
	small := bytes.Repeat([]byte("s"), 1024)
	var last string
	for i := range 2000 {
		ctx := context.Background()
		if i%2 == 0 {
			ctx = WithRecord(ctx, "ckpt-n")
		}
		out := small
		if i%50 == 0 {
			out = big
		}
		ref := WriteBytes(ctx, "suspend", out)
		if ref.IsZero() {
			t.Fatalf("run %d kept no log", i)
		}
		last = Path(ref)
	}
	files, total, largest := treeStats(t, dir)
	if files > wantFiles || total > wantTotalBytes || largest > MaxBytes {
		t.Errorf("after 2000 runs: %d files, %d bytes, largest %d; want <= %d files, <= %d bytes, each <= %d", files, total, largest, wantFiles, wantTotalBytes, MaxBytes)
	}
	if _, err := os.Stat(last); err != nil {
		t.Errorf("the newest log was pruned: %v", err)
	}
}

// A file never exceeds MaxBytes, the line marking the gap included.
func TestToolLog_NeverOverMaxBytes(t *testing.T) {
	dir := t.TempDir()
	t.Cleanup(Configure(dir, "n"))
	for _, n := range []int{MaxBytes, MaxBytes + 1, MaxBytes + 10, 9 << 20, 3 * MaxBytes} {
		ref := WriteBytes(context.Background(), "dump-log", bytes.Repeat([]byte("x"), n))
		if fi, err := os.Stat(Path(ref)); err != nil || fi.Size() > MaxBytes {
			t.Errorf("WriteBytes of %d bytes: %v, %d bytes kept", n, err, fi.Size())
		}
		c := NewCapture(0)
		_, _ = c.Out().Write(bytes.Repeat([]byte("y"), n))
		ref = Write(context.Background(), "run", c)
		if fi, err := os.Stat(Path(ref)); err != nil || fi.Size() > MaxBytes {
			t.Errorf("Write of %d bytes: %v, %d bytes kept", n, err, fi.Size())
		}
	}
}

// keepTree is a failed run's directory: logs, a nested one, a log that
// is a symlink to a file outside it, and one that is a FIFO.
func keepTree(t *testing.T) (src, outside string) {
	t.Helper()
	src = filepath.Join(t.TempDir(), "ckpt-1")
	if err := os.MkdirAll(filepath.Join(src, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string]string{"dump.log": "criu out", "sub/x.log": "nested", "img.bin": "image"} {
		if err := os.WriteFile(filepath.Join(src, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	outside = filepath.Join(t.TempDir(), "host-secret")
	if err := os.WriteFile(outside, []byte("HOSTSECRET"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(src, "evil.log")); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Mkfifo(filepath.Join(src, "fifo.log"), 0o600); err != nil {
		t.Fatal(err)
	}
	return src, outside
}

func isLog(name string) bool { return filepath.Ext(name) == ".log" }

// KeepFailed keeps a failed run's logs with the tool log's modes (0700
// directories, 0600 files) whatever the umask, follows no symlink, and
// copies no FIFO: only regular files.
func TestKeepFailed_ModesAndRegularFilesOnly(t *testing.T) {
	for _, mask := range []int{0o002, 0o022} {
		old := syscall.Umask(mask)
		root := t.TempDir()
		if err := os.Chmod(root, 0o755); err != nil { // as a hostPath DirectoryOrCreate makes it
			t.Fatal(err)
		}
		restore := Configure(root, "n")
		src, _ := keepTree(t)
		kept, _ := KeepFailed("ckpt-1", src, isLog)
		restore()
		syscall.Umask(old)
		if len(kept) != 2 {
			t.Errorf("umask %03o: kept %v, want dump.log and sub/x.log", mask, kept)
		}
		_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil || p == root {
				return nil
			}
			fi, _ := os.Lstat(p)
			want := fs.FileMode(0o600)
			if d.IsDir() {
				want = fs.ModeDir | 0o700
			}
			if fi.Mode() != want {
				t.Errorf("umask %03o: %s is %v, want %v", mask, p, fi.Mode(), want)
			}
			if b, _ := os.ReadFile(p); bytes.Contains(b, []byte("HOSTSECRET")) {
				t.Errorf("umask %03o: %s holds a symlink's target", mask, p)
			}
			return nil
		})
	}
}

// KeepFailed keeps at most keptFiles files of one run, each within
// MaxBytes, and the newest keptRuns runs.
func TestKeepFailed_Bounds(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(Configure(root, "n"))
	src := t.TempDir()
	for i := range keptFiles + 5 {
		if err := os.WriteFile(filepath.Join(src, "f"+string(rune('a'+i%26))+string(rune('a'+i/26))+".log"), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(src, "0-huge.log"), bytes.Repeat([]byte("h"), MaxBytes+100), 0o600); err != nil {
		t.Fatal(err)
	}
	if kept, _ := KeepFailed("run-0", src, isLog); len(kept) != keptFiles {
		t.Errorf("kept %d files of one run, want %d", len(kept), keptFiles)
	}
	for i := 1; i <= keptRuns+3; i++ {
		_, _ = KeepFailed("run-"+string(rune('a'+i)), src, isLog)
	}
	ents, _ := os.ReadDir(filepath.Join(root, FailedDir))
	if len(ents) != keptRuns {
		t.Errorf("%d runs kept, want %d", len(ents), keptRuns)
	}
	if _, _, largest := treeStats(t, root); largest > MaxBytes {
		t.Errorf("a kept file holds %d bytes", largest)
	}
}

// A tool log directory that does not exist yet is made, 0700: 7c43fb2bd
// made only the directories below it, so a missing root kept no log.
func TestToolLog_MakesAMissingRoot(t *testing.T) {
	root := filepath.Join(t.TempDir(), "a", "tool-logs")
	t.Cleanup(Configure(root, "n0"))
	ref := WriteBytes(t.Context(), "step", []byte("out"))
	if ref.IsZero() {
		t.Fatal("no log kept under a missing root")
	}
	fi, err := os.Stat(root)
	if err != nil || fi.Mode().Perm() != 0o700 {
		t.Fatalf("root %v, %v: want a 0700 directory", fi, err)
	}
	if b, err := os.ReadFile(Path(ref)); err != nil || string(b) != "out" {
		t.Fatalf("log %q, %v", b, err)
	}
}
