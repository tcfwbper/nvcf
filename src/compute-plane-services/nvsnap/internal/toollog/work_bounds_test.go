// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package toollog

import (
	"context"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

// treeSize is the bytes and regular files under dir.
func treeSize(t *testing.T, dir string) (total int64, files int) {
	t.Helper()
	_ = filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			if fi, ierr := d.Info(); ierr == nil {
				total += fi.Size()
				files++
			}
		}
		return nil
	})
	return total, files
}

// Work directories a crash left (no run of this process owns them) are
// held to the caps in a budget of their own, and the kept logs to theirs;
// a running tool's files are neither counted nor pruned.
func TestWork_CountsTowardTheBounds(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(Configure(root, "n0"))
	ctx := WithRecord(context.Background(), "ck1")
	big := make([]byte, 40<<20)
	// Eight restores that crashed with a 40 MiB restore.log: an earlier
	// process made their work directories, so none is owned now.
	for i := range 8 {
		d := filepath.Join(root, WorkDir, "ck1.restore.crashed"+string(rune('a'+i)))
		if err := os.MkdirAll(d, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(d, "restore.log"), big, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	live, err := NewWork(ctx, "restore")
	if err != nil {
		t.Fatal(err)
	}
	defer live.Remove()
	if err := os.WriteFile(live.File("restore.log"), make([]byte, 10<<20), 0o600); err != nil {
		t.Fatal(err)
	}
	chunk := make([]byte, 6<<20)
	for range 50 {
		WriteBytes(ctx, "step", chunk)
	}
	if total, files := keptTree(t, root); total > MaxTotalBytes || files > MaxFiles {
		t.Errorf("kept logs hold %d bytes in %d files: over %d bytes or %d files", total, files, MaxTotalBytes, MaxFiles)
	}
	if total, files := unownedTree(t, root); total > MaxTotalBytes || files > MaxFiles {
		t.Errorf("crashed work holds %d bytes in %d files: over %d bytes or %d files", total, files, MaxTotalBytes, MaxFiles)
	} else if total == 0 {
		t.Error("every crashed work file was pruned: the budget is to hold up to the caps")
	}
	if total, _ := treeSize(t, root); total > 2*MaxTotalBytes+10<<20 {
		t.Errorf("the directory holds %d bytes: over the two budgets plus the live run's 10 MiB", total)
	}
	if fi, err := os.Stat(live.File("restore.log")); err != nil || fi.Size() != 10<<20 {
		t.Errorf("a running tool's log was pruned: %v %v", fi, err)
	}
}

// A work directory that cannot be made names the tool log by its code,
// not UNKNOWN: the restore or net-unlock that needed it says why.
func TestNewWork_UnwritableHasACode(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root writes a 0500 directory")
	}
	root := t.TempDir()
	t.Cleanup(Configure(root, "n0"))
	if err := os.Chmod(root, 0o500); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(root, 0o700) })
	_, err := NewWork(context.Background(), "restore")
	if err == nil {
		t.Fatal("a work directory made in a read-only tool log")
	}
	if c := report.CodeOf(err, report.Unknown).String(); c != "TOOL_LOG_UNWRITABLE" {
		t.Errorf("code %s, want TOOL_LOG_UNWRITABLE", c)
	}
	if strings.Contains(err.Error(), root) {
		t.Errorf("the error's text names the path: %q", err.Error())
	}
}

// Probe proves a directory takes a directory and a file, and leaves
// nothing behind.
func TestProbe(t *testing.T) {
	dir := t.TempDir()
	if err := Probe(dir); err != nil {
		t.Fatalf("a writable directory: %v", err)
	}
	if ents, _ := os.ReadDir(dir); len(ents) != 0 {
		t.Errorf("Probe left %v", ents)
	}
	if os.Geteuid() == 0 {
		t.Skip("root writes a 0500 directory")
	}
	if err := os.Chmod(dir, 0o500); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o700) })
	if err := Probe(dir); err == nil {
		t.Error("a directory it cannot write passed")
	}
}

// sparseLog makes name in w a file of size bytes without writing them: a
// tool's log as big as a verbose restore's.
func sparseLog(t *testing.T, w *Work, name string, size int64) {
	t.Helper()
	f, err := os.Create(w.File(name))
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(size); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

// missingLogs are the refs of refs whose file is gone.
func missingLogs(refs []report.LogRef) []report.LogRef {
	var out []report.LogRef
	for _, r := range refs {
		if _, err := os.Stat(Path(r)); err != nil {
			out = append(out, r)
		}
	}
	return out
}

// A live run's bytes are not the kept logs' budget: a run that wrote past
// the caps on its own prunes none of the logs a reason already named.
func TestBounds_LiveWorkPastTheCapsPrunesNoKeptLog(t *testing.T) {
	t.Run("bytes", func(t *testing.T) {
		t.Cleanup(Configure(t.TempDir(), "n0"))
		ctx := WithRecord(context.Background(), "ck1")
		var refs []report.LogRef
		for range 10 {
			refs = append(refs, WriteBytes(ctx, "step", []byte("failed\n")))
		}
		w, err := NewWork(ctx, "restore")
		if err != nil {
			t.Fatal(err)
		}
		defer w.Remove()
		sparseLog(t, w, "restore.log", 300<<20)
		for range 2 {
			refs = append(refs, WriteBytes(ctx, "step", []byte("failed\n")))
		}
		if gone := missingLogs(refs); len(gone) != 0 {
			t.Errorf("%d of %d kept logs pruned on account of a live run's 300 MiB: %v", len(gone), len(refs), gone)
		}
	})
	t.Run("files", func(t *testing.T) {
		t.Cleanup(Configure(t.TempDir(), "n0"))
		ctx := WithRecord(context.Background(), "ck1")
		var refs []report.LogRef
		for range 5 {
			refs = append(refs, WriteBytes(ctx, "step", []byte("failed\n")))
		}
		w, err := NewWork(ctx, "restore")
		if err != nil {
			t.Fatal(err)
		}
		defer w.Remove()
		for i := range MaxFiles + 10 {
			if err := os.WriteFile(w.File("f"+strconv.Itoa(i)), nil, 0o600); err != nil {
				t.Fatal(err)
			}
		}
		for range 5 {
			refs = append(refs, WriteBytes(ctx, "step", []byte("failed\n")))
		}
		if gone := missingLogs(refs); len(gone) != 0 {
			t.Errorf("%d of %d kept logs pruned on account of a live run's %d files", len(gone), len(refs), MaxFiles+10)
		}
	})
}

// Eight restores at once with a 40 MiB log each (320 MiB live): the one
// that fails keeps its log and gives its work directory back, and the
// next failure on the node prunes neither that log nor an earlier one.
func TestBounds_ConcurrentRestoresKeepTheFailedOnesLog(t *testing.T) {
	t.Cleanup(Configure(t.TempDir(), "n0"))
	ctx := WithRecord(context.Background(), "ck1")
	earlier := WriteBytes(ctx, "earlier", []byte("failed\n"))
	var works []*Work
	for range 8 {
		w, err := NewWork(ctx, "restore")
		if err != nil {
			t.Fatal(err)
		}
		sparseLog(t, w, "restore.log", 40<<20)
		works = append(works, w)
	}
	defer func() {
		for _, w := range works {
			w.Remove()
		}
	}()
	failed := WriteBytes(ctx, "restore", make([]byte, MaxBytes))
	works[0].Remove()
	next := WriteBytes(ctx, "restore", []byte("failed\n"))
	if gone := missingLogs([]report.LogRef{earlier, failed, next}); len(gone) != 0 {
		t.Errorf("pruned with 280 MiB of live restores: %v", gone)
	}
}

// keptTree is the bytes and files of the kept logs: everything under
// root outside WorkDir.
func keptTree(t *testing.T, root string) (total int64, files int) {
	return budgetTree(t, root, false)
}

// unownedTree is the bytes and files of the work directories no live run
// owns.
func unownedTree(t *testing.T, root string) (total int64, files int) {
	return budgetTree(t, root, true)
}

func budgetTree(t *testing.T, root string, unowned bool) (total int64, files int) {
	t.Helper()
	capMu.Lock()
	defer capMu.Unlock()
	work := filepath.Join(root, WorkDir)
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() {
			return nil
		}
		inWork := false
		if rel, rerr := filepath.Rel(work, p); rerr == nil && !strings.HasPrefix(rel, "..") {
			if run, _, _ := strings.Cut(rel, "/"); liveWork[filepath.Join(work, run)] {
				return nil
			}
			inWork = true
		}
		if inWork != unowned {
			return nil
		}
		if fi, ierr := d.Info(); ierr == nil {
			total += fi.Size()
			files++
		}
		return nil
	})
	return total, files
}

// Runs that start, write past the caps and end, at once with failures
// being kept: a live run's file is never pruned, and what is not live
// stays within the caps.
func TestBounds_ConcurrentWorkAndWrites(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(Configure(root, "n0"))
	ctx := WithRecord(context.Background(), "ck1")
	var wg sync.WaitGroup
	errs := make(chan string, 64)
	for g := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 20 {
				w, err := NewWork(ctx, "restore")
				if err != nil {
					errs <- err.Error()
					return
				}
				sparseLog(t, w, "restore.log", 40<<20)
				WriteBytes(ctx, "restore", make([]byte, 1<<20))
				if _, err := os.Stat(w.File("restore.log")); err != nil {
					errs <- "goroutine " + strconv.Itoa(g) + ": a live run's log was pruned"
				}
				w.Remove()
			}
		}()
	}
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 100 {
				WriteBytes(ctx, "step", make([]byte, 2<<20))
			}
		}()
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Error(e)
	}
	if total, files := keptTree(t, root); total > MaxTotalBytes || files > MaxFiles {
		t.Errorf("kept logs hold %d bytes in %d files: over %d bytes or %d files", total, files, MaxTotalBytes, MaxFiles)
	}
}

// A work directory an earlier agent process opened (a restore that
// outlived a rollout, or a crash) has its own budget: past the caps on
// its own, it prunes none of the logs a reason already named.
func TestBounds_UnownedWorkPastTheCapsPrunesNoKeptLog(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(Configure(root, "n0"))
	ctx := WithRecord(context.Background(), "ck1")
	var refs []report.LogRef
	for range 10 {
		refs = append(refs, WriteBytes(ctx, "step", []byte("failed\n")))
	}
	d := filepath.Join(root, WorkDir, "ck1.restore.x.1")
	if err := os.MkdirAll(d, 0o700); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(d, "restore.log"))
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(300 << 20); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	next := WriteBytes(ctx, "step", []byte("failed\n"))
	if gone := missingLogs(append(refs, next)); len(gone) != 0 {
		t.Errorf("%d of %d kept logs pruned on account of an unowned work dir's 300 MiB: %v", len(gone), len(refs)+1, gone)
	}
}

// The file just written is never the one pruned for it, even when it is
// not the newest by mtime (a coarse clock, or files stamped ahead): the
// log a reason is about to name survives its own write.
func TestBounds_NeverPrunesTheFileJustWritten(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(Configure(root, "n0"))
	ctx := WithRecord(context.Background(), "ck1")
	var refs []report.LogRef
	for range MaxFiles {
		refs = append(refs, WriteBytes(ctx, "step", []byte("failed\n")))
	}
	ahead := time.Now().Add(time.Hour)
	for _, r := range refs {
		if err := os.Chtimes(Path(r), ahead, ahead); err != nil {
			t.Fatal(err)
		}
	}
	last := WriteBytes(ctx, "step", []byte("failed\n"))
	if gone := missingLogs([]report.LogRef{last}); len(gone) != 0 {
		t.Errorf("the file just written was pruned for its own write: %v", gone)
	}
	if _, files := keptTree(t, root); files > MaxFiles {
		t.Errorf("%d kept files, cap %d", files, MaxFiles)
	}
}
