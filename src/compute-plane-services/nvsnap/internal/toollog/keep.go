// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package toollog

// The tool log is the only writer into its directory: a tool's output
// (Write, WriteBytes) and the files a failed run left (KeepFailed) both go
// through here, so every file is 0600 in a 0700 directory whatever the
// umask, no symlink is followed, and its kept files, and apart from them
// the work directories no live run owns, each stay within MaxTotalBytes
// and MaxFiles (oldest files pruned first).

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

const (
	// MaxTotalBytes and MaxFiles bound the tool log directory's kept
	// files: past either, its oldest are removed, whatever record they
	// belong to (unattributed and failed runs' files included). Work
	// directories no live run of this process owns (an earlier agent
	// process opened them) have a budget of their own, with the same
	// caps, so they never prune a kept log. A live run's work directory
	// (Work) is in neither: see Work for its bound.
	MaxTotalBytes = 256 << 20
	MaxFiles      = 1024
	// FailedDir holds the files failed runs left (KeepFailed), one
	// directory per run, the newest keptRuns of them.
	FailedDir = ".failed-logs"
	keptRuns  = 20
	// keptFiles bounds the files kept of one failed run.
	keptFiles = 32
	// nameTries bounds the names tried for one file (place).
	nameTries = 64
)

// ErrNotConfigured: no tool log directory is configured.
var ErrNotConfigured = errors.New("toollog: no tool log directory configured")

// capMu serialises the writes and the prune that holds the bounds.
var capMu sync.Mutex

// KeepFailed keeps the regular files under src whose names match (a
// failed run's logs, CRIU's dump.log above all) in FailedDir/<run>, each
// within MaxBytes, at most keptFiles in the run directory across calls
// (and KeepFile), and returns the paths under src it kept, and how many
// it could not keep: a matching file past the bound or whose copy failed,
// an entry it could not read, and every matching file when it keeps
// nothing (no log configured, run not a plain name, the run directory not
// made). It follows no symlink and copies nothing but regular files. A
// file is never lost to another's name: one already there with the same
// content counts as kept, one with other content keeps its name and this
// file takes a unique one (place).
func KeepFailed(run, src string, match func(name string) bool) (kept []string, missed int) {
	cfg := cur.Load()
	if cfg == nil {
		return nil, countMatching(src, match)
	}
	if _, ok := report.NewLogRef("n", run, "s"); !ok {
		return nil, countMatching(src, match)
	}
	capMu.Lock()
	defer capMu.Unlock()
	dst, err := privateDir(cfg.dir, FailedDir, run)
	if err != nil {
		return nil, countMatching(src, match)
	}
	// The bound is the run directory's, across calls (and KeepFile).
	have := countRegular(dst)
	var written []string
	_ = filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			// An entry, or a directory's listing, that could not be read.
			missed++
			return nil
		}
		if !d.Type().IsRegular() || !match(d.Name()) {
			return nil
		}
		rel, rerr := filepath.Rel(src, p)
		if rerr != nil {
			missed++
			return nil
		}
		out, created, cerr := copyRegular(p, dst, strings.ReplaceAll(rel, string(filepath.Separator), "_"), have < keptFiles)
		if cerr != nil {
			missed++
			return nil
		}
		if created {
			have++
		}
		kept = append(kept, p)
		written = append(written, out)
		return nil
	})
	if len(kept) == 0 {
		_ = os.Remove(dst)
		return nil, missed
	}
	now := time.Now()
	_ = os.Chtimes(dst, now, now)
	pruneRuns(filepath.Join(cfg.dir, FailedDir), keptRuns)
	enforceBounds(cfg.dir, written...)
	return kept, missed
}

// KeepFile keeps the regular file src (no symlink followed) as name in
// FailedDir/<run>, within MaxBytes, and returns where. Run again after an
// interruption it finds the copy it made (the same content) and returns
// it, so a caller that removes src once KeepFile returns can always end
// its move. A run directory that holds keptFiles files takes no new one.
func KeepFile(run, name, src string) (string, error) {
	cfg := cur.Load()
	if cfg == nil {
		return "", ErrNotConfigured
	}
	if _, ok := report.NewLogRef("n", run, "s"); !ok || name == "" || strings.ContainsAny(name, "/\x00") || name == "." || name == ".." {
		return "", fmt.Errorf("toollog: run %q or name %q is not a plain name", run, name)
	}
	capMu.Lock()
	defer capMu.Unlock()
	dst, err := privateDir(cfg.dir, FailedDir, run)
	if err != nil {
		return "", err
	}
	out, _, err := copyRegular(src, dst, name, countRegular(dst) < keptFiles)
	if err != nil {
		removeIfEmpty(dst)
		return "", err
	}
	now := time.Now()
	_ = os.Chtimes(dst, now, now)
	pruneRuns(filepath.Join(cfg.dir, FailedDir), keptRuns)
	enforceBounds(cfg.dir, out)
	return out, nil
}

// KeepBytes keeps b, a failed run's log the agent read rather than a file
// (the kernel's fault lines), as name in FailedDir/<run>, within MaxBytes
// and the run's bound, and returns where; as KeepFile, a same-content copy
// already there is taken as this one.
func KeepBytes(run, name string, b []byte) (string, error) {
	cfg := cur.Load()
	if cfg == nil {
		return "", ErrNotConfigured
	}
	if _, ok := report.NewLogRef("n", run, "s"); !ok || name == "" || strings.ContainsAny(name, "/\x00") || name == "." || name == ".." {
		return "", fmt.Errorf("toollog: run %q or name %q is not a plain name", run, name)
	}
	parts := [][]byte{b}
	if len(b) > MaxBytes {
		parts = bounded(b[:MaxBytes/2], b[len(b)-MaxBytes/2:], int64(len(b)))
	}
	capMu.Lock()
	defer capMu.Unlock()
	dst, err := privateDir(cfg.dir, FailedDir, run)
	if err != nil {
		return "", err
	}
	out, _, err := place(dst, name, parts, countRegular(dst) < keptFiles)
	if err != nil {
		removeIfEmpty(dst)
		return "", err
	}
	now := time.Now()
	_ = os.Chtimes(dst, now, now)
	pruneRuns(filepath.Join(cfg.dir, FailedDir), keptRuns)
	enforceBounds(cfg.dir, out)
	return out, nil
}

func removeIfEmpty(dir string) {
	if ents, err := os.ReadDir(dir); err == nil && len(ents) == 0 {
		_ = os.Remove(dir)
	}
}

// ResolvePath is p as the kernel resolves it: every symlink of its
// longest existing prefix resolved, and a ".." taken after the symlink
// before it is resolved (logs/.. with logs -> checkpoints/ck1 is
// checkpoints), never lexically first; the rest (not made yet, so no
// symlink) joined as written.
func ResolvePath(p string) string {
	for end := len(p); end > 0; {
		if r, err := filepath.EvalSymlinks(p[:end]); err == nil {
			return filepath.Join(r, p[end:])
		}
		i := strings.LastIndexByte(strings.TrimRight(p[:end], "/"), '/')
		switch {
		case i < 0:
			return filepath.Clean(p)
		case i == 0:
			end = 1 // "/"
		default:
			end = i
		}
	}
	return filepath.Clean(p)
}

// ResolveDir is dir with every element but the last resolved as the kernel
// does (ResolvePath), and the last as written, so that a last element that
// is a symlink stays one (SecureDir refuses it). It is the one path a
// private directory is known by: its checks, SecureDir, Configure, the
// bounds and the sweep.
func ResolveDir(dir string) string {
	t := strings.TrimRight(dir, "/")
	if t == "" {
		return filepath.Clean(dir)
	}
	parent, last := ".", t
	if i := strings.LastIndexByte(t, '/'); i >= 0 {
		parent, last = t[:i], t[i+1:]
		if parent == "" {
			parent = "/"
		}
	}
	if last == "." || last == ".." {
		return ResolvePath(t) // never a symlink
	}
	return filepath.Join(ResolvePath(parent), last)
}

// SecureDir makes dir private, whatever made it: a directory (created
// 0700 when missing, the last element never a symlink) owned by the
// agent's user (root in the chart) and mode 0700, both set through a
// descriptor of the directory itself. An error means dir cannot be made
// private.
func SecureDir(dir string) error {
	// Resolved before anything is made (ResolveDir): a ".." after a
	// symlink is the kernel's, and without a trailing "/" the open below
	// does not follow a last element that is a symlink.
	dir = ResolveDir(dir)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	fd, err := syscall.Open(dir, syscall.O_RDONLY|syscall.O_DIRECTORY|syscall.O_NOFOLLOW|syscall.O_CLOEXEC, 0)
	if err != nil {
		return fmt.Errorf("toollog: open %s as a directory, no symlink: %w", dir, err)
	}
	defer func() { _ = syscall.Close(fd) }()
	var st syscall.Stat_t
	if err := syscall.Fstat(fd, &st); err != nil {
		return err
	}
	if uid := os.Geteuid(); int(st.Uid) != uid {
		if err := syscall.Fchown(fd, uid, os.Getegid()); err != nil {
			return fmt.Errorf("toollog: %s is owned by uid %d, not %d: %w", dir, st.Uid, uid, err)
		}
	}
	if st.Mode&0o7777 != 0o700 {
		if err := syscall.Fchmod(fd, 0o700); err != nil {
			return fmt.Errorf("toollog: chmod %s 0700: %w", dir, err)
		}
	}
	return nil
}

// privateDir makes root/parts..., each directory below root 0700, and
// root too (0700) when it does not exist yet; an existing root keeps its
// mode (the operator's mount).
func privateDir(root string, parts ...string) (string, error) {
	if err := os.MkdirAll(root, 0o700); err != nil {
		return "", err
	}
	dir := root
	for _, p := range parts {
		dir = filepath.Join(dir, p)
		if err := os.Mkdir(dir, 0o700); err != nil && !errors.Is(err, fs.ErrExist) {
			return "", err
		}
		fi, err := os.Lstat(dir)
		if err != nil || !fi.IsDir() {
			return "", fmt.Errorf("toollog: %s is not a directory", dir)
		}
		if err := os.Chmod(dir, 0o700); err != nil {
			return "", err
		}
	}
	return dir, nil
}

// copyRegular copies the regular file src (opened without following a
// symlink), within MaxBytes, as name in dir (place), and returns where.
func copyRegular(src, dir, name string, allowNew bool) (string, bool, error) {
	f, err := os.OpenFile(src, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0) //nolint:gosec // a failed run's own file, no symlink followed
	if err != nil {
		return "", false, err
	}
	defer func() { _ = f.Close() }()
	fi, err := f.Stat()
	if err != nil {
		return "", false, err
	}
	if !fi.Mode().IsRegular() {
		return "", false, fmt.Errorf("toollog: %s is not a regular file", src)
	}
	var parts [][]byte
	if size := fi.Size(); size <= MaxBytes {
		b, rerr := io.ReadAll(io.LimitReader(f, MaxBytes))
		if rerr != nil {
			return "", false, rerr
		}
		parts = [][]byte{b}
	} else {
		head := make([]byte, MaxBytes/2)
		tail := make([]byte, MaxBytes/2)
		if _, rerr := f.ReadAt(head, 0); rerr != nil {
			return "", false, rerr
		}
		if _, rerr := f.ReadAt(tail, size-int64(len(tail))); rerr != nil && !errors.Is(rerr, io.EOF) {
			return "", false, rerr
		}
		parts = bounded(head, tail, size)
	}
	return place(dir, name, parts, allowNew)
}

// errRunFull: the run directory holds keptFiles files.
var errRunFull = fmt.Errorf("toollog: the run already holds %d files", keptFiles)

// place writes parts as name in dir, a new 0600 file, and returns its
// path and whether it made one. A file already there with the same
// content is taken as this one (a copy an interrupted run made); one with
// other content keeps its name, and parts go under name.1, name.2, ...:
// never dropped for a name. Without allowNew (the run is full) only a
// same-content copy already there is taken.
func place(dir, name string, parts [][]byte, allowNew bool) (string, bool, error) {
	want := bytes.Join(parts, nil)
	for i := range nameTries {
		n := name
		if i > 0 {
			n = fmt.Sprintf("%s.%d", name, i)
		}
		p := filepath.Join(dir, n)
		if !allowNew {
			if sameContent(p, want) {
				return p, false, nil
			}
			continue
		}
		err := writeFile(p, [][]byte{want})
		if err == nil {
			return p, true, nil
		}
		if !errors.Is(err, fs.ErrExist) {
			return "", false, err
		}
		if sameContent(p, want) {
			return p, false, nil
		}
	}
	if !allowNew {
		return "", false, errRunFull
	}
	return "", false, fmt.Errorf("toollog: no free name for %s in %s", name, dir)
}

// countRegular is how many regular files dir holds (not followed).
func countRegular(dir string) int {
	ents, err := os.ReadDir(dir)
	if err != nil {
		return 0
	}
	n := 0
	for _, e := range ents {
		if e.Type().IsRegular() {
			n++
		}
	}
	return n
}

// countMatching is how many regular files under src match, and entries
// that could not be read: what KeepFailed could not keep when it keeps
// nothing.
func countMatching(src string, match func(string) bool) int {
	n := 0
	_ = filepath.WalkDir(src, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || (d.Type().IsRegular() && match(d.Name())) {
			n++
		}
		return nil
	})
	return n
}

// sameContent reports whether p is a regular file (not followed) holding
// exactly want.
func sameContent(p string, want []byte) bool {
	f, err := os.OpenFile(p, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0) //nolint:gosec // a name under the tool log's own directory
	if err != nil {
		return false
	}
	defer func() { _ = f.Close() }()
	fi, err := f.Stat()
	if err != nil || !fi.Mode().IsRegular() || fi.Size() != int64(len(want)) {
		return false
	}
	got, err := io.ReadAll(io.LimitReader(f, int64(len(want))+1))
	return err == nil && bytes.Equal(got, want)
}

// writeFile writes parts to dst, a new 0600 file; a write that fails
// leaves nothing.
func writeFile(dst string, parts [][]byte) error {
	f, err := os.OpenFile(dst, os.O_CREATE|os.O_EXCL|os.O_WRONLY|syscall.O_NOFOLLOW, 0o600) //nolint:gosec // a name under the tool log's own directory
	if err != nil {
		return err
	}
	werr := f.Chmod(0o600)
	for _, b := range parts {
		if werr != nil {
			break
		}
		_, werr = f.Write(b)
	}
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		_ = os.Remove(dst)
	}
	return werr
}

// bounded is head and tail, the ends of total bytes, with the gap between
// them marked, in at most MaxBytes: the tail gives up the room the gap's
// line takes.
func bounded(head, tail []byte, total int64) [][]byte {
	dropped := total - int64(len(head)) - int64(len(tail))
	if dropped <= 0 && int64(len(head)+len(tail)) <= MaxBytes {
		return [][]byte{head, tail}
	}
	cut := 0
	var gap string
	for {
		gap = fmt.Sprintf("\n… %d bytes not kept …\n", dropped+int64(cut))
		over := len(head) + len(gap) + len(tail) - cut - MaxBytes
		if over <= 0 {
			break
		}
		cut += over
	}
	return [][]byte{head, []byte(gap), tail[min(cut, len(tail)):]}
}

// pruneRuns keeps the newest keep run directories under dir.
func pruneRuns(dir string, keep int) {
	ents, err := os.ReadDir(dir)
	if err != nil || len(ents) <= keep {
		return
	}
	type run struct {
		name string
		at   time.Time
	}
	var runs []run
	for _, e := range ents {
		if fi, ierr := e.Info(); ierr == nil && e.IsDir() {
			runs = append(runs, run{e.Name(), fi.ModTime()})
		}
	}
	sort.Slice(runs, func(i, j int) bool { return runs[i].at.After(runs[j].at) })
	for _, r := range runs[min(keep, len(runs)):] {
		_ = os.RemoveAll(filepath.Join(dir, r.name))
	}
}

// enforceBounds holds two budgets under root, each to MaxFiles files and
// MaxTotalBytes bytes, oldest files removed first, never one of keep
// (just written), then removes the directories that emptied:
//   - the kept logs: every file outside WorkDir;
//   - unowned work: the files of work directories no live run of this
//     process owns (an earlier agent process opened them: a crash, or a
//     restore that outlived a rollout).
//
// Each is pruned only on account of its own files, so a kept log is
// never removed for a work directory's bytes. A live run's work directory
// (NewWork until Remove) is its tool's: neither counted nor touched.
func enforceBounds(root string, keep ...string) {
	var kept, unowned budget
	var dirs []string
	work := filepath.Join(root, WorkDir)
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			// No work directory is removed here, even empty (a tool may
			// still create files in it): Remove and Sweep do that.
			if p != root && p != work && filepath.Dir(p) != work && !strings.HasPrefix(p, work+"/") {
				dirs = append(dirs, p)
			}
			return nil
		}
		fi, ierr := d.Info()
		if ierr != nil {
			return nil
		}
		into := &kept
		if rel, err := filepath.Rel(work, p); err == nil && !strings.HasPrefix(rel, "..") {
			if run, _, _ := strings.Cut(rel, "/"); liveWork[filepath.Join(work, run)] {
				return nil // a live run's: in neither budget
			}
			into = &unowned
		}
		into.add(p, fi.Size(), fi.ModTime())
		return nil
	})
	kept.prune(keep)
	unowned.prune(keep)
	for i := len(dirs) - 1; i >= 0; i-- {
		_ = os.Remove(dirs[i]) // only an empty one goes
	}
}

// budget is one set of files held to MaxFiles and MaxTotalBytes.
type budget struct {
	files []budgetFile
	total int64
}

type budgetFile struct {
	path string
	size int64
	at   time.Time
}

func (b *budget) add(p string, size int64, at time.Time) {
	b.files = append(b.files, budgetFile{p, size, at})
	b.total += size
}

// prune removes b's oldest files, never one of keep, until b is within
// the caps.
func (b *budget) prune(keep []string) {
	n := len(b.files)
	if n <= MaxFiles && b.total <= MaxTotalBytes {
		return
	}
	sort.SliceStable(b.files, func(i, j int) bool { return b.files[i].at.Before(b.files[j].at) })
	for _, f := range b.files {
		if n <= MaxFiles && b.total <= MaxTotalBytes {
			break
		}
		if contains(keep, f.path) {
			continue
		}
		if os.Remove(f.path) == nil {
			n--
			b.total -= f.size
		}
	}
}

func contains(s []string, v string) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}
