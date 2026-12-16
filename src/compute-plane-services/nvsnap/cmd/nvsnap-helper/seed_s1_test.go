// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// S1, one writer: the external review's reproductions, run against the
// helper in a child process (seedChild) over a temporary root, each
// judged by the final state on disk. They use only the helper's command
// line, so the same file runs against the helper before the change.

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"golang.org/x/sys/unix"
)

// outsideState is a file and a directory outside every seed's root, whose
// bytes, modes, times and entries a seed must never change.
type outsideState struct {
	dir, file string
	dirMode   fs.FileMode
	fileMode  fs.FileMode
	mtime     time.Time
	entries   string
}

func newOutsideState(t *testing.T) outsideState {
	t.Helper()
	o := outsideState{dir: t.TempDir()}
	o.file = filepath.Join(o.dir, "k.so")
	if err := os.WriteFile(o.file, []byte("precious"), 0o600); err != nil {
		t.Fatal(err)
	}
	old := time.Date(2020, 1, 2, 3, 4, 5, 0, time.UTC)
	if err := os.Chtimes(o.file, old, old); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(o.dir, 0o700); err != nil {
		t.Fatal(err)
	}
	return o.snapshot(t)
}

func (o outsideState) snapshot(t *testing.T) outsideState {
	t.Helper()
	fi, err := os.Lstat(o.file)
	if err != nil {
		t.Fatal(err)
	}
	di, err := os.Lstat(o.dir)
	if err != nil {
		t.Fatal(err)
	}
	ents, _ := os.ReadDir(o.dir)
	var names []string
	for _, e := range ents {
		names = append(names, e.Name())
	}
	o.fileMode, o.mtime, o.dirMode, o.entries = fi.Mode(), fi.ModTime(), di.Mode(), strings.Join(names, ",")
	return o
}

// unchanged fails when anything of o changed.
func (o outsideState) unchanged(t *testing.T, what string) {
	t.Helper()
	now := o.snapshot(t)
	if now.fileMode != o.fileMode || !now.mtime.Equal(o.mtime) || readOr(o.file) != "precious" {
		t.Errorf("%s: the outside file changed: mode %v (was %v), mtime %v (was %v), %q", what, now.fileMode, o.fileMode, now.mtime, o.mtime, readOr(o.file))
	}
	if now.dirMode != o.dirMode || now.entries != o.entries {
		t.Errorf("%s: the outside directory changed: mode %v (was %v), entries %q (was %q)", what, now.dirMode, o.dirMode, now.entries, o.entries)
	}
}

// swapper is another writer of the destination: on every file created or
// moved into a directory it watches (inotify), it puts a link to target
// in its place. It watches the directories under root as they appear,
// the helper's own included.
type swapper struct {
	fd     int
	target string
	mu     sync.Mutex
	wds    map[int]string
	swaps  atomic.Int64
	stop   atomic.Bool
	done   chan struct{}
}

func startSwapper(t *testing.T, root, target string) *swapper {
	t.Helper()
	fd, err := unix.InotifyInit1(unix.IN_CLOEXEC | unix.IN_NONBLOCK)
	if err != nil {
		t.Skipf("inotify: %v", err)
	}
	s := &swapper{fd: fd, target: target, wds: map[int]string{}, done: make(chan struct{})}
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err == nil && d.IsDir() {
			s.watch(p)
		}
		return nil
	})
	go s.run()
	return s
}

func (s *swapper) watch(p string) {
	wd, err := unix.InotifyAddWatch(s.fd, p, unix.IN_CREATE|unix.IN_MOVED_TO|unix.IN_ONLYDIR)
	if err == nil {
		s.mu.Lock()
		s.wds[wd] = p
		s.mu.Unlock()
	}
}

func (s *swapper) run() {
	defer close(s.done)
	buf := make([]byte, 64<<10)
	for !s.stop.Load() {
		n, err := unix.Read(s.fd, buf)
		if err != nil || n <= 0 {
			time.Sleep(200 * time.Microsecond)
			continue
		}
		for off := 0; off+unix.SizeofInotifyEvent <= n; {
			ev := (*unix.InotifyEvent)(unsafe.Pointer(&buf[off]))
			nameBytes := buf[off+unix.SizeofInotifyEvent : off+unix.SizeofInotifyEvent+int(ev.Len)]
			off += unix.SizeofInotifyEvent + int(ev.Len)
			name := strings.TrimRight(string(nameBytes), "\x00")
			s.mu.Lock()
			dir := s.wds[int(ev.Wd)]
			s.mu.Unlock()
			if dir == "" || name == "" {
				continue
			}
			p := filepath.Join(dir, name)
			if ev.Mask&unix.IN_ISDIR != 0 {
				s.watch(p)
				continue
			}
			var st unix.Stat_t
			if unix.Lstat(p, &st) != nil || st.Mode&unix.S_IFMT != unix.S_IFREG {
				continue
			}
			if unix.Unlink(p) == nil && unix.Symlink(s.target, p) == nil {
				s.swaps.Add(1)
			}
		}
	}
}

func (s *swapper) close() int64 {
	s.stop.Store(true)
	<-s.done
	_ = unix.Close(s.fd)
	return s.swaps.Load()
}

// Review P1: a writer that swaps the seed's copy for a link to an outside
// file, while it is written or as soon as it is in place, never gets the
// outside file's mode, times or bytes changed: owner, mode and times are
// given through the copy's own descriptor, never a path.
func TestS1SwappedCopyChangesNothingOutside(t *testing.T) {
	out := newOutsideState(t)
	set := t.TempDir()
	files := map[string]string{}
	for i := range 60 {
		files[fmt.Sprintf("triton/k%03d.so", i)] = strings.Repeat("x", 64<<10)
	}
	writeTree(t, set, files)
	for p := range files {
		if err := os.Chmod(filepath.Join(set, p), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	dst := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dst, "triton"), 0o777); err != nil {
		t.Fatal(err)
	}
	s := startSwapper(t, dst, out.file)
	code, log := seedChild(t, []string{"--from", set, "--to", dst, "--label", "rank 0", "--keep-owners"})
	swaps := s.close()
	t.Logf("exit %d, %d swaps", code, swaps)
	if swaps == 0 {
		t.Fatalf("the other writer swapped nothing; the test proves nothing\n%s", log)
	}
	out.unchanged(t, "merge seed with --keep-owners")
}

// Review P1 (inherited): a directory link already in the destination
// never redirects a copy, a chmod or a chown, with or without
// --keep-owners. The other entries of the set are still copied.
func TestS1DirectoryLinkInTheDestinationRedirectsNothing(t *testing.T) {
	for _, exact := range []bool{false, true} {
		out := newOutsideState(t)
		set := t.TempDir()
		writeTree(t, set, map[string]string{"triton/k.so": "kernel", "triton/sub/m.so": "module", "other/a.py": "a"})
		dst := t.TempDir()
		if err := os.Symlink(out.dir, filepath.Join(dst, "triton")); err != nil {
			t.Fatal(err)
		}
		args := []string{"--from", set, "--to", dst, "--label", "rank 0"}
		if exact {
			args = append(args, "--keep-owners")
		}
		if code, log := seedChild(t, args); code != 0 {
			t.Fatalf("exact=%v: exit %d\n%s", exact, code, log)
		}
		out.unchanged(t, fmt.Sprintf("exact=%v", exact))
		if got := readOr(filepath.Join(dst, "other", "a.py")); got != "a" {
			t.Errorf("exact=%v: other/a.py reads %q", exact, got)
		}
		if l, err := os.Readlink(filepath.Join(dst, "triton")); err != nil || l != out.dir {
			t.Errorf("exact=%v: the destination's own link was changed: %q %v", exact, l, err)
		}
	}
}

// A destination root that is itself a link (or reached through one) is
// not written through: the seed refuses it and the outside is unchanged.
func TestS1DestinationRootThroughALinkIsRefused(t *testing.T) {
	for _, gen := range []bool{false, true} {
		out := newOutsideState(t)
		parent := t.TempDir()
		dst := filepath.Join(parent, "cachedir")
		if err := os.Symlink(out.dir, dst); err != nil {
			t.Fatal(err)
		}
		var args []string
		if gen {
			c := newCapture(t, map[string]string{ti + "/k.so": "kernel"}, nil)
			args = c.args(dst)
		} else {
			set := t.TempDir()
			writeTree(t, set, map[string]string{"k.so": "kernel"})
			args = []string{"--from", set, "--to", dst, "--label", "rank 0", "--index", ".nvsnap-seeded"}
		}
		if code, log := seedChild(t, args); code != 0 {
			t.Fatalf("gen=%v: exit %d\n%s", gen, code, log)
		}
		out.unchanged(t, fmt.Sprintf("gen=%v", gen))
		// Below a link, a root the seed would have to make is not made.
		dst2 := filepath.Join(dst, "made", "here")
		args[3] = dst2
		if code, log := seedChild(t, args); code != 0 {
			t.Fatalf("gen=%v: exit %d\n%s", gen, code, log)
		}
		out.unchanged(t, fmt.Sprintf("gen=%v, a root under a link", gen))
	}
}

// Review P2: a seeded file whose name looks like a copy the helper once
// wrote (.nvsnap-copy-<16 hex>) is the cache's own and stays when a later
// seed's set omits it: no cleanup matches names in the cachedir.
func TestS1SeededFileNamedLikeACopySurvivesALaterSeed(t *testing.T) {
	const name = ".nvsnap-copy-0123456789abcdef"
	dst := t.TempDir()
	set1 := t.TempDir()
	writeTree(t, set1, map[string]string{name: "seeded", "triton/" + name: "seeded too", "a.py": "1"})
	if code, log := seedChild(t, []string{"--from", set1, "--to", dst, "--label", "first", "--index", ".nvsnap-seeded"}); code != 0 {
		t.Fatalf("exit %d\n%s", code, log)
	}
	set2 := t.TempDir()
	writeTree(t, set2, map[string]string{"a.py": "2"})
	if code, log := seedChild(t, []string{"--from", set2, "--to", dst, "--label", "second", "--index", ".nvsnap-seeded"}); code != 0 {
		t.Fatalf("exit %d\n%s", code, log)
	}
	for p, want := range map[string]string{name: "seeded", "triton/" + name: "seeded too", "a.py": "2"} {
		if got := readOr(filepath.Join(dst, filepath.FromSlash(p))); got != want {
			t.Errorf("%s reads %q, want %q", p, got, want)
		}
	}
}

// fdCount is the number of descriptors this process holds.
func fdCount(t *testing.T) int {
	t.Helper()
	ents, err := os.ReadDir("/proc/self/fd")
	if err != nil {
		t.Skipf("no /proc/self/fd: %v", err)
	}
	return len(ents)
}

// 200 generation seeds of two captures in turn, and 200 merge seeds:
// each generation seed leaves only `current` and its generation in the
// generation root, the engine reads the capture just seeded, and the
// process holds as many descriptors after as before.
func TestS1TwoHundredSeedCyclesLeaveNothingBehind(t *testing.T) {
	const cycles = 200
	caps := []capture{
		newCapture(t, map[string]string{ti + "/a/k.so": "kernel a", ti + "/loader.py": "loader a"}, nil),
		newCapture(t, map[string]string{ti + "/b/k.so": "kernel b", ti + "/loader.py": "loader b"}, nil),
	}
	dst := t.TempDir()
	set := t.TempDir()
	writeTree(t, set, map[string]string{"triton/k.so": "kernel", "x/y/z.py": "z"})
	mdst := t.TempDir()
	quiet(t, func() {
		seedCmd(caps[1].args(dst)) // the first open of every lazily opened file
		seedCmd([]string{"--from", set, "--to", mdst, "--label", "merge", "--index", ".nvsnap-seeded"})
	})
	before := fdCount(t)
	for i := range cycles {
		c := caps[i%2]
		// A recapture each time: another marker, so another generation.
		if err := os.Remove(c.marker); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(c.marker, []byte(c.gen(t)), 0o644); err != nil {
			t.Fatal(err)
		}
		quiet(t, func() {
			seedCmd(c.args(dst))
			seedCmd([]string{"--from", set, "--to", mdst, "--label", "merge", "--index", ".nvsnap-seeded"})
		})
		want := "loader " + string("ab"[i%2])
		if got := readOr(filepath.Join(dst, ti, "loader.py")); got != want {
			t.Fatalf("cycle %d: the engine reads %q, want %q", i, got, want)
		}
		ents, err := os.ReadDir(filepath.Join(dst, genRootName))
		if err != nil {
			t.Fatal(err)
		}
		var names []string
		for _, e := range ents {
			names = append(names, e.Name())
		}
		if len(names) != 2 || !strings.Contains(strings.Join(names, " "), currentName) {
			t.Fatalf("cycle %d: the generation root holds %v; want only %s and its generation", i, names, currentName)
		}
		if ents, _ := os.ReadDir(filepath.Join(mdst, genRootName)); len(ents) != 0 {
			var left []string
			for _, e := range ents {
				left = append(left, e.Name())
			}
			t.Fatalf("cycle %d: the merge seed left %v in its generation root", i, left)
		}
	}
	if after := fdCount(t); after != before {
		t.Errorf("%d descriptors before %d seed cycles, %d after", before, cycles, after)
	}
}

// quiet runs f with stdout and stderr sent to /dev/null.
func quiet(t *testing.T, f func()) {
	t.Helper()
	null, err := os.OpenFile(os.DevNull, os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = null.Close() }()
	so, se := os.Stdout, os.Stderr
	os.Stdout, os.Stderr = null, null
	defer func() { os.Stdout, os.Stderr = so, se }()
	f()
}
