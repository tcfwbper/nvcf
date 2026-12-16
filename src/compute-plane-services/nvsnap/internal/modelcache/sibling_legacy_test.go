// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package modelcache

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

// oldShape rewrites gen's manifest as a build from before Manifest.Linked
// (and Manifest.Rule) wrote it: no "linked", no "rule".
func oldShape(t *testing.T, gen string) {
	t.Helper()
	p := filepath.Join(gen, ManifestFile)
	b, err := os.ReadFile(p)
	must(t, err)
	var raw map[string]any
	must(t, json.Unmarshal(b, &raw))
	delete(raw, "linked")
	delete(raw, "rule")
	b, err = json.Marshal(raw)
	must(t, err)
	must(t, os.WriteFile(p, b, 0o644))
}

// A link an earlier build made to a sibling's copy records no Linked:
// read as is, it is an ordinary copy, seeded without the owner check and
// copied by a stream with the sibling download's owners. A generation
// whose files share inodes with another key's, and were made before its
// tree (a link), is marked. The sibling's copy it shares them with, whose
// files were made in its own tree, is the original and stays the key's
// own. A copy sharing nothing is left alone.
func TestMarkLinksMarksCopiesSharingFilesWithAnotherKey(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	sgen := harvest(t, s, "ksib", modelTree(t))
	sm, err := ReadManifest(sgen)
	must(t, err)
	afterATick()
	lgen, err := s.Link("kworker", sgen, sm, Limits{})
	must(t, err)
	other := harvest(t, s, "kother", modelTree(t))
	for _, g := range []string{sgen, lgen, other} {
		oldShape(t, g)
	}
	if m, err := ReadManifest(lgen); err != nil || m.Linked {
		t.Fatalf("fixture: the old-shape link reads linked=%v (%v)", m.Linked, err)
	}

	marked, err := s.MarkLinks()
	must(t, err)
	if len(marked) != 1 || marked[0] != lgen {
		t.Fatalf("marked %v, want only the link %s", marked, lgen)
	}
	for g, linked := range map[string]bool{sgen: false, lgen: true, other: false} {
		m, err := ReadManifest(g)
		must(t, err)
		if m.Linked != linked {
			t.Fatalf("%s: linked = %v, want %v", filepath.Base(filepath.Dir(g)), m.Linked, linked)
		}
		if !m.Complete || m.Bytes != sm.Bytes || len(m.Entries) != len(sm.Entries) {
			t.Fatalf("%s: the manifest changed beyond linked: %+v", filepath.Base(filepath.Dir(g)), m)
		}
	}
	// Once marked, nothing more to do.
	if again, err := s.MarkLinks(); err != nil || len(again) != 0 {
		t.Fatalf("a second pass marked %v (%v)", again, err)
	}
}

// A link this build made is marked on the link side only: the sibling's
// own copy it shares files with is the original and stays the key's own,
// on every restart. An earlier build's link beside it (unmarked, newer
// than the original) is marked.
func TestMarkLinksLeavesTheOriginalOfAMarkedLink(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	sgen := harvest(t, s, "ksib", modelTree(t))
	sm, err := ReadManifest(sgen)
	must(t, err)
	afterATick()
	if _, err := s.Link("knew", sgen, sm, Limits{}); err != nil {
		t.Fatal(err)
	}
	if marked, err := s.MarkLinks(); err != nil || len(marked) != 0 {
		t.Fatalf("marked %v (%v); a current link and its original need nothing", marked, err)
	}
	if m, _ := ReadManifest(sgen); m.Linked {
		t.Fatal("the original of a link was marked linked")
	}
	old, err := s.Link("kold", sgen, sm, Limits{})
	must(t, err)
	oldShape(t, old)
	marked, err := s.MarkLinks()
	must(t, err)
	if len(marked) != 1 || marked[0] != old {
		t.Fatalf("marked %v, want only the earlier build's link %s", marked, old)
	}
	if m, _ := ReadManifest(sgen); m.Linked {
		t.Fatal("the original of a link was marked linked")
	}
}

// afterATick waits past the file system's timestamp granularity, so a
// link made next is made later than the files it links.
func afterATick() { time.Sleep(50 * time.Millisecond) }

// When the original of earlier build's links is gone (its key evicted),
// the links left share files with each other only: none of them made its
// files in its own tree, and the oldest is no original. Every one is
// marked, with or without a link this build made beside them.
func TestMarkLinksMarksEveryLinkWhenTheOriginalIsGone(t *testing.T) {
	for _, current := range []bool{false, true} {
		s := &Store{Root: t.TempDir()}
		sgen := harvest(t, s, "ksib", modelTree(t))
		sm, err := ReadManifest(sgen)
		must(t, err)
		afterATick()
		w1, err := s.Link("kw1", sgen, sm, Limits{})
		must(t, err)
		oldShape(t, w1)
		w2, err := s.Link("kw2", sgen, sm, Limits{})
		must(t, err)
		want := []string{w1}
		if !current {
			oldShape(t, w2)
			want = append(want, w2)
		}
		must(t, s.EvictKey("ksib"))
		marked, err := s.MarkLinks()
		must(t, err)
		sort.Strings(want)
		if len(marked) != len(want) || marked[0] != want[0] || marked[len(marked)-1] != want[len(want)-1] {
			t.Fatalf("this build's link %v: marked %v, want %v", current, marked, want)
		}
		for _, g := range []string{w1, w2} {
			if m, err := ReadManifest(g); err != nil || !m.Linked {
				t.Fatalf("this build's link %v: %s left unmarked (%v)", current, filepath.Base(filepath.Dir(g)), err)
			}
		}
	}
}

// A birth time of zero seconds is no birth time: some file systems set
// the statx flag and leave the time empty. Taken as a time, every file
// would look made before its tree, and an original would be marked.
func TestBirthTakesAZeroBirthTimeAsUnknown(t *testing.T) {
	defer func(f func(int, string, int, int, *unix.Statx_t) error) { statx = f }(statx)
	statx = func(_ int, _ string, _ int, _ int, st *unix.Statx_t) error {
		*st = unix.Statx_t{Mask: unix.STATX_BTIME}
		return nil
	}
	if at, ok := birth(t.TempDir()); ok {
		t.Fatalf("a zero birth time is taken as %v", at)
	}
	statx = func(_ int, _ string, _ int, _ int, st *unix.Statx_t) error {
		*st = unix.Statx_t{Mask: unix.STATX_BTIME, Btime: unix.StatxTimestamp{Sec: 1700000000}}
		return nil
	}
	if at, ok := birth(t.TempDir()); !ok || at.Unix() != 1700000000 {
		t.Fatalf("a birth time reads %v (%v)", at, ok)
	}
}

// noBirthTimes makes the file system record no birth time until the test
// ends.
func noBirthTimes(t *testing.T) {
	t.Helper()
	old := birth
	birth = func(string) (time.Time, bool) { return time.Time{}, false }
	t.Cleanup(func() { birth = old })
}

// With no birth time and no marked link in the group, the original cannot
// be told from the links: every member is marked.
func TestMarkLinksWithoutBirthTimesMarksTheWholeGroup(t *testing.T) {
	noBirthTimes(t)
	s := &Store{Root: t.TempDir()}
	sgen := harvest(t, s, "ksib", modelTree(t))
	sm, err := ReadManifest(sgen)
	must(t, err)
	lgen, err := s.Link("kworker", sgen, sm, Limits{})
	must(t, err)
	oldShape(t, sgen)
	oldShape(t, lgen)
	marked, err := s.MarkLinks()
	must(t, err)
	want := []string{sgen, lgen}
	sort.Strings(want)
	if len(marked) != 2 || marked[0] != want[0] || marked[1] != want[1] {
		t.Fatalf("marked %v, want the whole group %v", marked, want)
	}
}

// With no birth time, a link this build made says its original was there
// when it was made: the oldest unmarked member is that original and stays
// unmarked; an earlier build's newer link is marked.
func TestMarkLinksWithoutBirthTimesLeavesTheOldestBesideAMarkedLink(t *testing.T) {
	noBirthTimes(t)
	s := &Store{Root: t.TempDir()}
	sgen := harvest(t, s, "ksib", modelTree(t))
	sm, err := ReadManifest(sgen)
	must(t, err)
	if _, err := s.Link("knew", sgen, sm, Limits{}); err != nil {
		t.Fatal(err)
	}
	old, err := s.Link("kold", sgen, sm, Limits{})
	must(t, err)
	oldShape(t, old)
	oldShape(t, sgen)
	marked, err := s.MarkLinks()
	must(t, err)
	if len(marked) != 1 || marked[0] != old {
		t.Fatalf("marked %v, want only the earlier build's link %s", marked, old)
	}
	if m, _ := ReadManifest(sgen); m.Linked {
		t.Fatal("the oldest member beside a marked link was marked")
	}
}
