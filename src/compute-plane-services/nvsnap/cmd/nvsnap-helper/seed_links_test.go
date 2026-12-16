// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math/rand"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"syscall"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/cachedirlayout"
)

// captureLive captures the live cachedir at live as the agent does
// (copyCachedirCapture): the compile caches and the directories above
// them, every link recorded with the place the kernel resolves it to from
// where it is (cachedirlayout.ResolveLink, the cachedir mounted at live).
func captureLive(t *testing.T, live string) capture {
	t.Helper()
	c := capture{dir: t.TempDir()}
	c.tree = filepath.Join(c.dir, "tree")
	c.manifest = filepath.Join(c.dir, "nvsnap-cachedir.json")
	c.marker = filepath.Join(t.TempDir(), "ready")
	root, err := os.OpenRoot(live)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = root.Close() }()
	m := cachedirlayout.Manifest{Format: cachedirlayout.ManifestFormat, Files: []cachedirlayout.ManifestFile{},
		Links: map[string]string{}, Root: live, Resolved: map[string]string{}}
	allowed := func(rel string, dir bool) bool {
		for _, a := range cachedirlayout.Consumers() {
			if rel == a || strings.HasPrefix(rel, a+"/") || dir && (rel == "." || strings.HasPrefix(a, rel+"/")) {
				return true
			}
		}
		return false
	}
	err = fs.WalkDir(root.FS(), ".", func(rel string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !allowed(rel, d.IsDir()) {
			if d.IsDir() {
				return fs.SkipDir
			}
			return nil
		}
		dst := filepath.Join(c.tree, filepath.FromSlash(rel))
		switch {
		case d.IsDir():
			if rel != "." {
				m.Dirs = append(m.Dirs, rel)
			}
			return os.MkdirAll(dst, 0o755)
		case d.Type()&fs.ModeSymlink != 0:
			target, err := root.Readlink(rel)
			if err != nil {
				return err
			}
			m.Links[rel] = target
			if r, ok := cachedirlayout.ResolveLink(root, live, rel); ok {
				m.Resolved[rel] = r
			}
		case d.Type().IsRegular():
			b, err := root.ReadFile(rel)
			if err != nil {
				return err
			}
			m.Files = append(m.Files, cachedirlayout.ManifestFile{Path: rel, Size: int64(len(b))})
			return os.WriteFile(dst, b, 0o644)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := cachedirlayout.CheckManifest(m, cachedirlayout.Consumers()); err != nil {
		t.Fatalf("the capture's own check refuses it: %v", err)
	}
	b, _ := json.Marshal(m)
	if err := os.WriteFile(c.manifest, b, 0o644); err != nil {
		t.Fatal(err)
	}
	c.mark(t)
	return c
}

// readAs is what a read of p gives: a file's content, a directory's names
// (a seed's own generation root left out), or the errno the walk failed
// with.
func readAs(p string) string {
	fi, err := os.Stat(p)
	if err == nil && fi.IsDir() {
		ents, derr := os.ReadDir(p)
		if derr != nil {
			return "dir error " + errnoOf(derr)
		}
		var names []string
		for _, e := range ents {
			if e.Name() != cachedirlayout.GenerationRoot {
				names = append(names, e.Name())
			}
		}
		return "dir " + strings.Join(names, ",")
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return "error " + errnoOf(err)
	}
	return "file " + string(b)
}

func errnoOf(err error) string {
	var e syscall.Errno
	if errors.As(err, &e) {
		return e.Error()
	}
	return err.Error()
}

// cacheEntries lists every entry under the compile caches of live, links
// not followed.
func cacheEntries(t *testing.T, live string) []string {
	t.Helper()
	var out []string
	for _, c := range cachedirlayout.Consumers() {
		_ = filepath.WalkDir(filepath.Join(live, c), func(p string, d fs.DirEntry, err error) error {
			if err == nil {
				rel, _ := filepath.Rel(live, p)
				out = append(out, filepath.ToSlash(rel))
			}
			return nil
		})
	}
	sort.Strings(out)
	return out
}

// seedLiveAgain reads every entry of the compile caches of live, captures
// it (captureLive), takes the compile caches away (a new pod at the same
// path: what the image and its initializers supply stays) and seeds the
// capture back. It returns each entry's read before and after; reason is
// the seed's.
func seedLiveAgain(t *testing.T, live string) (before, after map[string]string, reason string) {
	t.Helper()
	before, after = map[string]string{}, map[string]string{}
	entries := cacheEntries(t, live)
	for _, e := range entries {
		before[e] = readAs(filepath.Join(live, e))
	}
	c := captureLive(t, live)
	for _, cons := range cachedirlayout.Consumers() {
		if err := os.RemoveAll(filepath.Join(live, cons)); err != nil {
			t.Fatal(err)
		}
	}
	quiet(t, func() { _, reason = seedGeneration(c.opts(live)) })
	for _, e := range entries {
		after[e] = readAs(filepath.Join(live, e))
	}
	return before, after, reason
}

// The reviewer's table (P2-1 of the review of b3fc0b64b): a link means
// what the kernel resolved at capture, a link on the way and a ".." after
// it included. Each entry of the compile caches reads after the seed what
// it read in the capture pod.
func TestS4LinkMeaningIsTheKernelsAtCapture(t *testing.T) {
	const tr = "cache/.triton/cache"
	outside := t.TempDir()
	writeTree(t, outside, map[string]string{"x.py": "outside-x", "sub/keep": "k"})
	for name, tc := range map[string]struct {
		files, links map[string]string
	}{
		"relative through a relative link": {
			files: map[string]string{tr + "/dir/f": "f", tr + "/y": "triton-y", ti + "/y": "inductor-y"},
			links: map[string]string{ti + "/s": "../.triton/cache/dir", ti + "/p": "s/../y"},
		},
		"relative through an absolute link": {
			files: map[string]string{ti + "/x.py": "inductor-x"},
			links: map[string]string{ti + "/s": filepath.Join(outside, "sub"), ti + "/p": "s/../x.py"},
		},
		"relative through a link, then out of its tree": {
			files: map[string]string{ti + "/k": "k"},
			links: map[string]string{ti + "/s": filepath.Join(outside, "sub"), ti + "/p": "s/../../" + filepath.Base(outside) + "/x.py"},
		},
		"to another cache": {
			files: map[string]string{tr + "/dir/y": "tri-dir-y"},
			links: map[string]string{ti + "/o": "../.triton/cache/dir/y"},
		},
		"dangling, leaving the tree": {
			files: map[string]string{ti + "/k": "k"},
			links: map[string]string{ti + "/d": "../nothere"},
		},
		"loop": {
			files: map[string]string{ti + "/k": "k"},
			links: map[string]string{ti + "/a": "b", ti + "/b": "a"},
		},
		"a sibling of the caches an initializer supplies": {
			files: map[string]string{tr + "/x/k.so": "kernel", "cache/.triton/runtime/plugin.py": "module"},
			links: map[string]string{tr + "/x/plugin.py": "../../runtime/plugin.py"},
		},
		"absolute into the cachedir": {
			files: map[string]string{tr + "/z": "z"},
			links: map[string]string{ti + "/abs": "<live>/" + tr + "/z"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			live := filepath.Join(t.TempDir(), "cachedir")
			writeTree(t, live, tc.files)
			for l, target := range tc.links {
				if err := os.MkdirAll(filepath.Dir(filepath.Join(live, l)), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(strings.ReplaceAll(target, "<live>", live), filepath.Join(live, l)); err != nil {
					t.Fatal(err)
				}
			}
			before, after, reason := seedLiveAgain(t, live)
			if reason != "" {
				t.Fatalf("not seeded: %s", reason)
			}
			for e, b := range before {
				if after[e] != b {
					tgt, _ := os.Readlink(filepath.Join(live, e))
					t.Errorf("%s read %q in the capture pod, %q after the seed (target written %q)", e, b, after[e], tgt)
				}
			}
		})
	}
}

// A property of the one rule: for random link graphs (relative and
// absolute links, links through links, ".." through links, dangling links
// and loops, inside the caches, beside them in the cachedir and outside
// it), every entry of the compile caches reads after the seed what it
// read in the capture pod, or fails the same way.
//
// Each graph also holds a library chain inside one compile cache,
// loader.so -> current.so -> version1.so, at random depths (a ".." that
// stays in the cache among them). After the seed, the engine rotates
// current.so atomically to version2.so. The rule pinned here (the
// external review of 63c0ec0e4, decided in CRIU-CAPTURE-FALLBACK.md 2.7):
// every link is seeded as the place the kernel resolved it to at capture,
// so loader.so is flattened and keeps reading version 1, while current.so
// itself, the link the engine switched, reads version 2.
func TestS4RandomLinkGraphsReadTheSameAfterTheSeed(t *testing.T) {
	const graphs = 500
	rng := rand.New(rand.NewSource(4185)) //nolint:gosec // a reproducible test corpus
	base := t.TempDir()
	bad := 0
	kinds := map[string]int{}
	for g := range graphs {
		dir := filepath.Join(base, fmt.Sprint(g))
		live, outside := filepath.Join(dir, "cachedir"), filepath.Join(dir, "outside")
		places := randomLinkGraph(t, rng, live, outside)
		for l, target := range places {
			kinds[linkKind(live, l, target)]++
		}
		loader, current := libraryChain(t, rng, live)
		before, after, reason := seedLiveAgain(t, live)
		if reason != "" {
			t.Errorf("graph %d: not seeded: %s", g, reason)
			bad++
		}
		for _, e := range slices.Sorted(maps.Keys(before)) {
			if after[e] != before[e] {
				tgt, _ := os.Readlink(filepath.Join(live, e))
				t.Errorf("graph %d: %s read %q in the capture pod, %q after the seed (target written %q; graph %v)", g, e, before[e], after[e], tgt, places)
				bad++
			}
		}
		if got := readAs(filepath.Join(live, loader)); got != "file v1" {
			t.Errorf("graph %d: %s reads %q after the seed, before any rotation", g, loader, got)
			bad++
		}
		rotate(t, filepath.Join(live, current), "version2.so")
		if got := readAs(filepath.Join(live, current)); got != "file v2" {
			t.Errorf("graph %d: %s reads %q after its rotation to version2.so", g, current, got)
			bad++
		}
		if got := readAs(filepath.Join(live, loader)); got != "file v1" {
			tgt, _ := os.Readlink(filepath.Join(live, loader))
			t.Errorf("graph %d: after %s is rotated, %s reads %q (its target %q); the seed flattens it to what it resolved to at capture", g, current, loader, got, tgt)
			bad++
		}
		if bad > 20 {
			t.Fatal("too many differences")
		}
		_ = os.RemoveAll(dir)
	}
	t.Logf("%d graphs, links by kind: %v", graphs, kinds)
	for _, k := range []string{"absolute", "relative", "through a link", "'..' through a link", "dangling", "loop"} {
		if kinds[k] == 0 {
			t.Errorf("no link of kind %q in the corpus", k)
		}
	}
}

// linkKind classes the link l (target) of the live cachedir, read before
// any seed, for the corpus count.
func linkKind(live, l, target string) string {
	_, err := os.Stat(filepath.Join(live, l))
	switch {
	case errors.Is(err, syscall.ELOOP):
		return "loop"
	case err != nil:
		return "dangling"
	}
	// A component the walk reaches as a link, before the last one: the
	// path to it, as text, resolved by the kernel.
	at, through := filepath.Join(live, path.Dir(l)), false
	if strings.HasPrefix(target, "/") {
		at = ""
	}
	parts := strings.Split(target, "/")
	for i, n := range parts[:len(parts)-1] {
		at += "/" + n
		if fi, err := os.Lstat(at); err == nil && fi.Mode()&fs.ModeSymlink != 0 {
			through = true
			if slices.Contains(parts[i+1:], "..") {
				return "'..' through a link"
			}
		}
	}
	if through {
		return "through a link"
	}
	if strings.HasPrefix(target, "/") {
		return "absolute"
	}
	return "relative"
}

// randomLinkGraph lays out a random cachedir at live and a world outside
// it, and returns the links it made (path: target).
func randomLinkGraph(t *testing.T, rng *rand.Rand, live, outside string) map[string]string {
	t.Helper()
	cons := cachedirlayout.Consumers()
	dirs := []string{}
	for _, c := range cons {
		dirs = append(dirs, c)
		for i := range rng.Intn(3) {
			dirs = append(dirs, c+"/d"+fmt.Sprint(i))
		}
	}
	// Beside the caches in the cachedir: what an initializer supplies.
	side := []string{"runtime", "cache/other", "cache/.triton/runtime"}
	for _, d := range append(slices.Clone(dirs), side...) {
		if err := os.MkdirAll(filepath.Join(live, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for _, d := range []string{"o", "o/sub"} {
		if err := os.MkdirAll(filepath.Join(outside, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	all := append(slices.Clone(dirs), side...)
	for i := range 4 + rng.Intn(6) {
		d := all[rng.Intn(len(all))]
		writeTree(t, live, map[string]string{d + "/f" + fmt.Sprint(i): fmt.Sprintf("%s/f%d", d, i)})
	}
	writeTree(t, outside, map[string]string{"o/x": "outside-x", "o/sub/y": "outside-y"})
	// A target is a walk the kernel can take from the link's directory:
	// each step an entry of where the walk has got to (a link among them),
	// "..", ".", or a name that is not there.
	floor := filepath.Dir(live) // the graph's own directory: a walk stays under it
	walk := func(from string, n int) string {
		var steps []string
		at := from
		for range n {
			var step string
			real, rerr := filepath.EvalSymlinks(at)
			switch r := rng.Intn(10); {
			case r < 3 && rerr == nil && real != floor:
				step = ".."
			case r == 3:
				step = []string{"missing", ".", ""}[rng.Intn(3)]
			default:
				ents, _ := os.ReadDir(at)
				if len(ents) == 0 {
					step = "missing"
					break
				}
				step = ents[rng.Intn(len(ents))].Name()
			}
			steps = append(steps, step)
			at = filepath.Join(at, step)
		}
		return strings.Join(steps, "/")
	}
	links := map[string]string{}
	for i := range 3 + rng.Intn(6) {
		d := dirs[rng.Intn(len(dirs))]
		l := d + "/l" + fmt.Sprint(i)
		var target string
		switch rng.Intn(7) {
		case 0: // absolute, into the cachedir
			target = path.Join(live, all[rng.Intn(len(all))])
			if rng.Intn(2) == 0 {
				target += "/" + walk(filepath.Join(live, all[0]), 1+rng.Intn(3))
			}
		case 1: // absolute, outside
			target = path.Join(outside, []string{"o", "o/sub", "o/x", "o/sub/y", "nothere"}[rng.Intn(5)])
			if rng.Intn(3) == 0 {
				target += []string{"/", "/.", "/..", "/../x"}[rng.Intn(4)]
			}
		case 2, 3: // through an earlier link, then on (".." often)
			if len(links) > 0 {
				prev := slices.Sorted(maps.Keys(links))[rng.Intn(len(links))]
				target = relTo(d, prev)
				target += "/" + walk(filepath.Join(live, prev), 1+rng.Intn(3))
				break
			}
			fallthrough
		case 4: // a loop: to itself, or to a link that comes back
			if rng.Intn(2) == 0 {
				target = "l" + fmt.Sprint(i)
				break
			}
			if len(links) > 0 {
				prev := slices.Sorted(maps.Keys(links))[rng.Intn(len(links))]
				target = relTo(d, prev)
				break
			}
			fallthrough
		default: // relative, any walk
			target = walk(filepath.Join(live, d), 1+rng.Intn(5))
		}
		if target == "" {
			target = "."
		}
		if err := os.Symlink(target, filepath.Join(live, l)); err != nil {
			t.Fatal(err)
		}
		links[l] = target
	}
	return links
}

// relTo is the relative path from directory dir to p, both under the
// cachedir.
func relTo(dir, p string) string {
	r, _ := filepath.Rel(dir, p)
	return filepath.ToSlash(r)
}

// libraryChain lays out, in one compile cache of live, version1.so and
// version2.so in a directory, current.so -> version1.so beside them, and
// loader.so -> current.so in a random directory of the same cache (a ".."
// that stays in the cache when it is another). It returns the paths of
// loader.so and current.so under live.
func libraryChain(t *testing.T, rng *rand.Rand, live string) (loader, current string) {
	t.Helper()
	cons := cachedirlayout.Consumers()
	c := cons[rng.Intn(len(cons))]
	at := func() string {
		if rng.Intn(2) == 0 {
			return c
		}
		return c + "/lib" + fmt.Sprint(rng.Intn(2))
	}
	lib, from := at(), at()
	writeTree(t, live, map[string]string{lib + "/version1.so": "v1", lib + "/version2.so": "v2"})
	if err := os.MkdirAll(filepath.Join(live, from), 0o755); err != nil {
		t.Fatal(err)
	}
	current, loader = lib+"/current.so", from+"/loader.so"
	if err := os.Symlink("version1.so", filepath.Join(live, current)); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(relTo(from, current), filepath.Join(live, loader)); err != nil {
		t.Fatal(err)
	}
	return loader, current
}

// rotate switches the link at p to target atomically, as an engine
// switching a library does: a new link beside it, renamed over it.
func rotate(t *testing.T, p, target string) {
	t.Helper()
	tmp := filepath.Join(filepath.Dir(p), ".rotate-"+filepath.Base(p))
	if err := os.Symlink(target, tmp); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(tmp, p); err != nil {
		t.Fatal(err)
	}
}
