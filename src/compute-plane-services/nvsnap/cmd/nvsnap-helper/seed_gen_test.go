// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/cachedirlayout"
)

// gens lists the generation directories under dst's generation root.
func gens(t *testing.T, dst string) []string {
	t.Helper()
	m, _ := filepath.Glob(filepath.Join(dst, genRootName, genPrefix+"*"))
	return m
}

// current is the generation dst's pointer names, "" for none.
func current(t *testing.T, dst string) string {
	t.Helper()
	l, err := os.Readlink(filepath.Join(dst, genRootName, currentName))
	if err != nil {
		return ""
	}
	return l
}

// The generation layout: every consumer path is the link to it in the
// current generation, the files are read through them, the index lives in
// the generation and nothing else of the seed is in the cachedir.
func TestGenSeedKeepsAWholeCapture(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a/k.py": "kernel", "cache/.triton/cache/x/t.so": "triton"}, nil)
	dst := t.TempDir()
	seedCmd(c.args(dst))
	cur := current(t, dst)
	if !genNameRE.MatchString(cur) {
		t.Fatalf("current = %q", cur)
	}
	for _, con := range cachedirlayout.Consumers() {
		l, err := os.Readlink(filepath.Join(dst, con))
		if err != nil || l != consumerTarget(con) {
			t.Errorf("consumer %s: %q, %v", con, l, err)
		}
		if fi, err := os.Stat(filepath.Join(dst, con)); err != nil || !fi.IsDir() || fi.Mode().Perm() != 0o777 {
			t.Errorf("consumer %s does not reach an open directory: %v, %v", con, fi, err)
		}
	}
	if got := readOr(filepath.Join(dst, ti, "a", "k.py")); got != "kernel" {
		t.Errorf("k.py: %q", got)
	}
	if got := readOr(filepath.Join(dst, "cache/.triton/cache/x/t.so")); got != "triton" {
		t.Errorf("t.so: %q", got)
	}
	idx := readOr(filepath.Join(dst, genRootName, cur, ".nvsnap-seeded"))
	if !strings.Contains(idx, "cache/torchinductor/a/k.py") || !strings.Contains(idx, "cache/.triton/cache/x/t.so") {
		t.Errorf("index: %q", idx)
	}
	if _, err := os.Lstat(filepath.Join(dst, ".nvsnap-seeded")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("an index was written in the shared cachedir: %v", err)
	}
	if fi, err := os.Stat(filepath.Join(dst, genRootName, cur)); err != nil || fi.Mode().Perm() != 0o755 {
		t.Errorf("the generation is not open to the engine: %v, %v", fi, err)
	}
	ents, _ := os.ReadDir(dst)
	var names []string
	for _, e := range ents {
		names = append(names, e.Name())
	}
	if strings.Join(names, ",") != genRootName+",cache" {
		t.Errorf("the cachedir holds %v", names)
	}
}

// A capture whose tree does not hold what its manifest lists is not
// seeded: no generation is left, nothing points anywhere.
func TestGenSeedRefusesACopyThatDoesNotMatchItsManifest(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "aaaa"}, nil)
	if err := os.WriteFile(filepath.Join(c.tree, ti, "a.bin"), []byte("a"), 0o644); err != nil {
		t.Fatal(err)
	}
	dst := t.TempDir()
	// The refused generation is removed by the build itself, not only by
	// a collection (none runs while the root cannot be synced).
	orig := syncGenRoot
	syncGenRoot = func(int) error { return errors.New("injected EIO") }
	defer func() { syncGenRoot = orig }()
	seedCmd(c.args(dst))
	if cur := current(t, dst); cur != "" {
		t.Errorf("a capture that does not match its manifest is current: %s", cur)
	}
	if g := gens(t, dst); len(g) != 0 {
		t.Errorf("generations left: %v", g)
	}
	if _, err := os.Lstat(filepath.Join(dst, ti)); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("a consumer path was made without a generation: %v", err)
	}
}

// A merge seed never opens a generation seed's root or generations: a
// generation seed refuses a root others can write.
func TestSeedMergeLeavesTheGenerationRootAsItIs(t *testing.T) {
	dst := t.TempDir()
	root := filepath.Join(dst, genRootName)
	writeTree(t, root, map[string]string{genPrefix + "00000000000000aa/tree/x": "y"})
	for _, d := range []string{root, filepath.Join(root, genPrefix+"00000000000000aa")} {
		if err := os.Chmod(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	quiet(t, func() { seedMerge(raceSet(t), dst, "rank 0", ".nvsnap-seeded", false) })
	for _, d := range []string{root, filepath.Join(root, genPrefix+"00000000000000aa")} {
		if fi, err := os.Stat(d); err != nil || fi.Mode().Perm() != 0o755 {
			t.Errorf("%s: %v %v; want 0755", filepath.Base(d), fi.Mode().Perm(), err)
		}
	}
}

// A refused seed keeps the current generation: what the engine reads is
// the earlier seed's, whole.
func TestGenSeedRefusedKeepsTheCurrentGeneration(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "v1"}, nil)
	dst := t.TempDir()
	seedCmd(c.args(dst))
	first := current(t, dst)
	c.write(t, map[string]string{ti + "/a.bin": "v2", ti + "/b.bin": "v2"}, nil)
	_ = os.Remove(filepath.Join(c.tree, ti, "b.bin"))
	seedCmd(c.args(dst))
	if cur := current(t, dst); cur != first {
		t.Errorf("current moved to %s on a refused seed (was %s)", cur, first)
	}
	if got := readOr(filepath.Join(dst, ti, "a.bin")); got != "v1" {
		t.Errorf("a.bin: %q", got)
	}
	if g := gens(t, dst); len(g) != 1 {
		t.Errorf("generations: %v", g)
	}
}

// A new capture flips loader and kernel together: one rename.
func TestGenSeedLinksAndFilesFlipTogether(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/loader.py": "loader v1", ti + "/k-v1/kernel.so": "kernel v1"},
		map[string]string{ti + "/current": "k-v1"})
	dst := t.TempDir()
	seedCmd(c.args(dst))
	c.write(t, map[string]string{ti + "/loader.py": "loader v2", ti + "/k-v2/kernel.so": "kernel v2"},
		map[string]string{ti + "/current": "k-v2"})
	seedCmd(c.args(dst))
	if l, k := readOr(filepath.Join(dst, ti, "loader.py")), readOr(filepath.Join(dst, ti, "current", "kernel.so")); l != "loader v2" || k != "kernel v2" {
		t.Errorf("loader %q, kernel %q", l, k)
	}
	if g := gens(t, dst); len(g) != 1 {
		t.Errorf("the old generation was not collected: %v", g)
	}
}

// The same capture again (a restarted init container) keeps the current
// generation and what the engine added to it.
func TestGenSeedSameCaptureKeepsTheGeneration(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "v1"}, nil)
	dst := t.TempDir()
	seedCmd(c.args(dst))
	first := current(t, dst)
	if err := os.WriteFile(filepath.Join(dst, ti, "engine.bin"), []byte("compiled while serving"), 0o644); err != nil {
		t.Fatal(err)
	}
	seedCmd(c.args(dst))
	if cur := current(t, dst); cur != first {
		t.Errorf("a seed of the same capture made a new generation %s (was %s)", cur, first)
	}
	if got := readOr(filepath.Join(dst, ti, "engine.bin")); got != "compiled while serving" {
		t.Errorf("the engine's file: %q", got)
	}
}

// A consumer path that is the engine's own (a cold start's directory, a
// link elsewhere) is left as it is; the others are linked. With none
// left, nothing is seeded.
func TestGenSeedLeavesTheEnginesOwnConsumerPaths(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "seeded", "cache/.nv/ComputeCache/c": "cuda"}, nil)
	dst := t.TempDir()
	writeTree(t, dst, map[string]string{ti + "/own.bin": "the engine's"})
	outside := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dst, "cache/.triton"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(dst, "cache/.triton/cache")); err != nil {
		t.Fatal(err)
	}
	seedCmd(c.args(dst))
	if got := readOr(filepath.Join(dst, ti, "own.bin")); got != "the engine's" {
		t.Errorf("the engine's directory changed: %q", got)
	}
	if _, err := os.Lstat(filepath.Join(dst, ti, "a.bin")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("seeded into the engine's directory: %v", err)
	}
	if got := readOr(filepath.Join(dst, "cache/.nv/ComputeCache/c")); got != "cuda" {
		t.Errorf("a free consumer was not linked: %q", got)
	}
	if ents, _ := os.ReadDir(outside); len(ents) != 0 {
		t.Errorf("written through a consumer link to elsewhere: %v", ents)
	}
	if got, err := os.Readlink(filepath.Join(dst, "cache/.triton/cache")); err != nil || got != outside {
		t.Errorf("the engine's link was rewritten: %q, %v", got, err)
	}
	// Every consumer the engine's: refused before anything is made.
	all := t.TempDir()
	for _, con := range cachedirlayout.Consumers() {
		writeTree(t, all, map[string]string{con + "/own": "x"})
	}
	seedCmd(c.args(all))
	if _, err := os.Lstat(filepath.Join(all, genRootName, currentName)); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("seeded with no consumer to read it: %v", err)
	}
}

// Links a previous writer planted (the generation root, a generation
// name, the pointer, a consumer path's directory) are never followed:
// nothing outside the cachedir changes.
func TestGenSeedNeverWritesThroughAPlantedLink(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "seeded"}, nil)
	outside := t.TempDir()
	writeTree(t, outside, map[string]string{"keep": "precious", genPrefix + "0123456789abcdef/keep": "precious"})
	snap := func() string {
		var b strings.Builder
		_ = filepath.WalkDir(outside, func(p string, d os.DirEntry, err error) error {
			fi, _ := os.Lstat(p)
			fmt.Fprintf(&b, "%s %v %s\n", p, fi.Mode(), readOr(p))
			return nil
		})
		return b.String()
	}
	was := snap()

	// The generation root a link: refused.
	dst := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(dst, genRootName)); err != nil {
		t.Fatal(err)
	}
	seedCmd(c.args(dst))
	if got := snap(); got != was {
		t.Errorf("written through a linked generation root:\n%s", got)
	}

	// A generation name and the pointer as links, a consumer's directory
	// a link: removed or left, never followed.
	dst = t.TempDir()
	if err := os.Mkdir(filepath.Join(dst, genRootName), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(outside, genPrefix+"0123456789abcdef"), filepath.Join(dst, genRootName, genPrefix+"0123456789abcdef")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(dst, genRootName, currentName)); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(dst, "cache"), 0o777); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(dst, "cache", ".nv")); err != nil {
		t.Fatal(err)
	}
	seedCmd(c.args(dst))
	if got := snap(); got != was {
		t.Errorf("written through a planted link:\n%s", got)
	}
	if !genNameRE.MatchString(current(t, dst)) {
		t.Errorf("not seeded past planted links: current %q", current(t, dst))
	}
}

// A generation root that is not the helper's (writable by others) is
// refused.
func TestGenSeedRefusesAGenerationRootOfAnother(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "x"}, nil)
	dst := t.TempDir()
	if err := os.Mkdir(filepath.Join(dst, genRootName), 0o777); err != nil {
		t.Fatal(err)
	}
	_ = os.Chmod(filepath.Join(dst, genRootName), 0o777)
	seedCmd(c.args(dst))
	if g := gens(t, dst); len(g) != 0 || current(t, dst) != "" {
		t.Errorf("seeded under a generation root writable by others: %v", g)
	}
}

// A pointer to anything but a generation name is no current generation,
// even when what it names holds this capture's source record: the capture
// is seeded again and the pointer replaced.
func TestGenSeedTrustsOnlyAGenerationNameAsCurrent(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "x"}, nil)
	dst := t.TempDir()
	seedCmd(c.args(dst))
	root := filepath.Join(dst, genRootName)
	first := current(t, dst)
	if err := os.Rename(filepath.Join(root, first), filepath.Join(root, "planted")); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(root, currentName)); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("planted", filepath.Join(root, currentName)); err != nil {
		t.Fatal(err)
	}
	seedCmd(c.args(dst))
	if cur := current(t, dst); !genNameRE.MatchString(cur) {
		t.Errorf("current is %q, not a generation", cur)
	}
	if got := readOr(filepath.Join(dst, ti, "a.bin")); got != "x" {
		t.Errorf("the capture reads %q through its consumer", got)
	}
}

// A generation that cannot be synced is never made current: the earlier
// one stays, and the unsynced one is removed.
func TestGenSeedUnsyncedGenerationIsNotMadeCurrent(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "one"}, nil)
	dst := t.TempDir()
	seedCmd(c.args(dst))
	first := current(t, dst)
	c.write(t, map[string]string{ti + "/a.bin": "two"}, nil)
	orig := syncGeneration
	syncGeneration = func(int) error { return errors.New("injected EIO") }
	defer func() { syncGeneration = orig }()
	seedCmd(c.args(dst))
	if cur := current(t, dst); cur != first {
		t.Errorf("current is %q after a failed sync; want %q", cur, first)
	}
	if g := gens(t, dst); len(g) != 1 {
		t.Errorf("generations after a failed sync: %v", g)
	}
	if got := readOr(filepath.Join(dst, ti, "a.bin")); got != "one" {
		t.Errorf("the consumer reads %q", got)
	}
}

// An index name that is not one component of the generation's own is not
// written (nothing outside the generation, no generation file replaced);
// the seed goes on without it.
func TestGenSeedWritesNoIndexOfABadName(t *testing.T) {
	for _, name := range []string{"../escaped", genSource, genTree, "a/b"} {
		c := newCapture(t, map[string]string{ti + "/a.bin": "x"}, nil)
		dst := t.TempDir()
		args := c.args(dst)
		for i := range args {
			if args[i] == "--index" {
				args[i+1] = name
			}
		}
		seedCmd(args)
		cur := current(t, dst)
		if cur == "" {
			t.Errorf("index %q: not seeded", name)
			continue
		}
		if _, err := os.Lstat(filepath.Join(dst, genRootName, "escaped")); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("index %q written outside the generation: %v", name, err)
		}
		if got := readOr(filepath.Join(dst, ti, "a.bin")); got != "x" {
			t.Errorf("index %q: the consumer reads %q", name, got)
		}
	}
}

// A capture without its manifest is refused, and the refusal says why;
// so is a seed with no capture.
func TestGenSeedNeedsACaptureAndItsManifest(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "x"}, nil)
	dst := t.TempDir()
	o := genOpts{from: c.tree, to: dst, marker: c.marker, index: ".nvsnap-seeded", consumers: cachedirlayout.Consumers()}
	if _, why := seedGeneration(o); !strings.Contains(why, "only with its manifest") {
		t.Errorf("a capture without its manifest: %q", why)
	}
	o.from, o.manifest = "", c.manifest
	if _, why := seedGeneration(o); why != "no capture to seed" {
		t.Errorf("no capture: %q", why)
	}
	if cur := current(t, dst); cur != "" {
		t.Errorf("seeded: %s", cur)
	}
}

// A cachedir that is itself a link is not followed: nothing is seeded
// where it points.
func TestGenSeedRefusesACachedirThatIsALink(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "x"}, nil)
	elsewhere := t.TempDir()
	dst := filepath.Join(t.TempDir(), "cachedir")
	if err := os.Symlink(elsewhere, dst); err != nil {
		t.Fatal(err)
	}
	seedCmd(c.args(dst))
	if ents, _ := os.ReadDir(elsewhere); len(ents) != 0 {
		t.Errorf("seeded through a cachedir link: %v", ents)
	}
}

// While the rename of `current` is not known durable (the root's sync
// failed), the previous generation, which a power loss may bring back, is
// kept; the next seed whose sync succeeds collects it.
func TestGenSeedKeepsThePreviousGenerationUntilTheRenameIsSynced(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "one"}, nil)
	dst := t.TempDir()
	seedCmd(c.args(dst))
	first := current(t, dst)
	c.write(t, map[string]string{ti + "/a.bin": "two"}, nil)
	orig := syncGenRoot
	syncGenRoot = func(int) error { return errors.New("injected EIO") }
	seedCmd(c.args(dst))
	syncGenRoot = orig
	second := current(t, dst)
	if second == first || second == "" {
		t.Fatalf("not seeded: current %q", second)
	}
	if _, err := os.Stat(filepath.Join(dst, genRootName, first, genSource)); err != nil {
		t.Errorf("the previous generation went before the rename was synced: %v", err)
	}
	seedCmd(c.args(dst)) // the same capture: nothing to build; the sync succeeds
	if g := gens(t, dst); len(g) != 1 || filepath.Base(g[0]) != second {
		t.Errorf("generations after a synced seed: %v; want %s", g, second)
	}
}

// Nothing is collected while the generation root cannot be synced, even
// by a seed that is refused: a leftover may be what a power loss brings
// back as current.
func TestGenSeedCollectsNothingWhileTheRootIsNotSynced(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "x"}, nil)
	dst := t.TempDir()
	seedCmd(c.args(dst))
	leftover := filepath.Join(dst, genRootName, genPrefix+"00000000000000aa")
	writeTree(t, leftover, map[string]string{"tree/x": "y"})
	saved := c.marker + ".saved"
	if err := os.Rename(c.marker, saved); err != nil {
		t.Fatal(err)
	}
	orig := syncGenRoot
	syncGenRoot = func(int) error { return errors.New("injected EIO") }
	seedCmd(c.args(dst)) // refused: the capture is withdrawn
	syncGenRoot = orig
	if _, err := os.Stat(leftover); err != nil {
		t.Errorf("a generation was collected while the root could not be synced: %v", err)
	}
	seedCmd(c.args(dst))
	if _, err := os.Stat(leftover); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("the leftover was not collected once the root synced: %v", err)
	}
}

// A capture is seeded only with its ready marker: a manifest alone tells
// neither a retry (whose engine additions stay) nor a new capture of the
// same listing (whose bytes differ) apart.
func TestGenSeedNeedsAMarker(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "one"}, nil)
	dst := t.TempDir()
	o := genOpts{from: c.tree, to: dst, manifest: c.manifest, index: ".nvsnap-seeded", consumers: cachedirlayout.Consumers()}
	if _, why := seedGeneration(o); !strings.Contains(why, "ready marker") {
		t.Errorf("a capture without its marker: %q", why)
	}
	if cur := current(t, dst); cur != "" {
		t.Errorf("seeded without a marker: %s", cur)
	}
}

// A capture root that is a link is refused: the generation's tree would
// be that link, and the seed would make its links in the capture.
func TestGenSeedRefusesACaptureRootThatIsALink(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "x"}, map[string]string{ti + "/l": "a.bin"})
	link := filepath.Join(t.TempDir(), "tree")
	if err := os.Symlink(c.tree, link); err != nil {
		t.Fatal(err)
	}
	before := listFiles(c.tree, "")
	dst := t.TempDir()
	args := c.args(dst)
	args[1] = link
	seedCmd(args)
	if cur := current(t, dst); cur != "" {
		t.Errorf("seeded through a capture root link: %s", cur)
	}
	if after := listFiles(c.tree, ""); strings.Join(after, ",") != strings.Join(before, ",") {
		t.Errorf("the capture changed: %v -> %v", before, after)
	}
}

// Leftovers of killed seeds (generations, unrenamed pointers) are removed
// by name; anything else in the generation root is left.
func TestGenSeedCollectsLeftovers(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "x"}, nil)
	dst := t.TempDir()
	root := filepath.Join(dst, genRootName)
	writeTree(t, root, map[string]string{genPrefix + "00000000000000aa/tree/x": "half", "keepme": "other"})
	if err := os.Chmod(filepath.Join(root, genPrefix+"00000000000000aa", "tree"), 0o500); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(genPrefix+"00000000000000aa", filepath.Join(root, currentTmpName+"00000000000000bb")); err != nil {
		t.Fatal(err)
	}
	_ = os.Chmod(root, 0o755)
	seedCmd(c.args(dst))
	ents, _ := os.ReadDir(root)
	var names []string
	for _, e := range ents {
		names = append(names, e.Name())
	}
	cur := current(t, dst)
	if want := strings.Join([]string{currentName, cur, "keepme"}, ","); strings.Join(names, ",") != want {
		t.Errorf("generation root holds %v; want %s", names, want)
	}
}

// Manifests a generation cannot hold as they are are refused whole.
func TestGenSeedRefusesBadManifests(t *testing.T) {
	cons := cachedirlayout.Consumers()
	for name, body := range map[string]string{
		"format":            `{"format":"home","files":[]}`,
		"dotdot":            `{"format":"compile-caches","files":[{"path":"cache/torchinductor/../../x","size":1}]}`,
		"long name":         `{"format":"compile-caches","files":[{"path":"cache/torchinductor/` + strings.Repeat("n", 256) + `","size":1}]}`,
		"outside":           `{"format":"compile-caches","files":[{"path":"model/w","size":1}]}`,
		"at a consumer":     `{"format":"compile-caches","files":[],"links":{"cache/torchinductor":"/etc"}}`,
		"above a consumer":  `{"format":"compile-caches","files":[],"links":{"cache":"/etc"}}`,
		"file and link":     `{"format":"compile-caches","files":[{"path":"cache/torchinductor/a","size":1}],"links":{"cache/torchinductor/a":"b"}}`,
		"under a link":      `{"format":"compile-caches","files":[{"path":"cache/torchinductor/l/a","size":1}],"links":{"cache/torchinductor/l":"b"}}`,
		"empty link target": `{"format":"compile-caches","files":[],"links":{"cache/torchinductor/l":""}}`,
		"not clean":         `{"format":"compile-caches","files":[{"path":"cache/torchinductor//a","size":1}]}`,
		"dir outside":       `{"format":"compile-caches","files":[],"dirs":["home"]}`,
	} {
		if _, err := parseSeedManifest([]byte(body), cons); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	ok := `{"format":"compile-caches","files":[{"path":"cache/torchinductor/a","size":1}],"dirs":["cache","cache/.triton","cache/torchinductor"],"links":{"cache/torchinductor/l":"a"}}`
	if _, err := parseSeedManifest([]byte(ok), cons); err != nil {
		t.Errorf("a good manifest: %v", err)
	}
}

// An oversized (sparse) manifest is refused without being read, and an
// oversized source record of the current generation is not trusted: the
// capture is seeded again.
func TestGenSeedCapsWhatItReads(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/a.bin": "x"}, nil)
	dst := t.TempDir()
	seedCmd(c.args(dst))
	first := current(t, dst)
	src := filepath.Join(dst, genRootName, first, genSource)
	_ = os.Chmod(filepath.Join(dst, genRootName, first), 0o755)
	if err := os.Truncate(src, 4<<30); err != nil {
		t.Skipf("no sparse files here: %v", err)
	}
	start := time.Now()
	if code, out := seedChild(t, c.args(dst), seedChildAS+"="+strconv.Itoa(3<<29)); code != 0 {
		t.Fatalf("the seed exited %d under a 1.5 GiB limit: %s", code, out)
	}
	if cur := current(t, dst); cur == first || cur == "" {
		t.Errorf("a generation with an oversized source record was trusted: %s", cur)
	}
	big := newCapture(t, map[string]string{ti + "/a.bin": "x"}, nil)
	if err := os.Truncate(big.manifest, maxManifestBytes+1); err != nil {
		t.Fatal(err)
	}
	other := t.TempDir()
	seedCmd(big.args(other))
	if current(t, other) != "" {
		t.Error("a capture with an oversized manifest was seeded")
	}
	if d := time.Since(start); d > 30*time.Second {
		t.Errorf("reading capped files took %v", d)
	}
	if b, err := readCapped(big.manifest, 10); err == nil {
		t.Errorf("readCapped read %d bytes past its cap", len(b))
	}
}

// Each cap holds alone. A file whose size is over the cap is refused by
// its fstat size, before a byte is read; a file that reports a small size
// and holds more (a /proc file reports 0) is read no further than the cap.
func TestSeedReadCappedChecksTheSizeThenLimitsTheRead(t *testing.T) {
	big := filepath.Join(t.TempDir(), "big")
	if err := os.WriteFile(big, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(big, 1<<20); err != nil {
		t.Fatal(err)
	}
	if _, err := readCapped(big, 10); err == nil || !strings.Contains(err.Error(), "1048576 bytes, more than 10") {
		t.Errorf("an oversized file was not refused by its size: %v", err)
	}
	const unsized = "/proc/kallsyms" // size 0, megabytes of content
	if fi, err := os.Stat(unsized); err != nil || fi.Size() != 0 || !fi.Mode().IsRegular() {
		t.Skipf("no %s of size 0 here: %v", unsized, err)
	}
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	_, err := readCapped(unsized, 4096)
	runtime.ReadMemStats(&after)
	if err == nil {
		t.Errorf("%s was read past the cap", unsized)
	}
	if n := after.TotalAlloc - before.TotalAlloc; n > 1<<20 {
		t.Errorf("reading %s with a 4 KiB cap allocated %d bytes", unsized, n)
	}
}

// A copy rewritten during it is not seeded.
func TestGenSeedRefusesACaptureRewrittenDuringTheCopy(t *testing.T) {
	files := map[string]string{}
	for i := 0; i < 200; i++ {
		files[fmt.Sprintf("%s/d%02d/f%03d", ti, i%10, i)] = "G1"
	}
	c := newCapture(t, files, nil)
	dst := t.TempDir()
	defer func(f func(string)) { afterCopyEntry = f }(afterCopyEntry)
	n := 0
	afterCopyEntry = func(string) {
		if n++; n == 20 {
			for p := range files {
				files[p] = "G2"
			}
			c.write(t, files, nil)
		}
	}
	seedCmd(c.args(dst))
	if current(t, dst) != "" || len(gens(t, dst)) != 0 {
		t.Errorf("a capture rewritten during the copy was seeded: %v", gens(t, dst))
	}
}

// The ordinary (merge) seed writes its index as a new file: a link a
// previous writer left at the index's name is replaced, never followed.
func TestSeedMergeIndexNeverFollowsALink(t *testing.T) {
	src, dst, outside := t.TempDir(), t.TempDir(), t.TempDir()
	writeTree(t, src, map[string]string{"k.bin": "kernel"})
	sentinel := filepath.Join(outside, "sentinel")
	if err := os.WriteFile(sentinel, []byte("precious"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(sentinel, filepath.Join(dst, ".nvsnap-seeded")); err != nil {
		t.Fatal(err)
	}
	seedCmd([]string{"--from", src, "--to", dst, "--label", "rank 0", "--index", ".nvsnap-seeded"})
	if got := readOr(sentinel); got != "precious" {
		t.Errorf("the index was written through a link: %q", got)
	}
	fi, err := os.Lstat(filepath.Join(dst, ".nvsnap-seeded"))
	if err != nil || !fi.Mode().IsRegular() || strings.TrimSpace(readOr(filepath.Join(dst, ".nvsnap-seeded"))) != "k.bin" {
		t.Errorf("index: %v %v %q", fi, err, readOr(filepath.Join(dst, ".nvsnap-seeded")))
	}
}

// seedProblem names each way a copy is not the capture it started from.
func TestSeedProblem(t *testing.T) {
	setup := func(t *testing.T) (manifest, marker, dst string, before seedSource) {
		c := newCapture(t, map[string]string{"a": "0123456789"}, nil)
		dst = t.TempDir()
		if err := copyTree(c.tree, dst, copyOpts{strict: true}); err != nil {
			t.Fatal(err)
		}
		var err error
		if before, err = readSeedSource(c.marker, c.manifest); err != nil {
			t.Fatal(err)
		}
		return c.manifest, c.marker, dst, before
	}
	for name, tc := range map[string]struct {
		change func(t *testing.T, manifest, marker, dst string)
		want   string
	}{
		"whole":          {func(*testing.T, string, string, string) {}, ""},
		"marker removed": {func(_ *testing.T, _, marker, _ string) { _ = os.Remove(marker) }, "withdrawn"},
		"marker again": {func(_ *testing.T, _, marker, _ string) {
			_ = os.Remove(marker)
			_ = os.WriteFile(marker, nil, 0o644)
			later := time.Now().Add(time.Second)
			_ = os.Chtimes(marker, later, later)
		}, "changed"},
		"manifest changed": {func(_ *testing.T, manifest, _, _ string) {
			_ = os.WriteFile(manifest, []byte(`{"format":"compile-caches","files":[{"path":"a","size":10}],"capturedAt":"x"}`), 0o644)
		}, "changed"},
		"short":   {func(_ *testing.T, _, _, dst string) { _ = os.WriteFile(filepath.Join(dst, "a"), []byte("x"), 0o644) }, "bytes"},
		"missing": {func(_ *testing.T, _, _, dst string) { _ = os.Remove(filepath.Join(dst, "a")) }, "missing"},
		"a link": {func(_ *testing.T, _, _, dst string) {
			_ = os.Remove(filepath.Join(dst, "a"))
			_ = os.Symlink("elsewhere", filepath.Join(dst, "a"))
		}, "regular"},
	} {
		t.Run(name, func(t *testing.T) {
			manifest, marker, dst, before := setup(t)
			tc.change(t, manifest, marker, dst)
			got := seedProblem(before, marker, manifest, dst, nil)
			if tc.want == "" && got != "" || tc.want != "" && !strings.Contains(got, tc.want) {
				t.Errorf("seedProblem = %q; want %q", got, tc.want)
			}
		})
	}
	manifest, marker, dst, before := setup(t)
	if got := seedProblem(before, marker, manifest, dst, errors.New("x")); got == "" {
		t.Error("a copy error was ignored")
	}
}

// A copy that could not read an entry is not seeded.
func TestGenSeedRefusesACopyThatMissedAnEntry(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root reads a directory of mode 0")
	}
	c := newCapture(t, map[string]string{ti + "/a": "x", ti + "/locked/b": "y"}, nil)
	locked := filepath.Join(c.tree, ti, "locked")
	if err := os.Chmod(locked, 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(locked, 0o755) })
	dst := t.TempDir()
	seedCmd(c.args(dst))
	if current(t, dst) != "" || len(gens(t, dst)) != 0 {
		t.Error("seeded a copy that missed an entry")
	}
}
