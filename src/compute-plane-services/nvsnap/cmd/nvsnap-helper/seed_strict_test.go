// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// seed --strict: the cold namespace seed places each root whole or not at
// all, only for a target that could read the source, and never fails the
// pod. Reviewer scenarios of passes 11 to 13 (#4140) are re-pointed here.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/fsaccess"
)

var strictRoots = []string{"cache/torchinductor", "cache/.triton/cache"}

// strictCapture is a published cold namespace capture: its tree, manifest
// path, generation and ready marker.
type strictCapture struct{ tree, manifest, gen, marker string }

// publishStrict writes a capture of files (path: body, mode 0644 unless
// modes says) and links (path: target), owned by the test's own user;
// tweak may change each entry before the manifest is written.
func publishStrict(t *testing.T, files map[string]string, modes map[string]uint32, links map[string]string, tweak func(e *fsaccess.Entry)) strictCapture {
	t.Helper()
	dir := t.TempDir()
	c := strictCapture{tree: filepath.Join(dir, "tree"), manifest: filepath.Join(dir, "nvsnap-cachedir.json"), marker: filepath.Join(t.TempDir(), "ready")}
	uid, gid := os.Getuid(), os.Getgid()
	byPath := map[string]fsaccess.Entry{".": {Path: ".", Type: fsaccess.TypeDir, Mode: 0o777, UID: uid, GID: gid}}
	addDirs := func(rel string) {
		for d := path.Dir(rel); d != "."; d = path.Dir(d) {
			byPath[d] = fsaccess.Entry{Path: d, Type: fsaccess.TypeDir, Mode: 0o755, UID: uid, GID: gid}
		}
	}
	for p, b := range files {
		put(t, filepath.Join(c.tree, p), b)
		sum := sha256.Sum256([]byte(b))
		m := uint32(0o644)
		if v, ok := modes[p]; ok {
			m = v
		}
		byPath[p] = fsaccess.Entry{Path: p, Type: fsaccess.TypeFile, Mode: m, UID: uid, GID: gid, Size: int64(len(b)), Sha256: hex.EncodeToString(sum[:])}
		addDirs(p)
	}
	for p, target := range links {
		byPath[p] = fsaccess.Entry{Path: p, Type: fsaccess.TypeLink, Mode: 0o777, UID: uid, GID: gid, Target: target}
		addDirs(p)
	}
	paths := make([]string, 0, len(byPath))
	for p := range byPath {
		paths = append(paths, p)
	}
	sort.Strings(paths)
	man := strictManifest{Roots: strictRoots}
	for _, p := range paths {
		e := byPath[p]
		if tweak != nil {
			tweak(&e)
		}
		man.Entries = append(man.Entries, e)
	}
	b, err := json.Marshal(man)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(b)
	c.gen = hex.EncodeToString(sum[:])[:32]
	put(t, c.manifest, string(b))
	put(t, c.marker, "")
	return c
}

func put(t *testing.T, p, b string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(b), 0o644); err != nil {
		t.Fatal(err)
	}
}

// strictArgs seeds c into dst for the test's own user.
func strictArgs(c strictCapture, dst string) []string {
	return []string{"seed", "--from", c.tree, "--to", dst, "--label", "test", "--index", ".nvsnap-seeded",
		"--marker", c.marker, "--deadline", "2", "--links", c.manifest, "--strict", "--gen", c.gen,
		"--uid", strconv.Itoa(os.Getuid()), "--gid", strconv.Itoa(os.Getgid()), "--groups", strconv.Itoa(os.Getgid())}
}

// runStrict runs the helper's seed --strict in-process.
func runStrict(t *testing.T, args []string) {
	t.Helper()
	saved := os.Args
	t.Cleanup(func() { os.Args = saved })
	seedCmd(args[1:])
}

// contents is what dst holds, files by body and links by target, the
// seed's own dot names left out.
func contents(t *testing.T, dst string) map[string]string {
	t.Helper()
	got := map[string]string{}
	_ = filepath.WalkDir(dst, func(p string, d os.DirEntry, err error) error {
		if err != nil || p == dst || d.IsDir() {
			return nil
		}
		rel, _ := filepath.Rel(dst, p)
		if d.Type()&os.ModeSymlink != 0 {
			target, _ := os.Readlink(p)
			got[filepath.ToSlash(rel)] = "-> " + target
			return nil
		}
		b, _ := os.ReadFile(p) //nolint:gosec // the test's own temp tree
		got[filepath.ToSlash(rel)] = string(b)
		return nil
	})
	return got
}

var (
	strictFiles = map[string]string{"cache/torchinductor/a.py": "g1-a", "cache/torchinductor/b.so": "g1-b", "cache/.triton/cache/k/k.cubin": "cubin"}
	strictLinks = map[string]string{"cache/torchinductor/cur": "a.py"}
)

func TestStrictSeedPlacesAVerifiedCapture(t *testing.T) {
	c := publishStrict(t, strictFiles, nil, strictLinks, nil)
	dst := t.TempDir()
	runStrict(t, strictArgs(c, dst))
	got := contents(t, dst)
	want := map[string]string{"cache/torchinductor/cur": "-> a.py"}
	for p, b := range strictFiles {
		want[p] = b
	}
	if len(got) != len(want) {
		t.Errorf("seeded %v, want %v", got, want)
	}
	for p, b := range want {
		if got[p] != b {
			t.Errorf("%s = %q, want %q", p, got[p], b)
		}
	}
	// The posture: no group or other write on a file; directories open
	// for every user to create in, never sticky.
	_ = filepath.WalkDir(dst, func(p string, d os.DirEntry, err error) error {
		if err != nil || p == dst || d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		fi, _ := os.Lstat(p)
		switch {
		case d.IsDir() && (fi.Mode().Perm()&0o733 != 0o733 || fi.Mode()&os.ModeSticky != 0):
			t.Errorf("%s: directory mode %v", p, fi.Mode())
		case !d.IsDir() && fi.Mode().Perm()&0o022 != 0:
			t.Errorf("%s: file mode %v gives group or other write", p, fi.Mode())
		}
		return nil
	})
	if _, err := os.Stat(filepath.Join(dst, ".nvsnap-seeded")); err == nil {
		t.Error("the strict seed wrote an index naming its files for every user")
	}
}

// A manifest of another generation than the pod was admitted for seeds
// nothing (I3).
func TestStrictSeedNeverSeedsAnotherGeneration(t *testing.T) {
	c := publishStrict(t, strictFiles, nil, nil, nil)
	c.gen = strings.Repeat("0", 32)
	dst := t.TempDir()
	runStrict(t, strictArgs(c, dst))
	if got := contents(t, dst); len(got) != 0 {
		t.Errorf("seeded from another generation: %v", got)
	}
}

// Eleventh pass: the helper interrupted before its first manifest read
// (here the manifest is not there at all) leaves the cachedir cold.
func TestStrictSeedWithoutItsManifestStartsCold(t *testing.T) {
	c := publishStrict(t, strictFiles, nil, nil, nil)
	if err := os.Remove(c.manifest); err != nil {
		t.Fatal(err)
	}
	dst := t.TempDir()
	runStrict(t, strictArgs(c, dst))
	if got := contents(t, dst); len(got) != 0 {
		t.Errorf("seeded without a manifest: %v", got)
	}
}

// Eleventh pass: an attempt interrupted between its check and the links
// (a stage and a half-placed root left behind) is cleared by the next
// attempt, which places whole roots.
func TestStrictSeedRetryClearsAnInterruptedAttempt(t *testing.T) {
	c := publishStrict(t, strictFiles, nil, strictLinks, nil)
	dst := t.TempDir()
	put(t, filepath.Join(dst, strictStagePrefix+"0", "a.py"), "torn")
	put(t, filepath.Join(dst, "cache", "torchinductor", "b.so"), "g0-b")
	runStrict(t, strictArgs(c, dst))
	got := contents(t, dst)
	if got["cache/torchinductor/b.so"] != "g1-b" || got["cache/torchinductor/cur"] != "-> a.py" || len(got) != 4 {
		t.Errorf("after the retry: %v", got)
	}
}

// Eleventh pass: a short write on a compiled library (the file size
// limit) never leaves the truncated file where the loader reads it; its
// root compiles cold, the other root is seeded, and the pod starts.
func TestStrictSeedShortWriteNeverReachesTheLoader(t *testing.T) {
	lib := strings.Repeat("\x7fELF", 16<<10) // 64 KiB
	files := map[string]string{"cache/torchinductor/a.py": "g1-a", "cache/torchinductor/lib.so": lib, "cache/.triton/cache/k.cubin": "cubin"}
	c := publishStrict(t, files, nil, nil, nil)
	dst := t.TempDir()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	// ulimit -f 8: writes past 4 KiB (512-byte blocks) fail with EFBIG.
	cmd := exec.CommandContext(t.Context(), "sh", append([]string{"-c", `ulimit -f 8 && exec "$0" "$@"`, self}, strictArgs(c, dst)...)...) //nolint:gosec // re-executes this test binary as the helper
	cmd.Env = append(os.Environ(), "NVSNAP_HELPER_AS_MAIN=1")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Errorf("the helper failed the pod after a short write: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "file too large") {
		t.Errorf("no short write in the helper's output:\n%s", out)
	}
	got := contents(t, dst)
	if b, ok := got["cache/torchinductor/lib.so"]; ok && b != lib {
		t.Errorf("the loader can see a truncated lib.so: %d of %d bytes", len(b), len(lib))
	}
	if _, ok := got["cache/torchinductor/a.py"]; ok {
		t.Errorf("the failed root was placed in part: %v", got)
	}
	if got["cache/.triton/cache/k.cubin"] != "cubin" {
		t.Errorf("the other root was not seeded: %v\n%s", got, out)
	}
}

// A file whose bytes differ from the manifest fails its root only.
func TestStrictSeedChangedFileFailsItsRootOnly(t *testing.T) {
	c := publishStrict(t, strictFiles, nil, nil, nil)
	put(t, filepath.Join(c.tree, "cache", "torchinductor", "b.so"), "g9-b")
	dst := t.TempDir()
	runStrict(t, strictArgs(c, dst))
	got := contents(t, dst)
	if _, ok := got["cache/torchinductor/a.py"]; ok {
		t.Errorf("a root with a changed file was placed: %v", got)
	}
	if got["cache/.triton/cache/k/k.cubin"] != "cubin" {
		t.Errorf("the other root was not seeded: %v", got)
	}
}

// Twelfth and thirteenth passes: a named-user ACL that denies the target
// keeps the file out, and a file the target can read gets neither group
// nor other read when an ACL is on its way (I1).
func TestStrictSeedHonoursACLs(t *testing.T) {
	me := os.Getuid()
	files := map[string]string{"cache/torchinductor/denied.bin": "d", "cache/torchinductor/acl-ok.bin": "ok", "cache/torchinductor/plain.bin": "p"}
	c := publishStrict(t, files, nil, nil, func(e *fsaccess.Entry) {
		switch path.Base(e.Path) {
		case "denied.bin":
			// Owned by another user; the ACL names the target with nothing.
			e.UID = me + 1
			e.ACL = []fsaccess.ACLEntry{{Tag: fsaccess.ACLUserObj, Perm: 6}, {Tag: fsaccess.ACLUser, Perm: 0, ID: uint32(me)}, //nolint:gosec // test uid
				{Tag: fsaccess.ACLGroupObj, Perm: 4}, {Tag: fsaccess.ACLMask, Perm: 4}, {Tag: fsaccess.ACLOther, Perm: 4}}
		case "acl-ok.bin":
			e.ACL = []fsaccess.ACLEntry{{Tag: fsaccess.ACLUserObj, Perm: 6}, {Tag: fsaccess.ACLGroupObj, Perm: 0},
				{Tag: fsaccess.ACLMask, Perm: 4}, {Tag: fsaccess.ACLOther, Perm: 4}}
		}
	})
	dst := t.TempDir()
	runStrict(t, strictArgs(c, dst))
	got := contents(t, dst)
	if _, ok := got["cache/torchinductor/denied.bin"]; ok {
		t.Error("a file the ACL denied the target was seeded")
	}
	fi, err := os.Stat(filepath.Join(dst, "cache", "torchinductor", "acl-ok.bin"))
	if err != nil {
		t.Fatalf("the file the target could read was not seeded: %v", err)
	}
	if fi.Mode().Perm()&0o077 != 0 {
		t.Errorf("acl-ok.bin: %v, want no group or other access (its ACL denied its group)", fi.Mode())
	}
	if fi, err := os.Stat(filepath.Join(dst, "cache", "torchinductor", "plain.bin")); err != nil || fi.Mode().Perm() != 0o644 {
		t.Errorf("plain.bin: %v %v, want 0644", fi, err)
	}
}

// Twelfth and thirteenth passes: a link is the target's, in a directory
// that is not sticky (protected_symlinks never applies), and only a link
// to a placed file in its own root is made.
func TestStrictSeedLinks(t *testing.T) {
	files := map[string]string{"cache/torchinductor/a.py": "a", "cache/torchinductor/private.bin": "p", "cache/.triton/cache/k": "k"}
	links := map[string]string{
		"cache/torchinductor/cur":     "a.py",
		"cache/torchinductor/abs":     "/etc/passwd",
		"cache/torchinductor/out":     "../.triton/cache/k",
		"cache/torchinductor/private": "private.bin",
	}
	c := publishStrict(t, files, nil, links, func(e *fsaccess.Entry) {
		if path.Base(e.Path) == "private.bin" {
			e.UID, e.Mode = os.Getuid()+1, 0o600
		}
	})
	dst := t.TempDir()
	runStrict(t, strictArgs(c, dst))
	got := contents(t, dst)
	if got["cache/torchinductor/cur"] != "-> a.py" {
		t.Errorf("the link within its root was not made: %v", got)
	}
	for _, p := range []string{"cache/torchinductor/abs", "cache/torchinductor/out", "cache/torchinductor/private"} {
		if _, ok := got[p]; ok {
			t.Errorf("%s made: %v", p, got)
		}
	}
	var st syscall.Stat_t
	if err := syscall.Lstat(filepath.Join(dst, "cache", "torchinductor", "cur"), &st); err != nil || int(st.Uid) != os.Getuid() {
		t.Errorf("the link is not the target's: %v uid %d", err, st.Uid)
	}
	if fi, err := os.Stat(filepath.Join(dst, "cache", "torchinductor")); err != nil || fi.Mode()&os.ModeSticky != 0 {
		t.Errorf("the link's directory: %v %v", fi, err)
	}
	if b, err := os.ReadFile(filepath.Join(dst, "cache", "torchinductor", "cur")); err != nil || string(b) != "a" {
		t.Errorf("the link does not open as the target: %q %v", b, err)
	}
}

// Every root of the manifest is one of what the seed was told, or left
// out: a root naming a path outside the volume is never placed.
func TestStrictSeedRootsStayInside(t *testing.T) {
	c := publishStrict(t, strictFiles, nil, nil, nil)
	b, _ := os.ReadFile(c.manifest)
	var m strictManifest
	_ = json.Unmarshal(b, &m)
	m.Roots = append(m.Roots, "../escape", "/abs")
	nb, _ := json.Marshal(m)
	sum := sha256.Sum256(nb)
	c.gen = hex.EncodeToString(sum[:])[:32]
	put(t, c.manifest, string(nb))
	parent := t.TempDir()
	dst := filepath.Join(parent, "dst")
	if err := os.Mkdir(dst, 0o777); err != nil {
		t.Fatal(err)
	}
	runStrict(t, strictArgs(c, dst))
	ents, _ := os.ReadDir(parent)
	if names := func() []string {
		var n []string
		for _, e := range ents {
			n = append(n, e.Name())
		}
		return n
	}(); !slices.Equal(names, []string{"dst"}) {
		t.Errorf("the seed wrote outside its volume: %v", names)
	}
}

// A directory the target could not enter is not placed, nor anything
// under it: the copy would show the target its names.
func TestStrictSeedLeavesOutDirectoriesTheTargetCannotEnter(t *testing.T) {
	files := map[string]string{"cache/torchinductor/a.py": "a", "cache/torchinductor/hidden/sub/k.py": "k"}
	c := publishStrict(t, files, nil, nil, func(e *fsaccess.Entry) {
		if e.Path == "cache/torchinductor/hidden" {
			e.UID, e.Mode = os.Getuid()+1, 0o700
		}
	})
	dst := t.TempDir()
	runStrict(t, strictArgs(c, dst))
	if _, err := os.Lstat(filepath.Join(dst, "cache", "torchinductor", "hidden")); err == nil {
		t.Error("a directory the target could not enter was placed")
	}
	if got := contents(t, dst); got["cache/torchinductor/a.py"] != "a" || len(got) != 1 {
		t.Errorf("seeded %v", got)
	}
}

// A link in the destination must not let a retry remove another volume
// or install a staged root in it.
func TestStrictSeedRefusesLinkedDestination(t *testing.T) {
	c := publishStrict(t, strictFiles, nil, nil, nil)
	outside := t.TempDir()
	put(t, filepath.Join(outside, "keep"), "outside")
	dst := filepath.Join(t.TempDir(), "cache")
	if err := os.Symlink(outside, dst); err != nil {
		t.Fatal(err)
	}
	runStrict(t, strictArgs(c, dst))
	if files := contents(t, outside); len(files) != 1 || files["keep"] != "outside" {
		t.Error("strict seed changed files through a destination link")
	}
}

// A missing --to must not turn the working directory into the cache.
func TestStrictSeedRequiresDestination(t *testing.T) {
	cwd := t.TempDir()
	t.Chdir(cwd)
	put(t, filepath.Join(cwd, "keep"), "untouched")
	runStrict(t, []string{"seed", "--strict"})
	if b, err := os.ReadFile("keep"); err != nil || string(b) != "untouched" {
		t.Errorf("cleared the working directory: %v", err)
	}
}

func TestStrictSeedRefusesLegacyCredentialManifest(t *testing.T) {
	c := publishStrict(t, map[string]string{"cache/torchinductor/.netrc": "secret"}, nil, nil, nil)
	dst := t.TempDir()
	runStrict(t, strictArgs(c, dst))
	if len(contents(t, dst)) != 0 {
		t.Error("installed a credential from a legacy capture")
	}
}
