// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// Regression tests for the review of f0fa672d9 (its missing-tests table).
// They drive the helper through its command line and the filesystem
// only, so they run against that head as well: each fails there.

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"testing"

	"golang.org/x/sys/unix"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/cachedirlayout"
)

// The child mode of the test binary: TestMain runs the seed with the
// arguments in seedChildEnv and exits, killed by itself where
// seedChildKill says, under an address-space limit of seedChildAS bytes.
const (
	seedChildEnv  = "NVSNAP_HELPER_TEST_SEED_ARGS"
	seedChildKill = "NVSNAP_HELPER_TEST_SEED_KILL"
	seedChildAS   = "NVSNAP_HELPER_TEST_SEED_AS"
)

// seedChildKillers install the kill points other files know; each returns
// whether it handled the spec.
var seedChildKillers = []func(spec string, kill func()) bool{
	func(spec string, kill func()) bool {
		if spec != "after-check" {
			return false
		}
		afterSeedCheck = kill
		return true
	},
}

// runSeedChild is the child: it never returns.
func runSeedChild(raw string) {
	var args []string
	if err := json.Unmarshal([]byte(raw), &args); err != nil {
		fmt.Fprintln(os.Stderr, "child args:", err)
		os.Exit(3)
	}
	if as := os.Getenv(seedChildAS); as != "" {
		n, _ := strconv.ParseUint(as, 10, 64)
		if err := unix.Setrlimit(unix.RLIMIT_AS, &unix.Rlimit{Cur: n, Max: n}); err != nil {
			fmt.Fprintln(os.Stderr, "rlimit:", err)
			os.Exit(3)
		}
	}
	kill := func() { _ = syscall.Kill(os.Getpid(), syscall.SIGKILL); select {} }
	if spec := os.Getenv(seedChildKill); spec != "" {
		handled := false
		for _, k := range seedChildKillers {
			handled = handled || k(spec, kill)
		}
		if !handled {
			fmt.Fprintln(os.Stderr, "unknown kill point", spec)
			os.Exit(3)
		}
	}
	seedCmd(args)
	os.Exit(0)
}

// seedChild runs the seed in a child process and returns its exit status
// (-1: killed) and output.
func seedChild(t *testing.T, args []string, env ...string) (int, string) {
	t.Helper()
	raw, _ := json.Marshal(args)
	c := exec.Command(os.Args[0], "-test.run=^$")
	c.Env = append(append(os.Environ(), seedChildEnv+"="+string(raw)), env...)
	out, err := c.CombinedOutput()
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		if ws, ok := ee.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
			return -1, string(out)
		}
		return ee.ExitCode(), string(out)
	} else if err != nil {
		t.Fatal(err)
	}
	return 0, string(out)
}

// capture is a cachedir capture as the fallback seed mounts it: the tree,
// its manifest and its ready marker.
type capture struct {
	dir, tree, manifest, marker string
}

// newCapture lays out a capture of files (path: content) and links (path:
// target) under the compile caches.
func newCapture(t *testing.T, files, links map[string]string) capture {
	t.Helper()
	c := capture{dir: t.TempDir()}
	c.tree = filepath.Join(c.dir, "tree")
	c.manifest = filepath.Join(c.dir, "nvsnap-cachedir.json")
	c.marker = filepath.Join(t.TempDir(), "ready")
	c.write(t, files, links)
	return c
}

// write replaces the capture with files and links, as a recapture does:
// the marker withdrawn first, written again last.
func (c capture) write(t *testing.T, files, links map[string]string) {
	t.Helper()
	_ = os.Remove(c.marker)
	_ = os.RemoveAll(c.tree)
	type file struct {
		Path string `json:"path"`
		Size int64  `json:"size"`
	}
	man := struct {
		Format string            `json:"format"`
		Files  []file            `json:"files"`
		Dirs   []string          `json:"dirs"`
		Links  map[string]string `json:"links"`
	}{Format: "compile-caches", Files: []file{}, Links: links}
	dirs := map[string]bool{}
	for p, content := range files {
		full := filepath.Join(c.tree, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		man.Files = append(man.Files, file{Path: p, Size: int64(len(content))})
		for d := filepath.Dir(p); d != "."; d = filepath.Dir(d) {
			dirs[filepath.ToSlash(d)] = true
		}
	}
	for d := range dirs {
		man.Dirs = append(man.Dirs, d)
	}
	sort.Strings(man.Dirs)
	if err := os.MkdirAll(c.tree, 0o755); err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(man)
	if err := os.WriteFile(c.manifest, b, 0o644); err != nil {
		t.Fatal(err)
	}
	c.mark(t)
}

// mark marks the capture ready, as the agent's publish does: the marker
// holds the generation it marks.
func (c capture) mark(t *testing.T) {
	t.Helper()
	if err := os.WriteFile(c.marker, []byte(c.gen(t)), 0o644); err != nil {
		t.Fatal(err)
	}
}

// gen is the capture's generation, as its rank record names it: the
// digest of its manifest.
func (c capture) gen(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile(c.manifest)
	if err != nil {
		t.Fatal(err)
	}
	return generationOf(b)
}

// opts are the generation seed's options for the capture into dst, as
// the webhook's arguments give them.
func (c capture) opts(dst string) genOpts {
	gen := ""
	if b, err := os.ReadFile(c.manifest); err == nil {
		gen = generationOf(b)
	}
	return genOpts{from: c.tree, to: dst, marker: c.marker, manifest: c.manifest, index: ".nvsnap-seeded",
		generation: gen, consumers: cachedirlayout.Consumers()}
}

// args are the fallback seed's arguments, as the webhook writes them,
// with the generation the record names now (the capture's).
func (c capture) args(dst string) []string {
	gen := ""
	if b, err := os.ReadFile(c.manifest); err == nil {
		gen = generationOf(b)
	}
	return []string{"--from", c.tree, "--to", dst, "--label", "fallback cache", "--index", ".nvsnap-seeded",
		"--marker", c.marker, "--deadline", "1", "--links", c.manifest, "--generation", gen}
}

func writeTree(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for p, content := range files {
		full := filepath.Join(dir, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func readOr(p string) string {
	b, err := os.ReadFile(p)
	if err != nil {
		return "<" + err.Error() + ">"
	}
	return string(b)
}

const ti = "cache/torchinductor"

// Row 1. A previous writer planted a link to a file on another mount and
// an old-format journal whose undo moves it to the index's path. A seed
// never replays it: the file on the other mount keeps its content, and
// the seed is made.
func TestReviewSeedNeverWritesTheIndexThroughAPlantedLink(t *testing.T) {
	other := t.TempDir() // another writable mount
	sentinel := filepath.Join(other, "sentinel")
	if err := os.WriteFile(sentinel, []byte("precious"), 0o644); err != nil {
		t.Fatal(err)
	}
	dst := t.TempDir()
	if err := os.Symlink(sentinel, filepath.Join(dst, "evil")); err != nil {
		t.Fatal(err)
	}
	aside := filepath.Join(dst, ".nvsnap-seed-planted")
	writeTree(t, aside, map[string]string{
		".nvsnap-seed-owner":   "nvsnap-helper seed staging\n",
		".nvsnap-seed-journal": `{"steps":[{"from":".nvsnap-seeded","to":"evil"}]}`,
	})
	c := newCapture(t, map[string]string{ti + "/k.py": "kernel"}, nil)
	seedCmd(c.args(dst))
	if got := readOr(sentinel); got != "precious" {
		t.Errorf("the file on another mount was written through a planted link: %q", got)
	}
	if got := readOr(filepath.Join(dst, ti, "k.py")); got != "kernel" {
		t.Errorf("the seed was not made: k.py %q", got)
	}
}

// Row 3. The helper is killed once the new generation's files are in
// place and before its links are (SIGKILL right after the check), the
// capture is withdrawn and the seed runs again: the loader and the kernel
// its link selects are of one generation.
func TestReviewSeedKilledBeforeItsLinksKeepsOneGeneration(t *testing.T) {
	c := newCapture(t, map[string]string{ti + "/loader.py": "loader v1", ti + "/k-v1/kernel.so": "kernel v1"},
		map[string]string{ti + "/current": "k-v1"})
	dst := t.TempDir()
	if code, out := seedChild(t, c.args(dst)); code != 0 {
		t.Fatalf("first seed: %d %s", code, out)
	}
	c.write(t, map[string]string{ti + "/loader.py": "loader v2", ti + "/k-v2/kernel.so": "kernel v2"},
		map[string]string{ti + "/current": "k-v2"})
	if code, out := seedChild(t, c.args(dst), seedChildKill+"=after-check"); code != -1 {
		t.Fatalf("the seed was not killed: %d %s", code, out)
	}
	_ = os.Remove(c.marker) // withdrawn: the restart refuses
	if code, out := seedChild(t, c.args(dst)); code != 0 {
		t.Fatalf("restart: %d %s", code, out)
	}
	loader := readOr(filepath.Join(dst, ti, "loader.py"))
	kernel := readOr(filepath.Join(dst, ti, "current", "kernel.so"))
	if strings.TrimPrefix(loader, "loader ") != strings.TrimPrefix(kernel, "kernel ") {
		t.Errorf("the loader and the kernel are of two generations: %q, %q", loader, kernel)
	}
}

// Row 5. A capture whose file has the name the old link replacement used
// for its temporary link, and one with a 250-byte link name: every file
// survives and every link selects the new target.
func TestReviewSeedKeepsCollidingNamesAndLongLinks(t *testing.T) {
	long := strings.Repeat("l", 250)
	tmpName := fmt.Sprintf(".%s.nvsnap-link-%d", "sel", os.Getpid())
	c := newCapture(t, map[string]string{ti + "/k-old": "old"},
		map[string]string{ti + "/sel": "k-old", ti + "/" + long: "k-old"})
	dst := t.TempDir()
	seedCmd(c.args(dst))
	c.write(t, map[string]string{ti + "/k-new": "new", ti + "/" + tmpName: "a file of the capture"},
		map[string]string{ti + "/sel": "k-new", ti + "/" + long: "k-new"})
	seedCmd(c.args(dst))
	if got := readOr(filepath.Join(dst, ti, tmpName)); got != "a file of the capture" {
		t.Errorf("a file of the capture was lost: %q", got)
	}
	for _, l := range []string{"sel", long} {
		if got := readOr(filepath.Join(dst, ti, l)); got != "new" {
			t.Errorf("link %.20s... selects %q; want the new kernel", l, got)
		}
	}
}

// Row 5. Oversized sparse staging metadata a previous writer left (an
// owner marker and a journal of 4 GiB) neither crashes the seed nor keeps
// it from seeding, under a 1.5 GiB address-space limit.
func TestReviewSeedSurvivesSparseStagingMetadata(t *testing.T) {
	dst := t.TempDir()
	stage := filepath.Join(dst, ".nvsnap-seed-sparse")
	if err := os.MkdirAll(stage, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{".nvsnap-seed-owner", ".nvsnap-seed-journal"} {
		f, err := os.Create(filepath.Join(stage, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := f.Truncate(4 << 30); err != nil {
			t.Skipf("no sparse files here: %v", err)
		}
		_ = f.Close()
	}
	c := newCapture(t, map[string]string{ti + "/k.py": "kernel"}, nil)
	code, out := seedChild(t, c.args(dst), seedChildAS+"="+strconv.Itoa(3<<29))
	if code != 0 {
		t.Fatalf("the seed exited %d: %s", code, out)
	}
	if got := readOr(filepath.Join(dst, ti, "k.py")); got != "kernel" {
		t.Errorf("not seeded past sparse metadata: %q (%s)", got, out)
	}
}

// The marker is read again when the seed reads its source: a marker of
// another generation there (the node marked another capture after the
// wait for it ended) is not seeded, even with the manifest of the
// admitted generation.
func TestS3SeedRefusesAMarkerOfAnotherGeneration(t *testing.T) {
	c := newCapture(t, map[string]string{"cache/torchinductor/a.py": "code"}, nil)
	other := "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	if err := os.WriteFile(c.marker, []byte(other), 0o644); err != nil {
		t.Fatal(err)
	}
	dst := t.TempDir()
	if files, reason := seedGeneration(c.opts(dst)); reason == "" || files != 0 {
		t.Fatalf("seeded %d files under a marker of another generation (%q)", files, reason)
	}
	if _, err := os.ReadFile(filepath.Join(dst, "cache", "torchinductor", "a.py")); err == nil {
		t.Error("the capture reads in the cachedir under a marker of another generation")
	}
	c.mark(t)
	if files, reason := seedGeneration(c.opts(dst)); reason != "" || files != 1 {
		t.Fatalf("the marker of the admitted generation: %d files (%q)", files, reason)
	}
}
