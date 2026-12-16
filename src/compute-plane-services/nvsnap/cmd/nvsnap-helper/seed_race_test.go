// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// writerPoints are the places the writer has checked or made an entry and
// is about to use it (atWriterCheck).
var writerPoints = []string{"root-dir", "gen-root", "copy-dir", "copy-link", "copy-file-temp", "copy-file-placed",
	"gen-dir", "gen-link", "consumer-dir", "consumer-link", "index"}

// swapKinds are what another process puts in place of the entry: a link
// to the outside file, a link to the outside directory, a file or a
// directory of its own.
var swapKinds = map[string]string{
	"link-file": `rm -rf "$1" && ln -s "$2" "$1"`,
	"link-dir":  `rm -rf "$1" && ln -s "$3" "$1"`,
	"file":      `rm -rf "$1" && printf attacker > "$1"`,
	"dir":       `rm -rf "$1" && mkdir "$1"`,
}

// raceScenario runs one seed into dst (not there yet) and reports whether
// it claims the whole result, and, if it does, what is wrong with it.
type raceScenario func(t *testing.T, dst string) (claimed bool, wrong []string)

var raceScenarios = map[string]raceScenario{
	// The merge seed with --keep-owners: every failure is reported.
	"merge exact": func(t *testing.T, dst string) (bool, []string) {
		set := raceSet(t)
		if err := copyTree(set, dst, copyOpts{exact: true}); err != nil {
			return false, nil
		}
		return true, raceTreeWrong(dst, true)
	},
	// The merge seed opened to every user: what it claims is its index,
	// the files the agent later takes for the seed's.
	"merge open": func(t *testing.T, dst string) (bool, []string) {
		set := raceSet(t)
		seedMerge(set, dst, "race", ".nvsnap-seeded", false)
		index := readOr(filepath.Join(dst, ".nvsnap-seeded"))
		for _, f := range []string{"a.py", "triton/k.so", "triton/sub/m.so"} {
			if !slices.Contains(strings.Split(index, "\n"), f) {
				return false, nil
			}
		}
		return true, raceTreeWrong(dst, false) // the index lists files, not links
	},
	// A generation seed: whole when it made the capture current; read
	// through every consumer path that is the seed's link.
	"generation": func(t *testing.T, dst string) (bool, []string) {
		c := newCapture(t, map[string]string{ti + "/triton/k.so": "kernel", ti + "/triton/sub/m.so": "m", ti + "/a.py": "a"},
			map[string]string{ti + "/triton/l": "k.so"})
		_, reason := seedGeneration(c.opts(dst))
		if reason != "" {
			return false, nil
		}
		if l, err := os.Readlink(filepath.Join(dst, ti)); err != nil || l != consumerTarget(ti) {
			return false, nil // that cache is the engine's own: refused, cold
		}
		return true, raceTreeWrong(filepath.Join(dst, ti), true)
	},
}

func raceSet(t *testing.T) string {
	t.Helper()
	set := t.TempDir()
	writeTree(t, set, map[string]string{"triton/k.so": "kernel", "triton/sub/m.so": "m", "a.py": "a"})
	if err := os.Symlink("k.so", filepath.Join(set, "triton", "l")); err != nil {
		t.Fatal(err)
	}
	return set
}

// raceTreeWrong is what of the race set is not as it is in the set at
// root: each file a regular file with its bytes, and with links the link
// with its target.
func raceTreeWrong(root string, links bool) []string {
	var wrong []string
	for p, want := range map[string]string{"triton/k.so": "kernel", "triton/sub/m.so": "m", "a.py": "a"} {
		full := filepath.Join(root, filepath.FromSlash(p))
		if fi, err := os.Lstat(full); err != nil || !fi.Mode().IsRegular() || readOr(full) != want {
			wrong = append(wrong, fmt.Sprintf("%s: %q", p, readOr(full)))
		}
	}
	if l, err := os.Readlink(filepath.Join(root, "triton", "l")); links && (err != nil || l != "k.so") {
		wrong = append(wrong, fmt.Sprintf("triton/l -> %q (%v)", l, err))
	}
	return wrong
}

// Race hooks: at every point where the writer has checked or made an
// entry and is about to use it, another process swaps that entry for a
// link to an outside file or directory, a file or a directory. Nothing
// outside the root ever changes, and a seed that claims its result has
// written the same tree as without the swap: otherwise it refuses.
func TestS1RaceAtEveryCheckChangesNothingOutside(t *testing.T) {
	if _, err := exec.LookPath("sh"); err != nil {
		t.Skip("no sh to swap with")
	}
	defer func(f func(string, int, string)) { atWriterCheck = f }(atWriterCheck)
	hit := map[string]bool{}
	for _, point := range writerPoints {
		for _, kind := range slices.Sorted(func(yield func(string) bool) {
			for k := range swapKinds {
				if !yield(k) {
					return
				}
			}
		}) {
			for _, name := range []string{"merge exact", "merge open", "generation"} {
				t.Run(point+"/"+kind+"/"+name, func(t *testing.T) {
					out := newOutsideState(t)
					dst := filepath.Join(t.TempDir(), "pod", "cachedir")
					fired := false
					atWriterCheck = func(p string, dir int, entry string) {
						hit[p] = true
						if p != point || fired {
							return
						}
						fired = true
						at := fmt.Sprintf("/proc/%d/fd/%d/%s", os.Getpid(), dir, entry)
						cmd := exec.Command("sh", "-c", swapKinds[kind], "swap", at, out.file, out.dir)
						if b, err := cmd.CombinedOutput(); err != nil {
							t.Errorf("swap %s at %s: %v %s", kind, at, err, b)
						}
					}
					var claimed bool
					var wrong []string
					quiet(t, func() { claimed, wrong = raceScenarios[name](t, dst) })
					atWriterCheck = func(string, int, string) {}
					out.unchanged(t, fmt.Sprintf("swap to %s at %s", kind, point))
					if claimed && len(wrong) > 0 {
						t.Errorf("the seed claims its result, swapped at %s (fired %v), but %v", point, fired, wrong)
					}
				})
			}
		}
	}
	for _, p := range writerPoints {
		if !hit[p] {
			t.Errorf("no seed reached the point %s: its hook proves nothing", p)
		}
	}
	if t.Failed() {
		return
	}
	t.Logf("%d points x %d swaps x %d seeds", len(writerPoints), len(swapKinds), len(raceScenarios))
}
