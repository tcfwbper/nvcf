// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// seedSteps are the steps of a generation seed (atSeedStep), in order.
var seedSteps = []string{"locked", "collected", "made", "copied", "checked", "linked", "written", "synced", "pointed", "renamed", "consumers", "done"}

func init() {
	// "step:<name>": the child kills itself at that step.
	seedChildKillers = append(seedChildKillers, func(spec string, kill func()) bool {
		step, ok := strings.CutPrefix(spec, "step:")
		if !ok {
			return false
		}
		atSeedStep = func(s string) {
			if s == step {
				kill()
			}
		}
		return true
	})
}

// generation is what dst's engine reads: the version of the loader and
// of the kernel its link selects ("" for none), read through the consumer
// path, or through `current` when the consumer link is not made yet.
func generation(t *testing.T, dst string) (loader, kernel string) {
	t.Helper()
	base := filepath.Join(dst, ti)
	if _, err := os.Lstat(base); err != nil {
		if current(t, dst) == "" {
			return "", ""
		}
		base = filepath.Join(dst, genRootName, currentName, genTree, ti)
	}
	l, k := readOr(filepath.Join(base, "loader.py")), readOr(filepath.Join(base, "current", "kernel.so"))
	return strings.TrimPrefix(l, "loader "), strings.TrimPrefix(k, "kernel ")
}

// SIGKILL at every step of a seed, from an empty cachedir and over an
// earlier generation, then a restart with the capture withdrawn and one
// with it ready: after each, `current` is whole (loader and kernel of one
// generation, the old one or the new), and the restarts leave no other
// generation behind.
func TestSeedKilledAtEveryStepLeavesAConsistentCurrent(t *testing.T) {
	v := func(n string) (map[string]string, map[string]string) {
		return map[string]string{ti + "/loader.py": "loader " + n, ti + "/k-" + n + "/kernel.so": "kernel " + n},
			map[string]string{ti + "/current": "k-" + n}
	}
	for _, over := range []bool{false, true} {
		for _, step := range seedSteps {
			name := step
			if over {
				name = "over an earlier generation/" + step
			}
			t.Run(name, func(t *testing.T) {
				f, l := v("v1")
				c := newCapture(t, f, l)
				dst := t.TempDir()
				was := ""
				if over {
					if code, out := seedChild(t, c.args(dst)); code != 0 {
						t.Fatalf("first seed: %d %s", code, out)
					}
					was = "v1"
					f, l = v("v2")
					c.write(t, f, l)
				}
				if code, out := seedChild(t, c.args(dst), seedChildKill+"=step:"+step); code != -1 {
					t.Fatalf("not killed at %s: %d %s", step, code, out)
				}
				want := map[string]bool{was: true, map[bool]string{false: "v1", true: "v2"}[over]: true}
				check := func(when string) string {
					lo, k := generation(t, dst)
					if lo != k || !want[lo] {
						t.Errorf("%s: loader %q, kernel %q; want one generation of %v", when, lo, k, want)
					}
					return lo
				}
				at := check("at the kill")
				// A generation not yet whole is private: no one but its
				// maker enters it.
				if slices.Index(seedSteps, step) < slices.Index(seedSteps, "synced") {
					for _, g := range gens(t, dst) {
						if filepath.Base(g) == current(t, dst) {
							continue
						}
						if fi, err := os.Stat(g); err == nil && fi.Mode().Perm() != 0o700 {
							t.Errorf("an unfinished generation %s has mode %v", filepath.Base(g), fi.Mode().Perm())
						}
					}
				}
				// Restart with the capture withdrawn: the seed refuses, and
				// what was current stays current, linked.
				saved := c.marker + ".saved"
				_ = os.Rename(c.marker, saved)
				if code, out := seedChild(t, c.args(dst)); code != 0 {
					t.Fatalf("restart: %d %s", code, out)
				}
				linked := func(when string) {
					if got, err := os.Readlink(filepath.Join(dst, ti)); err != nil || got != consumerTarget(ti) {
						t.Errorf("%s: the consumer path is %q (%v), not the link to current", when, got, err)
					}
				}
				if current(t, dst) != "" {
					linked("after a refused restart")
				}
				if got := check("after a refused restart"); got != at {
					t.Errorf("a refused restart changed the generation from %q to %q", at, got)
				}
				if g := gens(t, dst); len(g) > 1 {
					t.Errorf("generations left after a restart: %v", g)
				}
				// Restart with it ready: the new generation, whole.
				_ = os.Rename(saved, c.marker)
				if code, out := seedChild(t, c.args(dst)); code != 0 {
					t.Fatalf("restart: %d %s", code, out)
				}
				newest := map[bool]string{false: "v1", true: "v2"}[over]
				linked("after a ready restart")
				if lo, k := generation(t, dst); lo != newest || k != newest {
					t.Errorf("after a ready restart: loader %q, kernel %q; want %s", lo, k, newest)
				}
				if g := gens(t, dst); len(g) != 1 {
					t.Errorf("generations after the ready restart: %v", g)
				}
				if ents, _ := os.ReadDir(filepath.Join(dst, genRootName)); len(ents) != 2 {
					t.Errorf("the generation root holds %d entries; want current and one generation", len(ents))
				}
			})
		}
	}
}
