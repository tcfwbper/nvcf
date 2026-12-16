// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cachedirlayout

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A link means what the kernel resolves it to from where it is: a link
// on the way is followed, and ".." applies to where the walk got to. A
// walk that fails names the place it failed at and what was left; one
// that leaves the volume keeps what was left as it is.
func TestResolveLink(t *testing.T) {
	live := filepath.Join(t.TempDir(), "cachedir")
	const ti, tr = "cache/torchinductor", "cache/.triton/cache"
	for _, d := range []string{ti, tr + "/dir", "cache/.triton/runtime"} {
		if err := os.MkdirAll(filepath.Join(live, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for _, f := range []string{tr + "/y", ti + "/y", ti + "/f", "cache/.triton/runtime/plugin.py"} {
		if err := os.WriteFile(filepath.Join(live, f), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	links := map[string]string{
		ti + "/s":       "../.triton/cache/dir",
		ti + "/p":       "s/../y", // through s: the triton cache's y, not this one's
		ti + "/plugin":  "../.triton/runtime/plugin.py",
		ti + "/abs":     live + "/" + tr + "/y",
		ti + "/absout":  "/usr/lib/p.py",
		ti + "/up":      "../../../etc/x/../y",
		ti + "/missing": "s/nothere/../y",
		ti + "/notdir":  "f/x",
		ti + "/a":       "b",
		ti + "/b":       "a",
		ti + "/self":    ".",
	}
	for l, target := range links {
		if err := os.Symlink(target, filepath.Join(live, l)); err != nil {
			t.Fatal(err)
		}
	}
	root, err := os.OpenRoot(live)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = root.Close() }()
	for l, want := range map[string]string{
		ti + "/s":       live + "/" + tr + "/dir",
		ti + "/p":       live + "/" + tr + "/y",
		ti + "/plugin":  live + "/cache/.triton/runtime/plugin.py",
		ti + "/abs":     live + "/" + tr + "/y",
		ti + "/absout":  "/usr/lib/p.py",
		ti + "/up":      filepath.Dir(live) + "/etc/x/../y",
		ti + "/missing": live + "/" + tr + "/dir/nothere/../y",
		ti + "/notdir":  live + "/" + ti + "/f/x",
		ti + "/a":       live + "/" + ti + "/a", // the loop's link it gave up at: the kernel loops there too
		ti + "/self":    live + "/" + ti,
	} {
		if got, ok := ResolveLink(root, live, l); !ok || got != want {
			t.Errorf("%s -> %s: %q %v, want %q", l, links[l], got, ok, want)
		}
	}
	if _, ok := ResolveLink(root, live, ti+"/f"); ok {
		t.Error("a file resolves as a link")
	}
}

// The manifest check refuses what a seed cannot install, a compile cache
// that is itself a link included; a link that leaves the caches is
// accepted (the seed rewrites it, SeedLinkTarget).
func TestCheckManifest(t *testing.T) {
	ok := Manifest{Format: ManifestFormat, Files: []ManifestFile{{Path: "cache/torchinductor/a.py", Size: 1}},
		Dirs: []string{"cache", "cache/torchinductor"}, Links: map[string]string{"cache/torchinductor/l": "a.py"}}
	if err := CheckManifest(ok, Consumers()); err != nil {
		t.Fatalf("a good manifest is refused: %v", err)
	}
	for name, tc := range map[string]struct {
		m    func(Manifest) Manifest
		want string
	}{
		"other format": {func(m Manifest) Manifest { m.Format = "home"; return m }, "not of the compile caches"},
		"a compile cache that is a link": {func(m Manifest) Manifest {
			m.Files, m.Dirs = nil, []string{"cache"}
			m.Links = map[string]string{"cache/torchinductor": ".triton/cache"}
			return m
		}, "not inside a compile cache"},
		"file outside": {func(m Manifest) Manifest {
			m.Files = append(m.Files, ManifestFile{Path: "model/w.bin", Size: 1})
			return m
		}, "outside the compile caches"},
		"unclean path": {func(m Manifest) Manifest {
			m.Files = append(m.Files, ManifestFile{Path: "cache/torchinductor/../x", Size: 1})
			return m
		}, "not a path in the cachedir"},
		"under a link": {func(m Manifest) Manifest {
			m.Files = append(m.Files, ManifestFile{Path: "cache/torchinductor/l/x", Size: 1})
			return m
		}, "under the link"},
		// encoding/json writes U+FFFD for an invalid byte: the name read
		// back is another name.
		"a name that is not UTF-8": {func(m Manifest) Manifest {
			m.Files = append(m.Files, ManifestFile{Path: "cache/torchinductor/k\xff.so", Size: 1})
			return m
		}, "not a path in the cachedir"},
		"a link target that is not UTF-8": {func(m Manifest) Manifest {
			m.Links = map[string]string{"cache/torchinductor/l": "k\xff.so"}
			return m
		}, "no usable target"},
		"a resolved place that is not UTF-8": {func(m Manifest) Manifest {
			m.Root, m.Resolved = "/opt/nvsnap", map[string]string{"cache/torchinductor/l": "/opt/nvsnap/cache/torchinductor/k\xff.so"}
			return m
		}, "not an absolute path"},
		"long name": {func(m Manifest) Manifest {
			m.Files = append(m.Files, ManifestFile{Path: "cache/torchinductor/" + strings.Repeat("n", NameMax+1), Size: 1})
			return m
		}, "longer than"},
	} {
		m := ok
		m.Files = append([]ManifestFile(nil), ok.Files...)
		m.Dirs = append([]string(nil), ok.Dirs...)
		if err := CheckManifest(tc.m(m), Consumers()); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v; want %q", name, err, tc.want)
		}
	}
}

// The seed writes the place a link resolved to at capture, under its own
// root when it is in the cachedir; a link with none as it was.
func TestSeedLinkTarget(t *testing.T) {
	m := Manifest{Root: "/opt/nvsnap", Links: map[string]string{"a": "x", "b": "y", "c": "z", "d": "w"},
		Resolved: map[string]string{"a": "/opt/nvsnap/cache/.triton/cache/y", "b": "/usr/lib/p.py", "c": "/opt/nvsnap"}}
	for l, want := range map[string]string{
		"a": "/seed/cache/.triton/cache/y",
		"b": "/usr/lib/p.py",
		"c": "/seed",
		"d": "w",
	} {
		if got := SeedLinkTarget(l, m, "/seed"); got != want {
			t.Errorf("%s: %q, want %q", l, got, want)
		}
	}
	bad := Manifest{Format: ManifestFormat, Dirs: []string{"cache", "cache/torchinductor"}, Links: map[string]string{"cache/torchinductor/l": "x"}}
	for name, tc := range map[string]struct {
		root     string
		resolved map[string]string
	}{
		"relative root":     {"opt", map[string]string{"cache/torchinductor/l": "/x"}},
		"slash root":        {"/", map[string]string{"cache/torchinductor/l": "/x"}},
		"relative resolved": {"/opt", map[string]string{"cache/torchinductor/l": "x"}},
		"not a link":        {"/opt", map[string]string{"cache/torchinductor/m": "/x"}},
	} {
		m := bad
		m.Root, m.Resolved = tc.root, tc.resolved
		if err := CheckManifest(m, Consumers()); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
