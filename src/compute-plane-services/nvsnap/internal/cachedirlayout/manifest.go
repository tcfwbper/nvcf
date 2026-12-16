// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cachedirlayout

import (
	"errors"
	"fmt"
	"io/fs"
	"path"
	"path/filepath"
	"strings"
	"unicode/utf8"
)

// ManifestFormat is the format of a cachedir capture's manifest.
const ManifestFormat = "compile-caches"

// NameMax is NAME_MAX; PathMax keeps a generation's tree/<path> under
// PATH_MAX.
const (
	NameMax = 255
	PathMax = 3800
)

// ManifestFile is a regular file of a capture, by its path under the
// cachedir.
type ManifestFile struct {
	Path string `json:"path"`
	Size int64  `json:"size"`
}

// Manifest is what CheckManifest judges of a cachedir capture's manifest:
// its format, files, directories and symbolic links (path: target). Root
// is where the capture's engine mounted the cachedir, and Resolved the
// place each link resolved to there (path: absolute path, ResolveLink);
// a link that did not resolve has none.
type Manifest struct {
	Format   string            `json:"format"`
	Files    []ManifestFile    `json:"files"`
	Dirs     []string          `json:"dirs"`
	Links    map[string]string `json:"links"`
	Root     string            `json:"root,omitempty"`
	Resolved map[string]string `json:"resolved,omitempty"`
}

// CheckManifest is the one judgment of what a seed may install: the agent
// asks it before it marks a capture ready, and the seed before it copies
// one, so the agent never publishes what the seed would refuse. It refuses
// a manifest of another format (a capture from when the cachedir was HOME
// may hold credentials), a path that is not clean and under the cachedir,
// a name longer than NameMax, a file or link outside the compile caches
// (consumers), a link at or above a compile cache's own path, two entries
// of one path, and an entry under a link or a file. A link may name any
// target: the seed writes it as the place it resolved to at capture
// (SeedLinkTarget), which must be an absolute path, of a link the
// manifest lists, with the cachedir's absolute root.
func CheckManifest(m Manifest, consumers []string) error {
	if m.Format != ManifestFormat {
		return errors.New("the capture is not of the compile caches only")
	}
	under := func(p string, strict bool) bool {
		for _, c := range consumers {
			if strings.HasPrefix(p, c+"/") || !strict && p == c {
				return true
			}
		}
		return false
	}
	above := func(p string) bool {
		for _, c := range consumers {
			if strings.HasPrefix(c, p+"/") {
				return true
			}
		}
		return false
	}
	seen := map[string]string{}
	add := func(p, kind string) error {
		if err := ValidPath(p); err != nil {
			return err
		}
		if k, dup := seen[p]; dup {
			return fmt.Errorf("%s is both a %s and a %s in the manifest", p, k, kind)
		}
		seen[p] = kind
		return nil
	}
	for _, f := range m.Files {
		if err := add(f.Path, "file"); err != nil {
			return err
		}
		if !under(f.Path, true) || f.Size < 0 {
			return fmt.Errorf("file %s is outside the compile caches", f.Path)
		}
	}
	for _, d := range m.Dirs {
		if err := add(d, "directory"); err != nil {
			return err
		}
		if !under(d, false) && !above(d) {
			return fmt.Errorf("directory %s is outside the compile caches", d)
		}
	}
	for l, target := range m.Links {
		if err := add(l, "link"); err != nil {
			return err
		}
		if !under(l, true) {
			return fmt.Errorf("link %s is not inside a compile cache", l)
		}
		if target == "" || len(target) > PathMax || strings.ContainsRune(target, 0) || !utf8.ValidString(target) {
			return fmt.Errorf("link %s has no usable target", l)
		}
	}
	if len(m.Resolved) > 0 && (!path.IsAbs(m.Root) || path.Clean(m.Root) != m.Root || m.Root == "/") {
		return fmt.Errorf("the cachedir root %q is not an absolute path", m.Root)
	}
	for l, r := range m.Resolved {
		if _, ok := m.Links[l]; !ok {
			return fmt.Errorf("%s resolves, but is not a link of the manifest", l)
		}
		if !path.IsAbs(r) || len(r) > PathMax || strings.ContainsRune(r, 0) || !utf8.ValidString(r) {
			return fmt.Errorf("link %s resolves to %q, not an absolute path", l, r)
		}
	}
	for p := range seen {
		for d := path.Dir(p); d != "."; d = path.Dir(d) {
			if seen[d] == "link" || seen[d] == "file" {
				return fmt.Errorf("%s is under the %s %s", p, seen[d], d)
			}
		}
	}
	return nil
}

// LinkFS is what ResolveLink reads of a live cachedir: an entry's own
// mode and a link's target, by a path relative to the cachedir, no link
// followed (an os.Root of the cachedir).
type LinkFS interface {
	Lstat(name string) (fs.FileInfo, error)
	Readlink(name string) (string, error)
}

// maxFollows is the kernel's limit on the links one walk follows
// (MAXSYMLINKS): past it the walk fails with ELOOP.
const maxFollows = 40

// ResolveLink is the one rule of a link's meaning: what the kernel
// resolves the link l (a path under the cachedir) to, read on the live
// cachedir fsys mounted at root (the absolute path the engine sees it at).
// The walk is the kernel's, component by component from l's directory:
// a link on the way is followed from where it is, and ".." applies to
// where the walk has got to, never to the text. It returns an absolute
// path that names the same place from anywhere:
//   - the place the walk ends at;
//   - for a walk that fails (a missing entry, a file with more of the path
//     after it, a loop), the place it failed at followed by what was left
//     to walk, so the kernel fails there the same way;
//   - for a walk that leaves the volume (".." above root, or an absolute
//     path not under it), which the capture cannot read, the place it
//     left at followed by what was left to walk, for the kernel to walk
//     there as it did at capture. An absolute path under root comes back
//     in, and the walk goes on.
//
// False only when l cannot be read as a link.
func ResolveLink(fsys LinkFS, root, l string) (string, bool) {
	target, err := fsys.Readlink(l)
	if err != nil {
		return "", false
	}
	in, cur, abs := true, path.Dir(l), ""
	// enter moves the walk to the absolute path p: back into the volume
	// when p is root or under it.
	enter := func(p string) {
		if rel, ok := strings.CutPrefix(p, root+"/"); ok || p == root {
			in, cur = true, "."
			if ok {
				cur = rel
			}
			return
		}
		in, abs = false, p
	}
	// then is the place at followed by the steps left, as one path.
	then := func(at string, left []string) string {
		if at == "/" {
			return "/" + strings.Join(left, "/")
		}
		return at + "/" + strings.Join(left, "/")
	}
	rest := strings.Split(target, "/")
	if strings.HasPrefix(target, "/") {
		enter("/")
		rest = rest[1:]
	}
	follows := 1
	for len(rest) > 0 {
		n := rest[0]
		left := rest
		rest = rest[1:]
		if !in {
			if n == "" || n == "." || n == ".." {
				// Not ours to walk: what "..", or a "/" or "." after a
				// name, means here depends on entries the capture
				// cannot see. Kept as it is, for the kernel.
				return then(abs, left), true
			}
			enter(path.Join(abs, n))
			continue
		}
		switch n {
		case "", ".":
			continue // cur is a directory
		case "..":
			if cur == "." {
				enter(path.Dir(root))
			} else {
				cur = path.Dir(cur)
			}
			continue
		}
		next := path.Join(cur, n)
		fi, err := fsys.Lstat(next)
		if err != nil {
			return then(path.Join(root, cur), left), true
		}
		switch {
		case fi.Mode()&fs.ModeSymlink != 0:
			t, err := fsys.Readlink(next)
			if follows++; follows > maxFollows || err != nil || t == "" {
				return then(path.Join(root, cur), left), true
			}
			parts := strings.Split(t, "/")
			if strings.HasPrefix(t, "/") {
				enter("/")
				parts = parts[1:]
			}
			rest = append(parts, rest...)
		case fi.IsDir():
			cur = next
		case len(rest) > 0:
			// ENOTDIR: a file with more of the path after it.
			return then(path.Join(root, next), rest), true
		default:
			cur = next
		}
	}
	if !in {
		return abs, true
	}
	return path.Join(root, cur), true
}

// SeedLinkTarget is the target a seed writes for the captured link l of
// m in a generation of the cachedir mounted at root: the place the kernel
// resolved it to at capture (m.Resolved, ResolveLink), as an absolute
// path, so it resolves to that same place from anywhere. A place in the
// cachedir (under m.Root) is written under root: inside a compile cache
// that is the consumer path, a link into the current generation, so it
// reaches the seeded copy. A place outside the cachedir keeps its path. A
// link with no such place (a manifest without one) is written as it was.
func SeedLinkTarget(l string, m Manifest, root string) string {
	r, ok := m.Resolved[l]
	if !ok {
		return m.Links[l]
	}
	if rel, in := strings.CutPrefix(r, m.Root+"/"); in {
		// Joined as text, never cleaned: a ".." after a file must stay
		// for the kernel to fail on.
		return root + "/" + rel
	}
	if r == m.Root {
		return root
	}
	return r
}

// ValidPath refuses a manifest path that is not clean, slash-separated and
// under the cachedir, not UTF-8 (encoding/json would record another name),
// or with a name past NameMax.
func ValidPath(p string) error {
	if p == "" || len(p) > PathMax || strings.ContainsRune(p, 0) || !utf8.ValidString(p) || !filepath.IsLocal(p) || path.Clean(p) != p || strings.Contains(p, "\\") {
		return fmt.Errorf("%q is not a path in the cachedir", p)
	}
	for _, c := range strings.Split(p, "/") {
		if len(c) > NameMax {
			return fmt.Errorf("%q has a name longer than %d bytes", p, NameMax)
		}
	}
	return nil
}
