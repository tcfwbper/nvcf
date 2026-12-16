// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package modelcache

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"

	"golang.org/x/sys/unix"
)

// Siblings (docs/design/node-model-cache.md, "Sibling keys"). Two
// downloads of one model version for one tenant whose recipes differ (a
// Dynamo frontend's init and its workers') have two keys. They form a
// family: the tenant scope and the model's ShareKey, without the recipe.
// A key with no generation of its own may be given one that shares a
// sibling's files (Link): no second copy of the model on disk, and the
// seed that serves it still checks every file against the manifest.

// familyFile, in a key directory, names the key's family.
const familyFile = ".family"

// Family is the family of the keys Key makes from scope and shareKey,
// whatever the image and recipe. It is hex, like a key, but never one.
func Family(scope, shareKey string) string {
	h := sha256.New()
	for _, s := range []string{"family", scope, shareKey} {
		fmt.Fprintf(h, "%d:%s\n", len(s), s)
	}
	return hex.EncodeToString(h.Sum(nil)[:16])
}

// SetFamily records key's family, replacing the file whole.
func (s *Store) SetFamily(key, family string) error {
	if !ValidKey(key) && !testKey(key) {
		return fmt.Errorf("model cache: bad key %q", key)
	}
	if !ValidKey(family) {
		return fmt.Errorf("model cache: bad family %q", family)
	}
	dir := s.KeyDir(key)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	return writeFamily(dir, family)
}

// writeFamily records family in the key directory keyDir, replacing the
// file whole.
func writeFamily(keyDir, family string) error {
	if !ValidKey(family) {
		return fmt.Errorf("model cache: bad family %q", family)
	}
	return writeKeyFile(keyDir, familyFile, []byte(family))
}

// keyTmpPrefix starts the name of a temporary file in a key directory;
// the agent's start removes one left behind (CleanAttempts).
const keyTmpPrefix = ".tmp-"

// writeKeyFile replaces the key directory's file name whole with b,
// through a temporary file of its own: writers that run at once (a
// publish and SetFamily) never rename away each other's file, and the
// last rename wins whole.
func writeKeyFile(keyDir, name string, b []byte) error {
	f, err := os.CreateTemp(keyDir, keyTmpPrefix+name+"-*")
	if err != nil {
		return err
	}
	tmp := f.Name()
	if _, err := f.Write(b); err != nil {
		f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Chmod(0o644); err != nil {
		f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, filepath.Join(keyDir, name)); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// FamilyOf is key's recorded family, "" when none is.
func (s *Store) FamilyOf(key string) string {
	b, err := os.ReadFile(filepath.Join(s.KeyDir(key), familyFile))
	if err != nil || !ValidKey(string(b)) {
		return ""
	}
	return string(b)
}

// recipeTreeFile, in a key directory, holds the ContentDigest of the tree
// the key's own recipe made: a generation harvested or fetched for the key,
// or a sibling's tree the key's own download matched exactly.
const recipeTreeFile = ".recipe-tree"

// SetRecipeTree records digest (a ContentDigest) as the tree key's recipe
// makes, replacing the file whole.
func (s *Store) SetRecipeTree(key, digest string) error {
	if !ValidKey(key) && !testKey(key) {
		return fmt.Errorf("model cache: bad key %q", key)
	}
	if !validDigest(digest) {
		return fmt.Errorf("model cache: bad tree digest %q", digest)
	}
	dir := s.KeyDir(key)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	return writeKeyFile(dir, recipeTreeFile, []byte(digest))
}

// RecipeTreeOf is the recorded ContentDigest of the tree key's recipe
// makes, "" when none is recorded: the key's download has not run on this
// node since its key directory was made.
func (s *Store) RecipeTreeOf(key string) string {
	b, err := os.ReadFile(filepath.Join(s.KeyDir(key), recipeTreeFile))
	if err != nil || !validDigest(string(b)) {
		return ""
	}
	return string(b)
}

// validDigest reports whether d is a ContentDigest: 64 lowercase hex.
func validDigest(d string) bool {
	if len(d) != 64 {
		return false
	}
	for _, c := range d {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// Siblings lists, sorted, the keys other than key whose recorded family is
// family and that have a complete generation.
func (s *Store) Siblings(family, key string) []string {
	if family == "" {
		return nil
	}
	var out []string
	for _, k := range s.Keys() {
		if k == key || s.FamilyOf(k) != family {
			continue
		}
		if _, _, ok := s.Latest(k); ok {
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}

// ContentDigest is what a tree holds: every entry's path, type, size,
// sha256 and link target. Owners, modes and times are left out: two
// downloads of one model version hold the same content whenever and by
// whom they ran, and a tree missing files (a metadata-only download)
// differs.
func ContentDigest(m Manifest) string {
	h := sha256.New()
	for _, e := range m.Entries {
		fmt.Fprintf(h, "%d:%s %s %d %s %d:%s\n", len(e.Path), e.Path, e.Type, e.Size, e.SHA256, len(e.Target), e.Target)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// WorldReadable reports whether any user can read the tree a seed of m
// leaves: every file and the root readable by others, every directory
// readable and searchable. A sibling's tree was written by another
// recipe, perhaps as another user; only such a tree serves a pod whatever
// user its engine runs as.
func WorldReadable(m Manifest) bool {
	if m.Root != nil && m.Root.Mode&0o005 != 0o005 {
		return false
	}
	for _, e := range m.Entries {
		switch e.Type {
		case TypeDir:
			if e.Mode&0o005 != 0o005 {
				return false
			}
		case TypeFile:
			if e.Mode&0o004 == 0 {
				return false
			}
		}
	}
	return true
}

// Link publishes a generation of key whose files are hard links to those
// of generation gen (a sibling's), with gen's manifest m. Each linked
// file must be the regular file of the size its entry records; content is
// checked by every seed (Seed hashes each file as it copies). Directories
// and symlinks are made anew. The sibling's verdict is not taken: the
// linked tree is judged again for key (lim.Sharing), and with
// lim.CompleteOnly only a tree the rule proves complete is published
// (ErrIncomplete, ErrVariesByPod otherwise). The generation is marked
// Linked: its owners are the sibling's, so a seed serves it only where it
// changes no owner (Seed). Any error leaves nothing.
func (s *Store) Link(key, gen string, m Manifest, lim Limits) (string, error) {
	if err := m.Check(Limits{}); err != nil {
		return "", err
	}
	a, err := s.newAttempt(key)
	if err != nil {
		return "", err
	}
	a.family = lim.Family
	src, dst := filepath.Join(gen, TreeDir), filepath.Join(a.dir, TreeDir)
	for _, e := range m.Entries {
		out := filepath.Join(dst, filepath.FromSlash(e.Path))
		switch e.Type {
		case TypeDir:
			err = os.Mkdir(out, 0o755)
		case TypeSymlink:
			err = os.Symlink(e.Target, out)
		case TypeFile:
			err = linkFile(filepath.Join(src, filepath.FromSlash(e.Path)), out, e)
		default:
			err = ErrUnsupported
		}
		if err != nil {
			a.abort()
			return "", fmt.Errorf("%s: %w", e.Path, err)
		}
	}
	m.Complete, m.Unjudged, m.Linked = false, false, true
	if err := stamp(&m, dst, lim.Sharing); err != nil {
		a.abort()
		return "", err
	}
	if lim.CompleteOnly && !m.Complete {
		a.abort()
		return "", fmt.Errorf("%w: a sibling's tree the rule cannot judge proves nothing for another recipe", ErrIncomplete)
	}
	out, err := a.publish(m)
	if err != nil {
		a.abort()
		return "", err
	}
	return out, nil
}

// linkFile links in to out after checking in is a regular file (not a
// symlink) of e's size.
func linkFile(in, out string, e Entry) error {
	var st unix.Stat_t
	if err := unix.Lstat(in, &st); err != nil {
		return err
	}
	if st.Mode&unix.S_IFMT != unix.S_IFREG || st.Size != e.Size {
		return ErrCorrupt
	}
	if err := os.Link(in, out); err != nil {
		return err
	}
	// The link is the file checked above only if nothing swapped it in
	// between.
	var got unix.Stat_t
	if err := unix.Lstat(out, &got); err != nil {
		return err
	}
	if got.Ino != st.Ino || got.Dev != st.Dev {
		return ErrChanged
	}
	return nil
}

// TreeMatches reports whether the tree at root (a pod's finished download
// volume) is m's tree as a seed of m would leave it: the same entries
// (ContentDigest), each file of the same size and sha256, and every entry,
// and the root when m records it, with the same owner and mode. A seed
// gives the tree m's owners and modes, so a tree the pod's download left
// with others (another user's download) does not match: linking it would
// hand the key another download's owners. It reads every file, without
// following a symlink anywhere.
func TreeMatches(root string, m Manifest, max int) (bool, error) {
	ents, err := Scan(root, max)
	if err != nil {
		return false, err
	}
	if len(ents) != len(m.Entries)+1 {
		return false, nil
	}
	if r := m.Root; r != nil && !sameMeta(*r, ents[0]) {
		return false, nil
	}
	want := make(map[string]Entry, len(m.Entries))
	for _, e := range m.Entries {
		want[e.Path] = e
	}
	for _, e := range ents[1:] { // [0] is the root
		w, ok := want[e.Path]
		if !ok || w.Type != e.Type || w.Target != e.Target || (e.Type == TypeFile && w.Size != e.Size) || !sameMeta(w, e) {
			return false, nil
		}
	}
	for _, e := range m.Entries {
		if e.Type != TypeFile {
			continue
		}
		f, st, err := OpenBeneath(root, e.Path)
		if err != nil {
			return false, err
		}
		sum, err := HashOpen(f, st)
		f.Close()
		if err != nil {
			return false, err
		}
		if sum != e.SHA256 {
			return false, nil
		}
	}
	return true, nil
}

// sameMeta reports whether a and b have the same owner and, but for a
// symlink (whose mode a seed does not set), the same mode.
func sameMeta(a, b Entry) bool {
	return a.UID == b.UID && a.GID == b.GID && (a.Type == TypeSymlink || a.Mode == b.Mode)
}

// MarkLinks marks Linked the links to siblings' copies a build from
// before Manifest.Linked made without saying so, and returns the
// generations it marked. Such a copy holds the sibling download's owners
// and must not be served as the key's own (Seed, the agent's stream).
//
// Generations whose regular files share inodes (the same device and inode
// number) across keys form a group: links, and the original they link to
// unless it is gone (its key evicted). The original is the oldest
// unmarked generation (a link is made after the copy it links to) whose
// files were made in its own tree (bornInTree): a link's files are older
// than its tree. It is left as it is; every other unmarked generation is
// an earlier build's link and is marked. When the file system does not
// tell when a file was made, the oldest unmarked generation is taken for
// the original only beside a link this build made (which says the
// original was there when it was made); otherwise the original cannot be
// told from the links, and every generation of the group is marked: a
// marked copy is still seeded where its owners are the pod's
// (LinkedOwnersMatch), and a pod that downloads instead replaces it. The
// manifest is replaced whole; the tree is not touched.
func (s *Store) MarkLinks() ([]string, error) {
	type fileID struct{ dev, ino uint64 }
	type genInfo struct {
		key, gen string
		m        Manifest
	}
	var gens []genInfo
	parent := []int{}
	var find func(int) int
	find = func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	owner := map[fileID]int{} // a file -> the first generation holding it
	for _, key := range s.Keys() {
		for _, gen := range s.Generations(key) {
			m, err := ReadManifest(gen)
			if err != nil {
				continue // never served; nothing to mark
			}
			i := len(gens)
			gens = append(gens, genInfo{key: key, gen: gen, m: m})
			parent = append(parent, i)
			for _, e := range m.Entries {
				if e.Type != TypeFile {
					continue
				}
				var st unix.Stat_t
				if err := unix.Lstat(filepath.Join(gen, TreeDir, filepath.FromSlash(e.Path)), &st); err != nil {
					continue
				}
				id := fileID{uint64(st.Dev), st.Ino}
				if j, ok := owner[id]; ok {
					if gens[j].key != key {
						parent[find(i)] = find(j)
					}
				} else {
					owner[id] = i
				}
			}
		}
	}
	groups := map[int][]int{}
	for i := range gens {
		groups[find(i)] = append(groups[find(i)], i)
	}
	var marked []string
	var first error
	for _, members := range groups {
		if len(members) < 2 {
			continue
		}
		anyMarked, original := false, -1
		for _, i := range members {
			if gens[i].m.Linked {
				anyMarked = true
			} else if original < 0 || filepath.Base(gens[i].gen) < filepath.Base(gens[original].gen) {
				original = i // generation names start with a zero-padded time
			}
		}
		keep := -1
		if original >= 0 {
			born, known := bornInTree(gens[original].gen, gens[original].m)
			switch {
			case known && born:
				keep = original
			case !known && anyMarked:
				keep = original
			}
		}
		for _, i := range members {
			g := gens[i]
			if g.m.Linked || i == keep {
				continue
			}
			g.m.Linked = true
			if err := replaceManifest(g.gen, g.m); err != nil {
				if first == nil {
					first = fmt.Errorf("%s: %w", g.gen, err)
				}
				continue
			}
			marked = append(marked, g.gen)
		}
	}
	sort.Strings(marked)
	return marked, first
}

// bornInTree reports whether generation gen's files were made in its own
// tree: the first regular file of m was made no earlier than the tree's
// directory. A copy's files are (Harvest, Fetch write them into the new
// tree); a link's are older than its tree (Link makes the tree, then
// links files made before). known is false when the file system does not
// record when a file was made (statx without a birth time).
func bornInTree(gen string, m Manifest) (born, known bool) {
	tree := filepath.Join(gen, TreeDir)
	dir, ok := birth(tree)
	if !ok {
		return false, false
	}
	for _, e := range m.Entries {
		if e.Type != TypeFile {
			continue
		}
		f, ok := birth(filepath.Join(tree, filepath.FromSlash(e.Path)))
		if !ok {
			return false, false
		}
		return !f.Before(dir), true
	}
	return false, false
}

// birth is when p was made, without following a symlink; ok is false when
// the file system does not say, or says zero. A test replaces it.
var birth = func(p string) (time.Time, bool) {
	var st unix.Statx_t
	// A zero time with the flag set is no time: taken as one, every file
	// would look made before its tree.
	if err := statx(unix.AT_FDCWD, p, unix.AT_SYMLINK_NOFOLLOW, unix.STATX_BTIME, &st); err != nil || st.Mask&unix.STATX_BTIME == 0 || st.Btime.Sec == 0 {
		return time.Time{}, false
	}
	return time.Unix(st.Btime.Sec, int64(st.Btime.Nsec)), true
}

// statx is unix.Statx; a test replaces it.
var statx = unix.Statx
