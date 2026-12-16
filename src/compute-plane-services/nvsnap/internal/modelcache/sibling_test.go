// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package modelcache

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

var oldTime = time.Unix(1_700_000_000, 0)

func inode(t *testing.T, p string) uint64 {
	t.Helper()
	fi, err := os.Stat(p)
	must(t, err)
	return fi.Sys().(*syscall.Stat_t).Ino
}

// A key whose recipe differs from a sibling's (same tenant, same model
// version) gets a generation that shares the sibling's files: no second
// copy on disk, and a seed from it reproduces the tree.
func TestLinkFromASiblingSharesItsFilesAndSeeds(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "kworker", modelTree(t))
	before, err := s.Usage()
	must(t, err)
	sgen, sm, _ := s.Latest("kworker")
	gen, err := s.Link("kfrontend", sgen, sm, Limits{})
	must(t, err)
	if g, _, ok := s.Latest("kfrontend"); !ok || g != gen {
		t.Fatalf("no generation of the linked key: %q %v", g, ok)
	}
	w := "m/weights/w-0001.safetensors"
	if inode(t, filepath.Join(sgen, TreeDir, w)) != inode(t, filepath.Join(gen, TreeDir, w)) {
		t.Fatal("the linked generation copied the file instead of sharing it")
	}
	after, err := s.Usage()
	must(t, err)
	if after-before > 1<<20 {
		t.Fatalf("usage grew by %d bytes for a linked generation of a 3 MiB tree", after-before)
	}
	dst := t.TempDir()
	must(t, Seed(gen, sm, dst))
	if b, err := os.ReadFile(filepath.Join(dst, "m/config.json")); err != nil || string(b) != `{"a":1}` {
		t.Fatalf("config.json = %q, %v", b, err)
	}
	// Evicting the sibling leaves the linked key whole.
	must(t, s.EvictKey("kworker"))
	g, m, ok := s.Latest("kfrontend")
	if !ok {
		t.Fatal("the linked key lost its generation with its sibling")
	}
	must(t, Seed(g, m, t.TempDir()))
}

// A sibling file that does not match its manifest (size or type) is not
// linked: nothing is published and no attempt is left.
func TestLinkRefusesASiblingThatDoesNotMatchItsManifest(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "kworker", modelTree(t))
	sgen, sm, _ := s.Latest("kworker")
	must(t, os.Truncate(filepath.Join(sgen, TreeDir, "m/weights/w-0001.safetensors"), 10))
	if _, err := s.Link("kfrontend", sgen, sm, Limits{}); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("link = %v, want ErrCorrupt", err)
	}
	if _, _, ok := s.Latest("kfrontend"); ok {
		t.Fatal("a generation was published from a bad sibling")
	}
	ents, _ := os.ReadDir(s.KeyDir("kfrontend"))
	for _, e := range ents {
		if strings.HasPrefix(e.Name(), AttemptPrefix) {
			t.Fatalf("attempt left: %s", e.Name())
		}
	}
}

// A sibling file whose bytes changed at the same size links, but the seed
// that would serve it checks every file's sha256 and refuses: a pod never
// gets a tree that fails verification.
func TestSeedFromALinkedGenerationRefusesChangedBytes(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "kworker", modelTree(t))
	sgen, sm, _ := s.Latest("kworker")
	f := filepath.Join(sgen, TreeDir, "m/config.json")
	must(t, os.Chmod(f, 0o644))
	must(t, os.WriteFile(f, []byte(`{"a":2}`), 0o644))
	gen, err := s.Link("kfrontend", sgen, sm, Limits{})
	must(t, err)
	if err := Seed(gen, sm, t.TempDir()); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("seed = %v, want ErrCorrupt", err)
	}
}

// Siblings are the other keys of the same family with a complete
// generation; a key without a recorded family is nobody's sibling.
func TestSiblingsAreTheSameFamilyOnly(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	fam, other := Family("tenant:a", "ngc://m:1#init-ngc:."), Family("tenant:a", "ngc://m:2#init-ngc:.")
	for k, f := range map[string]string{"kw1": fam, "kw2": fam, "kx": other, "kold": ""} {
		harvest(t, s, k, modelTree(t))
		if f != "" {
			must(t, s.SetFamily(k, f))
		}
	}
	must(t, os.MkdirAll(s.KeyDir("kempty"), 0o755)) // no generation
	must(t, s.SetFamily("kempty", fam))
	must(t, s.SetFamily("kfe", fam))
	got := s.Siblings(fam, "kfe")
	if len(got) != 2 || got[0] != "kw1" || got[1] != "kw2" {
		t.Fatalf("siblings = %v, want [kw1 kw2]", got)
	}
	if s.FamilyOf("kold") != "" || s.FamilyOf("kw1") != fam {
		t.Fatalf("families: old %q w1 %q", s.FamilyOf("kold"), s.FamilyOf("kw1"))
	}
	if Family("tenant:a", "ngc://m:1#init-ngc:.") == Family("tenant:b", "ngc://m:1#init-ngc:.") {
		t.Fatal("the family does not depend on the tenant")
	}
	if err := s.SetFamily("kw1", "not-hex"); err == nil {
		t.Fatal("a malformed family was recorded")
	}
}

// Content compares what two trees hold, not when or by whom they were
// written; a tree missing a file (a metadata-only download) differs.
func TestContentDigest(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "ka", modelTree(t))
	src := modelTree(t)
	must(t, os.Chtimes(filepath.Join(src, "m/config.json"), oldTime, oldTime))
	harvest(t, s, "kb", src)
	_, ma, _ := s.Latest("ka")
	_, mb, _ := s.Latest("kb")
	// A tree without a weight file is not kept (the completeness rule),
	// so its manifest is made from ma's.
	mc := ma
	mc.Entries = nil
	for _, e := range ma.Entries {
		if e.Path != "m/weights/w-0001.safetensors" {
			mc.Entries = append(mc.Entries, e)
		}
	}
	if ContentDigest(ma) != ContentDigest(mb) {
		t.Fatal("an mtime changed the content digest")
	}
	if ContentDigest(ma) == ContentDigest(mc) {
		t.Fatal("a tree without its weights has the same content digest")
	}
}

// A tree any user can read serves a pod whatever user it runs as.
func TestWorldReadable(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "ka", modelTree(t))
	_, m, _ := s.Latest("ka")
	if WorldReadable(m) {
		t.Fatal("m/empty is 0750, yet the tree counts as world-readable")
	}
	src := modelTree(t)
	must(t, os.Chmod(filepath.Join(src, "m/empty"), 0o755))
	harvest(t, s, "kb", src)
	_, m, _ = s.Latest("kb")
	if !WorldReadable(m) {
		t.Fatal("a 0644/0755 tree is not world-readable")
	}
	src = modelTree(t)
	must(t, os.Chmod(filepath.Join(src, "m/empty"), 0o755))
	must(t, os.Chmod(filepath.Join(src, "m/config.json"), 0o600))
	harvest(t, s, "kc", src)
	_, m, _ = s.Latest("kc")
	if WorldReadable(m) {
		t.Fatal("a 0600 file counts as world-readable")
	}
}

// Usage counts a file linked into two generations once.
func TestUsageCountsAHardLinkOnce(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "ka", modelTree(t))
	one, err := s.Usage()
	must(t, err)
	gen, m, _ := s.Latest("ka")
	_, err = s.Link("kb", gen, m, Limits{})
	must(t, err)
	two, err := s.Usage()
	must(t, err)
	if two >= 2*one-(1<<20) {
		t.Fatalf("usage %d with a linked copy of a %d-byte key: the shared file is counted twice", two, one)
	}
}

// A finished download is matched to a sibling's manifest by content: same
// entries, same bytes.
func TestTreeMatches(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "ka", modelTree(t))
	_, m, _ := s.Latest("ka")
	for name, tc := range map[string]struct {
		mut  func(dir string)
		want bool
	}{
		"same":        {func(string) {}, true},
		"other mtime": {func(d string) { must(t, os.Chtimes(filepath.Join(d, "m/config.json"), oldTime, oldTime)) }, true},
		"other bytes": {func(d string) { must(t, os.WriteFile(filepath.Join(d, "m/config.json"), []byte(`{"a":2}`), 0o644)) }, false},
		"a file less": {func(d string) { must(t, os.Remove(filepath.Join(d, "m/run.sh"))) }, false},
		"a file more": {func(d string) { must(t, os.WriteFile(filepath.Join(d, "m/extra"), nil, 0o644)) }, false},
		"other symlink": {func(d string) {
			must(t, os.Remove(filepath.Join(d, "m/latest")))
			must(t, os.Symlink("run.sh", filepath.Join(d, "m/latest")))
		}, false},
	} {
		d := modelTree(t)
		tc.mut(d)
		got, err := TreeMatches(d, m, 0)
		if err != nil || got != tc.want {
			t.Errorf("%s: %v (%v), want %v", name, got, err, tc.want)
		}
	}
}

// Link does not take the sibling's verdict. With CompleteOnly it publishes
// only a tree the rule proves complete: an unjudged tree (no index, no
// safetensors file) is refused. Without it, the tree is judged for the
// linking key: an unjudged tree is refused for a key whose download
// varies by pod. A manifest that claims complete for a tree the rule
// calls incomplete is refused either way.
func TestLinkJudgesTheTreeAgainForTheLinkingKey(t *testing.T) {
	unjudged := func(t *testing.T) string {
		src := t.TempDir()
		must(t, os.MkdirAll(filepath.Join(src, "m"), 0o755))
		must(t, os.WriteFile(filepath.Join(src, "m/tokenizer.json"), []byte("{}"), 0o644))
		return src
	}
	noAttempt := func(t *testing.T, s *Store, key string) {
		t.Helper()
		if _, _, ok := s.Latest(key); ok {
			t.Fatal("a generation was published")
		}
		ents, _ := os.ReadDir(s.KeyDir(key))
		for _, e := range ents {
			if strings.HasPrefix(e.Name(), AttemptPrefix) {
				t.Fatalf("attempt left: %s", e.Name())
			}
		}
	}
	t.Run("complete only refuses an unjudged tree", func(t *testing.T) {
		s := &Store{Root: t.TempDir()}
		harvest(t, s, "kfe", unjudged(t))
		sgen, sm, _ := s.Latest("kfe")
		if !sm.Unjudged {
			t.Fatal("fixture: the tree should be unjudged")
		}
		if _, err := s.Link("kworker", sgen, sm, Limits{CompleteOnly: true}); !errors.Is(err, ErrIncomplete) {
			t.Fatalf("link = %v, want ErrIncomplete", err)
		}
		noAttempt(t, s, "kworker")
	})
	t.Run("varies by pod refuses an unjudged tree", func(t *testing.T) {
		s := &Store{Root: t.TempDir()}
		harvest(t, s, "kfe", unjudged(t))
		sgen, sm, _ := s.Latest("kfe")
		if _, err := s.Link("kworker", sgen, sm, Limits{Sharing: Sharing{VariesByPod: true}}); !errors.Is(err, ErrVariesByPod) {
			t.Fatalf("link = %v, want ErrVariesByPod", err)
		}
		noAttempt(t, s, "kworker")
	})
	t.Run("a manifest's claim is not taken", func(t *testing.T) {
		s := &Store{Root: t.TempDir()}
		harvest(t, s, "kfe", modelTree(t))
		sgen, sm, _ := s.Latest("kfe")
		// An index naming a shard the tree lacks, recorded as complete.
		ix := []byte(`{"weight_map":{"a":"missing.safetensors"}}`)
		must(t, os.WriteFile(filepath.Join(sgen, TreeDir, "m/model.safetensors.index.json"), ix, 0o644))
		sum := sha256.Sum256(ix)
		sm.Entries = append(sm.Entries, Entry{Path: "m/model.safetensors.index.json", Type: TypeFile, Mode: 0o644,
			Size: int64(len(ix)), SHA256: hex.EncodeToString(sum[:])})
		sm.Bytes += int64(len(ix))
		sm.Complete, sm.Unjudged = true, false
		if _, err := s.Link("kworker", sgen, sm, Limits{}); !errors.Is(err, ErrIncomplete) {
			t.Fatalf("link = %v, want ErrIncomplete", err)
		}
		noAttempt(t, s, "kworker")
	})
	t.Run("a complete tree is linked and recorded complete", func(t *testing.T) {
		s := &Store{Root: t.TempDir()}
		// Indexed: for a key that varies by pod, only an index proves a
		// tree has every shard.
		src := modelTree(t)
		must(t, os.WriteFile(filepath.Join(src, "m/model.safetensors.index.json"), []byte(`{"weight_map":{"a":"weights/w-0001.safetensors"}}`), 0o644))
		harvest(t, s, "kfe", src)
		sgen, sm, _ := s.Latest("kfe")
		gen, err := s.Link("kworker", sgen, sm, Limits{Sharing: Sharing{VariesByPod: true}, CompleteOnly: true})
		must(t, err)
		m, err := ReadManifest(gen)
		must(t, err)
		if !m.Complete || m.Unjudged {
			t.Fatalf("linked verdict complete=%v unjudged=%v", m.Complete, m.Unjudged)
		}
	})
}

// otherGroup is a group the test user is in other than its effective
// one, or skips.
func otherGroup(t *testing.T) int {
	t.Helper()
	gs, err := os.Getgroups()
	must(t, err)
	for _, g := range gs {
		if g != os.Getegid() {
			return g
		}
	}
	t.Skip("the test user is in no other group")
	return 0
}

// chgrpTree gives every entry under root (not root itself) group gid.
func chgrpTree(t *testing.T, root string, gid int) {
	t.Helper()
	must(t, filepath.Walk(root, func(p string, _ os.FileInfo, err error) error {
		if err != nil || p == root {
			return err
		}
		return os.Lchown(p, -1, gid)
	}))
}

// A linked generation records its sibling's owners, which another recipe's
// download gave the tree, perhaps as another user. A seed of it changes no
// owner: it serves only a helper whose own download would have left
// exactly those owners, and otherwise refuses before writing (the pod
// downloads, and the agent keeps that download for the key). A root helper
// no longer chowns the volume to the sibling's user, and a non-root helper
// no longer gives it the sibling's group.
func TestSeedOfALinkedGenerationChangesNoOwner(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("runs as a non-root helper")
	}
	linked := func(t *testing.T, src string, mut func(*Manifest)) (string, Manifest) {
		t.Helper()
		must(t, os.Chmod(filepath.Join(src, "m/empty"), 0o755))
		s := &Store{Root: t.TempDir()}
		harvest(t, s, "kworker", src)
		sgen, sm, _ := s.Latest("kworker")
		if mut != nil {
			mut(&sm)
		}
		if !WorldReadable(sm) {
			t.Fatal("fixture: the sibling's tree should be world readable")
		}
		gen, err := s.Link("kfrontend", sgen, sm, Limits{CompleteOnly: true})
		must(t, err)
		_, lm, _ := s.Latest("kfrontend")
		if !lm.Linked {
			t.Fatal("the linked generation is not marked linked")
		}
		return gen, lm
	}
	refused := func(t *testing.T, gen string, m Manifest, dst string) {
		t.Helper()
		err := Seed(gen, m, dst)
		if !errors.Is(err, ErrOwner) {
			t.Fatalf("seed of a linked generation with another download's owners: %v, want ErrOwner", err)
		}
		if ents, _ := os.ReadDir(dst); len(ents) != 0 {
			t.Fatalf("the refused seed wrote %d entries", len(ents))
		}
	}
	t.Run("another user", func(t *testing.T) {
		gen, m := linked(t, modelTree(t), func(m *Manifest) {
			for i := range m.Entries {
				m.Entries[i].UID = os.Geteuid() + 1
			}
		})
		refused(t, gen, m, t.TempDir())
	})
	t.Run("another group", func(t *testing.T) {
		src := modelTree(t)
		chgrpTree(t, src, otherGroup(t))
		gen, m := linked(t, src, nil)
		refused(t, gen, m, t.TempDir())
	})
	t.Run("the volume's group, set-group-ID", func(t *testing.T) {
		// A pod's fsGroup: the volume is set-group-ID, so the download's
		// entries take its group. A sibling whose entries have it seeds.
		g := otherGroup(t)
		src := modelTree(t)
		chgrpTree(t, src, g)
		must(t, os.Chown(src, -1, g))
		must(t, os.Chmod(src, os.ModeSetgid|0o755))
		gen, m := linked(t, src, nil)
		dst := t.TempDir()
		must(t, os.Chown(dst, -1, g))
		must(t, os.Chmod(dst, os.ModeSetgid|0o755))
		must(t, Seed(gen, m, dst))
		var st syscall.Stat_t
		must(t, syscall.Lstat(filepath.Join(dst, "m/config.json"), &st))
		if int(st.Gid) != g || int(st.Uid) != os.Geteuid() {
			t.Fatalf("seeded file is %d:%d", st.Uid, st.Gid)
		}
	})
	t.Run("the helper's own owners", func(t *testing.T) {
		gen, m := linked(t, modelTree(t), nil)
		must(t, Seed(gen, m, t.TempDir()))
	})
}

// A finished download matches a sibling's manifest only if a seed of the
// manifest would leave it as it is: owners and modes too, the volume's
// own included. Otherwise the key would be linked to another download's
// owners.
func TestTreeMatchesComparesOwnersAndModes(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "ka", modelTree(t))
	_, m, _ := s.Latest("ka")
	for name, mut := range map[string]func(t *testing.T, dir string){
		"a file's mode":   func(t *testing.T, d string) { must(t, os.Chmod(filepath.Join(d, "m/config.json"), 0o600)) },
		"a dir's mode":    func(t *testing.T, d string) { must(t, os.Chmod(filepath.Join(d, "m/weights"), 0o700)) },
		"the root's mode": func(t *testing.T, d string) { must(t, os.Chmod(d, 0o700)) },
		"a file's group": func(t *testing.T, d string) {
			must(t, os.Lchown(filepath.Join(d, "m/config.json"), -1, otherGroup(t)))
		},
		"the root's group": func(t *testing.T, d string) { must(t, os.Chown(d, -1, otherGroup(t))) },
	} {
		t.Run(name, func(t *testing.T) {
			d := modelTree(t)
			must(t, os.Chmod(d, os.FileMode(m.Root.Mode&0o777)))
			mut(t, d)
			if got, err := TreeMatches(d, m, 0); err != nil || got {
				t.Fatalf("TreeMatches = %v (%v), want false", got, err)
			}
		})
	}
}

// A key's own tree (a harvest of its download) records what its recipe
// makes; a link to a sibling's tree does not, since the key's recipe has
// not been seen to make it.
func TestPublishRecordsTheRecipeTreeOnlyForAKeysOwnTree(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	harvest(t, s, "kworker", modelTree(t))
	sgen, sm, _ := s.Latest("kworker")
	if got := s.RecipeTreeOf("kworker"); got != ContentDigest(sm) {
		t.Fatalf("harvested key's recipe tree = %q, want its content digest", got)
	}
	if _, err := s.Link("kfrontend", sgen, sm, Limits{}); err != nil {
		t.Fatal(err)
	}
	if got := s.RecipeTreeOf("kfrontend"); got != "" {
		t.Fatalf("a linked key's recipe tree = %q, want none recorded", got)
	}
	if err := s.SetRecipeTree("kfrontend", "not-a-digest"); err == nil {
		t.Fatal("a bad digest was recorded")
	}
}
