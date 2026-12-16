// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package modelcache

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
)

func TestJudgeAppliesTheCompletenessRule(t *testing.T) {
	index := `{"weight_map":{"a":"s-1.safetensors","b":"s-2.safetensors","c":"s-2.safetensors"}}`
	for _, tc := range []struct {
		name  string
		files map[string]string
		links map[string]string
		want  Verdict
	}{
		{"every shard the index names", map[string]string{"m/i.safetensors.index.json": index, "m/s-1.safetensors": "1", "m/s-2.safetensors": "2"}, nil, Complete},
		{"a shard missing (metadata only)", map[string]string{"m/i.safetensors.index.json": index, "m/s-1.safetensors": "1", "m/config.json": "{}"}, nil, Incomplete},
		{"no shard at all (metadata only)", map[string]string{"m/i.safetensors.index.json": index, "m/config.json": "{}"}, nil, Incomplete},
		{"an empty shard", map[string]string{"m/i.safetensors.index.json": index, "m/s-1.safetensors": "1", "m/s-2.safetensors": ""}, nil, Incomplete},
		{"no index, nonzero shards", map[string]string{"model.safetensors": "w", "config.json": "{}"}, nil, Complete},
		{"no index, an empty shard", map[string]string{"model.safetensors": "", "config.json": "{}"}, nil, Incomplete},
		{"no safetensors at all", map[string]string{"model.bin": "w", "config.json": "{}"}, nil, Unjudged},
		{"an index that is not JSON", map[string]string{"m/i.safetensors.index.json": "{", "m/s-1.safetensors": "1"}, nil, Incomplete},
		{"an index that names no shard", map[string]string{"m/i.safetensors.index.json": `{"weight_map":{}}`, "m/s-1.safetensors": "1"}, nil, Incomplete},
		{"an index naming a path out of the tree", map[string]string{"i.safetensors.index.json": `{"weight_map":{"a":"../s.safetensors"}}`}, nil, Incomplete},
		{"a .bin index with a shard missing", map[string]string{"pytorch_model.bin.index.json": `{"weight_map":{"a":"p-1.bin","b":"p-2.bin"}}`, "p-1.bin": "1"}, nil, Incomplete},
		{"a .bin index with every shard", map[string]string{"pytorch_model.bin.index.json": `{"weight_map":{"a":"p-1.bin","b":"p-2.bin"}}`, "p-1.bin": "1", "p-2.bin": "2"}, nil, Complete},
		{"another index.json without a weight map", map[string]string{"search.index.json": `{"x":1}`, "w.bin": "w"}, nil, Unjudged},
		{"a draft index over symlinked shards", map[string]string{"m/i.safetensors.index.json": index, "m/s-1.safetensors": "1", "m/s-2.safetensors": "2",
			"m/d/i.safetensors.index.json": `{"weight_map":{"a":"s-1.safetensors"}}`}, map[string]string{"m/d/s-1.safetensors": "../s-1.safetensors"}, Complete},
		{"a draft index whose shard link dangles", map[string]string{"m/d/i.safetensors.index.json": `{"weight_map":{"a":"s-1.safetensors"}}`, "m/x.safetensors": "x"},
			map[string]string{"m/d/s-1.safetensors": "../s-1.safetensors"}, Incomplete},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src := t.TempDir()
			for p, b := range tc.files {
				must(t, os.MkdirAll(filepath.Join(src, filepath.Dir(p)), 0o755))
				must(t, os.WriteFile(filepath.Join(src, p), []byte(b), 0o644))
			}
			for p, target := range tc.links {
				must(t, os.MkdirAll(filepath.Join(src, filepath.Dir(p)), 0o755))
				must(t, os.Symlink(target, filepath.Join(src, p)))
			}
			ents, err := Scan(src, 0)
			must(t, err)
			got, err := Judge(ents[1:], ReadUnder(src)) // ents[0] is the root
			if got != tc.want {
				t.Fatalf("verdict %d (%v), want %d", got, err, tc.want)
			}
			if (got == Incomplete) != errors.Is(err, ErrIncomplete) {
				t.Fatalf("verdict %d with error %v", got, err)
			}
		})
	}
}

// An index whose bytes are not those the manifest records is not trusted.
func TestReadUnderChecksTheRecordedChecksum(t *testing.T) {
	src := t.TempDir()
	must(t, os.WriteFile(filepath.Join(src, "i.safetensors.index.json"), []byte(`{"weight_map":{"a":"s.safetensors"}}`), 0o644))
	must(t, os.WriteFile(filepath.Join(src, "s.safetensors"), []byte("w"), 0o644))
	ents, err := Scan(src, 0)
	must(t, err)
	for i := range ents {
		if ents[i].Path == "i.safetensors.index.json" {
			ents[i].SHA256 = "0000000000000000000000000000000000000000000000000000000000000000"
		}
	}
	if v, err := Judge(ents[1:], ReadUnder(src)); v != Incomplete || !errors.Is(err, ErrCorrupt) {
		t.Fatalf("verdict %d, err %v; want incomplete, corrupt", v, err)
	}
}

func TestHarvestPublishesOnlyAShareableTree(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	meta := t.TempDir()
	must(t, os.WriteFile(filepath.Join(meta, "i.safetensors.index.json"), []byte(`{"weight_map":{"a":"s.safetensors"}}`), 0o644))
	if _, err := s.Harvest("k1", meta, Limits{}); !errors.Is(err, ErrIncomplete) {
		t.Fatalf("harvest of a metadata-only tree: %v", err)
	}
	bin := t.TempDir()
	must(t, os.WriteFile(filepath.Join(bin, "w.bin"), []byte("w"), 0o644))
	if _, err := s.Harvest("k2", bin, Limits{Sharing: Sharing{VariesByPod: true}}); !errors.Is(err, ErrVariesByPod) {
		t.Fatalf("harvest of an unjudged tree that varies by pod: %v", err)
	}
	for _, k := range []string{"k1", "k2"} {
		if gens := s.Generations(k); len(gens) != 0 {
			t.Fatalf("%s: generations left %v", k, gens)
		}
	}
	if _, m, ok := s.Latest("k2"); ok {
		t.Fatalf("served %+v", m)
	}
	gen, err := s.Harvest("k3", bin, Limits{})
	must(t, err)
	if _, m, ok := s.Latest("k3"); !ok || !m.Unjudged || m.Complete {
		t.Fatalf("unjudged tree of a download that does not vary: %s %+v ok=%v", gen, m, ok)
	}
}

func TestCheckRefusesAManifestBothCompleteAndUnjudged(t *testing.T) {
	m := Manifest{Version: ManifestVersion, Complete: true, Unjudged: true}
	if err := m.Check(Limits{}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("check: %v", err)
	}
	if m.Servable() || (Manifest{}).Servable() {
		t.Fatal("servable without exactly one verdict")
	}
}

// A generation with no verdict (built before the rule) is not seeded,
// even when a caller has its manifest.
func TestSeedRefusesAGenerationWithoutAVerdict(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	gen := harvest(t, s, "k", modelTree(t))
	m, err := ReadManifest(gen)
	must(t, err)
	m.Complete, m.Unjudged = false, false
	if err := Seed(gen, m, t.TempDir()); !errors.Is(err, ErrIncomplete) {
		t.Fatalf("seed: %v", err)
	}
}

// A generation built before the rule is judged in place: a complete one
// gets its verdict and is served again; a metadata-only one stays unused.
func TestRestampJudgesAGenerationFromBeforeTheRule(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	for _, tc := range []struct {
		key   string
		files map[string]string
		want  bool
	}{
		{"kfull", map[string]string{"i.safetensors.index.json": `{"weight_map":{"a":"s.safetensors"}}`, "s.safetensors": "w"}, true},
		{"kmeta", map[string]string{"i.safetensors.index.json": `{"weight_map":{"a":"s.safetensors"}}`, "config.json": "{}"}, false},
	} {
		src := t.TempDir()
		for p, b := range tc.files {
			must(t, os.WriteFile(filepath.Join(src, p), []byte(b), 0o644))
		}
		// Built as before the rule: copied, no verdict.
		a, err := s.newAttempt(tc.key)
		must(t, err)
		m, err := copyIn(src, filepath.Join(a.dir, TreeDir), Limits{})
		must(t, err)
		gen, err := a.publish(m)
		must(t, err)
		if _, _, ok := s.Latest(tc.key); ok {
			t.Fatalf("%s: served before it was judged", tc.key)
		}
		ok, err := s.Restamp(gen, Sharing{})
		if ok != tc.want || (tc.want && err != nil) {
			t.Fatalf("%s: restamp = %v, %v", tc.key, ok, err)
		}
		if _, _, ok := s.Latest(tc.key); ok != tc.want {
			t.Fatalf("%s: servable after restamp = %v", tc.key, ok)
		}
	}
}

// A model config with no weight file at all is what a metadata-only
// download of an unsharded model leaves (it drops every weight file and
// there is no index to name the one it dropped). That tree is
// incomplete, not unjudged. A tree with a weight file of any format the
// downloaders write stays unjudged, and a tree with no model config is
// not a model the rule can call incomplete.
func TestJudgeRefusesAModelConfigWithoutWeights(t *testing.T) {
	for _, tc := range []struct {
		name  string
		files map[string]string
		links map[string]string
		want  Verdict
	}{
		{"config and tokenizer only (metadata only)", map[string]string{"m/config.json": "{}", "m/tokenizer.json": "{}", "m/generation_config.json": "{}"}, nil, Incomplete},
		{"config and an empty weight file", map[string]string{"config.json": "{}", "pytorch_model.bin": ""}, nil, Incomplete},
		{"config and a weight link that dangles", map[string]string{"config.json": "{}"}, map[string]string{"model.bin": "blobs/x"}, Incomplete},
		{"config and a .bin", map[string]string{"config.json": "{}", "pytorch_model.bin": "w"}, nil, Unjudged},
		{"config and a .pt", map[string]string{"config.json": "{}", "model.pt": "w"}, nil, Unjudged},
		{"config and a .pth", map[string]string{"config.json": "{}", "consolidated.pth": "w"}, nil, Unjudged},
		{"config and a .ckpt", map[string]string{"config.json": "{}", "model.ckpt": "w"}, nil, Unjudged},
		{"config and a .gguf", map[string]string{"config.json": "{}", "model-q4.gguf": "w"}, nil, Unjudged},
		{"config and an .onnx", map[string]string{"config.json": "{}", "model.onnx": "w"}, nil, Unjudged},
		{"config and an .npz", map[string]string{"config.json": "{}", "weights.npz": "w"}, nil, Unjudged},
		{"config and an .npy", map[string]string{"config.json": "{}", "embed.npy": "w"}, nil, Unjudged},
		{"a TensorRT-LLM engine", map[string]string{"engine/config.json": "{}", "engine/rank0.engine": "w"}, nil, Unjudged},
		{"config and a weight file in a blob behind a link", map[string]string{"config.json": "{}", "blobs/x": "w"}, map[string]string{"model.gguf": "blobs/x"}, Unjudged},
		{"no model config", map[string]string{"tokenizer.json": "{}", "tokenizer_config.json": "{}"}, nil, Unjudged},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src := t.TempDir()
			for p, b := range tc.files {
				must(t, os.MkdirAll(filepath.Join(src, filepath.Dir(p)), 0o755))
				must(t, os.WriteFile(filepath.Join(src, p), []byte(b), 0o644))
			}
			for p, target := range tc.links {
				must(t, os.MkdirAll(filepath.Join(src, filepath.Dir(p)), 0o755))
				must(t, os.Symlink(target, filepath.Join(src, p)))
			}
			ents, err := Scan(src, 0)
			must(t, err)
			got, err := Judge(ents[1:], ReadUnder(src))
			if got != tc.want {
				t.Fatalf("verdict %d (%v), want %d", got, err, tc.want)
			}
			if (got == Incomplete) != errors.Is(err, ErrIncomplete) {
				t.Fatalf("verdict %d with error %v", got, err)
			}
		})
	}
}

// A metadata-only tree of an unsharded model is neither harvested nor,
// as a copy from before the rule, given a verdict.
func TestHarvestAndRestampRefuseAModelConfigWithoutWeights(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	meta := t.TempDir()
	must(t, os.WriteFile(filepath.Join(meta, "config.json"), []byte("{}"), 0o644))
	must(t, os.WriteFile(filepath.Join(meta, "tokenizer.json"), []byte("{}"), 0o644))
	if _, err := s.Harvest("kh", meta, Limits{}); !errors.Is(err, ErrIncomplete) {
		t.Fatalf("harvest of a metadata-only unsharded tree: %v", err)
	}
	if gens := s.Generations("kh"); len(gens) != 0 {
		t.Fatalf("generations left %v", gens)
	}
	// Built as before the rule: copied, no verdict.
	a, err := s.newAttempt("kr")
	must(t, err)
	m, err := copyIn(meta, filepath.Join(a.dir, TreeDir), Limits{})
	must(t, err)
	gen, err := a.publish(m)
	must(t, err)
	if ok, err := s.Restamp(gen, Sharing{}); ok || !errors.Is(err, ErrIncomplete) {
		t.Fatalf("restamp = %v, %v", ok, err)
	}
	if _, m, ok := s.Latest("kr"); ok {
		t.Fatalf("served %+v", m)
	}
}

// An I/O error is not a verdict: a restamp that hit one may pass later.
// A file the manifest names that is gone is a verdict.
func TestTransientTellsIOErrorsFromVerdicts(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{"an index read fails", fmt.Errorf("%w: index i.json: %w", ErrIncomplete, syscall.EIO), true},
		{"the disk is full", &fs.PathError{Op: "write", Path: "MANIFEST.restamp", Err: syscall.ENOSPC}, true},
		{"permission denied", &os.LinkError{Op: "rename", Old: "a", New: "b", Err: syscall.EACCES}, true},
		{"a shard is missing", fmt.Errorf("%w: s is missing or empty", ErrIncomplete), false},
		{"an index is gone", fmt.Errorf("%w: index i.json: %w", ErrIncomplete, syscall.ENOENT), false},
		{"the download varies by pod", ErrVariesByPod, false},
		{"an index does not match its checksum", fmt.Errorf("%w: index i.json: %w", ErrIncomplete, ErrCorrupt), false},
	} {
		if got := Transient(tc.err); got != tc.want {
			t.Errorf("%s: transient = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// RemoveGeneration takes a generation out of view and deletes it; it
// touches nothing outside the key's generations.
func TestRemoveGeneration(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	gen := harvest(t, s, "k", modelTree(t))
	other := harvest(t, s, "k2", modelTree(t))
	if err := s.RemoveGeneration("k", other); err == nil {
		t.Fatal("removed a generation of another key")
	}
	if err := s.RemoveGeneration("k", s.KeyDir("k")); err == nil {
		t.Fatal("removed the key directory")
	}
	must(t, s.RemoveGeneration("k", gen))
	if _, err := os.Stat(gen); !os.IsNotExist(err) {
		t.Fatalf("generation still there: %v", err)
	}
	ents, err := os.ReadDir(s.KeyDir("k"))
	must(t, err)
	for _, e := range ents {
		if strings.HasPrefix(e.Name(), AttemptPrefix) || strings.HasPrefix(e.Name(), GenPrefix) {
			t.Fatalf("left %s", e.Name())
		}
	}
	if gens := s.Generations("k2"); len(gens) != 1 {
		t.Fatalf("k2 generations %v", gens)
	}
}

// A key's recorded sharing parameters read back as written, also when an
// earlier rule version's build wrote them; a record of another schema, or
// none, is not taken.
func TestSharingRecordRoundTrips(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	if _, ok := s.SharingOf("kshare"); ok {
		t.Fatal("a key with no record has parameters")
	}
	must(t, os.MkdirAll(s.KeyDir("kshare"), 0o755))
	want := Sharing{VariesByPod: true, ModelDir: "model_v1"}
	must(t, s.SetSharing("kshare", want))
	if got, ok := s.SharingOf("kshare"); !ok || got != want {
		t.Fatalf("read %+v (%v), want %+v", got, ok, want)
	}
	must(t, os.WriteFile(filepath.Join(s.KeyDir("kshare"), sharingFile), []byte(`{"schema":1,"rule":1,"variesByPod":true,"modelDir":"model_v1"}`), 0o644))
	if got, ok := s.SharingOf("kshare"); !ok || got != want {
		t.Fatalf("an earlier rule version's record read %+v (%v), want %+v", got, ok, want)
	}
	for _, rec := range []string{`{"schema":2,"rule":2,"variesByPod":true}`, `{"rule":2,"variesByPod":true}`, `not json`} {
		must(t, os.WriteFile(filepath.Join(s.KeyDir("kshare"), sharingFile), []byte(rec), 0o644))
		if _, ok := s.SharingOf("kshare"); ok {
			t.Fatalf("record %s is taken", rec)
		}
	}
	if err := s.SetSharing("kshare", Sharing{ModelDir: "../x"}); err == nil {
		t.Fatal("a model directory leaving the tree is recorded")
	}
}
