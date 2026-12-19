// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package modelcache

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// For a key whose download varies by pod, one pod's tree says nothing of
// another's unless an index names every shard the model has: without one,
// a pod that wrote part of the model (its own rank, the files it kept)
// leaves a tree the rule would otherwise call complete. And where the
// key's ShareKey names the model's directory, a tree with the model in
// another (another artifact's download) is not the key's.

const variesIndex = `{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}`

// variesTree is a tree of files, each with its content, judged in place.
func variesTree(t *testing.T, files map[string]string) ([]Entry, func(Entry) ([]byte, error)) {
	t.Helper()
	root := t.TempDir()
	for p, b := range files {
		full := filepath.Join(root, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(b), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	ents, err := Scan(root, 1000)
	if err != nil {
		t.Fatal(err)
	}
	return ents[1:], ReadUnder(root)
}

func TestShareableNeedsAnIndexForADownloadThatVariesByPod(t *testing.T) {
	varies := Sharing{VariesByPod: true, ModelDir: "model_v1"}
	cases := []struct {
		name  string
		files map[string]string
	}{
		// A TensorRT-LLM checkpoint fetched per rank: the pod of rank 0
		// writes its rank's file only.
		{"an unindexed per-rank subset", map[string]string{
			"model_v1/config.json":       "{}",
			"model_v1/rank0.safetensors": "rank zero",
		}},
		// NGC_MODEL_METADATA_KEEP: a metadata-only download keeps one of
		// an unindexed model's weight files.
		{"a metadata-only tree keeping one unindexed weight file", map[string]string{
			"model_v1/config.json":     "{}",
			"model_v1/mtp.safetensors": "kept",
		}},
		// No model config either: still nothing says what the model has.
		{"unindexed weight files alone", map[string]string{
			"model_v1/model.safetensors": "weights",
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ents, read := variesTree(t, tc.files)
			if v, err := Shareable(ents, read, varies); !errors.Is(err, ErrVariesByPod) || v == Complete {
				t.Fatalf("varies by pod: verdict %v, err %v; want unjudged, ErrVariesByPod", v, err)
			}
			// A download that does not vary by pod writes this tree for
			// every pod: it stays complete.
			if v, err := Shareable(ents, read, Sharing{ModelDir: "model_v1"}); err != nil || v != Complete {
				t.Fatalf("same for every pod: verdict %v, err %v; want complete", v, err)
			}
		})
	}
}

// A ModelExpress target replica switches its download to a metadata
// artifact (MX_TARGET_NGC_MODEL_NAME): its tree holds that artifact's
// <name>_v<version>, not the key's. Even indexed and complete, it is not
// shared with a pod of the key.
func TestShareableRefusesAnotherArtifactsModelDirectory(t *testing.T) {
	varies := Sharing{VariesByPod: true, ModelDir: "model_v1"}
	other := map[string]string{
		"model-mx-target_v1/config.json":                      "{}",
		"model-mx-target_v1/model.safetensors.index.json":     variesIndex,
		"model-mx-target_v1/model-00001-of-00002.safetensors": "one",
		"model-mx-target_v1/model-00002-of-00002.safetensors": "two",
	}
	ents, read := variesTree(t, other)
	if v, err := Shareable(ents, read, varies); !errors.Is(err, ErrVariesByPod) || v == Complete {
		t.Fatalf("another artifact's directory: verdict %v, err %v; want ErrVariesByPod", v, err)
	}
	// The key's own directory beside another holding model files: the
	// tree is not what one download of the key writes either.
	both := map[string]string{
		"model_v1/config.json":                      "{}",
		"model_v1/model.safetensors.index.json":     variesIndex,
		"model_v1/model-00001-of-00002.safetensors": "one",
		"model_v1/model-00002-of-00002.safetensors": "two",
		"model-mx-target_v1/config.json":            "{}",
	}
	ents, read = variesTree(t, both)
	if _, err := Shareable(ents, read, varies); !errors.Is(err, ErrVariesByPod) {
		t.Fatalf("model files outside the key's directory: err %v; want ErrVariesByPod", err)
	}
}

// The positive case: an indexed tree with every shard, in the key's
// directory, is shared for a download that varies by pod (DeepSeek's
// keeps single flight and the cache). The downloader's own state beside
// the model (.ngc-verify) is not model files.
func TestShareableKeepsAnIndexedTreeThatVariesByPod(t *testing.T) {
	full := map[string]string{
		"model_v1/config.json":                      "{}",
		"model_v1/tokenizer.json":                   "{}",
		"model_v1/model.safetensors.index.json":     variesIndex,
		"model_v1/model-00001-of-00002.safetensors": "one",
		"model_v1/model-00002-of-00002.safetensors": "two",
		".ngc-verify/model_v1.done":                 "ok",
	}
	ents, read := variesTree(t, full)
	for _, sh := range []Sharing{{VariesByPod: true, ModelDir: "model_v1"}, {VariesByPod: true}} {
		if v, err := Shareable(ents, read, sh); err != nil || v != Complete {
			t.Fatalf("%+v: verdict %v, err %v; want complete", sh, v, err)
		}
	}
}

// Every path that publishes a generation applies the rule: a harvest of
// an unindexed subset for a key that varies by pod leaves nothing.
func TestHarvestRefusesAnUnindexedTreeThatVariesByPod(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	src := t.TempDir()
	for p, b := range map[string]string{"model_v1/config.json": "{}", "model_v1/rank0.safetensors": "rank zero"} {
		full := filepath.Join(src, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(b), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.Harvest("k", src, Limits{Sharing: Sharing{VariesByPod: true, ModelDir: "model_v1"}}); !errors.Is(err, ErrVariesByPod) {
		t.Fatalf("harvest = %v, want ErrVariesByPod", err)
	}
	if len(s.Generations("k")) != 0 {
		t.Fatal("a refused harvest left a generation")
	}
}

// A generation judged by an earlier rule is not served until judged
// again. A draft index used to let a helper seed an
// unindexed primary subset. Judged again for a key that
// varies by pod, it is refused; for one that does not, it is servable.
func TestAGenerationJudgedByAnEarlierRuleIsJudgedAgain(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	src := t.TempDir()
	for p, b := range map[string]string{
		"model_v1/config.json":                        "{}",
		"model_v1/rank0.safetensors":                  "rank zero",
		"model_v1/draft/model.safetensors.index.json": `{"weight_map":{"draft":"draft.safetensors"}}`,
		"model_v1/draft/draft.safetensors":            "draft weights",
	} {
		full := filepath.Join(src, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(b), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, varies := range []bool{true, false} {
		key := "kv"
		if !varies {
			key = "kn"
		}
		gen, err := s.Harvest(key, src, Limits{})
		if err != nil {
			t.Fatal(err)
		}
		// As version 2 stamped it, relying on the draft index.
		p := filepath.Join(gen, ManifestFile)
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var raw map[string]any
		if err := json.Unmarshal(b, &raw); err != nil {
			t.Fatal(err)
		}
		raw["rule"] = 2
		raw["complete"] = true
		if b, err = json.Marshal(raw); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, _, ok := LatestIn(s.KeyDir(key)); ok {
			t.Fatalf("varies=%v: a generation judged by an earlier rule is served", varies)
		}
		ok, err := s.Restamp(gen, Sharing{VariesByPod: varies, ModelDir: "model_v1"})
		if varies && (ok || !errors.Is(err, ErrVariesByPod)) {
			t.Fatalf("restamp for a key that varies by pod = %v, %v; want refused", ok, err)
		}
		if !varies && (!ok || err != nil) {
			t.Fatalf("restamp for a key that does not vary = %v, %v; want servable", ok, err)
		}
		if _, _, ok := LatestIn(s.KeyDir(key)); ok != !varies {
			t.Fatalf("varies=%v: servable after the restamp = %v", varies, ok)
		}
	}
}

// A fetch from a peer and a link to a sibling's copy are judged for the
// key like a harvest: an unindexed subset is not published for a key
// that varies by pod.
func TestFetchAndLinkRefuseAnUnindexedTreeThatVariesByPod(t *testing.T) {
	s := &Store{Root: t.TempDir()}
	src := t.TempDir()
	for p, b := range map[string]string{
		"model_v1/config.json":                        "{}",
		"model_v1/rank0.safetensors":                  "rank zero",
		"model_v1/draft/model.safetensors.index.json": `{"weight_map":{"draft":"draft.safetensors"}}`,
		"model_v1/draft/draft.safetensors":            "draft weights",
	} {
		full := filepath.Join(src, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(b), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	gen, err := s.Harvest("ksrc", src, Limits{}) // a key that does not vary
	if err != nil {
		t.Fatal(err)
	}
	m, err := ReadManifest(gen)
	if err != nil {
		t.Fatal(err)
	}
	varies := Limits{Sharing: Sharing{VariesByPod: true, ModelDir: "model_v1"}}
	open := func(rel string) (ReadCloser, error) {
		return os.Open(filepath.Join(gen, TreeDir, filepath.FromSlash(rel)))
	}
	if _, err := s.Fetch("kfetch", m, open, varies); !errors.Is(err, ErrVariesByPod) {
		t.Fatalf("fetch = %v, want ErrVariesByPod", err)
	}
	if _, err := s.Link("klink", gen, m, varies); !errors.Is(err, ErrVariesByPod) {
		t.Fatalf("link = %v, want ErrVariesByPod", err)
	}
	if len(s.Generations("kfetch"))+len(s.Generations("klink")) != 0 {
		t.Fatal("a refused fetch or link left a generation")
	}
}

func TestPrimaryAndDraftNeedIndependentEvidence(t *testing.T) {
	files := map[string]string{
		"model_v1/config.json":                        "{}",
		"model_v1/draft/config.json":                  "{}",
		"model_v1/draft/model.safetensors.index.json": `{"weight_map":{"draft":"draft.safetensors"}}`,
		"model_v1/draft/draft.safetensors":            "draft",
	}
	sh := Sharing{VariesByPod: true, ModelDir: "model_v1"}
	entries, read := variesTree(t, files)
	for _, sharing := range []Sharing{sh, {}} {
		if _, err := Shareable(entries, read, sharing); !errors.Is(err, ErrIncomplete) {
			t.Fatalf("missing primary: %v", err)
		}
	}
	files["model_v1/model.safetensors"] = "primary"
	entries, read = variesTree(t, files)
	if _, err := Shareable(entries, read, sh); !errors.Is(err, ErrVariesByPod) {
		t.Fatalf("unindexed primary: %v", err)
	}
	files["model_v1/model.safetensors.index.json"] = `{"weight_map":{"primary":"model.safetensors"}}`
	entries, read = variesTree(t, files)
	if v, err := Shareable(entries, read, sh); v != Complete || err != nil {
		t.Fatalf("both complete: %v %v", v, err)
	}
}
