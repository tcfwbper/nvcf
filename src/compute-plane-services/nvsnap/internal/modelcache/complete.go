// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package modelcache

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"
	"syscall"
)

// The completeness rule (docs/design/node-model-cache.md, "Complete trees
// only"). One key can hold the downloads of replicas that chose what to
// fetch from their pod identity: a ModelExpress replica fetches only the
// metadata, a seed replica every shard. The cache keeps, serves, fetches
// and streams only a tree the rule finds complete, so a pod is never
// seeded with a tree that lacks the weights its own download would have
// written.

// Verdict is what the completeness rule says of a tree.
type Verdict int

const (
	// Incomplete: a shard an index names is missing or empty, an index
	// cannot be read, a safetensors file is empty, or a model config has
	// no weight file beside it.
	Incomplete Verdict = iota
	// Complete: every shard named by every safetensors index is present
	// with a nonzero size; with no index, every safetensors file is.
	Complete
	// Unjudged: the tree has no safetensors file and no index, so the
	// rule cannot tell a full tree from part of one. A model config
	// with no weight file at all is not unjudged but incomplete.
	Unjudged
)

var (
	// ErrIncomplete: the tree lacks a shard its index names.
	ErrIncomplete = errors.New("model cache: the tree is not complete")
	// ErrVariesByPod: the rule cannot judge the tree, and the download
	// can write another tree for another pod of the key.
	ErrVariesByPod = errors.New("model cache: the tree cannot be judged complete, and the download varies by pod")
)

const (
	// IndexSuffix ends a safetensors index's name; ShardSuffix a shard's.
	IndexSuffix = ".safetensors.index.json"
	ShardSuffix = ".safetensors"
	// maxIndexBytes bounds an index the rule reads: a real one is a few
	// megabytes. A larger one is not judged complete.
	maxIndexBytes = 64 << 20
	// maxLinkHops bounds the symlinks followed to a shard.
	maxLinkHops = 40
	// ConfigName is a model's config (transformers' CONFIG_NAME; a
	// TensorRT-LLM engine directory has one too).
	ConfigName = "config.json"
)

// WeightSuffixes end the names of the weight files a download can write.
// The set is the one the NGC download init drops in metadata-only mode
// (WEIGHTS in its ngc_todo.py: .safetensors .bin .pt .pth .ckpt .gguf
// .onnx .npy .npz), which covers the formats vLLM's loader fetches
// (*.safetensors, *.bin, *.pt; GGUF), plus TensorRT-LLM engines
// (rank<N>.engine) and TensorRT plans. A tree with a model config and
// none of these is a metadata-only copy of an unsharded model.
var WeightSuffixes = []string{".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".npy", ".npz", ".engine", ".plan"}

func isWeight(name string) bool {
	for _, s := range WeightSuffixes {
		if strings.HasSuffix(name, s) {
			return true
		}
	}
	return false
}

// Judge applies the completeness rule to a tree's entries. read returns
// the bytes of a file entry (an index); its errors make the tree
// Incomplete. An Incomplete verdict comes with an error that says why.
func Judge(entries []Entry, read func(Entry) ([]byte, error)) (Verdict, error) {
	v, _, err := judge(entries, read)
	return v, err
}

// judge is Judge, and also returns the paths of the indexes a Complete
// verdict rests on (none when it rests on unindexed safetensors files).
func judge(entries []Entry, read func(Entry) ([]byte, error)) (Verdict, []string, error) {
	byPath := make(map[string]Entry, len(entries))
	for _, e := range entries {
		byPath[e.Path] = e
	}
	// resolve follows symlinks, inside the tree, to the entry rel names.
	resolve := func(rel string) (Entry, bool) {
		for hop := 0; hop <= maxLinkHops; hop++ {
			e, ok := byPath[rel]
			if !ok {
				return Entry{}, false
			}
			if e.Type != TypeSymlink {
				return e, true
			}
			rel = path.Join(path.Dir(rel), e.Target)
			if !validRel(rel) {
				return Entry{}, false
			}
		}
		return Entry{}, false
	}
	var indexes, others []Entry
	shards := 0
	var configs []string
	weightDirs := map[string]bool{}
	for _, e := range entries {
		name := strings.ToLower(path.Base(e.Path))
		if name == ConfigName {
			configs = append(configs, e.Path)
		}
		if isWeight(name) {
			if f, ok := resolve(e.Path); ok && f.Type == TypeFile && f.Size > 0 {
				weightDirs[path.Dir(e.Path)] = true
			}
		}
		switch {
		case strings.HasSuffix(name, IndexSuffix):
			indexes = append(indexes, e)
		case strings.HasSuffix(name, ".index.json"):
			// Another sharded format's index (pytorch_model.bin.index.json):
			// judged by its weight_map when it has one.
			others = append(others, e)
		case strings.HasSuffix(name, ShardSuffix):
			f, ok := resolve(e.Path)
			if !ok || f.Type != TypeFile || f.Size <= 0 {
				return Incomplete, nil, fmt.Errorf("%w: %s is missing or empty", ErrIncomplete, e.Path)
			}
			shards++
		}
	}
	for _, ix := range others {
		f, ok := resolve(ix.Path)
		if !ok || f.Type != TypeFile {
			continue
		}
		b, err := read(f)
		if err != nil {
			return Incomplete, nil, fmt.Errorf("%w: index %s: %w", ErrIncomplete, ix.Path, err)
		}
		var doc struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if json.Unmarshal(b, &doc) == nil && len(doc.WeightMap) > 0 {
			indexes = append(indexes, ix)
		}
	}
	// Each config or index starts a component. A file under a plain
	// weights/ subdirectory counts for the enclosing component. A
	// draft model with its own index cannot satisfy its parent's config.
	components := make(map[string]bool, len(configs)+len(indexes))
	for _, config := range configs {
		components[path.Dir(config)] = false
	}
	for _, ix := range indexes {
		components[path.Dir(ix.Path)] = true // index verified below
	}
	for dir := range weightDirs {
		for {
			if _, found := components[dir]; found {
				components[dir] = true
				break
			}
			parent := path.Dir(dir)
			if parent == dir {
				break
			}
			dir = parent
		}
	}
	for _, config := range configs {
		if !components[path.Dir(config)] {
			return Incomplete, nil, fmt.Errorf("%w: %s and no weight file or index", ErrIncomplete, config)
		}
	}
	if len(indexes) == 0 && shards == 0 {
		return Unjudged, nil, nil
	}
	for _, ix := range indexes {
		f, ok := resolve(ix.Path)
		if !ok || f.Type != TypeFile {
			return Incomplete, nil, fmt.Errorf("%w: index %s is not a file in the tree", ErrIncomplete, ix.Path)
		}
		b, err := read(f)
		if err != nil {
			return Incomplete, nil, fmt.Errorf("%w: index %s: %w", ErrIncomplete, ix.Path, err)
		}
		var doc struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(b, &doc); err != nil {
			return Incomplete, nil, fmt.Errorf("%w: index %s: %w", ErrIncomplete, ix.Path, err)
		}
		if len(doc.WeightMap) == 0 {
			return Incomplete, nil, fmt.Errorf("%w: index %s names no shard", ErrIncomplete, ix.Path)
		}
		// Shard names are relative to the index's own directory.
		dir := path.Dir(ix.Path)
		seen := map[string]bool{}
		for _, shard := range doc.WeightMap {
			if seen[shard] {
				continue
			}
			seen[shard] = true
			rel := path.Join(dir, shard)
			if shard == "" || path.IsAbs(shard) || !validRel(rel) {
				return Incomplete, nil, fmt.Errorf("%w: index %s names %q", ErrIncomplete, ix.Path, shard)
			}
			s, ok := resolve(rel)
			if !ok || s.Type != TypeFile || s.Size <= 0 {
				return Incomplete, nil, fmt.Errorf("%w: index %s names %s, which is missing or empty", ErrIncomplete, ix.Path, rel)
			}
		}
	}
	paths := make([]string, len(indexes))
	for i, ix := range indexes {
		paths[i] = ix.Path
	}
	return Complete, paths, nil
}

// ReadUnder returns a reader for Judge of the tree at root: it opens an
// entry beneath root without following a symlink, and checks its bytes
// against the entry's size and, when the entry has one, its sha256.
func ReadUnder(root string) func(Entry) ([]byte, error) {
	return func(e Entry) ([]byte, error) {
		if e.Size > maxIndexBytes {
			return nil, fmt.Errorf("%d bytes, over %d", e.Size, maxIndexBytes)
		}
		f, _, err := OpenBeneath(root, e.Path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		b, err := io.ReadAll(io.LimitReader(f, e.Size+1))
		if err != nil {
			return nil, err
		}
		if int64(len(b)) != e.Size {
			return nil, ErrCorrupt
		}
		if e.SHA256 != "" {
			sum := sha256.Sum256(b)
			if hex.EncodeToString(sum[:]) != e.SHA256 {
				return nil, ErrCorrupt
			}
		}
		return b, nil
	}
}

// Sharing is what the completeness rule knows of a key's download when it
// judges a tree for another pod of the key.
type Sharing struct {
	// VariesByPod: the download can write another tree for another pod of
	// the key (it reads the pod's identity).
	VariesByPod bool
	// ModelDir, when the key's ShareKey names one, is the directory,
	// relative to the download volume, the model lies in
	// (modelid.Result.ModelDir): the NGC CLI writes <name>_v<version>.
	ModelDir string
}

// sharingFile, in a key directory, records the key's Sharing (SetSharing).
const sharingFile = ".sharing"

// SharingSchema is sharingFile's format version. It is independent of
// RuleVersion: the record beside a manifest an earlier rule judged was
// written by that rule's build, and is exactly what the next rule's
// start needs to judge the manifest again. Bump it only when Sharing
// gains a field a record without it cannot answer; a reader then refuses
// the older records, and their keys wait for a pod.
const SharingSchema = 1

// sharingRecord is sharingFile's content. Rule is the rule version of the
// build that wrote it, for the record's reader to log; it does not gate
// the record.
type sharingRecord struct {
	Schema      int    `json:"schema"`
	Rule        int    `json:"rule"`
	VariesByPod bool   `json:"variesByPod"`
	ModelDir    string `json:"modelDir,omitempty"`
}

// SetSharing records key's Sharing in its key directory, replacing the
// record whole, so a generation of key can be judged again (Restamp)
// when no pod of the key is on the node, as one would judge it. The key
// directory must exist: a key with no generation needs no record.
func (s *Store) SetSharing(key string, sh Sharing) error {
	if !ValidKey(key) && !testKey(key) {
		return fmt.Errorf("model cache: bad key %q", key)
	}
	if sh.ModelDir != "" && !validRel(sh.ModelDir) {
		return fmt.Errorf("model cache: bad model directory %q", sh.ModelDir)
	}
	b, err := json.Marshal(sharingRecord{Schema: SharingSchema, Rule: RuleVersion, VariesByPod: sh.VariesByPod, ModelDir: sh.ModelDir})
	if err != nil {
		return err
	}
	return writeKeyFile(s.KeyDir(key), sharingFile, b)
}

// SharingOf is key's recorded Sharing, whatever rule version's build
// wrote it. ok is false when none is recorded, or the record is
// unreadable, or its schema is not SharingSchema: the key's generations
// then wait for a pod of the key to be judged.
func (s *Store) SharingOf(key string) (sh Sharing, ok bool) {
	b, err := os.ReadFile(filepath.Join(s.KeyDir(key), sharingFile))
	if err != nil {
		return sh, false
	}
	var r sharingRecord
	if err := json.Unmarshal(b, &r); err != nil || r.Schema != SharingSchema {
		return sh, false
	}
	if r.ModelDir != "" && !validRel(r.ModelDir) {
		return sh, false
	}
	return Sharing{VariesByPod: r.VariesByPod, ModelDir: r.ModelDir}, true
}

// Shareable reports whether a tree may be kept, served, fetched, linked
// or streamed to another pod of its key. The error says why not.
//
// For a download that does not vary by pod, every pod of the key writes
// the same tree: the rule must not find it incomplete.
//
// For one that varies by pod, one pod's tree says what another pod needs
// only when indexes name the shards for every configured component.
// The rule must find at least one index. A tree complete with no index (a
// per-rank subset, a metadata-only download that kept one weight file)
// counts as unjudged. And when sh names the model's directory, every
// model file (weights, indexes, model configs) lies in it: a tree with
// the model elsewhere is another artifact's download (a ModelExpress
// target replica's).
func Shareable(entries []Entry, read func(Entry) ([]byte, error), sh Sharing) (Verdict, error) {
	if sh.VariesByPod && sh.ModelDir != "" {
		if err := inModelDir(entries, sh.ModelDir); err != nil {
			return Unjudged, err
		}
	}
	v, indexes, err := judge(entries, read)
	switch {
	case v == Incomplete:
		return v, err
	case !sh.VariesByPod:
		return v, nil
	case v == Unjudged:
		return v, ErrVariesByPod
	case len(indexes) == 0:
		return Unjudged, fmt.Errorf("%w: no index names the shards", ErrVariesByPod)
	}
	// A retained, unindexed subset in one component cannot borrow
	// the proof from another component's index.
	indexed := make(map[string]bool, len(indexes))
	for _, ix := range indexes {
		indexed[path.Dir(ix)] = true
	}
	for _, e := range entries {
		if strings.EqualFold(path.Base(e.Path), ConfigName) && !indexed[path.Dir(e.Path)] {
			return Unjudged, fmt.Errorf("%w: no index alongside %s", ErrVariesByPod, e.Path)
		}
	}
	return v, nil
}

// inModelDir reports, as an ErrVariesByPod error, a model file of the
// tree that is not in dir, or dir missing.
func inModelDir(entries []Entry, dir string) error {
	found := false
	for _, e := range entries {
		if e.Path == dir && e.Type == TypeDir {
			found = true
		}
		name := strings.ToLower(path.Base(e.Path))
		model := isWeight(name) || name == ConfigName || strings.HasSuffix(name, ".index.json")
		if model && !strings.HasPrefix(e.Path, dir+"/") {
			return fmt.Errorf("%w: %s is not in the model directory %s", ErrVariesByPod, e.Path, dir)
		}
	}
	if !found {
		return fmt.Errorf("%w: no model directory %s", ErrVariesByPod, dir)
	}
	return nil
}

// stamp judges the tree at root, whose manifest is m, and records the
// verdict in m; a tree that may not be shared is an error.
func stamp(m *Manifest, root string, sh Sharing) error {
	v, err := Shareable(m.Entries, ReadUnder(root), sh)
	if err != nil {
		return err
	}
	m.Complete, m.Unjudged, m.Rule = v == Complete, v == Unjudged, RuleVersion
	return nil
}

// Restamp judges a generation of key built before the completeness rule
// (its manifest records no verdict), or judged by an earlier version of
// it (Manifest.Rule below RuleVersion), and, when the rule lets its tree be
// shared, records the verdict, so a node's copies from an earlier version
// are not all downloaded again at once. The manifest is replaced whole (a
// temporary file renamed over it); the tree is not touched. It reports
// whether the generation is servable afterwards.
func (s *Store) Restamp(gen string, sh Sharing) (bool, error) {
	m, err := ReadManifest(gen)
	if err != nil {
		return false, err
	}
	if m.Servable() {
		return true, nil
	}
	if (m.Complete || m.Unjudged) && m.Rule >= RuleVersion {
		return false, nil
	}
	// No verdict, or one an earlier rule gave: judged again whole.
	m.Complete, m.Unjudged = false, false
	if err := stamp(&m, filepath.Join(gen, TreeDir), sh); err != nil {
		return false, err
	}
	if err := replaceManifest(gen, m); err != nil {
		return false, err
	}
	return true, nil
}

// replaceManifest replaces gen's manifest whole with m: a temporary file,
// synced, renamed over it, and the generation directory synced.
func replaceManifest(gen string, m Manifest) error {
	b, err := json.Marshal(m)
	if err != nil {
		return err
	}
	tmp := filepath.Join(gen, ManifestFile+".restamp")
	if err := writeSynced(tmp, b); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, filepath.Join(gen, ManifestFile)); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return syncDir(gen)
}

// Transient reports whether err, from Restamp, may pass on a retry: an
// operating-system error reading or writing the generation (EIO,
// ENOSPC, EACCES), not a verdict on its tree. A file the manifest names
// that is not there (ENOENT, ENOTDIR, ELOOP) is a verdict: the tree is
// damaged and stays so.
func Transient(err error) bool {
	var errno syscall.Errno
	if !errors.As(err, &errno) {
		return false
	}
	switch errno {
	case syscall.ENOENT, syscall.ENOTDIR, syscall.ELOOP:
		return false
	}
	return true
}

// RemoveGeneration deletes gen, a generation of key. It is first renamed
// to an attempt, out of view at once: nothing lists, serves or seeds
// from an attempt, and the agent's start removes one left behind. The
// caller holds the key, so it is not evicted meanwhile.
func (s *Store) RemoveGeneration(key, gen string) error {
	keyDir := s.KeyDir(key)
	if filepath.Dir(gen) != keyDir || !strings.HasPrefix(filepath.Base(gen), GenPrefix) {
		return fmt.Errorf("model cache: %s is not a generation of %s", gen, key)
	}
	dead := filepath.Join(keyDir, AttemptPrefix+newID())
	if err := os.Rename(gen, dead); err != nil {
		return err
	}
	// Not synced: after a crash the generation is back, still without a
	// verdict, and is refused and removed again.
	return os.RemoveAll(dead)
}
