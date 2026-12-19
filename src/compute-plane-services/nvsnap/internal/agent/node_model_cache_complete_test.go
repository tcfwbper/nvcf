// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelcache"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// The completeness rule (docs/design/node-model-cache.md, "Complete
// trees only"). One key can hold the downloads of replicas that chose
// differently from their pod identity: a ModelExpress replica that
// fetches only the metadata, and a seed replica that fetches every
// shard. Only a tree with every shard its index names may be kept,
// served, fetched or streamed.

const testIndex = `{"metadata":{"total_size":22},"weight_map":{"a.w":"model-00001-of-00002.safetensors","b.w":"model-00002-of-00002.safetensors"}}`

// fullTree is what a replica that downloads the whole checkpoint leaves.
func fullTree() map[string]string {
	return map[string]string{
		"m/config.json":                      "{}",
		"m/model.safetensors.index.json":     testIndex,
		"m/model-00001-of-00002.safetensors": "weights one",
		"m/model-00002-of-00002.safetensors": "weights two",
		"m/tokenizer.json":                   "{}",
	}
}

// metadataOnlyTree is what a replica told to download metadata only
// leaves: the index, the configs, no shard.
func metadataOnlyTree() map[string]string {
	return map[string]string{
		"m/config.json":                  "{}",
		"m/model.safetensors.index.json": testIndex,
		"m/tokenizer.json":               "{}",
	}
}

// harvestEnded waits until the node is done looking at pod's volume.
func harvestEnded(t *testing.T, n *mcNode, pod *corev1.Pod) {
	t.Helper()
	mcEventually(t, "the harvest of "+pod.Name+" ended", func() bool {
		n.c.mu.Lock()
		defer n.c.mu.Unlock()
		return n.c.harvested[pod.UID] && n.c.busy[keyOf(pod)] == 0
	})
}

// A metadata-only replica finishes first and is harvested first. A full
// replica later seeded on that node must not get its tree: the cache
// keeps nothing a helper would seed from. A full replica's download is
// then kept and served.
func TestModelCacheDoesNotKeepAMetadataOnlyTree(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	meta := initDone(cachePod(t, "decode-1", "a", "u1"), 0)
	addPod(t, kube, meta)
	a.downloaded(t, meta, metadataOnlyTree())
	a.c.tick(context.Background())
	harvestEnded(t, a, meta)

	key := keyOf(meta)
	if gen, _, ok := modelcache.LatestIn(a.c.store.KeyDir(key)); ok {
		t.Fatalf("the metadata-only tree was kept (%s): a full replica seeded here would start without its weights", gen)
	}
	if sourcesOf(t, kube, key)["a"] != "" {
		t.Fatal("the node is listed as a source of a metadata-only tree")
	}

	// A full replica of the same key downloads the whole checkpoint: that
	// tree is kept, and a seed from it has every shard.
	full := initDone(cachePod(t, "decode-0", "a", "u2"), 0)
	if keyOf(full) != key {
		t.Fatal("fixture: the replicas do not share a key")
	}
	addPod(t, kube, full)
	a.downloaded(t, full, fullTree())
	a.c.tick(context.Background())
	mcEventually(t, "the full tree is kept", func() bool { return a.has(key) })
	gen, m, ok := modelcache.LatestIn(a.c.store.KeyDir(key))
	if !ok {
		t.Fatal("no generation to seed from")
	}
	dst := t.TempDir()
	if err := modelcache.Seed(gen, m, dst); err != nil {
		t.Fatal(err)
	}
	assertTree(t, dst, fullTree())
}

// A peer that serves a tree missing a shard its index names (a peer from
// before the rule, or one that lies) is not fetched from: the node checks
// the tree it fetched, not the peer's word.
func TestModelCacheDoesNotFetchAnIncompleteTreeFromAPeer(t *testing.T) {
	kube := fake.NewSimpleClientset()
	urls := map[string]string{}
	a, b := newMCNode(t, kube, "a", urls), newMCNode(t, kube, "b", urls)
	cold := cachePod(t, "decode-0", "b", "u2")
	key := keyOf(cold)

	// a's generation: the full tree, then one shard taken out of the tree
	// and the manifest, still marked complete.
	src := t.TempDir()
	for p, b := range fullTree() {
		write(t, src, p, b)
	}
	gen, err := a.c.store.Harvest(key, src, modelcache.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	dropFromGeneration(t, gen, "m/model-00002-of-00002.safetensors")
	if err := a.c.register(context.Background(), key, filepath.Base(gen)); err != nil {
		t.Fatal(err)
	}

	addPod(t, kube, cold)
	b.c.tick(context.Background())
	mcEventually(t, "b's fill ended", func() bool {
		b.c.mu.Lock()
		defer b.c.mu.Unlock()
		return b.c.busy[key] == 0
	})
	if _, _, ok := modelcache.LatestIn(b.c.store.KeyDir(key)); ok {
		t.Fatal("b keeps a fetched tree that lacks a shard its index names")
	}
}

// dropFromGeneration removes rel from a published generation's tree and
// manifest, and marks the manifest complete, as a peer from before the
// rule or a lying peer could serve it.
func dropFromGeneration(t *testing.T, gen, rel string) {
	t.Helper()
	p := filepath.Join(gen, modelcache.ManifestFile)
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	var kept []any
	bytes := 0.0
	for _, e := range m["entries"].([]any) {
		ent := e.(map[string]any)
		if ent["path"] == rel {
			continue
		}
		if s, ok := ent["size"].(float64); ok {
			bytes += s
		}
		kept = append(kept, e)
	}
	m["entries"], m["bytes"], m["complete"] = kept, bytes, true
	delete(m, "unjudged")
	out, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(gen, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, out, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(gen, modelcache.TreeDir, filepath.FromSlash(rel))); err != nil {
		t.Fatal(err)
	}
}

// A download whose choice can follow the pod's identity, and whose tree
// the rule cannot judge (no safetensors, no index), is not kept: another
// replica of the key could need another tree. The platform's
// per-instance variables do not make a download vary by pod.
func TestModelCacheDoesNotKeepAnUnjudgedTreeThatVariesByPod(t *testing.T) {
	podName := corev1.EnvVar{Name: "POD_NAME", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}}}
	for _, tc := range []struct {
		name   string
		mutate func(*corev1.Pod)
		kept   bool
	}{
		{"pod name by field reference", func(p *corev1.Pod) {
			p.Spec.InitContainers[0].Env = append(p.Spec.InitContainers[0].Env, podName)
		}, false},
		{"the host name in the script", func(p *corev1.Pod) {
			p.Spec.InitContainers[0].Args[0] = `case "$HOSTNAME" in *-0) ;; *) export NGC_MODEL_METADATA_ONLY=1;; esac; ` + p.Spec.InitContainers[0].Args[0]
		}, false},
		{"a Grove index", func(p *corev1.Pod) {
			p.Spec.InitContainers[0].Env = append(p.Spec.InitContainers[0].Env, corev1.EnvVar{Name: "GROVE_PCLQ_POD_INDEX", Value: "1"})
		}, false},
		{"the platform's per-instance labels", func(p *corev1.Pod) {
			p.Spec.InitContainers[0].Env = append(p.Spec.InitContainers[0].Env, corev1.EnvVar{Name: "NVCF_FUNCTION_ID",
				ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.labels['function-id']"}}})
		}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kube := fake.NewSimpleClientset()
			a := newMCNode(t, kube, "a", map[string]string{})
			pod := initDone(cachePodWith(t, "w-1", "a", "u1", tc.mutate), 0)
			addPod(t, kube, pod)
			a.downloaded(t, pod, map[string]string{"model/config.json": "{}", "model/w.bin": "weights"})
			a.c.tick(context.Background())
			harvestEnded(t, a, pod)
			if got := a.has(keyOf(pod)); got != tc.kept {
				t.Fatalf("kept = %v, want %v", got, tc.kept)
			}
		})
	}
}

// The single-flight holder is a metadata-only replica. Its streaming
// pods get its tree, find shards missing, and do not report the volume
// filled: their streams end without the done marker, so each helper
// downloads on its own, and nothing streamed is harvested.
func TestSingleFlightFollowersOfAMetadataOnlyHolderFallBack(t *testing.T) {
	kube := fake.NewSimpleClientset()
	urls := map[string]string{}
	a, b := newFlightNode(t, kube, "a", urls), newFlightNode(t, kube, "b", urls)
	pa, pb := flightPod(t, "pa", "a", "ua"), flightPod(t, "pb", "b", "ub")
	addPod(t, kube, pa)
	addPod(t, kube, pb)
	emptyVolumes(t, map[*mcNode]*corev1.Pod{a: pa, b: pb})
	tickAll(a, b)
	if a.plan(pa) != modelcache.PlanDownload || b.plan(pb) != modelcache.PlanWait {
		t.Fatalf("plans %q %q; want download, wait", a.plan(pa), b.plan(pb))
	}
	a.downloadedLive(t, pa, metadataOnlyTree())
	a.signal(t, pa)
	mcEventually(t, "a's final manifest", func() bool { tickAll(a); return a.marker(pa, modelcache.FinalFile(string(pa.UID))) })
	mcEventually(t, "b's stream ended", func() bool {
		tickAll(a, b)
		return !b.marker(pb, modelcache.StreamingFileOf(string(pb.UID)))
	})
	if b.marker(pb, modelcache.DoneFile(string(pb.UID))) {
		t.Fatal("b's volume was reported filled with a tree that lacks its shards")
	}
	if tree, _ := b.c.streamedTree(pb.UID); tree != "" {
		t.Fatal("b recorded the streamed tree for harvest")
	}
}

// A holder that downloads every shard is streamed as before.
func TestSingleFlightFollowersOfACompleteHolderStream(t *testing.T) {
	kube := fake.NewSimpleClientset()
	urls := map[string]string{}
	a, b := newFlightNode(t, kube, "a", urls), newFlightNode(t, kube, "b", urls)
	pa, pb := flightPod(t, "pa", "a", "ua"), flightPod(t, "pb", "b", "ub")
	addPod(t, kube, pa)
	addPod(t, kube, pb)
	emptyVolumes(t, map[*mcNode]*corev1.Pod{a: pa, b: pb})
	tickAll(a, b)
	a.downloadedLive(t, pa, fullTree())
	a.signal(t, pa)
	mcEventually(t, "b done", func() bool {
		tickAll(a, b)
		return b.marker(pb, modelcache.DoneFile(string(pb.UID)))
	})
	assertTree(t, b.volume(pb, "ngc-models"), fullTree())
	mcEventually(t, "b knows the streamed tree", func() bool { tree, _ := b.c.streamedTree(pb.UID); return tree != "" })
}

// variesByPodFlightPod is a single-flight pod whose download reads its
// pod's identity, as DeepSeek's: a Grove index and ${HOSTNAME} in its
// script. Admission gives it single flight like any other download.
func variesByPodFlightPod(t *testing.T, name, node string, uid types.UID) *corev1.Pod {
	t.Helper()
	pod := flightPodWith(t, name, node, uid, func(p *corev1.Pod) {
		c := &p.Spec.InitContainers[0]
		c.Env = append(c.Env, corev1.EnvVar{Name: "GROVE_PCLQ_POD_INDEX", Value: "1"})
		c.Args[0] = `echo "downloading on ${HOSTNAME}"; ` + c.Args[0]
	})
	if d, _ := webhook.ResolveModelCacheDownload(context.Background(), testCacheTenants{}, pod, 0); !d.VariesByPod {
		t.Fatal("fixture: the download should vary by pod")
	}
	return pod
}

// For a key whose download varies by pod, a follower of a metadata-only
// holder streams its tree, finds shards missing, and gets no done marker:
// its helper downloads on its own, and nothing streamed is harvested.
func TestSingleFlightFollowersOfAMetadataOnlyHolderFallBackWhenTheDownloadVariesByPod(t *testing.T) {
	kube := fake.NewSimpleClientset()
	urls := map[string]string{}
	a, b := newFlightNode(t, kube, "a", urls), newFlightNode(t, kube, "b", urls)
	pa, pb := variesByPodFlightPod(t, "pa", "a", "ua"), variesByPodFlightPod(t, "pb", "b", "ub")
	addPod(t, kube, pa)
	addPod(t, kube, pb)
	emptyVolumes(t, map[*mcNode]*corev1.Pod{a: pa, b: pb})
	tickAll(a, b)
	if a.plan(pa) != modelcache.PlanDownload || b.plan(pb) != modelcache.PlanWait {
		t.Fatalf("plans %q %q; want download, wait", a.plan(pa), b.plan(pb))
	}
	a.downloadedLive(t, pa, metadataOnlyTree())
	a.signal(t, pa)
	mcEventually(t, "a's final manifest", func() bool { tickAll(a); return a.marker(pa, modelcache.FinalFile(string(pa.UID))) })
	mcEventually(t, "b's stream ended", func() bool {
		tickAll(a, b)
		return !b.marker(pb, modelcache.StreamingFileOf(string(pb.UID)))
	})
	if b.marker(pb, modelcache.DoneFile(string(pb.UID))) {
		t.Fatal("b's volume was reported filled with a tree that lacks its shards")
	}
	if tree, _ := b.c.streamedTree(pb.UID); tree != "" {
		t.Fatal("b recorded the streamed tree for harvest")
	}
}

// The regression: for a key whose download varies by pod, a follower of a
// holder that downloaded every shard, in the directory the NGC CLI writes
// the key's artifact to, streams the tree and gets the done
// marker, so the model is downloaded from the registry once, not once per
// pod.
func TestSingleFlightFollowersOfACompleteHolderStreamWhenTheDownloadVariesByPod(t *testing.T) {
	kube := fake.NewSimpleClientset()
	urls := map[string]string{}
	a, b := newFlightNode(t, kube, "a", urls), newFlightNode(t, kube, "b", urls)
	pa, pb := variesByPodFlightPod(t, "pa", "a", "ua"), variesByPodFlightPod(t, "pb", "b", "ub")
	addPod(t, kube, pa)
	addPod(t, kube, pb)
	emptyVolumes(t, map[*mcNode]*corev1.Pod{a: pa, b: pb})
	tickAll(a, b)
	if a.plan(pa) != modelcache.PlanDownload || b.plan(pb) != modelcache.PlanWait {
		t.Fatalf("plans %q %q; want download, wait", a.plan(pa), b.plan(pb))
	}
	a.downloadedLive(t, pa, under("model_v1", fullTree()))
	a.signal(t, pa)
	mcEventually(t, "b done", func() bool {
		tickAll(a, b)
		return b.marker(pb, modelcache.DoneFile(string(pb.UID)))
	})
	assertTree(t, b.volume(pb, "ngc-models"), under("model_v1", fullTree()))
}

// A generation built before the completeness rule records no verdict: it
// may hold a metadata-only tree. The node neither counts it as a copy
// (it harvests again) nor serves it to peers.
func TestModelCacheDoesNotServeAGenerationWithoutAVerdict(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	key := keyOf(cachePod(t, "decode-0", "a", "u1"))
	src := t.TempDir()
	for p, b := range fullTree() {
		write(t, src, p, b)
	}
	gen, err := a.c.store.Harvest(key, src, modelcache.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	stripVerdict(t, gen)
	if a.has(key) {
		t.Fatal("a generation without a verdict counts as a copy")
	}
	resp, err := a.srv.Client().Get(a.srv.URL + "/v1/model-cache/" + key)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("manifest of a generation without a verdict: %s", resp.Status)
	}
}

func stripVerdict(t *testing.T, gen string) {
	t.Helper()
	p := filepath.Join(gen, modelcache.ManifestFile)
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	delete(m, "complete")
	delete(m, "unjudged")
	out, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, out, 0o644); err != nil {
		t.Fatal(err)
	}
}

// A peer that serves an unjudged tree for a key whose download varies by
// pod (a peer that lies; an honest one never keeps it) is not fetched
// from.
func TestModelCacheDoesNotFetchAnUnjudgedTreeForAKeyThatVariesByPod(t *testing.T) {
	kube := fake.NewSimpleClientset()
	urls := map[string]string{}
	a, b := newMCNode(t, kube, "a", urls), newMCNode(t, kube, "b", urls)
	cold := cachePodWith(t, "w-1", "b", "u2", func(p *corev1.Pod) {
		p.Spec.InitContainers[0].Env = append(p.Spec.InitContainers[0].Env,
			corev1.EnvVar{Name: "POD_NAME", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}}})
	})
	key := keyOf(cold)
	src := t.TempDir()
	write(t, src, "model/w.bin", "weights")
	gen, err := a.c.store.Harvest(key, src, modelcache.Limits{}) // as if it did not vary
	if err != nil {
		t.Fatal(err)
	}
	if err := a.c.register(context.Background(), key, filepath.Base(gen)); err != nil {
		t.Fatal(err)
	}
	addPod(t, kube, cold)
	b.c.tick(context.Background())
	mcEventually(t, "b's fill ended", func() bool {
		b.c.mu.Lock()
		defer b.c.mu.Unlock()
		return b.c.busy[key] == 0
	})
	if b.has(key) {
		t.Fatal("b keeps an unjudged tree for a download that varies by pod")
	}
}

// A copy from before the completeness rule that is complete is judged in
// place and used: an upgrade does not make every node download again.
func TestModelCacheKeepsUsingACompleteCopyFromBeforeTheRule(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	pod := cachePod(t, "decode-0", "a", "u1") // init not run yet
	key := keyOf(pod)
	src := t.TempDir()
	for p, b := range fullTree() {
		write(t, src, p, b)
	}
	gen, err := a.c.store.Harvest(key, src, modelcache.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	stripVerdict(t, gen)
	addPod(t, kube, pod)
	a.c.tick(context.Background())
	if !a.has(key) {
		t.Fatal("a complete copy from before the rule is not used")
	}
}

// A tree that will not be kept is judged before the harvest reserves
// room: it evicts nothing.
func TestModelCacheAHarvestItWillNotKeepEvictsNothing(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	other := "ffffffffffffffffffffffffffffffff"
	src := t.TempDir()
	write(t, src, "w.bin", strings.Repeat("w", 1<<20)) // larger than the new tree, so evicting it would make room
	if _, err := a.c.store.Harvest(other, src, modelcache.Limits{}); err != nil {
		t.Fatal(err)
	}
	used, err := a.c.store.Usage()
	if err != nil {
		t.Fatal(err)
	}
	// The budget (50%) is the cache as it is: any new copy needs an eviction.
	a.c.statfs = func(string) (int64, int64, error) { return 2 * used, 90 << 30, nil }
	meta := initDone(cachePod(t, "decode-1", "a", "u1"), 0)
	addPod(t, kube, meta)
	a.downloaded(t, meta, metadataOnlyTree())
	a.c.tick(context.Background())
	harvestEnded(t, a, meta)
	if !a.has(other) {
		t.Fatal("a harvest that kept nothing evicted another key")
	}
}

// unshardedMetadataTree is what a replica told to download metadata only
// leaves of an unsharded model: its one weight file dropped, and no index
// that names it.
func unshardedMetadataTree() map[string]string {
	return map[string]string{
		"m/config.json":            "{}",
		"m/generation_config.json": "{}",
		"m/tokenizer.json":         "{}",
	}
}

// A metadata-only replica of an unsharded model is harvested first. Its
// tree, a model config without any weight file, is not kept: a full
// replica seeded from it would start without its weights.
func TestModelCacheDoesNotKeepAMetadataOnlyUnshardedTree(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	meta := initDone(cachePod(t, "decode-1", "a", "u1"), 0)
	addPod(t, kube, meta)
	a.downloaded(t, meta, unshardedMetadataTree())
	a.c.tick(context.Background())
	harvestEnded(t, a, meta)
	if gen, _, ok := modelcache.LatestIn(a.c.store.KeyDir(keyOf(meta))); ok {
		t.Fatalf("the metadata-only tree was kept (%s)", gen)
	}
}

// legacyGeneration publishes files as a generation built before the
// completeness rule: copied whole, with no verdict in its manifest.
func legacyGeneration(t *testing.T, s *modelcache.Store, key string, files map[string]string) string {
	t.Helper()
	// Harvested with the files of a full tree and a weight file added,
	// so the rule accepts it; those are then taken out of the tree and
	// the manifest, and the verdict stripped: the tree is exactly files.
	all := fullTree()
	all["legacy-filler.bin"] = "w"
	for p, b := range files {
		all[p] = b
	}
	src := t.TempDir()
	for p, b := range all {
		write(t, src, p, b)
	}
	gen, err := s.Harvest(key, src, modelcache.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	for p := range all {
		if _, keep := files[p]; !keep {
			dropFromGeneration(t, gen, p)
		}
	}
	stripVerdict(t, gen)
	return gen
}

// A metadata-only copy of an unsharded model from before the rule is
// not given a verdict when a pod of its key comes to the node.
func TestModelCacheDoesNotRestampAMetadataOnlyUnshardedCopy(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	pod := cachePod(t, "decode-0", "a", "u1") // init not run yet
	key := keyOf(pod)
	legacyGeneration(t, a.c.store, key, unshardedMetadataTree())
	addPod(t, kube, pod)
	a.c.tick(context.Background())
	if a.has(key) {
		t.Fatal("a metadata-only copy from before the rule is served")
	}
}

// podNameEnv makes a download vary by pod: it reads its pod's name.
func podNameEnv(p *corev1.Pod) {
	p.Spec.InitContainers[0].Env = append(p.Spec.InitContainers[0].Env, corev1.EnvVar{Name: "POD_NAME",
		ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}}})
}

// A copy from before the rule is judged in place when a pod of its key
// comes to the node: an unjudged tree is served again unless the
// download varies by pod; a complete tree is served either way.
func TestModelCacheRestampsACopyFromBeforeTheRuleByItsVerdict(t *testing.T) {
	unjudged := map[string]string{"m/config.json": "{}", "m/w.bin": "weights"}
	for _, tc := range []struct {
		name     string
		mutate   func(*corev1.Pod)
		files    map[string]string
		served   bool
		unjudged bool
	}{
		{"unjudged, the same for every pod", nil, unjudged, true, true},
		{"unjudged, varies by pod", podNameEnv, unjudged, false, false},
		{"complete, varies by pod", podNameEnv, under("model_v1", fullTree()), true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kube := fake.NewSimpleClientset()
			a := newMCNode(t, kube, "a", map[string]string{})
			pod := cachePodWith(t, "decode-0", "a", "u1", tc.mutate) // init not run yet
			key := keyOf(pod)
			gen := legacyGeneration(t, a.c.store, key, tc.files)
			addPod(t, kube, pod)
			a.c.tick(context.Background())
			if a.has(key) != tc.served {
				t.Fatalf("served = %v, want %v", a.has(key), tc.served)
			}
			if !tc.served {
				return
			}
			m, err := modelcache.ReadManifest(gen)
			if err != nil {
				t.Fatal(err)
			}
			if m.Unjudged != tc.unjudged || m.Complete == tc.unjudged {
				t.Fatalf("verdict complete=%v unjudged=%v", m.Complete, m.Unjudged)
			}
		})
	}
}

// A copy from before the rule whose verdict cannot be written (the disk
// is full, or fails) is not used: its manifest and tree stay as they
// were.
func TestModelCacheDoesNotUseACopyFromBeforeTheRuleItCannotRestamp(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	pod := cachePod(t, "decode-0", "a", "u1") // init not run yet
	key := keyOf(pod)
	gen := legacyGeneration(t, a.c.store, key, fullTree())
	before, err := os.ReadFile(filepath.Join(gen, modelcache.ManifestFile))
	if err != nil {
		t.Fatal(err)
	}
	readOnly(t, gen)
	addPod(t, kube, pod)
	a.c.tick(context.Background())
	if a.has(key) {
		t.Fatal("a copy whose verdict was not written is served")
	}
	after, err := os.ReadFile(filepath.Join(gen, modelcache.ManifestFile))
	if err != nil {
		t.Fatal(err)
	}
	if string(after) != string(before) {
		t.Fatal("the manifest changed")
	}
	if _, err := os.Stat(filepath.Join(gen, modelcache.TreeDir, "m", "model-00001-of-00002.safetensors")); err != nil {
		t.Fatalf("the tree changed: %v", err)
	}
}

// readOnly makes dir unwritable, as a full or failing disk would for a
// new file in it, until the test ends. Root ignores the mode.
func readOnly(t *testing.T, dir string) {
	t.Helper()
	if os.Geteuid() == 0 {
		t.Skip("root writes through a read-only mode")
	}
	if err := os.Chmod(dir, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o755) })
}

// A copy from before the rule whose verdict could not be written (the
// disk full or failing) is judged again on a later tick, once the write
// can succeed: the node does not download a second copy of a tree it
// has.
func TestModelCacheRetriesRestampingACopyAfterAnIOError(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	pod := cachePod(t, "decode-0", "a", "u1") // init not run yet
	key := keyOf(pod)
	gen := legacyGeneration(t, a.c.store, key, fullTree())
	readOnly(t, gen)
	addPod(t, kube, pod)
	a.c.tick(context.Background())
	if a.has(key) {
		t.Fatal("served while its verdict could not be written")
	}
	if err := os.Chmod(gen, 0o755); err != nil {
		t.Fatal(err)
	}
	a.c.tick(context.Background())
	if !a.has(key) {
		t.Fatal("a complete copy is not judged again after an I/O error")
	}
	if gens := a.c.store.Generations(key); len(gens) != 1 || gens[0] != gen {
		t.Fatalf("generations %v, want only %s", gens, gen)
	}
}

// A copy from before the rule that the rule refuses can never be served:
// it is removed, not left to take room until its key is evicted.
func TestModelCacheRemovesACopyFromBeforeTheRuleItRefuses(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(*corev1.Pod)
		files  map[string]string
	}{
		{"metadata only", nil, metadataOnlyTree()},
		{"unjudged, varies by pod", podNameEnv, map[string]string{"m/config.json": "{}", "m/w.bin": "weights"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kube := fake.NewSimpleClientset()
			a := newMCNode(t, kube, "a", map[string]string{})
			pod := cachePodWith(t, "decode-0", "a", "u1", tc.mutate) // init not run yet
			key := keyOf(pod)
			gen := legacyGeneration(t, a.c.store, key, tc.files)
			addPod(t, kube, pod)
			a.c.tick(context.Background())
			if a.has(key) {
				t.Fatal("a refused copy is served")
			}
			if _, err := os.Stat(gen); !os.IsNotExist(err) {
				t.Fatalf("the refused copy is still there: %v", err)
			}
			if gens := a.c.store.Generations(key); len(gens) != 0 {
				t.Fatalf("generations left %v", gens)
			}
		})
	}
}
