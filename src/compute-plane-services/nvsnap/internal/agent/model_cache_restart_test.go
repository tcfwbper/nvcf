// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelcache"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// startAgent runs the controller as the agent does when it starts. The
// context is cancelled already: run does its start and one tick, then
// returns.
func startAgent(n *mcNode) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	n.c.run(ctx)
}

// ruleZero rewrites gen's manifest as a build before the completeness
// rule's current version wrote it: no verdict and no rule version.
func ruleZero(t *testing.T, gen string) {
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
	delete(m, "rule")
	if b, err = json.Marshal(m); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

// earlierRulesSharing rewrites the key's sharing record as the build of
// the earlier rule version wrote it: that build wrote it beside the
// manifest the new rule judges again.
func earlierRulesSharing(t *testing.T, keyDir string) {
	t.Helper()
	p := filepath.Join(keyDir, ".sharing")
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("no sharing record: %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	m["rule"] = modelcache.RuleVersion - 1
	if b, err = json.Marshal(m); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

// restartedOn is a new agent on node, over root (the same node's cache
// after an upgrade), with kube.
func restartedOn(t *testing.T, kube *fake.Clientset, node, root string) *mcNode {
	t.Helper()
	n := newMCNode(t, kube, node, map[string]string{})
	n.c.store = &modelcache.Store{Root: root}
	return n
}

// After an upgrade that judges every copy again (a new rule version), a
// node offers its copies of a key whose sharing parameters it recorded
// as soon as the agent starts, judged as a pod of the key would judge
// them (here: a download that varies by pod, indexed, in its model
// directory): no pod of the key needs to run on the node first, and
// peers do not download the model once more meanwhile.
func TestModelCacheOffersAnEarlierRulesCopiesAtStartWithoutAPod(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	pod := initDone(cachePodWith(t, "w-1", "a", "u1", podNameEnv), 0)
	key := keyOf(pod)
	addPod(t, kube, pod)
	a.downloaded(t, pod, under("model_v1", fullTree()))
	a.c.tick(context.Background())
	harvestEnded(t, a, pod)
	gen, _, ok := a.c.store.Latest(key)
	if !ok {
		t.Fatal("the indexed tree was not kept")
	}
	ruleZero(t, gen)
	earlierRulesSharing(t, a.c.store.KeyDir(key))

	// The upgraded agent: a new API (no pod, no source listed).
	kube2 := fake.NewSimpleClientset()
	b := restartedOn(t, kube2, "a", a.c.store.Root)
	startAgent(b)
	if got := sourcesOf(t, kube2, key)["a"]; got != filepath.Base(gen) {
		t.Fatalf("the node is listed for generation %q, want %q", got, filepath.Base(gen))
	}
	m, err := modelcache.ReadManifest(gen)
	if err != nil {
		t.Fatal(err)
	}
	if !m.Servable() || !m.Complete {
		t.Fatalf("verdict complete=%v unjudged=%v rule=%d", m.Complete, m.Unjudged, m.Rule)
	}
}

// A copy from a build that recorded no sharing parameters for its key is
// left as it is at start: judging it without them could pass a tree the
// key's own rule refuses (a model outside the key's model directory). A
// pod of the key judges it (restampLegacy).
func TestModelCacheLeavesACopyWithoutRecordedParametersForItsPod(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	pod := cachePodWith(t, "w-1", "a", "u1", podNameEnv)
	key := keyOf(pod)
	gen := legacyGeneration(t, a.c.store, key, under("model_v1", fullTree()))
	ruleZero(t, gen)
	startAgent(a)
	if _, listed := sourcesOf(t, kube, key)["a"]; listed {
		t.Fatal("a copy judged without its key's parameters is offered")
	}
	if gens := a.c.store.Generations(key); len(gens) != 1 || gens[0] != gen {
		t.Fatalf("generations %v, want %s untouched", gens, gen)
	}
	if m, err := modelcache.ReadManifest(gen); err != nil || m.Rule != 0 {
		t.Fatalf("manifest rule %d (%v), want 0", m.Rule, err)
	}
	// A pod of the key judges and offers it.
	addPod(t, kube, pod)
	a.c.tick(context.Background())
	if got := sourcesOf(t, kube, key)["a"]; got != filepath.Base(gen) {
		t.Fatalf("after a pod of the key: listed for %q, want %q", got, filepath.Base(gen))
	}
}

// At start, a copy is judged by its key's recorded parameters exactly as
// a pod of the key judges it: for a download that varies by pod, a tree
// complete in another directory than the key's model directory is
// refused, so not offered, and removed.
func TestModelCacheJudgesAtStartByTheKeysRecordedRule(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	pod := cachePodWith(t, "w-1", "a", "u1", podNameEnv)
	key := keyOf(pod)
	gen := legacyGeneration(t, a.c.store, key, variesRefused()["another artifact's directory"])
	ruleZero(t, gen)
	d, ok := webhook.ResolveModelCacheDownload(context.Background(), testCacheTenants{}, pod, 0)
	if !ok || !d.VariesByPod || d.ModelDir == "" {
		t.Fatalf("fixture: resolved %v, varies %v, model dir %q", ok, d.VariesByPod, d.ModelDir)
	}
	if err := a.c.store.SetSharing(key, d.Sharing()); err != nil {
		t.Fatal(err)
	}
	startAgent(a)
	if _, listed := sourcesOf(t, kube, key)["a"]; listed {
		t.Fatal("another artifact's tree is offered for the key")
	}
	if gens := a.c.store.Generations(key); len(gens) != 0 {
		t.Fatalf("the refused copy is kept: %v", gens)
	}
}

// A pod of a key records the key's sharing parameters once the key has a
// generation, so the agent's next start can judge it.
func TestModelCacheRecordsAKeysSharingParameters(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	pod := cachePodWith(t, "w-1", "a", "u1", podNameEnv)
	key := keyOf(pod)
	legacyGeneration(t, a.c.store, key, under("model_v1", fullTree()))
	addPod(t, kube, pod)
	a.c.tick(context.Background())
	sh, ok := a.c.store.SharingOf(key)
	if !ok || !sh.VariesByPod || sh.ModelDir != "model_v1" {
		t.Fatalf("recorded %+v (%v), want varies by pod in model_v1", sh, ok)
	}
}

// A copy judged at start whose verdict could not be written (the disk
// full or failing) is judged again on a later tick, with no pod of its
// key on the node, and offered once the write succeeds.
func TestModelCacheRetriesAStartJudgingAfterAnIOError(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	pod := cachePodWith(t, "w-1", "a", "u1", podNameEnv)
	key := keyOf(pod)
	gen := legacyGeneration(t, a.c.store, key, under("model_v1", fullTree()))
	ruleZero(t, gen)
	d, ok := webhook.ResolveModelCacheDownload(context.Background(), testCacheTenants{}, pod, 0)
	if !ok {
		t.Fatal("fixture is not a cache download")
	}
	if err := a.c.store.SetSharing(key, d.Sharing()); err != nil {
		t.Fatal(err)
	}
	readOnly(t, gen)
	startAgent(a)
	if _, listed := sourcesOf(t, kube, key)["a"]; listed {
		t.Fatal("offered while its verdict could not be written")
	}
	if err := os.Chmod(gen, 0o755); err != nil {
		t.Fatal(err)
	}
	a.c.tick(context.Background())
	if got := sourcesOf(t, kube, key)["a"]; got != filepath.Base(gen) {
		t.Fatalf("after the disk recovered: listed for %q, want %q", got, filepath.Base(gen))
	}
}
