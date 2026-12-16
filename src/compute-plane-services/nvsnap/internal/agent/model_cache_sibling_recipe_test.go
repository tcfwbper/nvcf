// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"maps"
	"os"
	"path/filepath"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelcache"
)

// Two recipes download identical weights, and one of them also generates
// chat_template.jinja. A seed from the weights-only sibling would skip
// that recipe's init and leave its pod without the file. A sibling is
// linked before a key's download runs only when it is known to hold the
// whole tree that key's recipe makes; otherwise the recipe's own init
// runs, and the key keeps what it made.
func TestModelCacheDoesNotSeedARecipeFromASiblingMissingItsGeneratedFiles(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	cachedWorker(t, a, kube, "w", "uw", modelFiles) // weights only
	fe := frontendCachePod(t, "fe", "a", "ufe")
	addPod(t, kube, fe)
	a.c.tick(context.Background())
	if gen, m, ok := a.c.store.Latest(keyOf(fe)); ok {
		t.Fatalf("the frontend's key was given the weights-only sibling (%s, %d entries) before its recipe ran: its init, which writes chat_template.jinja, is skipped", gen, len(m.Entries))
	}

	// The recipe's own init runs and writes its generated file: the key
	// keeps that tree, not a link to the sibling's.
	feFiles := maps.Clone(modelFiles)
	feFiles["model_v1/chat_template.jinja"] = "{{ messages }}"
	fe = initDone(fe, 0)
	a.downloaded(t, fe, feFiles)
	// Ticked until it harvests: the first tick's background fill can
	// still hold the key, and a tick then skips the pod.
	mcEventually(t, "frontend harvest", func() bool { a.c.tick(context.Background()); return a.has(keyOf(fe)) })
	harvestEnded(t, a, fe)
	gen, _, _ := a.c.store.Latest(keyOf(fe))
	if _, err := os.Stat(filepath.Join(gen, modelcache.TreeDir, "model_v1/chat_template.jinja")); err != nil {
		t.Fatalf("the frontend's generation lacks its generated file: %v", err)
	}
}

// Once a key's recipe is known to make exactly a sibling's tree (its own
// download matched it), a later pod of the key may be linked before its
// download runs again.
func TestModelCacheLinksBeforeTheDownloadOnlyWhenTheRecipesTreeIsKnown(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	cachedWorker(t, a, kube, "w", "uw", modelFiles)
	fe := initDone(frontendCachePod(t, "fe", "a", "ufe"), 0)
	addPod(t, kube, fe)
	a.downloaded(t, fe, modelFiles)
	mcEventually(t, "frontend link after its download", func() bool { a.c.tick(context.Background()); return a.has(keyOf(fe)) })
	// The link is published before the key's recipe tree is recorded:
	// read the record once the harvest has ended.
	harvestEnded(t, a, fe)
	gen, m, _ := a.c.store.Latest(keyOf(fe))
	if !m.Linked {
		t.Fatalf("the frontend's identical download was kept as a second copy (%s)", gen)
	}
	if got := a.c.store.RecipeTreeOf(keyOf(fe)); got != modelcache.ContentDigest(m) {
		t.Fatalf("the key's recipe tree is %q, want the digest of what its download made", got)
	}
}

// recipeMakesSiblingsTree records that pod's key's recipe makes exactly the
// tree of sibling's latest generation, as an earlier download of the key
// on this node would have.
func recipeMakesSiblingsTree(t *testing.T, n *mcNode, pod *corev1.Pod, sibling string) {
	t.Helper()
	_, m, ok := n.c.store.Latest(sibling)
	if !ok {
		t.Fatal("fixture: the sibling has no generation")
	}
	if err := n.c.store.SetRecipeTree(keyOf(pod), modelcache.ContentDigest(m)); err != nil {
		t.Fatal(err)
	}
}
