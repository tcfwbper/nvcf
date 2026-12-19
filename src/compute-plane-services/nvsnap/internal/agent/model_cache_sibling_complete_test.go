// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelcache"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// cachedFrontend leaves a harvested frontend key on node n holding files,
// its pod gone from the node's work (init finished).
func cachedFrontend(t *testing.T, n *mcNode, kube *fake.Clientset, uid types.UID, files map[string]string) *corev1.Pod {
	t.Helper()
	fe := initDone(frontendCachePod(t, "fe", "a", uid), 0)
	addPod(t, kube, fe)
	n.downloaded(t, fe, files)
	n.c.tick(context.Background())
	return fe
}

// nonVaryingWorkerCachePod is a worker of the frontend's family whose
// download does not read its pod's identity (no NODE_NAME): for its key
// an unjudged tree is shareable, so only the sibling guard (the
// completeness rule must prove the sibling's tree complete) keeps such a
// tree from it.
func nonVaryingWorkerCachePod(t *testing.T, name, node string, uid types.UID) *corev1.Pod {
	t.Helper()
	pod := cachePod(t, name, node, uid)
	init := &pod.Spec.InitContainers[0]
	init.Env = append(init.Env, corev1.EnvVar{Name: "NGC_NODE_CACHE_DIR", Value: "/ngc-node-cache"})
	pod = relabel(t, pod)
	if d, _ := webhook.ResolveModelCacheDownload(context.Background(), testCacheTenants{}, pod, 0); d.VariesByPod {
		t.Fatal("fixture: the worker's download should not vary by pod")
	}
	return pod
}

// The prior review's HIGH: a lone sibling key is linked to a full
// worker's key with no other check than "unambiguous and readable", so a
// frontend's metadata-only tree could be handed to a worker that needs
// every weight. A sibling's tree was written by another recipe: only a
// tree the completeness rule proves complete may be linked to a key whose
// own download has not run.
//
// Each case runs for two workers. For one whose download varies by pod
// (NODE_NAME, as the Dynamo chart's), an unjudged tree is refused anyway:
// the linked tree is judged again for the worker's key, and the rule keeps
// no unjudged tree for a key that varies by pod (ErrVariesByPod). Only the
// worker whose download does not vary by pod exercises the sibling guard
// itself (linkHeld's m.Complete check, Limits.CompleteOnly in Store.Link):
// for its key an unjudged tree is shareable, so without the guard a
// tokenizer-only tree would be linked to it.
func TestModelCacheNeverLinksAWorkerToAnIncompleteSibling(t *testing.T) {
	for name, tc := range map[string]struct {
		files map[string]string // what the frontend's download left
		kept  bool              // the frontend's own key keeps it (its own rule)
		link  bool              // the worker's key may be linked to it
	}{
		// A config and no weight file: the rule calls it incomplete, so
		// the frontend's key never keeps it (int15u, complete.go).
		"config without weights": {files: map[string]string{"model_v1/config.json": "{}", "model_v1/tokenizer.json": "{}"}},
		// No config, no index, no weight: the rule cannot judge it. The
		// frontend's own key keeps it (its download does not vary by
		// pod), but it proves nothing for another recipe's key.
		"tokenizer only": {files: map[string]string{"model_v1/tokenizer.json": "{}", "model_v1/tokenizer_config.json": "{}"}, kept: true},
		// An index whose shard is missing: incomplete.
		"index without its shard": {files: map[string]string{
			"model_v1/config.json": "{}", "model_v1/model.safetensors.index.json": `{"weight_map":{"a":"model-00001-of-00001.safetensors"}}`}},
		// The control: a complete sharded tree is linked.
		"complete sharded tree": {files: modelFiles, kept: true, link: true},
	} {
		for wname, worker := range map[string]func(*testing.T, string, string, types.UID) *corev1.Pod{
			"worker varies by pod":        workerCachePod,
			"worker does not vary by pod": nonVaryingWorkerCachePod,
		} {
			t.Run(name+"/"+wname, func(t *testing.T) {
				kube := fake.NewSimpleClientset()
				a := newMCNode(t, kube, "a", map[string]string{})
				fe := cachedFrontend(t, a, kube, "ufe", tc.files)
				if tc.kept {
					mcEventually(t, "frontend harvest", func() bool { return a.has(keyOf(fe)) })
				} else if a.has(keyOf(fe)) {
					t.Fatal("the frontend's key kept a tree the completeness rule calls incomplete")
				}
				w := worker(t, "w", "a", "uw")
				if keyOf(w) == keyOf(fe) || familyOf(t, w) != familyOf(t, fe) {
					t.Fatal("fixture: the worker and frontend should be two keys of one family")
				}
				if tc.kept {
					// The worker's recipe is known to make the frontend's
					// tree: only the completeness rule decides here.
					recipeMakesSiblingsTree(t, a, w, keyOf(fe))
				}
				addPod(t, kube, w)
				a.c.tick(context.Background())
				gen, m, linked := a.c.store.Latest(keyOf(w))
				if linked != tc.link {
					t.Fatalf("worker key linked = %v, want %v", linked, tc.link)
				}
				if !linked {
					return
				}
				if !m.Complete {
					t.Fatal("the linked generation does not record the complete verdict")
				}
				if _, err := os.Stat(filepath.Join(gen, modelcache.TreeDir, modelShard)); err != nil {
					t.Fatal(err)
				}
			})
		}
	}
}
