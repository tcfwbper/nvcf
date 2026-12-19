// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelcache"
)

// For a key whose download varies by pod, a tree is shared (streamed,
// harvested, fetched, linked or seeded) only when an index names every
// shard and the model lies in the directory the key's ShareKey names
// (the fixture downloads org/team/model:1, which the NGC CLI writes to
// model_v1). Every refusal leaves the pod to its own download.

// under puts every path of tree below dir.
func under(dir string, tree map[string]string) map[string]string {
	out := make(map[string]string, len(tree))
	for p, b := range tree {
		out[dir+"/"+p] = b
	}
	return out
}

// variesRefused are trees one pod of a key that varies by pod can leave,
// and that another pod of the key may not be given.
func variesRefused() map[string]map[string]string {
	return map[string]map[string]string{
		// A TensorRT-LLM checkpoint fetched per rank: rank 0's file only.
		"an unindexed per-rank subset": {
			"model_v1/config.json":       "{}",
			"model_v1/rank0.safetensors": "rank zero",
		},
		// NGC_MODEL_METADATA_KEEP on an unindexed model.
		"a metadata-only tree keeping one unindexed weight file": {
			"model_v1/config.json":     "{}",
			"model_v1/mtp.safetensors": "kept",
		},
		"draft index cannot prove a missing primary": {
			"model_v1/config.json":                        "{}",
			"model_v1/draft/model.safetensors.index.json": `{"weight_map":{"draft":"draft.safetensors"}}`,
			"model_v1/draft/draft.safetensors":            "draft weights",
		},
		// MX_TARGET_NGC_MODEL_NAME: a target replica downloads another
		// artifact, complete in its own directory.
		"another artifact's directory": under("model-mx-target_v1", map[string]string{
			"config.json":                      "{}",
			"model.safetensors.index.json":     testIndex,
			"model-00001-of-00002.safetensors": "weights one",
			"model-00002-of-00002.safetensors": "weights two",
		}),
	}
}

func TestSingleFlightFollowersFallBackFromATreeThatVariesByPodWithoutProof(t *testing.T) {
	for name, tree := range variesRefused() {
		t.Run(name, func(t *testing.T) {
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
			a.downloadedLive(t, pa, tree)
			a.signal(t, pa)
			mcEventually(t, "a's final manifest", func() bool { tickAll(a); return a.marker(pa, modelcache.FinalFile(string(pa.UID))) })
			mcEventually(t, "b's stream ended", func() bool {
				tickAll(a, b)
				return !b.marker(pb, modelcache.StreamingFileOf(string(pb.UID)))
			})
			if b.marker(pb, modelcache.DoneFile(string(pb.UID))) {
				t.Fatal("b's volume was reported filled with another pod's tree; its helper should download")
			}
			if tree, _ := b.c.streamedTree(pb.UID); tree != "" {
				t.Fatal("b recorded the streamed tree for harvest")
			}
		})
	}
}

func TestModelCacheDoesNotKeepATreeThatVariesByPodWithoutProof(t *testing.T) {
	for name, tree := range variesRefused() {
		t.Run(name, func(t *testing.T) {
			kube := fake.NewSimpleClientset()
			a := newMCNode(t, kube, "a", map[string]string{})
			pod := initDone(cachePodWith(t, "w-1", "a", "u1", podNameEnv), 0)
			addPod(t, kube, pod)
			a.downloaded(t, pod, tree)
			a.c.tick(context.Background())
			harvestEnded(t, a, pod)
			if a.has(keyOf(pod)) {
				t.Fatal("kept a tree another pod of the key may not be given")
			}
		})
	}
}

// The positive case, as DeepSeek's: an indexed tree with every shard, in
// the key's directory, is kept for a key that varies by pod.
func TestModelCacheKeepsAnIndexedTreeThatVariesByPod(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	pod := initDone(cachePodWith(t, "w-1", "a", "u1", podNameEnv), 0)
	addPod(t, kube, pod)
	a.downloaded(t, pod, under("model_v1", fullTree()))
	a.c.tick(context.Background())
	harvestEnded(t, a, pod)
	if !a.has(keyOf(pod)) {
		t.Fatal("an indexed, complete tree in the key's directory was not kept")
	}
}
