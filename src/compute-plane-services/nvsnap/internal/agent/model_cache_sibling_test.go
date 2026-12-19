// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"os"
	"path/filepath"
	"syscall"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelcache"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// The Dynamo chart's worker and frontend download one model version with
// two recipes: the worker's init also has the node-cache variables and its
// node name. Two keys, one family.

func workerCachePod(t *testing.T, name, node string, uid types.UID) *corev1.Pod {
	t.Helper()
	pod := cachePod(t, name, node, uid)
	init := &pod.Spec.InitContainers[0]
	init.Env = append(init.Env,
		corev1.EnvVar{Name: "NGC_NODE_CACHE_DIR", Value: "/ngc-node-cache"},
		corev1.EnvVar{Name: "NODE_NAME", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "spec.nodeName"}}})
	return relabel(t, pod)
}

func frontendCachePod(t *testing.T, name, node string, uid types.UID) *corev1.Pod {
	t.Helper()
	pod := cachePod(t, name, node, uid)
	pod.Spec.Containers[0].Resources = corev1.ResourceRequirements{}
	return relabel(t, pod)
}

// relabel sets the key label the pod's (changed) recipe resolves to.
func relabel(t *testing.T, pod *corev1.Pod) *corev1.Pod {
	t.Helper()
	d, ok := webhook.ResolveModelCacheDownload(context.Background(), testCacheTenants{}, pod, 0)
	if !ok {
		t.Fatal("fixture is not a cache download")
	}
	pod.Labels[webhook.ModelCacheKeyLabel] = d.Key
	return pod
}

func familyOf(t *testing.T, pod *corev1.Pod) string {
	t.Helper()
	d, _ := webhook.ResolveModelCacheDownload(context.Background(), testCacheTenants{}, pod, 0)
	return d.Family
}

// cachedWorker leaves a harvested worker key on node n, its pod gone.
func cachedWorker(t *testing.T, n *mcNode, kube *fake.Clientset, name string, uid types.UID, files map[string]string) *corev1.Pod {
	t.Helper()
	w := initDone(workerCachePod(t, name, "a", uid), 0)
	addPod(t, kube, w)
	n.downloaded(t, w, files)
	n.c.tick(context.Background())
	mcEventually(t, "worker harvest", func() bool { return n.has(keyOf(w)) })
	return w
}

// modelFiles is a sharded model the completeness rule proves complete
// (its index names its one shard, which is there), where the NGC CLI
// writes the fixture's artifact (org/team/model:1 in model_v1). The worker's download
// varies by pod (NODE_NAME), so only such a tree is kept for its key, and
// only such a tree is linked to a key whose download has not run.
var modelFiles = map[string]string{
	"model_v1/config.json":                      "{}",
	"model_v1/model.safetensors.index.json":     `{"weight_map":{"a":"model-00001-of-00001.safetensors"}}`,
	"model_v1/model-00001-of-00001.safetensors": "weights",
}

const modelShard = "model_v1/model-00001-of-00001.safetensors"

func modelBytes() (n int) {
	for _, b := range modelFiles {
		n += len(b)
	}
	return n
}

func ino(t *testing.T, p string) uint64 {
	t.Helper()
	fi, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	return fi.Sys().(*syscall.Stat_t).Ino
}

// The failure this fixes: a frontend's init (another recipe, so another
// key) found no copy of its key on a node that held its workers' copy of
// the same model, and downloaded the whole model again. Its key now gets
// a generation sharing the worker's files before its init runs, once its
// recipe is known to make exactly that tree (RecipeTreeOf): no registry
// download, no second copy on disk.
func TestModelCacheLinksAFrontendToItsWorkersCopy(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	w := cachedWorker(t, a, kube, "w", "uw", modelFiles)
	fe := frontendCachePod(t, "fe", "a", "ufe")
	if keyOf(fe) == keyOf(w) || familyOf(t, fe) != familyOf(t, w) {
		t.Fatalf("fixture: keys %s %s should differ, families %s %s should match", keyOf(fe), keyOf(w), familyOf(t, fe), familyOf(t, w))
	}
	recipeMakesSiblingsTree(t, a, fe, keyOf(w))
	addPod(t, kube, fe)
	a.c.tick(context.Background())
	fgen, _, ok := a.c.store.Latest(keyOf(fe))
	if !ok {
		t.Fatal("the frontend's key has no generation: its init downloads the model again")
	}
	wgen, _, _ := a.c.store.Latest(keyOf(w))
	if ino(t, filepath.Join(fgen, modelcache.TreeDir, modelShard)) != ino(t, filepath.Join(wgen, modelcache.TreeDir, modelShard)) {
		t.Fatal("the frontend's generation is a second copy, not the worker's files")
	}
	if a.c.store.FamilyOf(keyOf(fe)) != familyOf(t, fe) {
		t.Fatal("the linked key's family is not recorded")
	}
}

// Do no harm: a sibling is used only when it is unambiguous and any user
// can read it, and only for a download that writes nothing else.
func TestModelCacheDoesNotLinkAnUncertainSibling(t *testing.T) {
	for name, tc := range map[string]struct {
		setup func(t *testing.T, a *mcNode, kube *fake.Clientset)
		fe    func(t *testing.T) *corev1.Pod
	}{
		// Two siblings that hold different complete trees (another
		// build of the shard): which the frontend's recipe makes cannot
		// be told.
		"siblings disagree": {
			setup: func(t *testing.T, a *mcNode, kube *fake.Clientset) {
				cachedWorker(t, a, kube, "w1", "uw1", modelFiles)
				p := workerCachePod(t, "w2", "a", "uw2")
				p.Spec.InitContainers[0].Env = append(p.Spec.InitContainers[0].Env, corev1.EnvVar{Name: "NGC_MODEL_METADATA_ONLY", Value: "1"})
				p = initDone(relabel(t, p), 0)
				addPod(t, kube, p)
				other := map[string]string{}
				for k, v := range modelFiles {
					other[k] = v
				}
				other[modelShard] = "other weights"
				a.downloaded(t, p, other)
				a.c.tick(context.Background())
				mcEventually(t, "second harvest", func() bool { return a.has(keyOf(p)) })
			},
			fe: func(t *testing.T) *corev1.Pod { return frontendCachePod(t, "fe", "a", "ufe") },
		},
		"the sibling is not world-readable": {
			setup: func(t *testing.T, a *mcNode, kube *fake.Clientset) {
				w := workerCachePod(t, "w", "a", "uw")
				w = initDone(w, 0)
				addPod(t, kube, w)
				a.downloaded(t, w, modelFiles)
				dir := filepath.Join(a.c.podsRoot, "uw", "volumes", "kubernetes.io~empty-dir", "ngc-models")
				if err := os.Chmod(filepath.Join(dir, modelShard), 0o600); err != nil {
					t.Fatal(err)
				}
				a.downloaded(t, w, nil) // report the tree as it is now
				a.c.tick(context.Background())
				mcEventually(t, "harvest", func() bool { return a.has(keyOf(w)) })
			},
			fe: func(t *testing.T) *corev1.Pod { return frontendCachePod(t, "fe", "a", "ufe") },
		},
		// The frontend's download also writes a volume its engine reads: a
		// seed would not produce that output.
		"the download writes another volume": {
			setup: func(t *testing.T, a *mcNode, kube *fake.Clientset) {
				cachedWorker(t, a, kube, "w", "uw", modelFiles)
			},
			fe: func(t *testing.T) *corev1.Pod {
				p := frontendCachePod(t, "fe", "a", "ufe")
				p.Spec.Volumes = append(p.Spec.Volumes, corev1.Volume{Name: "spec", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
				p.Spec.InitContainers[0].VolumeMounts = append(p.Spec.InitContainers[0].VolumeMounts, corev1.VolumeMount{Name: "spec", MountPath: "/spec"})
				p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "spec", MountPath: "/spec"})
				return relabel(t, p)
			},
		},
	} {
		t.Run(name, func(t *testing.T) {
			kube := fake.NewSimpleClientset()
			a := newMCNode(t, kube, "a", map[string]string{})
			tc.setup(t, a, kube)
			fe := tc.fe(t)
			addPod(t, kube, fe)
			a.c.tick(context.Background())
			if a.has(keyOf(fe)) {
				t.Fatal("the frontend's key was linked to an uncertain sibling")
			}
		})
	}
}

// A key of a family a pending or running pod uses is never evicted, a
// sibling of the pod's own key included: the pod's key may share its
// files, or be linked from it next.
func TestModelCacheDoesNotEvictASiblingOfAKeyInUse(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	w := cachedWorker(t, a, kube, "w", "uw", modelFiles)
	if err := kube.CoreV1().Pods(w.Namespace).Delete(context.Background(), w.Name, metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	fe := frontendCachePod(t, "fe", "a", "ufe")
	addPod(t, kube, fe)
	// A budget nothing fits in: every unused key goes.
	a.c.statfs = func(string) (int64, int64, error) { return 1, 1, nil }
	a.c.tick(context.Background())
	if !a.has(keyOf(w)) {
		t.Fatal("the worker's key, the sibling of a key a pod on the node uses, was evicted")
	}
}

// A frontend that downloaded (no sibling at the time) keeps no second copy
// once a sibling it can link is there: its key is linked, not harvested.
func TestModelCacheLinksInsteadOfHarvestingASecondCopy(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	w := cachedWorker(t, a, kube, "w", "uw", modelFiles)
	fe := initDone(frontendCachePod(t, "fe", "a", "ufe"), 0)
	addPod(t, kube, fe)
	a.downloaded(t, fe, modelFiles)
	a.c.tick(context.Background())
	mcEventually(t, "frontend key", func() bool { return a.has(keyOf(fe)) })
	fgen, _, _ := a.c.store.Latest(keyOf(fe))
	wgen, _, _ := a.c.store.Latest(keyOf(w))
	if ino(t, filepath.Join(fgen, modelcache.TreeDir, modelShard)) != ino(t, filepath.Join(wgen, modelcache.TreeDir, modelShard)) {
		t.Fatal("the frontend's download was harvested as a second copy")
	}
}

// Every wrapped init that finishes is counted by model and source, with
// its bytes: a model downloaded by two inits shows source="ngc" twice.
// Labels are the model and source only.
func TestModelCacheCountsEachInitsSourceAndBytes(t *testing.T) {
	defer metrics.SetFirstSightHold(metrics.SetFirstSightHold(0))
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	model := func(p *corev1.Pod) string {
		d, _ := webhook.ResolveModelCacheDownload(context.Background(), testCacheTenants{}, p, 0)
		return d.ShareKey
	}
	get := func(v *prometheus.CounterVec, m, src string) float64 {
		var out dto.Metric
		if err := v.WithLabelValues(m, src).Write(&out); err != nil {
			t.Fatal(err)
		}
		return out.GetCounter().GetValue()
	}
	w := initDone(workerCachePod(t, "w", "a", "uw"), 0)
	m := model(w)
	n0, b0 := get(metrics.ModelCacheSourceInits, m, "ngc"), get(metrics.ModelCacheSourceBytes, m, "ngc")
	s0 := get(metrics.ModelCacheSourceInits, m, "node")
	addPod(t, kube, w)
	a.downloaded(t, w, modelFiles)
	a.c.tick(context.Background())
	mcEventually(t, "harvest", func() bool { return a.has(keyOf(w)) })
	if get(metrics.ModelCacheSourceInits, m, "ngc")-n0 != 1 || get(metrics.ModelCacheSourceBytes, m, "ngc")-b0 != float64(modelBytes()) {
		t.Fatalf("ngc inits +%v bytes +%v", get(metrics.ModelCacheSourceInits, m, "ngc")-n0, get(metrics.ModelCacheSourceBytes, m, "ngc")-b0)
	}
	// A pod that seeded from this node's copy.
	fe := frontendCachePod(t, "fe", "a", "ufe")
	a.downloaded(t, fe, modelFiles) // what the seed wrote
	fe = initDone(fe, 0)
	fe.Status.InitContainerStatuses[0].State.Terminated.Message = modelcache.InitSeeded
	addPod(t, kube, fe)
	a.c.tick(context.Background())
	a.c.tick(context.Background()) // counted once
	if get(metrics.ModelCacheSourceInits, m, "node")-s0 != 1 || get(metrics.ModelCacheSourceInits, m, "ngc")-n0 != 1 {
		t.Fatalf("node inits +%v, ngc +%v; want 1 and 1", get(metrics.ModelCacheSourceInits, m, "node")-s0, get(metrics.ModelCacheSourceInits, m, "ngc")-n0)
	}
}

// A frontend's key linked to its workers' copy, whose pod then downloaded
// anyway: the helper's seed refused the link (the workers' download wrote
// the tree as another user: modelcache.LinkedOwnersMatch) or failed. The
// pod's own download is kept for the key, and the link it could not use is
// removed. Before, the key kept the link forever: every later frontend
// pod refused it too and downloaded the model from the registry again.
func TestModelCacheKeepsTheDownloadOfAPodItsLinkDidNotServe(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	w := cachedWorker(t, a, kube, "w", "uw", modelFiles)
	fe := frontendCachePod(t, "fe", "a", "ufe")
	recipeMakesSiblingsTree(t, a, fe, keyOf(w))
	addPod(t, kube, fe)
	a.c.tick(context.Background())
	if _, m, ok := a.c.store.Latest(keyOf(fe)); !ok || !m.Linked {
		t.Fatalf("fixture: the frontend's key should be linked (have %v, linked %v)", ok, m.Linked)
	}
	fe = initDone(fe, 0)
	a.downloaded(t, fe, modelFiles) // the init reports a download, not a seed
	a.c.tick(context.Background())
	mcEventually(t, "the frontend's own download kept", func() bool {
		_, m, ok := a.c.store.Latest(keyOf(fe))
		return ok && !m.Linked
	})
	// The harvest publishes the download, then removes the link.
	harvestEnded(t, a, fe)
	fgen, _, _ := a.c.store.Latest(keyOf(fe))
	wgen, _, _ := a.c.store.Latest(keyOf(w))
	if ino(t, filepath.Join(fgen, modelcache.TreeDir, modelShard)) == ino(t, filepath.Join(wgen, modelcache.TreeDir, modelShard)) {
		t.Fatal("the frontend's key still serves the worker's files")
	}
	if gens := a.c.store.Generations(keyOf(fe)); len(gens) != 1 {
		t.Fatalf("the frontend's key has %d generations; the unused link should be gone", len(gens))
	}
}

// After its download, a frontend is linked to its workers' copy only if a
// seed of that copy leaves the tree its own download did, owners and modes
// included. A download that left another mode (or, as another user,
// other owners) is kept as the key's own copy.
func TestModelCacheDoesNotLinkADownloadWithOtherOwnersOrModes(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	w := cachedWorker(t, a, kube, "w", "uw", modelFiles)
	fe := initDone(frontendCachePod(t, "fe", "a", "ufe"), 0)
	addPod(t, kube, fe)
	a.downloaded(t, fe, modelFiles)
	if err := os.Chmod(filepath.Join(a.c.podsRoot, "ufe", "volumes", "kubernetes.io~empty-dir", "ngc-models", "model_v1/config.json"), 0o600); err != nil {
		t.Fatal(err)
	}
	a.downloaded(t, fe, nil) // report the tree as it is now
	a.c.tick(context.Background())
	mcEventually(t, "frontend key", func() bool { return a.has(keyOf(fe)) })
	fgen, m, _ := a.c.store.Latest(keyOf(fe))
	wgen, _, _ := a.c.store.Latest(keyOf(w))
	if m.Linked || ino(t, filepath.Join(fgen, modelcache.TreeDir, modelShard)) == ino(t, filepath.Join(wgen, modelcache.TreeDir, modelShard)) {
		t.Fatal("the frontend's key was linked to a copy whose modes differ from its own download's")
	}
}
