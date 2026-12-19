// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"fmt"
	"path"
	"regexp"
	"strconv"
	"strings"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
)

// Compile-cache volume for Helm functions on block storage (mechanism 5 of
// docs/design/helm-shared-model-volume.md). Each pod compiles into its
// local cachedir emptyDir; the first pod of a given engine configuration
// and ordinal that becomes Ready has its cache subtree captured by the
// agent on its node into a sized read-only volume (the model-volume
// machinery with KindCache). Every later pod with the same key gets the
// volume mounted read-only and a seed init copies it into its writable
// cachedir before the engine starts, so torch.compile, Inductor, Triton
// and FlashInfer find their artifacts.
//
// Why per ordinal: in a tensor-parallel group every rank writes rank-
// specific artifacts, and shared paths (autotune results) differ in
// content between ranks (measured 2026-09-29), so caches are never merged.
// A single-pod TP group is ordinal 0 and holds every rank's directory.

// Stamps on a pod whose cachedir the agent captures once it is Ready.
const (
	// CacheCaptureLabel opts the pod into capture.
	CacheCaptureLabel = "nvsnap.io/cache-capture"
	// CacheURIAnnotation carries the cache identity (config hash, ordinal).
	CacheURIAnnotation = "nvsnap.io/cache-uri"
	// CacheVolumeAnnotation names the emptyDir volume holding the cache.
	CacheVolumeAnnotation = "nvsnap.io/cache-volume"
	// CacheSubpathAnnotation is the cache subtree inside that volume.
	CacheSubpathAnnotation = "nvsnap.io/cache-subpath"
)

const (
	cacheSeedVolumeName = "nvsnap-cache-seed"
	cacheSeedInitName   = "nvsnap-seed-cache"
	cacheSeedMount      = "/nvsnap-cache-seed"
	cacheSubdir         = "cache"
	lwsWorkerIndexLabel = "leaderworkerset.sigs.k8s.io/worker-index"
	lwsSizeAnnotation   = "leaderworkerset.sigs.k8s.io/size"
	// A Grove scaling group replica is one multi-pod engine instance (a
	// Dynamo multi-node worker: leader and workers); the pod index is its
	// rank, and the template's pod count is in the pods' environment.
	GroveScalingGroupLabel        = "grove.io/podcliquescalinggroup"
	GroveScalingGroupReplicaLabel = "grove.io/podcliquescalinggroup-replica-index"
	GroveScalingGroupPodLabel     = "grove.io/podcliquescalinggroup-pod-index"
	groveScalingGroupSizeEnv      = "GROVE_PCSG_TEMPLATE_NUM_PODS"
)

var ordinalSuffix = regexp.MustCompile(`-(\d+)$`)

// statefulSetRanks reports whether pod, a StatefulSet's, is a rank of one
// engine its StatefulSet's pods run together: the default, since a chart
// can make its pods one engine in a script the webhook cannot read (the
// kimi-k3 chart starts two pods of one TP 8 engine from start.sh). Not when
// every pod is a whole engine of its own: a Dynamo worker (independentEngine),
// which registers as its own instance, with no flag of an engine spanning
// pods (EngineSpansPods). Such a StatefulSet's replicas are independent:
// each pod is an instance of its own, as a Deployment's replicas are, not
// one instance of as many ranks as replicas (48 workers sharing an etcd
// were one 48-rank instance). Every pod of a StatefulSet has the same
// template, so they all answer the same.
func statefulSetRanks(pod *corev1.Pod) bool {
	for _, o := range pod.OwnerReferences { // as groupSize finds its StatefulSet
		if o.Kind == "StatefulSet" {
			return EngineSpansPods(pod) != "" || !independentEngine(pod)
		}
	}
	return false
}

// dynamoWorkerModule matches a Dynamo engine worker started as a Python
// module (python -m dynamo.vllm, dynamo.trtllm, dynamo.sglang, ...).
var dynamoWorkerModule = regexp.MustCompile(`^dynamo\.[a-z_]+$`)

// independentEngine reports whether a GPU container of pod starts a Dynamo
// engine worker (-m dynamo.<engine>, not the frontend): a whole engine
// that registers as an instance of its own unless it spans pods.
func independentEngine(pod *corev1.Pod) bool {
	for _, c := range pod.Spec.Containers {
		if _, ok := c.Resources.Limits["nvidia.com/gpu"]; !ok {
			continue
		}
		var words []string
		for _, a := range append(append([]string{}, c.Command...), c.Args...) {
			words = append(words, strings.Fields(a)...)
		}
		for i := 0; i+1 < len(words); i++ {
			if words[i] == "-m" && dynamoWorkerModule.MatchString(words[i+1]) && words[i+1] != "dynamo.frontend" {
				return true
			}
		}
	}
	return false
}

// podOrdinal is the pod's index in its group: the Grove scaling group pod
// index, else the LeaderWorkerSet worker index, else, for a rank of a
// StatefulSet engine (statefulSetRanks), its numeric name suffix, else 0.
func podOrdinal(pod *corev1.Pod) int {
	if v, ok := pod.Labels[GroveScalingGroupPodLabel]; ok {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	if v, ok := pod.Labels[lwsWorkerIndexLabel]; ok {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	if !statefulSetRanks(pod) {
		return 0
	}
	if m := ordinalSuffix.FindStringSubmatch(pod.Name); m != nil {
		if n, err := strconv.Atoi(m[1]); err == nil {
			return n
		}
	}
	return 0
}

// cacheURI is the cache set identity: the engine configuration hash. All
// ranks of a group share it; each rank lives in its own directory inside.
func (m *Mutator) cacheURI(pod *corev1.Pod) (string, bool) {
	if m.Composer == nil {
		return "", false
	}
	key := checkpointstore.ShortHash(checkpointstore.ComputeHash(m.Composer.Compose(pod, m.MainContainer)))[:16]
	return "cache://" + key, true
}

// SpecCacheURI is cacheURI of the pod's spec alone, as admission sees it:
// a running pod's status names the resolved image digest, which admission
// does not have. The agent hashes a companion this way to record the
// configuration its replacement is admitted by.
func (m *Mutator) SpecCacheURI(pod *corev1.Pod) (string, bool) {
	spec := pod.DeepCopy()
	spec.Status = corev1.PodStatus{}
	return m.cacheURI(spec)
}

// groupSize is how many ranks the pod's group has: the Grove scaling
// group's pod count, else the LeaderWorkerSet size annotation, else, for a
// rank of a StatefulSet engine (statefulSetRanks), the StatefulSet's
// replicas, else 1. A set is only collected once every rank is ready, so
// this must not guess low. Zero means the controller could not be verified.
func (m *Mutator) groupSize(ctx context.Context, pod *corev1.Pod) int {
	if _, ok := pod.Labels[GroveScalingGroupLabel]; ok {
		for _, c := range pod.Spec.Containers {
			for _, e := range c.Env {
				if e.Name == groveScalingGroupSizeEnv {
					if n, err := strconv.Atoi(e.Value); err == nil && n > 0 {
						return n
					}
				}
			}
		}
	}
	if v, ok := pod.Annotations[lwsSizeAnnotation]; ok {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	for _, o := range pod.OwnerReferences {
		if o.Kind != "StatefulSet" || !statefulSetRanks(pod) {
			continue
		}
		if m.Kube == nil {
			return 0
		}
		sts, err := m.Kube.AppsV1().StatefulSets(pod.Namespace).Get(ctx, o.Name, metav1.GetOptions{})
		if err == nil && (o.UID == "" || o.UID == sts.UID) && sts.Spec.Replicas != nil && *sts.Spec.Replicas > 0 {
			return int(*sts.Spec.Replicas)
		}
		m.logger().WithError(err).WithField("statefulset", pod.Namespace+"/"+o.Name).Warn("cache volume: group size unknown; skipping group admission")
		return 0
	}
	return 1
}

// cacheVolumePatches decorates a Block-mode model-volume reader with the
// compile-cache volume: complete, the read-only claim is minted in the
// pod's namespace and a seed init fills the cachedir from it; otherwise
// the pod is marked for capture. patches are the admission's patches so
// far; the result extends them.
func (m *Mutator) cacheVolumePatches(ctx context.Context, pod *corev1.Pod, main *corev1.Container, log logrus.FieldLogger, patches []PatchOp) []PatchOp {
	if m.CacheVolume == nil || m.CacheDir == "" {
		return patches
	}
	uri, ok := m.cacheURI(pod)
	if !ok {
		return patches
	}
	// The agent cannot reconstruct the original config hash from a
	// mutated pod. Keep its tenant explicit so every collector and
	// peer can verify the sharing boundary independently of the hash.
	scope, err := m.CacheVolume.Scope(ctx, pod.Namespace)
	if err != nil {
		log.WithError(err).Warn("cache volume: tenant unknown; pod compiles locally")
		return patches
	}
	uri = modelvolume.ScopedURI(scope, uri)
	log = log.WithField("cache", uri)
	size := m.groupSize(ctx, pod)
	if size == 0 {
		return patches
	}
	st, err := m.CacheVolume.Lookup(ctx, uri)
	if err != nil {
		log.WithError(err).Warn("cache volume: lookup failed; pod compiles locally")
		return patches
	}
	mp := newMetaPatcher(pod)
	switch {
	case st.Complete:
		if m.ViewMinter == nil {
			return patches
		}
		// The seed writes the cachedir as the app mounts it, never the
		// volume's root; a mount it cannot match is not seeded.
		dst, ok := cachedirWriteMount(pod, main, m.CacheDir, patches)
		if !ok {
			log.Warn("cache volume: the app's cachedir mount cannot be matched (read-only, subPathExpr, more than one, or not an emptyDir of the pod); pod compiles locally")
			return patches
		}
		// The view is the served generation's own, so the pod seeds from
		// the generation it is stamped with below.
		claim := m.CacheVolume.Cfg.GenerationReadOnlyClaimName(uri, st.Generation)
		if err := m.ViewMinter.MintReadOnlyFromPVLabels(ctx, st.PrimaryPV, m.CacheVolume.Cfg.GenerationReadOnlyPVName(uri, pod.Namespace, st.Generation), claim, pod.Namespace, m.CacheVolume.Cfg.ReadOnlyLabels(uri)); err != nil {
			log.WithError(err).Warn("cache volume: mint read-only claim failed; pod compiles locally")
			return patches
		}
		if err := m.CacheVolume.TouchLastUsed(ctx, st.PrimaryPV); err != nil {
			log.WithError(err).Warn("cache volume: record last use failed")
		}
		ordinal := podOrdinal(pod)
		patches = append(patches, mp.annotation(CacheURIAnnotation, uri)...)
		patches = append(patches, mp.annotation(modelvolume.CacheOrdinalAnnotation, strconv.Itoa(ordinal))...)
		// The same group identity a capture pod carries, so a warm rank can
		// be measured, listed and streamed by the agents when the set is
		// refreshed (docs/ARCHITECTURE.md, section 7).
		patches = append(patches, mp.label(modelvolume.CacheKeyLabel, modelvolume.Key(uri))...)
		patches = append(patches, mp.annotation(modelvolume.CacheGroupSizeAnnotation, strconv.Itoa(size))...)
		patches = append(patches, mp.annotation(modelvolume.CacheSeedGenerationAnnotation, strconv.Itoa(st.Generation))...)
		patches = append(patches, mp.annotation(CacheVolumeAnnotation, cacheDirVolumeName)...)
		// The tree the seed writes, in the volume: under the app's own
		// subPath, where the agent reads it.
		patches = append(patches, mp.annotation(CacheSubpathAnnotation, path.Join(dst.SubPath, cacheSubdir))...)
		patches = append(patches, PatchOp{Op: "add", Path: "/spec/volumes/-", Value: corev1.Volume{Name: cacheSeedVolumeName, VolumeSource: corev1.VolumeSource{
			PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: claim, ReadOnly: true}}}})
		// The pod's own rank directory of the set lands in its cachedir
		// (reader_steps.go): the engine then finds its compile caches at
		// the same path, writable. A set that kept the engine's owners
		// and modes is seeded with them, as root, so the files are as a
		// restored engine left them at its capture; an older set, whose
		// copies were made root's, is opened to the engine's user instead.
		posture := inheritPosture
		if st.OwnersKept {
			posture = rootPosture
		}
		seed := seedStep(cacheSeedInitName, main, volumeAt{Volume: cacheSeedVolumeName, Path: cacheSeedMount}, strconv.Itoa(ordinal),
			dst, cacheSubdir, fmt.Sprintf("rank %d", ordinal), posture, st.OwnersKept)
		patches = m.withHelperVolume(pod, appendInits(pod, patches, seed))
		log.WithField("claim", claim).Info("cache volume: complete; seeding the cachedir from the read-only claim")
		return patches
	case st.Failed:
		log.Info("cache volume: recent capture failure recorded; pod compiles locally")
		return patches
	default:
		// Collected from the tree the app writes: under its own subPath.
		// An app mount that cannot be matched, or a volume that is not an
		// emptyDir of the pod (the agent reads only those), is not collected.
		at, ok := cachedirWriteMount(pod, main, m.CacheDir, patches)
		if !ok {
			log.Warn("cache volume: the app's cachedir mount cannot be matched (read-only, subPathExpr, more than one, or not an emptyDir of the pod); not collecting it")
			return patches
		}
		patches = append(patches, mp.label(CacheCaptureLabel, "true")...)
		patches = append(patches, mp.label(modelvolume.CacheKeyLabel, modelvolume.Key(uri))...)
		patches = append(patches, mp.annotation(CacheURIAnnotation, uri)...)
		patches = append(patches, mp.annotation(modelvolume.CacheOrdinalAnnotation, strconv.Itoa(podOrdinal(pod)))...)
		patches = append(patches, mp.annotation(modelvolume.CacheGroupSizeAnnotation, strconv.Itoa(size))...)
		patches = append(patches, mp.annotation(CacheVolumeAnnotation, cacheDirVolumeName)...)
		patches = append(patches, mp.annotation(CacheSubpathAnnotation, path.Join(at.SubPath, cacheSubdir))...)
		log.WithFields(logrus.Fields{"ordinal": podOrdinal(pod), "group_size": size}).Info("cache volume: no set yet; rank marked for collection after Ready")
		return patches
	}
}
