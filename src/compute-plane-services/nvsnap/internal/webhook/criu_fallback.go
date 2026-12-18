// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

// A configuration CRIU cannot serve falls back to the caches
// (docs/design/CRIU-CAPTURE-FALLBACK.md §2.2 and §2.7). Its group record
// says why: the capture failed, its restore failed, or the workload does
// not start under the gpushare library. Its GPU pods then get the
// cachedir a cluster without CRIU gives them, the agent on each rank's
// node captures that rank's cachedir into the checkpoint directory, and a
// later pod of the rank is seeded from the capture, fetched to its node
// the way a checkpoint is.

import (
	"context"
	"path"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
)

const (
	// CaptureMethodAnnotation names how a pod of a CRIU cluster is captured
	// when it is not by CRIU: "cachedir" for a fallback pod.
	CaptureMethodAnnotation = "nvsnap.io/capture-method"
	// FallbackReasonAnnotation is the group record state that made the pod
	// fall back; the agent captures the cachedir of a pod that carries it.
	FallbackReasonAnnotation = "nvsnap.io/fallback-reason"
	// FallbackCaptureAnnotation names the cachedir capture a fallback pod
	// is seeded from; the agent on its node fetches it.
	FallbackCaptureAnnotation = "nvsnap.io/fallback-capture"

	// FallbackGPUShareFailed is the reason under which the gpushare library
	// is left out: the workload does not start under it.
	FallbackGPUShareFailed = "gpushare-failed"
	// FallbackDriver is the reason of a configuration the cluster's GPU
	// drivers keep from CRIU (the agent's driver gate): too old, or more
	// than one major. The gpushare library is left out too: nothing is
	// captured with it.
	FallbackDriver = "driver"
	// FallbackScope starts without a seed when admission cannot read
	// the namespace to identify its capture or a previous refusal.
	FallbackScope = "scope-unavailable"
	// FallbackNSCold is the reason of a GPU pod that namespace capture
	// admitted cold although its function version has a record (refused,
	// blocked, no session, or left out of a restore): it gets the cold
	// namespace cachedir (nscold.go), and keeps the gpushare library.
	FallbackNSCold = metrics.FallbackNSCold

	// FallbackCapturePrefix starts the name of every cachedir capture in
	// the checkpoint directory: cachedir-<configuration key>-<rank>.
	FallbackCapturePrefix = "cachedir-"
	// FallbackReadySubdir holds, under the checkpoint directory, one
	// directory per capture; the agent writes FallbackReadyFile in it once
	// the capture is whole on the node. A pod mounts only its own.
	FallbackReadySubdir = ".cachedir-ready"
	// FallbackReadyFile is the marker in it.
	FallbackReadyFile = "ready"
	// FallbackManifestFile is the file beside a capture's tree listing
	// what it holds: its files, directories and symbolic links, which the
	// seed makes.
	FallbackManifestFile = "nvsnap-cachedir.json"
	// FallbackCaptureTree is the cachedir's copy inside a capture, beside
	// the capture's manifest.
	FallbackCaptureTree = "tree"

	fallbackCaptureVolume = "nvsnap-fallback-capture"
	fallbackReadyVolume   = "nvsnap-fallback-ready"
	fallbackCaptureMount  = "/nvsnap-fallback-capture"
	fallbackReadyMount    = "/nvsnap-fallback-ready"
	fallbackSeedInit      = "nvsnap-seed-fallback"
	// fallbackSeedDeadline bounds the wait for the capture to reach the
	// node, in seconds: past it the engine starts as it would have,
	// compiling.
	fallbackSeedDeadline = 900
)

// CRIUFallback is why a configuration falls back, and the capture of the
// pod's rank to seed it from.
type CRIUFallback struct {
	// Reason is the group record state (failed, restore-failed or
	// gpushare-failed), FallbackDriver, or FallbackScope.
	Reason string
	// Capture is the complete cachedir capture of the pod's rank, a
	// directory of the checkpoint directory; "" for none yet.
	Capture string
	// Generation is the generation of Capture the rank record names, read
	// at admission: the only one the pod's seed installs. A capture with
	// none is not seeded.
	Generation string
	// NSCold is the seed of a FallbackNSCold pod (nscold.go): the
	// capture's bytes and the identity its seed is given; nil for v1.
	NSCold *NSColdSeed
}

// FallbackCaptureID is the name of the cachedir capture of rank ordinal of
// the configuration whose group record key is key.
func FallbackCaptureID(key string, ordinal int) string {
	return FallbackCapturePrefix + key + "-" + strconv.Itoa(ordinal)
}

// validFallbackCapture reports a capture name the webhook may turn into a
// host path: one segment, of the capture prefix.
func validFallbackCapture(id string) bool {
	return strings.HasPrefix(id, FallbackCapturePrefix) && !strings.ContainsAny(id, "/\x00") && id != "." && id != ".."
}

// validFallbackGeneration reports a generation the seed may be given: a
// manifest digest, 64 lower-case hex digits.
func validFallbackGeneration(gen string) bool {
	if len(gen) != 64 {
		return false
	}
	for _, c := range gen {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

type driverFallbackKey struct{}

// DriverFallbackRequested reports a driver refusal for this admission.
// The agent still checks the namespace scope and the seed generation.
func DriverFallbackRequested(ctx context.Context) bool {
	requested, _ := ctx.Value(driverFallbackKey{}).(bool)
	return requested
}

// criuFallback reports whether pod's configuration falls back, and how.
// Only a GPU pod admitted fresh on a CRIU cluster can: a restore
// placeholder is CRIU's. A driver refusal selects the driver fallback.
// With no v1 reason, cold namespace pods can use the compile cache.
func (m *Mutator) criuFallback(ctx context.Context, pod *corev1.Pod, nsa nsAdmission) (CRIUFallback, bool) {
	if !m.CRIUCapture || m.CRIUFallback == nil || m.CacheDir == "" || gpuRequest(pod) == 0 {
		return CRIUFallback{}, false
	}
	if pod.Annotations[RestoreFromAnnotation] != "" || pod.Annotations[CRIUGroupAnnotation] != "" {
		return CRIUFallback{}, false
	}
	uri, ok := m.cacheURI(pod)
	if !ok {
		return CRIUFallback{}, false
	}
	if nsa.driverFallback {
		ctx = context.WithValue(ctx, driverFallbackKey{}, true)
	}
	fb, ok := m.CRIUFallback(ctx, pod.Namespace, CRIUURI(uri, pod), podOrdinal(pod), ProcessConfig(pod))
	if !ok || fb.Reason == "" {
		if nsa.cold {
			return m.nsColdFallback(ctx, pod, CRIUURI(uri, pod))
		}
		return CRIUFallback{}, false
	}
	if fb.Capture != "" && (!validFallbackCapture(fb.Capture) || !validFallbackGeneration(fb.Generation)) {
		fb.Capture, fb.Generation = "", ""
	}
	return fb, true
}

type criuFallbackKey struct{}

// withCRIUFallback carries the admission's fallback decision to the
// branches that decorate the pod's cachedir.
func withCRIUFallback(ctx context.Context, fb CRIUFallback) context.Context {
	return context.WithValue(ctx, criuFallbackKey{}, fb)
}

// criuFallbackOf returns the admission's fallback decision, if any.
func criuFallbackOf(ctx context.Context) (CRIUFallback, bool) {
	fb, ok := ctx.Value(criuFallbackKey{}).(CRIUFallback)
	return fb, ok
}

// fallbackPatches stamps a fallback pod and, when its rank has a complete
// capture, seeds its cachedir from it: the capture's directory on the node
// and its ready directory are mounted into an init container that waits
// for the agent to have the capture whole on the node, then copies it into
// the cachedir. The pod's containers never see the checkpoint directory.
// The cachedir volume and its mount are the caller's: prior are the
// admission's patches so far, which may add them. The seed writes the
// cachedir as the app mounts it (cachedirWriteMount); a mount it cannot
// match keeps the capture from being seeded, and the pod starts cold.
func (m *Mutator) fallbackPatches(pod *corev1.Pod, main *corev1.Container, fb CRIUFallback, prior []PatchOp) []PatchOp {
	mp := newMetaPatcher(pod)
	patches := mp.annotation(CaptureMethodAnnotation, "cachedir")
	patches = append(patches, mp.annotation(FallbackReasonAnnotation, fb.Reason)...)
	if fb.Capture == "" {
		return patches
	}
	root := m.CheckpointHostRoot
	if root == "" {
		return patches
	}
	dst, ok := cachedirWriteMount(pod, main, m.CacheDir, prior)
	if !ok {
		m.logger().WithField("pod", pod.Namespace+"/"+pod.Name).
			Warn("CRIU fallback: the app's cachedir mount cannot be matched (read-only, subPathExpr, more than one, or not an emptyDir of the pod); not seeding the capture")
		return patches
	}
	patches = append(patches, mp.annotation(FallbackCaptureAnnotation, fb.Capture)...)
	orCreate := corev1.HostPathDirectoryOrCreate
	// Names no volume of the pod has: a second volume of one name makes
	// the pod invalid.
	captureVol := freeVolumeName(pod, fallbackCaptureVolume)
	readyVol := freeVolumeName(pod, fallbackReadyVolume, captureVol)
	vols := []corev1.Volume{
		{Name: captureVol, VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{
			Path: path.Join(root, fb.Capture), Type: &orCreate}}},
		{Name: readyVol, VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{
			Path: path.Join(root, FallbackReadySubdir, fb.Capture), Type: &orCreate}}},
	}
	for i := range vols {
		patches = append(patches, PatchOp{Op: "add", Path: "/spec/volumes/-", Value: vols[i]})
	}
	// Root reads the capture whatever owners the fetch left; the copy is
	// the pod's scratch and is opened to the engine's user: readable by
	// all, files writable only by their owner, each mode given through
	// the descriptor of the entry made.
	seed := seedStep(fallbackSeedInit, main, volumeAt{Volume: captureVol, Path: fallbackCaptureMount}, FallbackCaptureTree,
		dst, "", "fallback cache "+fb.Capture, rootPosture, false)
	seed.Command = append(seed.Command, "--marker", path.Join(fallbackReadyMount, FallbackReadyFile),
		"--deadline", strconv.Itoa(fallbackSeedDeadline), "--links", path.Join(fallbackCaptureMount, FallbackManifestFile),
		"--generation", fb.Generation)
	seed.VolumeMounts = append(seed.VolumeMounts, corev1.VolumeMount{Name: readyVol, MountPath: fallbackReadyMount, ReadOnly: true})
	return m.withHelperVolume(pod, appendInits(pod, patches, seed))
}
