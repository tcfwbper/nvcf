// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/election"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

// electionPatches is the admission decision for a model workload that
// carries no explicit restore-from (docs/ARCHITECTURE.md, section 7):
//
//   - a promoted cachedir capture exists for the composed hash: restore.
//   - otherwise elect. The leader gets the capture decoration and the
//     capture label so the watcher picks it up; followers get the restore
//     decoration against the claim the promote will bind, plus a
//     scheduling gate nvsnap-server removes on ready.
//
// The hash includes the GPU compute capability the pod will run on, which
// must be established at admission (election.ArchScope), and every pod
// the election decorates is pinned to it: a compile cache built for one
// architecture is never shared with another.
//
// Returns (nil, nil) when the pod is not a model workload, the election is
// off, its architecture is not established, or the pod is better left to
// the existing paths. Every returned patch set starts with the hash stamp,
// so the watcher captures under the same hash the followers were
// decorated against.
func (m *Mutator) electionPatches(ctx context.Context, pod *corev1.Pod) ([]PatchOp, error) {
	// The election picks one pod to take a cachedir capture for the rest;
	// with CRIU capture there is none to take.
	if m.CRIUCapture || m.Elector == nil || m.ArchScope == nil || m.Composer == nil || m.CacheDir == "" || m.L2Backend == nil {
		return nil, nil
	}
	modelID, ok := rootfsonly.IsModelWorkload(pod, m.MainContainer)
	if !ok {
		return nil, nil
	}
	cc, ok, err := m.ArchScope.ComputeCapability(ctx, pod)
	if err != nil {
		return nil, fmt.Errorf("establish the GPU architecture: %w", err)
	}
	if !ok {
		m.logger().WithFields(logrus.Fields{"pod": election.PodIdentity(pod), "model": modelID}).
			Info("election: the GPU nodes the pod may run on do not share one labelled compute capability; cold path")
		return nil, nil
	}
	in := m.Composer.Compose(pod, m.MainContainer)
	in.GPUComputeCapability = cc
	hash := checkpointstore.ComputeHash(in)
	log := m.logger().WithFields(logrus.Fields{
		"pod":    election.PodIdentity(pod),
		"hash":   checkpointstore.ShortHash(hash),
		"model":  modelID,
		"gpu_cc": cc,
	})

	mp := newMetaPatcher(pod)
	manifest, statErr := m.Backend.Stat(ctx, hash)
	switch {
	case statErr == nil:
		if manifest.CaptureMethod != "cachedir" {
			log.WithField("method", manifest.CaptureMethod).Info("election: existing capture is not cachedir; leaving pod to the explicit paths")
			return nil, nil
		}
		if why := m.restoreScopeMismatch(ctx, pod, manifest); why != "" {
			log.WithField("reason", why).Warn("election: promoted capture refused; cold start")
			return nil, nil
		}
		patches, restoreErr := m.tryL2CacheDir(ctx, pod, hash, manifest)
		if errors.Is(restoreErr, errCachedirNotDecorated) {
			log.WithError(restoreErr).Info("election: the pod refuses the cachedir restore; admitting unchanged")
			return nil, nil
		}
		if restoreErr == nil && patches != nil {
			log.Info("election: promoted capture exists; restoring")
			return append(mp.stamp(hash, election.RoleRestore, cc), patches...), nil
		}
		if restoreErr != nil && !errors.Is(restoreErr, checkpointstore.ErrNotFound) {
			return nil, fmt.Errorf("restore from existing capture: %w", restoreErr)
		}
		// A manifest without a bound claim: promote pending or failed. A
		// leader elected now would skip the capture (hash exists) and never
		// promote, leaving followers gated until the deadline. Stay out.
		log.Info("election: capture exists but its volume is not bound; admitting unchanged")
		return nil, nil
	case !errors.Is(statErr, checkpointstore.ErrNotFound):
		return nil, fmt.Errorf("backend stat: %w", statErr)
	}

	// Only a pod the capture can read is elected (or gated behind one):
	// with the leader's decoration, its main container mounts the cachedir
	// volume the capturer reads (rootfsonly.CachedirVolume, the capturer's
	// own rule). One whose cachedir volume is a sidecar's, or that mounts
	// one of its own elsewhere, would hold the lease and never capture.
	// The decoration judged here is the one the leader gets: nothing it
	// reads (a ConfigMap of the pod's env) is read again after the
	// election, where a failed read would leave a leader that cannot be
	// captured.
	capture := m.cacheDirCapturePatchesFor(ctx, pod, true)
	probe, err := applyPatchOps(pod, capture)
	if err != nil {
		return nil, fmt.Errorf("judge the capture decoration: %w", err)
	}
	// The live credential check recognises only the managed emptyDir.
	if cls, ok := rootfsonly.CachedirVolume(&probe.Spec, m.MainContainer, m.CacheDir); !ok ||
		cls.Name != cacheDirVolumeName || cls.VolumeType != "emptyDir" || len(CachedirEnvDenied(probe)) != 0 {
		log.Info("election: the main container would not mount the cachedir the capture reads; not elected, admitting unchanged")
		return nil, nil
	}

	role, id, err := m.Elector.Elect(ctx, hash, pod)
	if err != nil {
		return nil, err
	}
	switch role {
	case election.RoleLeader:
		patches := mp.stamp(hash, election.RoleLeader, cc)
		patches = append(patches, mp.annotation(election.ElectionIDAnnotation, id)...)
		patches = append(patches, mp.label(CaptureLabel, "true")...)
		patches = append(patches, capture...)
		log.WithField("election_id", id).Info("election: leader; capture decoration applied")
		return patches, nil
	case election.RoleFollower:
		pending, ok := m.L2Backend.(checkpointstore.PendingMounter)
		if !ok {
			log.Info("election: follower but the L2 backend cannot name the claim ahead of promote; cold start")
			return nil, nil
		}
		pm, ok := pending.PendingMountSpec(hash, cacheDirVolumeMeta(m.CacheDir, pod.Namespace))
		if !ok {
			log.Info("election: follower but storage is per-pod clone; cold start")
			return nil, nil
		}
		patches := mp.stamp(hash, election.RoleFollower, cc)
		patches = append(patches, mp.label(election.GatedLabel, "true")...)
		restore, err := m.cacheDirRestorePatches(ctx, pod, pm.Volume, m.cacheEnvFor(m.CacheDir+"/cache", m.CacheDir+"/model"))
		if errors.Is(err, errCachedirNotDecorated) || (err == nil && restore == nil) {
			log.WithError(err).Info("election: follower refuses the cachedir restore (it carries the cache mount); admitting unchanged")
			return nil, nil
		}
		if err != nil {
			return nil, err
		}
		patches = append(patches, restore...)
		patches = append(patches, gatePatch(pod))
		if m.L2WaitImage != "" {
			patches = prependInit(pod, patches, buildL2WaitContainer(m.L2WaitImage, m.NvSnapServerURL, hash, m.L2WaitTimeout))
		}
		log.WithField("claim", pm.Volume.PersistentVolumeClaim.ClaimName).Info("election: follower; gated until the capture is promoted")
		return patches, nil
	default:
		return nil, fmt.Errorf("election returned unknown role %q", role)
	}
}

// metaPatcher sets labels and annotations on the admitted pod, creating
// each map at most once. A second "add" of the map path would replace
// the map and drop the keys set before it.
type metaPatcher struct {
	pod          *corev1.Pod
	bootstrapped map[string]bool
}

func newMetaPatcher(pod *corev1.Pod) *metaPatcher {
	return &metaPatcher{pod: pod, bootstrapped: map[string]bool{}}
}

func (mp *metaPatcher) set(mapPath string, existing map[string]string, key, value string) []PatchOp {
	var patches []PatchOp
	if existing == nil && !mp.bootstrapped[mapPath] {
		mp.bootstrapped[mapPath] = true
		patches = append(patches, PatchOp{Op: "add", Path: mapPath, Value: map[string]string{}})
	}
	return append(patches, PatchOp{Op: "add", Path: mapPath + "/" + strings.ReplaceAll(key, "/", "~1"), Value: value})
}

func (mp *metaPatcher) label(key, value string) []PatchOp {
	return mp.set("/metadata/labels", mp.pod.Labels, key, value)
}

func (mp *metaPatcher) annotation(key, value string) []PatchOp {
	return mp.set("/metadata/annotations", mp.pod.Annotations, key, value)
}

// stamp records the composed hash (annotation full, label short) and the
// role on the pod, and pins it to the compute capability cc the hash was
// composed for.
func (mp *metaPatcher) stamp(hash string, role election.Role, cc string) []PatchOp {
	patches := mp.annotation(election.HashAnnotation, hash)
	patches = append(patches, mp.annotation(election.RoleAnnotation, string(role))...)
	patches = append(patches, mp.label(election.HashLabel, checkpointstore.ShortHash(hash))...)
	pin := election.ArchPin(cc)
	for _, k := range []string{election.ComputeMajorLabel, election.ComputeMinorLabel} {
		if v, ok := pin[k]; ok {
			patches = append(patches, mp.set("/spec/nodeSelector", mp.pod.Spec.NodeSelector, k, v)...)
		}
	}
	return patches
}

// gatePatch adds the wait-for-cache scheduling gate. Gates may only be
// removed after creation, so this is the one moment to add it.
func gatePatch(pod *corev1.Pod) PatchOp {
	gate := corev1.PodSchedulingGate{Name: election.GateName}
	if pod.Spec.SchedulingGates == nil {
		return PatchOp{Op: "add", Path: "/spec/schedulingGates", Value: []corev1.PodSchedulingGate{gate}}
	}
	return PatchOp{Op: "add", Path: "/spec/schedulingGates/-", Value: gate}
}
