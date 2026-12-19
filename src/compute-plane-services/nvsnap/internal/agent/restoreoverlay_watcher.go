/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Pod-delete watcher for OverlayFS cleanup (nvsnap#194).
//
// The webhook prepares an overlay per (pod UID, extract path) at
// admission time. Without a teardown path the agent would accumulate
// orphan overlay mounts + scratch trees on every pod cycle. This
// watcher subscribes to pod DELETE events for pods carrying the
// restore-from annotation and calls OverlayManager.Cleanup.
//
// A startup Sweep against the current live pod set covers the case
// where the agent crashed mid-flight and left mounts behind.

package agent

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/tools/cache"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// overlaySweepInterval is the cadence at which the agent re-runs Sweep
// against the live restore-pod set, on top of the startup sweep and the
// per-event Cleanup. Catches leaks from missed DELETE events (informer
// down during a delete) and from overlays the webhook keyed under a
// stale ns_name after a CREATE→DELETE→CREATE on the same pod name.
const overlaySweepInterval = 5 * time.Minute

// startOverlayWatcher starts a goroutine that:
//
//  1. Sweeps scratch trees missing from the live set.
//  2. Cleans up overlays and prep jobs on each restore pod deletion.
//  3. Re-runs Sweep every overlaySweepInterval. Catches leaks from
//     missed DELETE events (informer outage, agent restart between
//     CREATE and DELETE — observed 2026-06-08 when the v0.0.45 rollout
//     left an overlay live for a deleted pod the new agent never saw).
//
// kubeClient is nil-tolerated: the function logs and returns without
// starting the goroutine. Callers wire this in after they've populated
// a.kubeClient.
func (a *Agent) startOverlayWatcher(ctx context.Context, kubeClient kubernetes.Interface) error {
	if a.overlay == nil {
		return errors.New("startOverlayWatcher: overlay manager not initialised")
	}
	if kubeClient == nil {
		a.log.Warn("startOverlayWatcher: nil kubeClient, skipping cleanup without a live pod list")
		return nil
	}

	// An inline admission can mount during LIST, before CREATE commits.
	// Require absence on two successful sweeps at least one tick apart.
	var previous map[string]struct{}
	sweep := func() {
		alive, err := liveRestorePodKeys(ctx, kubeClient, a.overlay.Root, "")
		if err != nil {
			a.log.WithError(err).Warn("overlay-watcher: list pods failed")
			return
		}
		next := make(map[string]struct{})
		err = a.overlay.sweep(alive, func(key string) error {
			next[key] = struct{}{}
			if _, missed := previous[key]; !missed {
				return nil
			}
			return a.cleanupOverlay(key)
		})
		previous = next
		if err != nil {
			a.log.WithError(err).Warn("overlay-watcher: sweep failed")
		}
	}
	sweep()

	factory := informers.NewSharedInformerFactoryWithOptions(
		kubeClient, 30*time.Second,
	)
	informer := factory.Core().V1().Pods().Informer()
	if _, err := informer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		DeleteFunc: func(obj any) { a.handleOverlayPodDelete(obj) },
	}); err != nil {
		return fmt.Errorf("AddEventHandler: %w", err)
	}

	go func() {
		factory.Start(ctx.Done())
		if !cache.WaitForCacheSync(ctx.Done(), informer.HasSynced) {
			a.log.Warn("overlay-watcher: informer cache sync failed")
			return
		}
		a.log.Info("overlay-watcher: running")

		// Periodic safety-net sweep: if an event was missed or the agent
		// missed a delete during its own restart window, this catches up
		// after two consecutive misses.
		ticker := time.NewTicker(overlaySweepInterval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				sweep()
			}
		}
	}()
	return nil
}

func (a *Agent) cleanupOverlay(key string) error {
	if a.prepJobs != nil {
		return a.prepJobs.Cleanup(key)
	}
	return a.overlay.Cleanup(key)
}

func (a *Agent) handleOverlayPodDelete(obj any) {
	pod, ok := podFromDeleteObj(obj)
	if !ok || pod == nil || a.kubeClient == nil {
		return
	}
	keys := overlayKeys(pod, a.overlay.Root)
	if len(keys) == 0 {
		return
	}
	// A second pod may name the same hostPath. Check all current references
	// in this namespace before processing a stale delete or tombstone.
	live, err := liveRestorePodKeys(context.Background(), a.kubeClient, a.overlay.Root, pod.Namespace)
	if err != nil {
		a.log.WithError(err).Warn("overlay-watcher: delete postponed until sweep")
		return
	}
	for _, key := range keys {
		if _, used := live[key]; used {
			continue
		}
		if cleanupErr := a.cleanupOverlay(key); cleanupErr != nil {
			a.log.WithError(cleanupErr).WithField("overlayKey", key).Warn("overlay-watcher: cleanup failed")
		}
	}
}

// CREATE admission may not have a pod UID. Recover its generated key from
// the immutable hostPath in the admitted spec. Never derive a deletion key
// from a reusable pod name or mutable annotation.
func overlayKeys(pod *corev1.Pod, root string) []string {
	var keys []string
	seen := map[string]bool{}
	_, restore := pod.Annotations[webhook.RestoreFromAnnotation]
	if pod.UID != "" && restore {
		keys = append(keys, string(pod.UID))
		seen[string(pod.UID)] = true
	}
	for i := range pod.Spec.Volumes {
		v := &pod.Spec.Volumes[i]
		if v.HostPath == nil || pod.Namespace == "" {
			continue
		}
		rel, err := filepath.Rel(root, v.HostPath.Path)
		if err != nil {
			continue
		}
		k, rest, ok := strings.Cut(rel, "/")
		if !ok || (rest != "merged" && !strings.HasPrefix(rest, "merged/")) {
			continue
		}
		if seen[k] {
			continue
		}
		if k != "" && k == string(pod.UID) {
			keys = append(keys, k)
			seen[k] = true
			continue
		}
		suffix, ok := strings.CutPrefix(k, pod.Namespace+"__")
		if !ok || len(suffix) != 32 {
			continue
		}
		if _, err := hex.DecodeString(suffix); err == nil {
			keys = append(keys, k)
			seen[k] = true
		}
	}
	return keys
}

// podFromDeleteObj unwraps the two shapes a Delete event hands you:
// the *corev1.Pod itself, or a cache.DeletedFinalStateUnknown when the
// informer missed the delete and is catching up.
func podFromDeleteObj(obj any) (*corev1.Pod, bool) {
	if pod, ok := obj.(*corev1.Pod); ok {
		return pod, true
	}
	tomb, ok := obj.(cache.DeletedFinalStateUnknown)
	if !ok {
		return nil, false
	}
	pod, ok := tomb.Obj.(*corev1.Pod)
	return pod, ok
}

// liveRestorePodKeys includes legacy namespace_name keys only for retention.
// Sweep reclaims them when the name is no longer live.
func liveRestorePodKeys(ctx context.Context, kc kubernetes.Interface, root, ns string) (map[string]struct{}, error) {
	listCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	pods, err := kc.CoreV1().Pods(ns).List(listCtx, metav1.ListOptions{})
	if err != nil {
		return nil, err
	}
	out := make(map[string]struct{}, 2*len(pods.Items))
	for i := range pods.Items {
		p := &pods.Items[i]
		for _, key := range overlayKeys(p, root) {
			out[key] = struct{}{}
		}
		if p.Namespace != "" && p.Name != "" {
			out[p.Namespace+"_"+p.Name] = struct{}{}
		}
	}
	return out, nil
}
