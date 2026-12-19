// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"fmt"
	"time"

	corev1 "k8s.io/api/core/v1"
)

// WarmSince is when member p became warm: Running, every container
// running and started, none restarted, and its own containers ready
// (ContainersReady: every container's readiness probe passes, a container
// without one once it runs; readiness gates, the capture hold among them,
// are not containers and do not count). why says what is missing when it
// is not warm.
func WarmSince(p *corev1.Pod) (since time.Time, why string) {
	return heldWarmSince(p, nil)
}

// HeldWorker is a member's worker container that reported itself held,
// and since when (WorkerState.Since): its inference was ready then.
type HeldWorker struct {
	PodUID    string
	Container string
	Since     time.Time
}

// heldWarmSince is WarmSince; for a pod whose worker is held (hw), the
// worker's readiness does not count (it reports NotReady while held), every
// other container must be ready, and the pod is warm since the worker's
// report.
func heldWarmSince(p *corev1.Pod, hw *HeldWorker) (since time.Time, why string) {
	if p.Status.Phase != corev1.PodRunning {
		return time.Time{}, fmt.Sprintf("pod %s is %s", p.Name, p.Status.Phase)
	}
	if len(p.Status.ContainerStatuses) < len(p.Spec.Containers) {
		return time.Time{}, fmt.Sprintf("pod %s: not every container has started", p.Name)
	}
	for _, cs := range p.Status.InitContainerStatuses {
		if cs.RestartCount > 0 {
			return time.Time{}, fmt.Sprintf("pod %s: init container %s restarted", p.Name, cs.Name)
		}
	}
	for _, cs := range p.Status.ContainerStatuses {
		if cs.RestartCount > 0 {
			return time.Time{}, fmt.Sprintf("pod %s: container %s restarted", p.Name, cs.Name)
		}
		if cs.State.Running == nil || cs.Started == nil || !*cs.Started {
			return time.Time{}, fmt.Sprintf("pod %s: container %s is not running", p.Name, cs.Name)
		}
	}
	if hw != nil {
		if !ownContainersReady(p, hw.Container) {
			return time.Time{}, fmt.Sprintf("pod %s: containers not ready", p.Name)
		}
		return hw.Since, ""
	}
	for _, c := range p.Status.Conditions {
		if c.Type == corev1.ContainersReady {
			if c.Status != corev1.ConditionTrue {
				return time.Time{}, fmt.Sprintf("pod %s: containers not ready", p.Name)
			}
			return c.LastTransitionTime.Time, ""
		}
	}
	return time.Time{}, fmt.Sprintf("pod %s: containers not ready", p.Name)
}

// restartedMember names a member any of whose containers restarted: it is
// never warm (WarmSince), so its pod set is never captured.
func restartedMember(members []*corev1.Pod) (string, bool) {
	for _, p := range members {
		for _, cs := range p.Status.InitContainerStatuses {
			if cs.RestartCount > 0 {
				return p.Name, true
			}
		}
		for _, cs := range p.Status.ContainerStatuses {
			if cs.RestartCount > 0 {
				return p.Name, true
			}
		}
	}
	return "", false
}

// ownContainersReady reports whether every container of p but worker
// ("" for none) has started and is ready.
func ownContainersReady(p *corev1.Pod, worker string) bool {
	if len(p.Status.ContainerStatuses) < len(p.Spec.Containers) {
		return false
	}
	for _, cs := range p.Status.ContainerStatuses {
		if cs.Name != worker && !cs.Ready {
			return false
		}
	}
	return true
}

// Warm reports whether every member has been warm for warmFor at now.
// When not, why says which member is not, and at is when it would be, if
// it stays as it is (zero when it is not warm at all).
func Warm(members []*corev1.Pod, now time.Time, warmFor time.Duration) (ok bool, at time.Time, why string) {
	return WarmHeld(members, nil, now, warmFor)
}

// WarmHeld is Warm where held (pod name -> its held worker) are members
// whose worker reported itself held: warm from the worker's report, their
// worker's readiness not counted.
func WarmHeld(members []*corev1.Pod, held map[string]HeldWorker, now time.Time, warmFor time.Duration) (ok bool, at time.Time, why string) {
	if len(members) == 0 {
		return false, time.Time{}, "no members"
	}
	var latest time.Time
	for _, p := range members {
		var hw *HeldWorker
		if h, ok := held[p.Name]; ok {
			hw = &h
		}
		since, w := heldWarmSince(p, hw)
		if w != "" {
			return false, time.Time{}, w
		}
		if since.After(latest) {
			latest = since
		}
	}
	at = latest.Add(warmFor)
	if now.Before(at) {
		return false, at, fmt.Sprintf("warm for %s of %s", now.Sub(latest).Round(time.Second), warmFor)
	}
	return true, at, ""
}
