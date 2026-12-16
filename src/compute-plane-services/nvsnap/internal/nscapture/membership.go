// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"sort"
	"strings"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/labels"
)

// GPUResource is the extended resource a GPU member requests.
const GPUResource corev1.ResourceName = "nvidia.com/gpu"

// Scope returns the capture scope of a namespace from its labels: the
// function version it runs. ok is false when it carries none of the scope
// labels; such a namespace is not captured.
func (c Config) Scope(nsLabels map[string]string) (scope string, ok bool) {
	for _, l := range c.ScopeLabels {
		if v := nsLabels[l]; v != "" {
			return "function-version/" + v, true
		}
	}
	return "", false
}

// IsGPUPod reports a pod that requests GPUs in any container.
func IsGPUPod(p *corev1.Pod) bool {
	for _, cs := range [][]corev1.Container{p.Spec.InitContainers, p.Spec.Containers} {
		for _, c := range cs {
			if q, ok := c.Resources.Limits[GPUResource]; ok && !q.IsZero() {
				return true
			}
			if q, ok := c.Resources.Requests[GPUResource]; ok && !q.IsZero() {
				return true
			}
		}
	}
	return false
}

// MayHoldGPU reports a pod that may hold a GPU: one IsGPUPod counts, one
// that requests any extended resource with "gpu" in its name, or one with
// a dynamic resource claim (whatever it claims: a claim's device class is
// not read). Such a pod is never left out of a capture (LeaveOut).
func MayHoldGPU(p *corev1.Pod) bool {
	if IsGPUPod(p) || len(p.Spec.ResourceClaims) > 0 {
		return true
	}
	for _, cs := range [][]corev1.Container{p.Spec.InitContainers, p.Spec.Containers} {
		for _, c := range cs {
			if len(c.Resources.Claims) > 0 {
				return true
			}
			for _, rl := range []corev1.ResourceList{c.Resources.Limits, c.Resources.Requests} {
				for name, q := range rl {
					if strings.Contains(strings.ToLower(string(name)), "gpu") && !q.IsZero() {
						return true
					}
				}
			}
		}
	}
	return false
}

// Excluded reports whether p is excluded from namespace capture. A pod with
// a GPU container never is (R8-H5): a container function's GPU pod carries
// the platform's worker sidecar, and excluding is about freezing; the
// sidecar is frozen with its pod.
func (r ExcludeRules) Excluded(p *corev1.Pod) bool {
	if IsGPUPod(p) {
		return false
	}
	if r.Label != "" && p.Labels[r.Label] == "true" {
		return true
	}
	for _, a := range r.Annotations {
		if _, ok := p.Annotations[a]; ok {
			return true
		}
	}
	for _, n := range r.PodNames {
		if p.Name == n {
			return true
		}
	}
	for prefix, names := range r.NamespacePrefixPodNames {
		if !strings.HasPrefix(p.Namespace, prefix) {
			continue
		}
		for _, n := range names {
			if p.Name == n {
				return true
			}
		}
	}
	if _, ok := r.WorkerContainer(p); ok {
		return true
	}
	if r.Selector != "" {
		if sel, err := labels.Parse(r.Selector); err == nil && sel.Matches(labels.Set(p.Labels)) {
			return true
		}
	}
	return false
}

// WorkerContainer returns the name of the pod's NVCF worker container: one
// named as a worker container that carries the worker env (the platform
// rule, nvca_platform_pods.go). ok is false when it has none.
func (r ExcludeRules) WorkerContainer(p *corev1.Pod) (name string, ok bool) {
	if r.WorkerEnv == "" {
		return "", false
	}
	for _, c := range p.Spec.Containers {
		if !contains(r.WorkerContainers, c.Name) {
			continue
		}
		for _, e := range c.Env {
			if e.Name == r.WorkerEnv {
				return c.Name, true
			}
		}
	}
	return "", false
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

// Terminal reports a pod that has ended: Succeeded or Failed (an evicted
// pod is Failed). It is no member and never blocks a capture.
func Terminal(p *corev1.Pod) bool {
	return p.Status.Phase == corev1.PodSucceeded || p.Status.Phase == corev1.PodFailed
}

// Membership is a namespace's pods sorted into members and the rest.
type Membership struct {
	// Members are the pods captured and restored together, by name.
	Members []*corev1.Pod
	// Excluded are live pods the rules exclude.
	Excluded []*corev1.Pod
	// GPU is the number of members that request GPUs.
	GPU int
}

// Members sorts pods (one namespace's) into members: every pod Pending or
// Running and not being deleted, minus the excluded ones.
func (c Config) Members(pods []corev1.Pod) Membership {
	var m Membership
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || Terminal(p) {
			continue
		}
		if c.Exclude.Excluded(p) {
			m.Excluded = append(m.Excluded, p)
			continue
		}
		m.Members = append(m.Members, p)
		if IsGPUPod(p) {
			m.GPU++
		}
	}
	sort.Slice(m.Members, func(i, j int) bool { return m.Members[i].Name < m.Members[j].Name })
	return m
}

// Qualifies reports whether a namespace is a unit namespace capture
// applies to: it carries a scope label and runs at least one GPU member.
func (c Config) Qualifies(nsLabels map[string]string, m Membership) (scope string, ok bool) {
	scope, ok = c.Scope(nsLabels)
	return scope, ok && m.GPU > 0
}
