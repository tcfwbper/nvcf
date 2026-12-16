// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

// Hostile class test K2 of the #4140 redesign
// (~/nvsnap-state/design/4140-cachedir-redesign-2026-12-11.md, invariant
// I2): admitting a cold namespace pod changes nothing the workload could
// depend on. Written to fail on 2d436a21e, which mounts the cachedir's
// emptyDir at /opt/nvsnap, inside a workload volume at /opt (12th pass
// P1), and over a workload mount under /opt/nvsnap.

import (
	"path/filepath"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
)

// nsColdCompileEnv are the only names admission may add to a cold
// namespace pod (the pure-compile-cache rule).
var nsColdCompileEnv = map[string]bool{
	"TORCHINDUCTOR_CACHE_DIR": true, "TRITON_CACHE_DIR": true, "VLLM_CACHE_ROOT": true, "CUDA_CACHE_PATH": true,
}

// pathsRelated reports whether one mount path is the other or lies under
// it: a mount at either hides or is hidden by the other.
func pathsRelated(a, b string) bool {
	a, b = filepath.Clean(a), filepath.Clean(b)
	if a == b || a == "/" || b == "/" {
		return true
	}
	return strings.HasPrefix(a, b+"/") || strings.HasPrefix(b, a+"/")
}

// mountKey names a mount for the before/after comparison.
func mountKey(m corev1.VolumeMount) string {
	return m.Name + "\x00" + filepath.Clean(m.MountPath) + "\x00" + m.SubPath
}

// TestNSColdAdmissionTouchesNothingOfTheWorkload drives the webhook with
// cold namespace GPU pods carrying workload mounts at and around the
// places nvsnap might mount (/opt, the v1 cachedir, the reserved path),
// sidecars, env and envFrom. For every pod:
//   - admission succeeds and the pod starts (refusing means the pod is
//     admitted plain: no seed init that could hold it);
//   - no mount admission adds to a container is the same as, above, or
//     under a mount that container already had;
//   - admission adds only the four compile-cache names, and none the
//     container already sets;
//   - a pod with nothing in the way is decorated (coverage).
func TestNSColdAdmissionTouchesNothingOfTheWorkload(t *testing.T) {
	type variant struct {
		name     string
		mod      func(p *corev1.Pod)
		decorate bool // must still get the cachedir
	}
	claimAt := func(name, path string) func(p *corev1.Pod) {
		return func(p *corev1.Pod) {
			p.Spec.Volumes = append(p.Spec.Volumes, corev1.Volume{Name: name,
				VolumeSource: corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: name + "-pvc"}}})
			c := &p.Spec.Containers[0]
			c.VolumeMounts = append(c.VolumeMounts, corev1.VolumeMount{Name: name, MountPath: path})
		}
	}
	for _, v := range []variant{
		{name: "nothing in the way", mod: func(*corev1.Pod) {}, decorate: true},
		// 12th pass P1: weights on a claim at /opt, HF_HOME=/opt/nvsnap/model.
		{name: "claim at /opt", mod: func(p *corev1.Pod) {
			claimAt("weights", "/opt")(p)
			p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
				corev1.EnvVar{Name: "HF_HOME", Value: "/opt/nvsnap/model"}, corev1.EnvVar{Name: "HF_HUB_OFFLINE", Value: "1"})
		}},
		{name: "claim under the v1 cachedir", mod: claimAt("model", "/opt/nvsnap/model")},
		{name: "own volume at the v1 cache subtree", mod: claimAt("own-cache", "/opt/nvsnap/cache")},
		{name: "own volume at the reserved path", mod: claimAt("own-cc", "/nvsnap-compile-cache")},
		{name: "own volume under the reserved path", mod: claimAt("own-triton", "/nvsnap-compile-cache/triton")},
		{name: "workload sets a compile cache and uses envFrom", mod: func(p *corev1.Pod) {
			c := &p.Spec.Containers[0]
			c.Env = append(c.Env, corev1.EnvVar{Name: "TRITON_CACHE_DIR", Value: "/scratch/triton"})
			c.EnvFrom = append(c.EnvFrom, corev1.EnvFromSource{ConfigMapRef: &corev1.ConfigMapEnvSource{
				LocalObjectReference: corev1.LocalObjectReference{Name: "engine-env"}}})
		}, decorate: true},
	} {
		t.Run(v.name, func(t *testing.T) {
			b := nsColdBed(t)
			withSeed(b, 1<<20, true, true)
			p := nsShapes[0].pods("sr-b", "2")[0]
			if gpuRequest(p) == 0 {
				t.Fatal("the shape's first pod has no GPU")
			}
			v.mod(p)
			// The baseline is the same pod admitted cold without the
			// cachedir (no seed callback): what it adds (the gpushare
			// library, the identity env) is not the cachedir's doing.
			plain := nsColdBed(t)
			before := plain.admit(t, p.DeepCopy())
			got := b.admit(t, p)

			decorated := false
			for i := range got.Spec.Containers {
				was := map[string]bool{}
				var wasPaths []string
				wasEnv := map[string]bool{}
				if i < len(before.Spec.Containers) && before.Spec.Containers[i].Name == got.Spec.Containers[i].Name {
					for _, m := range before.Spec.Containers[i].VolumeMounts {
						was[mountKey(m)] = true
						wasPaths = append(wasPaths, m.MountPath)
					}
					for _, e := range before.Spec.Containers[i].Env {
						wasEnv[e.Name] = true
					}
				}
				c := got.Spec.Containers[i]
				for _, m := range c.VolumeMounts {
					if was[mountKey(m)] {
						continue
					}
					decorated = true
					for _, w := range wasPaths {
						if pathsRelated(m.MountPath, w) {
							t.Errorf("container %s: admission mounted %s at %s, related to the workload's mount at %s",
								c.Name, m.Name, m.MountPath, w)
						}
					}
				}
				added := map[string]bool{}
				for _, e := range c.Env {
					if wasEnv[e.Name] && !added[e.Name] {
						// A second entry of a name the workload sets: the last wins.
						n := 0
						for _, e2 := range c.Env {
							if e2.Name == e.Name {
								n++
							}
						}
						if n > 1 {
							t.Errorf("container %s: %s set over the workload's own value", c.Name, e.Name)
						}
						continue
					}
					if !wasEnv[e.Name] {
						added[e.Name] = true
						if !nsColdCompileEnv[e.Name] {
							t.Errorf("container %s: admission set %s=%s, not a compile cache", c.Name, e.Name, e.Value)
						}
					}
				}
			}
			if v.decorate && (!decorated || got.Annotations[FallbackReasonAnnotation] != FallbackNSCold) {
				t.Errorf("a pod with nothing in the way got no cachedir (annotations %v)", got.Annotations)
			}
			// Refused: the pod is admitted plain, with no seed that could
			// hold or fail its start.
			if !decorated && initNamed(got, fallbackSeedInit) != nil {
				t.Error("a pod admitted without the cachedir still has the seed init")
			}
		})
	}
}
