// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"os"
	"path/filepath"
	"testing"

	corev1 "k8s.io/api/core/v1"
)

// envCount is how many entries of c's env are named name.
func envCount(c corev1.Container, name string) int {
	n := 0
	for _, e := range c.Env {
		if e.Name == name {
			n++
		}
	}
	return n
}

// A cold namespace pod's own env wins: admission never adds a name its
// GPU container already sets, and never HOME, HF_HOME or a model path.
// Names the pod does not set still get their compile cache.
func TestNSColdWorkloadEnvWins(t *testing.T) {
	b := nsColdBed(t)
	withSeed(b, 1<<20, true, true)
	p := nsShapes[0].pods("sr-b", "2")[0]
	if gpuRequest(p) == 0 {
		t.Fatal("the shape's first pod has no GPU")
	}
	p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
		corev1.EnvVar{Name: "HF_HOME", Value: "/weights"},
		corev1.EnvVar{Name: "HF_HUB_OFFLINE", Value: "1"},
		corev1.EnvVar{Name: "HOME", Value: "/home/app"},
		corev1.EnvVar{Name: "TRITON_CACHE_DIR", Value: "/scratch/triton"})
	got := b.admit(t, p)
	if got.Annotations[FallbackReasonAnnotation] != FallbackNSCold {
		t.Fatalf("annotations %v", got.Annotations)
	}
	main := got.Spec.Containers[0]
	for name, want := range map[string]string{"HF_HOME": "/weights", "HOME": "/home/app", "HF_HUB_OFFLINE": "1", "TRITON_CACHE_DIR": "/scratch/triton"} {
		if n, v := envCount(main, name), fbEnv(main)[name]; n != 1 || v != want {
			t.Errorf("%s: %d entries, last %q; want one, %q", name, n, v, want)
		}
	}
	if v := fbEnv(main)["TORCHINDUCTOR_CACHE_DIR"]; v != NSColdRoot+"/cache/torchinductor" {
		t.Errorf("TORCHINDUCTOR_CACHE_DIR %q: names the pod does not set were not given their cache", v)
	}
	t.Run("image ENV model kept", checkImageEnvModelKept)
}

// A GPU container that takes env from a ConfigMap or Secret keeps HOME
// and its model's location.
func TestNSColdEnvFromKeepsHomeAndModel(t *testing.T) {
	b := nsColdBed(t)
	withSeed(b, 1<<20, true, true)
	p := nsShapes[0].pods("sr-b", "2")[0]
	p.Spec.Containers[0].EnvFrom = append(p.Spec.Containers[0].EnvFrom, corev1.EnvFromSource{
		ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-env"}}})
	got := b.admit(t, p)
	if got.Annotations[FallbackReasonAnnotation] != FallbackNSCold {
		t.Fatalf("annotations %v", got.Annotations)
	}
	env := fbEnv(got.Spec.Containers[0])
	for _, name := range []string{"HOME", "HF_HOME", "NIM_CACHE_PATH"} {
		if v, ok := env[name]; ok {
			t.Errorf("%s=%q added over the container's envFrom", name, v)
		}
	}
	if env["TORCHINDUCTOR_CACHE_DIR"] != NSColdRoot+"/cache/torchinductor" {
		t.Errorf("the compile caches were not pointed at the cachedir: %v", env)
	}
}

// checkImageEnvModelKept (tenth pass): HF_HOME=/weights comes from the
// image's ENV, which admission cannot see, with an offline model on a
// claim there. Admission adds no HF_HOME or HOME and nothing at or under
// /weights, so the model is read from the claim.
func checkImageEnvModelKept(t *testing.T) {
	b := nsColdBed(t)
	withSeed(b, 1<<20, true, true)
	p := nsShapes[0].pods("sr-b", "2")[0]
	p.Spec.Volumes = append(p.Spec.Volumes, corev1.Volume{Name: "weights",
		VolumeSource: corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "weights-pvc", ReadOnly: true}}})
	gpu := &p.Spec.Containers[0]
	gpu.VolumeMounts = append(gpu.VolumeMounts, corev1.VolumeMount{Name: "weights", MountPath: "/weights", ReadOnly: true})
	gpu.Env = append(gpu.Env, corev1.EnvVar{Name: "HF_HUB_OFFLINE", Value: "1"})
	got := b.admit(t, p)
	if got.Annotations[FallbackReasonAnnotation] != FallbackNSCold {
		t.Fatalf("annotations %v", got.Annotations)
	}
	main := got.Spec.Containers[0]
	for _, e := range main.Env {
		if e.Name == "HF_HOME" || e.Name == "HOME" || e.Name == "HF_HUB_CACHE" || e.Name == "NIM_CACHE_PATH" {
			t.Errorf("%s=%s set over the image's ENV", e.Name, e.Value)
		}
	}
	found := false
	for _, vm := range main.VolumeMounts {
		if filepath.Clean(vm.MountPath) == "/weights" {
			v := volumeNamed(got, vm.Name)
			found = v != nil && v.PersistentVolumeClaim != nil && v.PersistentVolumeClaim.ClaimName == "weights-pvc"
		}
	}
	if !found {
		t.Error("/weights is no longer the weights claim")
	}
}

// The configured cache env template does not move a cold namespace pod's
// caches: its capture holds only the four subtrees, at the reserved path.
func TestNSColdEnvIgnoresTheTemplate(t *testing.T) {
	b := nsColdBed(t)
	withSeed(b, 1<<20, true, true)
	tmpl := filepath.Join(t.TempDir(), "env")
	if err := os.WriteFile(tmpl, []byte("TORCHINDUCTOR_CACHE_DIR={cache}/custom\nHOME={cache}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	b.m.CacheEnvFile = tmpl
	env := fbEnv(b.admit(t, nsShapes[0].pods("sr-b", "2")[0]).Spec.Containers[0])
	if env["TORCHINDUCTOR_CACHE_DIR"] != NSColdRoot+"/cache/torchinductor" || env["HOME"] != "" {
		t.Errorf("the template moved a cold namespace pod's env: %v", env)
	}
}
