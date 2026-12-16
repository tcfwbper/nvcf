// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"path/filepath"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
)

// checkOfflineModelFromPVC (ninth pass, missing test 8): a cold pod with
// HF_HUB_OFFLINE=1 and HF_HOME=/weights, a populated claim mounted there,
// is admitted with an effective environment (the kubelet's: the last
// entry of a name) that opens the model from that claim.
func checkOfflineModelFromPVC(t *testing.T) {
	b := nsColdBed(t)
	withSeed(b, 1<<20, true, true)
	p := nsShapes[0].pods("sr-b", "2")[0]
	if gpuRequest(p) == 0 {
		t.Fatal("the shape's first pod has no GPU")
	}
	p.Spec.Volumes = append(p.Spec.Volumes, corev1.Volume{Name: "weights",
		VolumeSource: corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "weights-pvc", ReadOnly: true}}})
	gpu := &p.Spec.Containers[0]
	gpu.VolumeMounts = append(gpu.VolumeMounts, corev1.VolumeMount{Name: "weights", MountPath: "/weights", ReadOnly: true})
	gpu.Env = append(gpu.Env, corev1.EnvVar{Name: "HF_HUB_OFFLINE", Value: "1"}, corev1.EnvVar{Name: "HF_HOME", Value: "/weights"})
	got := b.admit(t, p)
	if got.Annotations[FallbackReasonAnnotation] != FallbackNSCold {
		t.Fatalf("annotations %v", got.Annotations)
	}
	main := got.Spec.Containers[0]
	env := fbEnv(main)
	if env["HF_HUB_OFFLINE"] != "1" {
		t.Errorf("HF_HUB_OFFLINE %q", env["HF_HUB_OFFLINE"])
	}
	home := env["HF_HOME"]
	// The mount the engine reads HF_HOME through: the deepest mount path
	// that holds it.
	var at *corev1.VolumeMount
	for i := range main.VolumeMounts {
		vm := &main.VolumeMounts[i]
		mp := filepath.Clean(vm.MountPath)
		if (home == mp || strings.HasPrefix(home, mp+"/")) && (at == nil || len(mp) > len(filepath.Clean(at.MountPath))) {
			at = vm
		}
	}
	if at == nil {
		t.Fatalf("HF_HOME=%q is on no mount", home)
	}
	v := volumeNamed(got, at.Name)
	if v == nil || v.PersistentVolumeClaim == nil || v.PersistentVolumeClaim.ClaimName != "weights-pvc" {
		t.Errorf("the engine opens the model at HF_HOME=%q from volume %s (%+v), not the weights claim", home, at.Name, v)
	}
}
