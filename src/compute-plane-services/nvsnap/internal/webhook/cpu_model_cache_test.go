// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"reflect"
	"testing"

	corev1 "k8s.io/api/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// The node model cache serves a pod by where it runs, not by what it
// requests. A Dynamo frontend requests no GPU, yet its download init
// fetches the same model its GPU workers do; left unwrapped, a namespace
// restore waited on it fetching the whole model from the registry while
// the workers on its node seeded from the node's copy.

// withNGCDownload gives p the NGC download init the node cache recognises,
// its volumes, and a main container that reads the model from it.
func withNGCDownload(p *corev1.Pod) *corev1.Pod {
	p = p.DeepCopy()
	ngc := ngcFunctionPod()
	p.Spec.InitContainers = append(p.Spec.InitContainers, ngc.Spec.InitContainers...)
	p.Spec.Volumes = append(p.Spec.Volumes, ngc.Spec.Volumes...)
	c := &p.Spec.Containers[0]
	c.Env = append(c.Env, ngc.Spec.Containers[0].Env...)
	c.VolumeMounts = append(c.VolumeMounts, corev1.VolumeMount{Name: "ngc-models", MountPath: "/config/models"})
	return p
}

func noGPU(p *corev1.Pod) *corev1.Pod {
	p = p.DeepCopy()
	for i := range p.Spec.Containers {
		p.Spec.Containers[i].Resources = corev1.ResourceRequirements{}
	}
	return p
}

// Namespace capture v2: every placeholder whose download runs seeds it
// from the node's copy, the frontend without GPUs as the workers.
func TestNSPlaceholderWithoutGPUsSeedsItsDownloadFromTheNodeCache(t *testing.T) {
	grove := nsShapes[1]
	b := newNSBed(t)
	b.labels["sr-b"] = nsFnLabels
	b.m.NodeModelCache = &NodeModelCache{Root: "/var/lib/kubelet/nvsnap-model-cache", Wait: 600, Tenants: fixedTenants{}}
	rec := recordOf(t, grove, "sr-src", b.scale, withNGCDownload)
	b.records[rec.Key] = rec
	cpu := 0
	for _, p := range grove.pods("sr-b", "2") {
		p = withNGCDownload(p)
		got := b.admit(t, p)
		if got.Annotations[nscapture.SessionAnnotation] != rec.Key {
			t.Fatalf("%s not a placeholder: %v", got.GenerateName, got.Annotations)
		}
		if gpuRequest(p) == 0 {
			cpu++
		}
		if c := initByName(got, "download-ngc-model"); !wrappedByCache(c) {
			t.Errorf("%s (GPUs %d): download not seeded from the node cache: %q", got.GenerateName, gpuRequest(p), c.Command)
		}
		if !hasVolume(got, ModelCacheVolume) || got.Labels[ModelCacheKeyLabel] == "" {
			t.Errorf("%s: no cache volume or key label", got.GenerateName)
		}
		for _, c := range got.Spec.Containers {
			for _, vm := range c.VolumeMounts {
				if vm.Name == ModelCacheVolume {
					t.Errorf("%s: the cache is mounted into container %s", got.GenerateName, c.Name)
				}
			}
		}
	}
	if cpu == 0 {
		t.Fatal("the shape has no member without GPUs")
	}
}

// v1 group restore: a companion placeholder (no GPUs) whose download runs
// seeds it from the node's copy too.
func TestGroupCompanionPlaceholderSeedsItsDownloadFromTheNodeCache(t *testing.T) {
	g := CRIUGroup{Checkpoints: []string{"w__1", "fe__1"}, Nodes: []string{"n0", "n1"}, GPUShare: true,
		Companion: []bool{false, true}, Slots: []int{1}}
	m, _ := groupMutator(t, g, "")
	m.NodeModelCache = &NodeModelCache{Root: "/var/lib/kubelet/nvsnap-model-cache", Wait: 600, Tenants: fixedTenants{}}
	pod := withNGCDownload(etcdPod())
	ops, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, ops)
	if got.Annotations[CRIUGroupCompanionAnnotation] != "true" {
		t.Fatalf("not admitted as a companion placeholder: %v", got.Annotations)
	}
	if c := initByName(got, "download-ngc-model"); !wrappedByCache(c) {
		t.Fatalf("companion download not seeded from the node cache: %q", c.Command)
	}
}

// A cold pod without GPUs is admitted exactly as before: nothing proves at
// admission that it lands on a node with the bundle the helper runs from
// (an agent placed is not an agent running, and a pool can scale from
// zero), and a wrapped init on a node without it never starts. Mutate
// leaves its download init, mounts and volumes byte-identical, even when
// the pod declares the bundle's helper volume itself.
func TestColdPodWithoutGPUsIsLeftAsItWas(t *testing.T) {
	dir := corev1.HostPathDirectory
	for name, mut := range map[string]func(*corev1.Pod){
		"plain":          func(*corev1.Pod) {},
		"gpushare asked": func(p *corev1.Pod) { p.Annotations = map[string]string{GPUShareAnnotation: "true"} },
		"declares the bundle helper": func(p *corev1.Pod) {
			p.Spec.Volumes = append(p.Spec.Volumes, corev1.Volume{Name: helperVolumeName,
				VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{Path: "/bundle/nvsnap", Type: &dir}}})
		},
	} {
		t.Run(name, func(t *testing.T) {
			m := nodeCacheMutator(t)
			m.HostBundleRoot = "/bundle"
			pod := noGPU(ngcFunctionPod())
			mut(pod)
			in := pod.DeepCopy()
			ops, err := m.Mutate(context.Background(), in)
			if err != nil {
				t.Fatal(err)
			}
			out := applyPatches(t, in, ops)
			if !reflect.DeepEqual(out.Spec.InitContainers, pod.Spec.InitContainers) {
				t.Fatalf("init containers changed:\n%+v\nwant\n%+v", out.Spec.InitContainers, pod.Spec.InitContainers)
			}
			if hasVolume(out, ModelCacheVolume) || out.Labels[ModelCacheKeyLabel] != "" {
				t.Fatal("the cache was added to a cold pod without GPUs")
			}
		})
	}
	// Direct: a pod without GPUs is not wrapped even when called bundled.
	if ops := nodeCacheMutator(t).nodeModelCachePatches(context.Background(), noGPU(ngcFunctionPod()), true); ops != nil {
		t.Fatalf("patched: %v", ops)
	}
}
