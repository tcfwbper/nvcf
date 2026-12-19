// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
)

// A step writes the cachedir only as the app mounts it.
func TestCachedirWriteMount(t *testing.T) {
	at := func(vms ...corev1.VolumeMount) *corev1.Container { return &corev1.Container{VolumeMounts: vms} }
	vm := func(name, p, sub, expr string, ro bool) corev1.VolumeMount {
		return corev1.VolumeMount{Name: name, MountPath: p, SubPath: sub, SubPathExpr: expr, ReadOnly: ro}
	}
	for _, tc := range []struct {
		name  string
		main  *corev1.Container
		added bool
		want  volumeAt
		ok    bool
	}{
		{"added by the admission", at(), true, volumeAt{Volume: cacheDirVolumeName, Path: "/opt/nvsnap"}, true},
		{"added, with its own view under it", at(vm(cacheDirVolumeName, "/opt/nvsnap/cache", "cache", "", false)), true, volumeAt{Volume: cacheDirVolumeName, Path: "/opt/nvsnap"}, true},
		{"added, with another volume under it", at(vm("models", "/opt/nvsnap/cache/hf", "cache/hf", "", false)), true, volumeAt{}, false},
		{"added, with a view of another subtree under it", at(vm(cacheDirVolumeName, "/opt/nvsnap/cache", "other", "", false)), true, volumeAt{}, false},
		{"the app's root mount", at(vm(cacheDirVolumeName, "/opt/nvsnap/", "", "", false)), false, volumeAt{Volume: cacheDirVolumeName, Path: "/opt/nvsnap"}, true},
		{"the app's subPath", at(vm(cacheDirVolumeName, "/opt/nvsnap", "p/a", "", false), vm(cacheDirVolumeName, "/opt/nvsnap/cache", "p/a/cache", "", false)), false,
			volumeAt{Volume: cacheDirVolumeName, Path: "/opt/nvsnap", SubPath: "p/a"}, true},
		{"another volume under it", at(vm(cacheDirVolumeName, "/opt/nvsnap", "p/a", "", false), vm("models", "/opt/nvsnap/cache/hf", "p/a/cache/hf", "", false)), false, volumeAt{}, false},
		{"a view of another subtree under it", at(vm(cacheDirVolumeName, "/opt/nvsnap", "p/a", "", false), vm(cacheDirVolumeName, "/opt/nvsnap/cache", "p/b/cache", "", false)), false, volumeAt{}, false},
		{"a view by subPathExpr under it", at(vm(cacheDirVolumeName, "/opt/nvsnap", "p/a", "", false), vm(cacheDirVolumeName, "/opt/nvsnap/cache", "", "p/a/cache", false)), false, volumeAt{}, false},
		{"a mount beside it", at(vm(cacheDirVolumeName, "/opt/nvsnap", "p/a", "", false), vm("models", "/opt/nvsnap-models", "", "", false)), false,
			volumeAt{Volume: cacheDirVolumeName, Path: "/opt/nvsnap", SubPath: "p/a"}, true},
		{"read-only", at(vm(cacheDirVolumeName, "/opt/nvsnap", "p/a", "", true)), false, volumeAt{}, false},
		{"subPathExpr", at(vm(cacheDirVolumeName, "/opt/nvsnap", "", "p/$(X)", false)), false, volumeAt{}, false},
		{"none", at(vm("other", "/opt/nvsnap", "", "", false)), false, volumeAt{}, false},
		{"two", at(vm(cacheDirVolumeName, "/opt/nvsnap", "a", "", false), vm(cacheDirVolumeName, "/opt/nvsnap", "b", "", false)), false, volumeAt{}, false},
	} {
		pod := &corev1.Pod{Spec: corev1.PodSpec{Volumes: []corev1.Volume{{Name: cacheDirVolumeName, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}}}
		var patches []PatchOp
		if tc.added {
			pod.Spec.Volumes = nil
			patches = []PatchOp{{Op: "add", Path: "/spec/volumes/-", Value: corev1.Volume{Name: cacheDirVolumeName,
				VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}}
		}
		got, ok := cachedirWriteMount(pod, tc.main, "/opt/nvsnap", patches)
		if ok != tc.ok || got != tc.want {
			t.Errorf("%s: %+v %v; want %+v %v", tc.name, got, ok, tc.want, tc.ok)
		}
	}
	// Only an emptyDir of the pod is written, as the agent reads only
	// those (emptyDirTree). A claim, a generic ephemeral volume (its class
	// may share one directory among replicas), or any other source is not,
	// whatever the mount.
	main := at(vm(cacheDirVolumeName, "/opt/nvsnap", "p/a", "", false))
	for _, tc := range []struct {
		name string
		src  *corev1.VolumeSource
		ok   bool
	}{
		{"emptyDir", &corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}, true},
		{"generic ephemeral", &corev1.VolumeSource{Ephemeral: &corev1.EphemeralVolumeSource{}}, false},
		{"a claim", &corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "shared"}}, false},
		{"a hostPath", &corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{Path: "/cache"}}, false},
		{"an NFS share", &corev1.VolumeSource{NFS: &corev1.NFSVolumeSource{Server: "s", Path: "/x"}}, false},
		{"no such volume", nil, false},
	} {
		pod := &corev1.Pod{}
		if tc.src != nil {
			pod.Spec.Volumes = []corev1.Volume{{Name: cacheDirVolumeName, VolumeSource: *tc.src}}
		}
		if _, ok := cachedirWriteMount(pod, main, "/opt/nvsnap", nil); ok != tc.ok {
			t.Errorf("%s: seeded %v; want %v", tc.name, ok, tc.ok)
		}
	}
	// The volume the admission adds is judged by its source, not its name:
	// the cachedir restore's read-only claim is not written.
	for _, tc := range []struct {
		name string
		src  corev1.VolumeSource
		ok   bool
	}{
		{"an added emptyDir", corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}, true},
		{"an added claim", corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "rox", ReadOnly: true}}, false},
		{"an added ephemeral volume", corev1.VolumeSource{Ephemeral: &corev1.EphemeralVolumeSource{}}, false},
	} {
		patches := []PatchOp{{Op: "add", Path: "/spec/volumes", Value: []corev1.Volume{{Name: cacheDirVolumeName, VolumeSource: tc.src}}}}
		if _, ok := cachedirWriteMount(&corev1.Pod{}, at(), "/opt/nvsnap", patches); ok != tc.ok {
			t.Errorf("%s: written %v; want %v", tc.name, ok, tc.ok)
		}
	}
	seed := seedStep("s", &corev1.Container{}, volumeAt{Volume: "src", Path: "/src"}, "", volumeAt{Volume: cacheDirVolumeName, Path: "/opt/nvsnap", SubPath: "p/a"}, "", "x", rootPosture, false)
	if m := seed.VolumeMounts[1]; m.SubPath != "p/a" || m.ReadOnly {
		t.Errorf("the seed's destination mount: %+v", m)
	}
}

// The cache-set seed follows the same rule: a cachedir volume of the
// pod's own mounted writable at a subPath is seeded at that subPath; a
// claim (read-only or not: other replicas mount it) is never seeded.
func TestCacheVolumeSeedFollowsTheAppsCachedirMount(t *testing.T) {
	for _, tc := range []struct {
		name   string
		claim  bool
		ro     bool
		seeded bool
	}{
		{"a read-only claim", true, true, false},
		{"a writable claim", true, false, false},
		{"the pod's emptyDir at a subPath", false, false, true},
	} {
		kc := fake.NewSimpleClientset()
		completeModelPV(t, kc, scoped("sr-fn", ngcFunctionKey))
		m := cacheMutator(t, kc)
		pod := ngcFunctionPod()
		pod.Name = "mini-service-kimi-k3-0"
		curi, ok := m.cacheURI(pod)
		curi = scoped(pod.Namespace, curi)
		if !ok {
			t.Fatal("cache uri")
		}
		cpv := &corev1.PersistentVolume{ObjectMeta: metav1.ObjectMeta{Name: "pv-cache",
			Labels: map[string]string{modelvolume.CacheLabel: modelvolume.Key(curi), modelvolume.CompleteLabel: "true"}},
			Spec: corev1.PersistentVolumeSpec{Capacity: corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("1Gi")},
				PersistentVolumeReclaimPolicy: corev1.PersistentVolumeReclaimRetain,
				PersistentVolumeSource:        corev1.PersistentVolumeSource{CSI: &corev1.CSIPersistentVolumeSource{Driver: "d", VolumeHandle: "c:csi-c:v"}}}}
		if _, err := kc.CoreV1().PersistentVolumes().Create(context.Background(), cpv, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		if tc.claim {
			withCachedirClaim(pod, tc.ro, "project/a", "")
		} else {
			withCachedirEmptyDir(pod, "project/a")
		}
		got := admit(t, m, pod)
		seed := initNamed(got, cacheSeedInitName)
		if !tc.seeded {
			if seed != nil {
				t.Errorf("%s is seeded: %+v", tc.name, seed.VolumeMounts)
			}
			continue
		}
		if seed == nil {
			t.Fatalf("%s is not seeded", tc.name)
		}
		for _, vm := range seed.VolumeMounts {
			if vm.Name == cacheDirVolumeName && (vm.SubPath != "project/a" || vm.ReadOnly) {
				t.Errorf("the seed mounts %+v; the app mounts project/a", vm)
			}
		}
		if sub := got.Annotations[CacheSubpathAnnotation]; sub != "project/a/cache" {
			t.Errorf("the agent reads the rank at %q; the seed writes project/a/cache", sub)
		}
	}
}

// A rank collected before any set exists is read where the app writes
// its compile caches: under its subPath, on an emptyDir of the pod. An
// app mount that cannot be matched, and a volume the agent does not read
// (a claim), are not collected.
func TestCacheVolumeCollectsTheAppsCachedirSubtree(t *testing.T) {
	for _, tc := range []struct {
		name      string
		claim, ro bool
		collected bool
	}{
		{"a read-only claim", true, true, false},
		{"a writable claim", true, false, false},
		{"the pod's emptyDir at a subPath", false, false, true},
	} {
		kc := fake.NewSimpleClientset()
		completeModelPV(t, kc, scoped("sr-fn", ngcFunctionKey))
		m := cacheMutator(t, kc)
		pod := ngcFunctionPod()
		pod.Name = "mini-service-kimi-k3-0"
		if tc.claim {
			withCachedirClaim(pod, tc.ro, "project/a", "")
		} else {
			withCachedirEmptyDir(pod, "project/a")
		}
		got := admit(t, m, pod)
		sub, marked := got.Annotations[CacheSubpathAnnotation], got.Labels[CacheCaptureLabel] == "true"
		if !tc.collected {
			if marked || sub != "" {
				t.Errorf("%s is collected at %q", tc.name, sub)
			}
			continue
		}
		if !marked || sub != "project/a/cache" {
			t.Errorf("%s: collected %v at %q; want project/a/cache", tc.name, marked, sub)
		}
	}
}

// A generic ephemeral volume is the pod's own claim, not its own storage:
// a ReadWriteMany template on a shared-filesystem class (an NFS driver
// with a per-namespace subdirectory) puts every replica's claim in one
// directory, and the agent reads only an emptyDir. It is not seeded.
func TestSharedBackedEphemeralCachedirIsNotSeeded(t *testing.T) {
	sc := "nfs-shared"
	pod := &corev1.Pod{Spec: corev1.PodSpec{Volumes: []corev1.Volume{{Name: cacheDirVolumeName, VolumeSource: corev1.VolumeSource{
		Ephemeral: &corev1.EphemeralVolumeSource{VolumeClaimTemplate: &corev1.PersistentVolumeClaimTemplate{
			Spec: corev1.PersistentVolumeClaimSpec{AccessModes: []corev1.PersistentVolumeAccessMode{corev1.ReadWriteMany}, StorageClassName: &sc},
		}},
	}}}}}
	main := &corev1.Container{VolumeMounts: []corev1.VolumeMount{{Name: cacheDirVolumeName, MountPath: "/opt/nvsnap", SubPath: "p/a"}}}
	if at, ok := cachedirWriteMount(pod, main, "/opt/nvsnap", nil); ok {
		t.Errorf("a ReadWriteMany ephemeral claim on class %q is seeded at %+v", sc, at)
	}
}
