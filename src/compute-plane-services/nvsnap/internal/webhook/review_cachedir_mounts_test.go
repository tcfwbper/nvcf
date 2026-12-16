// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

// Regression tests for the review of f0fa672d9 (its missing-tests table):
// the seed's writable mount is the app's own, and the election elects only
// a pod the capture can read.

import (
	"context"
	"fmt"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/election"
)

// withCachedirClaim gives pod's main container a shared claim under the
// cachedir volume's name, mounted at the cachedir as the chart mounts it.
func withCachedirClaim(pod *corev1.Pod, readOnly bool, subPath, subPathExpr string) {
	pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: cacheDirVolumeName, VolumeSource: corev1.VolumeSource{
		PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "shared-projects"}}})
	main := &pod.Spec.Containers[0]
	main.VolumeMounts = append(main.VolumeMounts, corev1.VolumeMount{Name: cacheDirVolumeName, MountPath: "/opt/nvsnap",
		ReadOnly: readOnly, SubPath: subPath, SubPathExpr: subPathExpr})
}

// withCachedirEmptyDir gives pod's main container an emptyDir of its own
// under the cachedir volume's name, mounted at the cachedir at subPath.
func withCachedirEmptyDir(pod *corev1.Pod, subPath string) {
	pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: cacheDirVolumeName, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
	main := &pod.Spec.Containers[0]
	main.VolumeMounts = append(main.VolumeMounts, corev1.VolumeMount{Name: cacheDirVolumeName, MountPath: "/opt/nvsnap", SubPath: subPath})
}

// Row 2. A model reader whose chart mounts a shared claim at the cachedir,
// read-only and at its own subPath: no step of the admission mounts the
// claim writable, and a step that mounts it at all mounts only the app's
// subtree. A claim is never seeded, writable or not: the replicas that
// share it run engines on what a seed would switch or rewrite.
func TestReviewSeedMountsOnlyTheAppsCachedirSubtree(t *testing.T) {
	for _, tc := range []struct {
		name                 string
		readOnly             bool
		subPath, subPathExpr string
		seeded               bool
	}{
		{"read-only subPath", true, "project/a", "", false},
		{"writable subPath", false, "project/a", "", false}, // a claim other replicas share is never seeded
		{"subPathExpr", false, "", "project/$(POD_NAME)", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			id := FallbackCaptureID("k", 0)
			m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id, Generation: testFallbackGen}, true)
			withCachedirClaim(pod, tc.readOnly, tc.subPath, tc.subPathExpr)
			got := admit(t, m, pod)
			for _, c := range append(append([]corev1.Container{}, got.Spec.InitContainers...), got.Spec.Containers[1:]...) {
				for _, vm := range c.VolumeMounts {
					if vm.Name != cacheDirVolumeName {
						continue
					}
					if !vm.ReadOnly && tc.readOnly {
						t.Errorf("%s mounts the app's read-only claim writable: %+v", c.Name, vm)
					}
					if vm.SubPath != tc.subPath || vm.SubPathExpr != "" {
						t.Errorf("%s mounts %q of the claim; the app mounts only %q", c.Name, vm.SubPath+vm.SubPathExpr, tc.subPath+tc.subPathExpr)
					}
				}
			}
			if seed := initNamed(got, fallbackSeedInit); (seed != nil) != tc.seeded {
				t.Errorf("seed step present = %v; want %v", seed != nil, tc.seeded)
			}
			if (got.Annotations[FallbackCaptureAnnotation] != "") != tc.seeded {
				t.Errorf("capture annotation %q with seeded=%v", got.Annotations[FallbackCaptureAnnotation], tc.seeded)
			}
		})
	}
}

// Row 4. A pod whose cachedir volume belongs to a sidecar (its main
// container has no cachedir mount the capture reads) is not elected: it
// holds no Lease, and another eligible pod of the same hash leads.
func TestReviewElectionSkipsAPodTheCaptureCannotRead(t *testing.T) {
	kc := fake.NewSimpleClientset()
	el := &election.LeaseElector{KubeClient: kc, Namespace: "nvsnap-system", Deadline: 30 * time.Minute}
	m := electionMutator(t, el, &pendingStub{pendingOK: true})

	sidecar := dynamoWorker()
	sidecar.Name, sidecar.UID = "with-sidecar", "uid-sidecar"
	sidecar.Spec.Volumes = append(sidecar.Spec.Volumes, corev1.Volume{Name: cacheDirVolumeName,
		VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
	sidecar.Spec.Containers = append(sidecar.Spec.Containers, corev1.Container{Name: "sidecar", Image: "busybox",
		VolumeMounts: []corev1.VolumeMount{{Name: cacheDirVolumeName, MountPath: "/scratch"}}})
	plain := dynamoWorker()
	plain.Name, plain.UID = "plain", "uid-plain"
	if electionHash(sidecar) != electionHash(plain) {
		t.Fatal("the two pods must share a hash")
	}
	for _, p := range []*corev1.Pod{sidecar, plain} {
		if _, err := kc.CoreV1().Pods(p.Namespace).Create(context.Background(), p, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}

	first, err := m.Mutate(context.Background(), sidecar)
	if err != nil {
		t.Fatal(err)
	}
	if role := viewPatches(first).annotations[election.RoleAnnotation]; role != "" {
		t.Errorf("a pod the capture cannot read got role %q", role)
	}
	second, err := m.Mutate(context.Background(), plain)
	if err != nil {
		t.Fatal(err)
	}
	v := viewPatches(second)
	if v.annotations[election.RoleAnnotation] != string(election.RoleLeader) || v.gates != 0 {
		t.Errorf("the capturable pod was not the leader: role %q, gates %d", v.annotations[election.RoleAnnotation], v.gates)
	}
}

// A pod whose main container mounts the cachedir volume at the cachedir
// only through a subPath is one the capturer cannot read whole: it is not
// elected.
func TestElectionSkipsACachedirMountedThroughASubPath(t *testing.T) {
	kc := fake.NewSimpleClientset()
	el := &election.LeaseElector{KubeClient: kc, Namespace: "nvsnap-system", Deadline: 30 * time.Minute}
	m := electionMutator(t, el, &pendingStub{pendingOK: true})
	pod := dynamoWorker()
	pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: cacheDirVolumeName,
		VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
	pod.Spec.Containers[0].VolumeMounts = append(pod.Spec.Containers[0].VolumeMounts,
		corev1.VolumeMount{Name: cacheDirVolumeName, MountPath: m.CacheDir, SubPath: "part"})
	if _, err := kc.CoreV1().Pods(pod.Namespace).Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	if role := viewPatches(patches).annotations[election.RoleAnnotation]; role != "" {
		t.Errorf("a pod whose cachedir is a subPath got role %q", role)
	}
}

// Two replicas of one deployment mount the same writable claim at the
// cachedir, at the same subPath. Neither is seeded, by the CRIU fallback
// or by a cache set: a seed of one would switch the generation, and
// collect the one, the other's running engine reads. No step but the
// app's own mount touches the claim, and the capture id is not stamped.
func TestSharedCachedirClaimIsNeverSeeded(t *testing.T) {
	id := FallbackCaptureID("k", 0)
	for _, name := range []string{"replica-0", "replica-1"} {
		m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id, Generation: testFallbackGen}, true)
		pod.Name = name
		withCachedirClaim(pod, false, "shared", "")
		got := admit(t, m, pod)
		if seed := initNamed(got, fallbackSeedInit); seed != nil {
			t.Errorf("%s: the shared claim is seeded: %+v", name, seed.VolumeMounts)
		}
		if a := got.Annotations[FallbackCaptureAnnotation]; a != "" {
			t.Errorf("%s: capture %q stamped on a pod that is not seeded", name, a)
		}
		for _, c := range got.Spec.InitContainers {
			for _, vm := range c.VolumeMounts {
				if vm.Name == cacheDirVolumeName && !vm.ReadOnly {
					t.Errorf("%s: init %s mounts the shared claim writable", name, c.Name)
				}
			}
		}
	}
}

// The pod's own emptyDir mounted at a subPath is seeded at that subPath.
func TestFallbackSeedsThePodsOwnCachedirAtItsSubPath(t *testing.T) {
	id := FallbackCaptureID("k", 0)
	m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id, Generation: testFallbackGen}, true)
	withCachedirEmptyDir(pod, "project/a")
	got := admit(t, m, pod)
	seed := initNamed(got, fallbackSeedInit)
	if seed == nil || got.Annotations[FallbackCaptureAnnotation] != id {
		t.Fatalf("the pod's own cachedir is not seeded: %v %q", seed != nil, got.Annotations[FallbackCaptureAnnotation])
	}
	for _, vm := range seed.VolumeMounts {
		if vm.Name == cacheDirVolumeName && (vm.SubPath != "project/a" || vm.ReadOnly) {
			t.Errorf("the seed mounts %+v; the app mounts project/a", vm)
		}
	}
}

// A worker that mounts its cachedir volume at the cachedir and a subtree
// of it (builds) over cache/ sees builds there, not the volume's cache/:
// a capture of the volume would give followers what the leader never
// read. It is neither elected nor gated as a follower.
func TestElectionSkipsAShadowedCachedir(t *testing.T) {
	kc := fake.NewSimpleClientset()
	el := &election.LeaseElector{KubeClient: kc, Namespace: "nvsnap-system", Deadline: 30 * time.Minute}
	m := electionMutator(t, el, &pendingStub{pendingOK: true})
	for i, extra := range []corev1.VolumeMount{
		{Name: "work", MountPath: m.CacheDir + "/cache", SubPath: "builds"},
		{Name: "models", MountPath: m.CacheDir + "/cache/hf"},
	} {
		pod := dynamoWorker()
		pod.Name = fmt.Sprintf("w-%d", i)
		pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: "work",
			VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
		pod.Spec.Containers[0].VolumeMounts = append(pod.Spec.Containers[0].VolumeMounts,
			corev1.VolumeMount{Name: "work", MountPath: m.CacheDir}, extra)
		if _, err := kc.CoreV1().Pods(pod.Namespace).Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		patches, err := m.Mutate(context.Background(), pod)
		if err != nil {
			t.Fatal(err)
		}
		if role := viewPatches(patches).annotations[election.RoleAnnotation]; role != "" {
			t.Errorf("%s under the cachedir: elected as %q", extra.MountPath, role)
		}
	}
}

// An elected leader must mount a volume the agent's process checks
// can identify. A refused leader would strand its followers.
func TestElectionSkipsUncheckedCachedir(t *testing.T) {
	for _, vol := range []corev1.Volume{
		{Name: "existing-cache", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}},
		{Name: cacheDirVolumeName, VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{Path: "/cache-host"}}},
	} {
		el := &fakeElector{role: election.RoleLeader}
		m := electionMutator(t, el, &pendingStub{pendingOK: true})
		p := dynamoWorker()
		p.Spec.Volumes = append(p.Spec.Volumes, vol)
		p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: vol.Name, MountPath: m.CacheDir})
		if _, err := m.Mutate(context.Background(), p); err != nil {
			t.Fatal(err)
		}
		if el.called != 0 {
			t.Errorf("elected leader for %s", vol.Name)
		}
	}
}
