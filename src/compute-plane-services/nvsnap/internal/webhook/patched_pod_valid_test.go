// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"errors"
	"path"
	"testing"

	dto "github.com/prometheus/client_model/go"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
)

// assertPodSpecValid fails t when pod breaks the uniqueness rules the API
// server applies to a pod's containers, volumes and mounts: container
// names are unique across init and regular containers, volume names are
// unique in the pod, mount paths are unique in each container, and every
// mount names a volume the pod declares.
func assertPodSpecValid(t *testing.T, pod *corev1.Pod) {
	t.Helper()
	names := map[string]bool{}
	for _, cs := range [][]corev1.Container{pod.Spec.InitContainers, pod.Spec.Containers} {
		for _, c := range cs {
			if names[c.Name] {
				t.Errorf("duplicate container name %q", c.Name)
			}
			names[c.Name] = true
		}
	}
	declared := map[string]bool{}
	for _, v := range pod.Spec.Volumes {
		if declared[v.Name] {
			t.Errorf("duplicate volume name %q: %v", v.Name, pod.Spec.Volumes)
		}
		declared[v.Name] = true
	}
	check := func(kind string, c corev1.Container) {
		at := map[string]bool{}
		for _, vm := range c.VolumeMounts {
			mp := path.Clean(vm.MountPath)
			if at[mp] {
				t.Errorf("%s %s: duplicate mountPath %s: %v", kind, c.Name, mp, c.VolumeMounts)
			}
			at[mp] = true
			if !declared[vm.Name] {
				t.Errorf("%s %s mounts undeclared volume %q", kind, c.Name, vm.Name)
			}
		}
	}
	for _, c := range pod.Spec.InitContainers {
		check("init container", c)
	}
	for _, c := range pod.Spec.Containers {
		check("container", c)
	}
}

// A workload's own volume may carry a name the cachedir restore uses, at
// a place of its own. The restore's patch still yields a valid pod: no
// second volume of that name, and the workload's volume and mount are
// kept as authored.
func TestCachedirRestore_VolumeNameTakenByTheWorkload(t *testing.T) {
	for _, taken := range []string{cacheScratchVolumeName, cacheRWVolumeName} {
		t.Run(taken, func(t *testing.T) {
			m := &Mutator{
				CacheDir: "/opt/nvsnap",
				L2Backend: &stubL2Backend{mountResult: checkpointstore.PodMount{
					Volume: corev1.Volume{Name: "x", VolumeSource: corev1.VolumeSource{
						PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "rox-abc"}}},
				}},
			}
			stamped := map[string]string{"TORCHINDUCTOR_CACHE_DIR": "/opt/nvsnap/cache/torchinductor"}
			for name, d := range CachedirScratchDirs {
				stamped[name] = path.Join(m.CacheDir, d)
			}
			own := corev1.Volume{Name: taken, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}
			ownMount := corev1.VolumeMount{Name: taken, MountPath: "/engine/tmp"}
			pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "r", Namespace: "ns"},
				Spec: corev1.PodSpec{
					Volumes:    []corev1.Volume{own},
					Containers: []corev1.Container{{Name: "vllm", VolumeMounts: []corev1.VolumeMount{ownMount}}},
				}}
			patches, err := m.tryL2CacheDir(context.Background(), pod, "abc", checkpointstore.Manifest{Hash: "abc", CaptureMethod: "cachedir", CacheEnv: stamped})
			if err != nil {
				t.Fatal(err)
			}
			if len(patches) == 0 {
				t.Fatal("no restore patch: the path under test was not taken")
			}
			got := applyPatches(t, pod, patches)
			assertPodSpecValid(t, got)
			if v := volumeNamed(got, taken); v == nil || v.EmptyDir == nil || v.PersistentVolumeClaim != nil {
				t.Errorf("the workload's volume %s was replaced: %+v", taken, v)
			}
			if vm := mountAt(got.Spec.Containers[0], "/engine/tmp"); vm == nil || vm.Name != taken {
				t.Errorf("the workload's mount at /engine/tmp was changed: %+v", vm)
			}
			// The restore still makes the scratch place writable.
			for _, d := range CachedirScratchDirs {
				vm := mountAt(got.Spec.Containers[0], path.Join(m.CacheDir, d))
				if vm == nil || vm.Name == taken {
					t.Errorf("scratch place %s is not on the restore's own volume: %+v", d, vm)
				}
			}
		})
	}
}

// A fallback pod seeded from a capture whose workload has its own
// volumes under the seed's volume names is admitted valid, through the
// whole admission: its volumes are kept, and the seed reads the capture
// and its ready directory from volumes of its own.
func TestCRIUFallbackSeedVolumeNamesTakenByTheWorkload(t *testing.T) {
	id := FallbackCaptureID("k", 0)
	m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id, Generation: testFallbackGen}, true)
	for i, name := range []string{fallbackCaptureVolume, fallbackReadyVolume} {
		pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: name, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
		pod.Spec.Containers[0].VolumeMounts = append(pod.Spec.Containers[0].VolumeMounts,
			corev1.VolumeMount{Name: name, MountPath: "/engine/own" + string(rune('a'+i))})
	}
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, patches)
	assertPodSpecValid(t, got)
	seed := initNamed(got, fallbackSeedInit)
	if seed == nil {
		t.Fatalf("no seed: the path under test was not taken (patches %v)", patches)
	}
	for at, hostPath := range map[string]string{
		fallbackCaptureMount: fbCheckpoints + "/" + id,
		fallbackReadyMount:   fbCheckpoints + "/" + FallbackReadySubdir + "/" + id,
	} {
		vm := mountAt(*seed, at)
		if vm == nil {
			t.Errorf("the seed mounts nothing at %s", at)
			continue
		}
		if v := volumeNamed(got, vm.Name); v == nil || v.HostPath == nil || v.HostPath.Path != hostPath {
			t.Errorf("the seed reads %s from %+v, want the node's %s", at, v, hostPath)
		}
	}
	for _, name := range []string{fallbackCaptureVolume, fallbackReadyVolume} {
		if v := volumeNamed(got, name); v == nil || v.EmptyDir == nil {
			t.Errorf("the workload's volume %s was replaced: %+v", name, v)
		}
	}
}

// A fallback pod that already declares an init container under the
// seed's name is not given a second one: the patched pod would carry two
// containers of one name and the API server would refuse the pod. The
// patch is dropped and counted, and the pod is admitted as it came.
func TestCRIUFallbackSeedInitNameTakenByTheWorkload(t *testing.T) {
	id := FallbackCaptureID("k", 0)
	m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id, Generation: testFallbackGen}, true)
	if patches, err := m.Mutate(context.Background(), pod.DeepCopy()); err != nil || initNamed(applyPatches(t, pod, patches), fallbackSeedInit) == nil {
		t.Fatalf("the path under test was not taken: %v, %v", err, patches)
	}
	pod.Spec.InitContainers = append(pod.Spec.InitContainers, corev1.Container{Name: fallbackSeedInit, Image: "workload/own"})
	dropped := droppedPatches(t, metrics.PatchDroppedInvalidPod)
	patches, err := m.Mutate(context.Background(), pod)
	if err == nil || len(patches) != 0 {
		t.Fatalf("a patch with a second %s was returned (err %v): %v", fallbackSeedInit, err, patches)
	}
	if got := droppedPatches(t, metrics.PatchDroppedInvalidPod) - dropped; got != 1 {
		t.Errorf("the dropped patch was counted %v times", got)
	}
	assertPodSpecValid(t, applyPatches(t, pod, patches))
}

// The guard behind every builder: a patch that would give the pod a
// second volume of one name, a second mount at one path in a container,
// or a mount of an undeclared volume is refused; a problem the pod came
// with is not the patch's; a patch that cannot be applied is refused.
func TestPatchedPodProblems(t *testing.T) {
	pod := func() *corev1.Pod {
		return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "p", Namespace: "ns"}, Spec: corev1.PodSpec{
			Volumes:    []corev1.Volume{{Name: "own", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}},
			Containers: []corev1.Container{{Name: "c", VolumeMounts: []corev1.VolumeMount{{Name: "own", MountPath: "/data"}}}},
		}}
	}
	emptyDir := corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}
	for name, tc := range map[string]struct {
		pod     *corev1.Pod
		patches []PatchOp
		refused bool
	}{
		"a new volume and mount": {pod(), []PatchOp{
			{Op: "add", Path: "/spec/volumes/-", Value: corev1.Volume{Name: "new", VolumeSource: emptyDir}},
			{Op: "add", Path: "/spec/containers/0/volumeMounts/-", Value: corev1.VolumeMount{Name: "new", MountPath: "/new"}},
		}, false},
		"a second volume of a name": {pod(), []PatchOp{
			{Op: "add", Path: "/spec/volumes/-", Value: corev1.Volume{Name: "own", VolumeSource: emptyDir}},
		}, true},
		"a second mount at a path": {pod(), []PatchOp{
			{Op: "add", Path: "/spec/volumes/-", Value: corev1.Volume{Name: "new", VolumeSource: emptyDir}},
			{Op: "add", Path: "/spec/containers/0/volumeMounts/-", Value: corev1.VolumeMount{Name: "new", MountPath: "/data/"}},
		}, true},
		"a mount of an undeclared volume": {pod(), []PatchOp{
			{Op: "add", Path: "/spec/containers/0/volumeMounts/-", Value: corev1.VolumeMount{Name: "nowhere", MountPath: "/n"}},
		}, true},
		"an init container with two mounts at a path": {pod(), []PatchOp{
			{Op: "add", Path: "/spec/initContainers", Value: []corev1.Container{{Name: "i", VolumeMounts: []corev1.VolumeMount{
				{Name: "own", MountPath: "/x"}, {Name: "own", MountPath: "/x"}}}}},
		}, true},
		"an init container under a container's name": {pod(), []PatchOp{
			{Op: "add", Path: "/spec/initContainers", Value: []corev1.Container{{Name: "c"}}},
		}, true},
		"a second init container of a name": {func() *corev1.Pod {
			p := pod()
			p.Spec.InitContainers = []corev1.Container{{Name: "i"}}
			return p
		}(), []PatchOp{{Op: "add", Path: "/spec/initContainers/-", Value: corev1.Container{Name: "i"}}}, true},
		"an ephemeral container under a container's name": {pod(), []PatchOp{
			{Op: "add", Path: "/spec/ephemeralContainers", Value: []corev1.EphemeralContainer{
				{EphemeralContainerCommon: corev1.EphemeralContainerCommon{Name: "c"}}}},
		}, true},
		"a problem the pod came with": {func() *corev1.Pod {
			p := pod()
			p.Spec.Volumes = append(p.Spec.Volumes, p.Spec.Volumes[0])
			return p
		}(), []PatchOp{{Op: "add", Path: "/metadata/annotations", Value: map[string]string{"a": "b"}}}, false},
		"a patch that cannot be applied": {pod(), []PatchOp{
			{Op: "replace", Path: "/spec/containers/3/command", Value: []string{"x"}},
		}, true},
	} {
		t.Run(name, func(t *testing.T) {
			if err := patchedPodProblems(tc.pod, tc.patches); (err != nil) != tc.refused {
				t.Errorf("problems %v, want refused %v", err, tc.refused)
			}
		})
	}
}

// Mutate returns no patch that would make the pod invalid: the pod is
// admitted unchanged (fail-open) rather than refused by the API server.
// The rootfs overlay restore adds its scratch volume under a fixed name;
// a workload with its own volume of that name is the builder this guard
// stands behind.
func TestMutateRefusesAPatchThatMakesThePodInvalid(t *testing.T) {
	m, pod := newRootfsOverlayMutator(t, buildRootfsManifest(1))
	if patches, err := m.Mutate(context.Background(), pod); err != nil || len(patches) == 0 {
		t.Fatalf("the valid admission: %v, %d patches", err, len(patches))
	}
	pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: scratchVolumeName, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
	pod.Spec.Containers[0].VolumeMounts = append(pod.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: scratchVolumeName, MountPath: "/engine/tmp"})
	dropped := droppedPatches(t, metrics.PatchDroppedInvalidPod)
	patches, err := m.Mutate(context.Background(), pod)
	if err == nil || len(patches) != 0 {
		t.Fatalf("an invalid patch was returned (err %v): %v", err, patches)
	}
	if got := droppedPatches(t, metrics.PatchDroppedInvalidPod) - dropped; got != 1 {
		t.Errorf("the dropped patch was counted %v times", got)
	}
}

// droppedPatches is the count of webhook patches dropped for reason.
func droppedPatches(t *testing.T, reason string) float64 {
	t.Helper()
	var m dto.Metric
	if err := metrics.PatchesDropped.WithLabelValues(reason).Write(&m); err != nil {
		t.Fatal(err)
	}
	return m.GetCounter().GetValue()
}

// A workload that mounts its own volume where a cachedir restore puts the
// writable cache, or declares a volume under the cachedir's name, is not
// decorated: either would take a second mount at one path or a second
// volume of one name. The pod is left as authored, and valid.
func TestCachedirRestore_LeavesAPodWhoseCachePlaceIsTaken(t *testing.T) {
	m := &Mutator{
		CacheDir: "/opt/nvsnap",
		L2Backend: &stubL2Backend{mountResult: checkpointstore.PodMount{
			Volume: corev1.Volume{Name: "x", VolumeSource: corev1.VolumeSource{
				PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "rox-abc"}}},
		}},
	}
	own := corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}
	for name, pod := range map[string]*corev1.Pod{
		"its own mount at the cache place": {Spec: corev1.PodSpec{
			Volumes:    []corev1.Volume{{Name: "own", VolumeSource: own}},
			Containers: []corev1.Container{{Name: "vllm", VolumeMounts: []corev1.VolumeMount{{Name: "own", MountPath: "/opt/nvsnap/cache/"}}}},
		}},
		"its own volume under the cachedir's name": {Spec: corev1.PodSpec{
			Volumes: []corev1.Volume{{Name: cacheDirVolumeName, VolumeSource: own}},
			Containers: []corev1.Container{{Name: "vllm"}, {Name: "sidecar", VolumeMounts: []corev1.VolumeMount{
				{Name: cacheDirVolumeName, MountPath: "/side"}}}},
		}},
	} {
		t.Run(name, func(t *testing.T) {
			patches, err := m.tryL2CacheDir(context.Background(), pod, "abc", checkpointstore.Manifest{Hash: "abc", CaptureMethod: "cachedir",
				CacheEnv: map[string]string{"TORCHINDUCTOR_CACHE_DIR": "/opt/nvsnap/cache/torchinductor"}})
			if !errors.Is(err, errCachedirNotDecorated) || len(patches) != 0 {
				t.Errorf("not refused: %v, %v", err, patches)
			}
		})
	}
}

// The capture's cachedir is not injected into a pod that declares a
// volume under the cachedir's name: the agent finds the cachedir by it,
// and a second volume of one name makes the pod invalid.
func TestCachedirCapture_LeavesAPodWithAVolumeOfTheCachedirsName(t *testing.T) {
	m := &Mutator{CacheDir: "/opt/nvsnap"}
	pod := &corev1.Pod{Spec: corev1.PodSpec{
		Volumes: []corev1.Volume{{Name: cacheDirVolumeName, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}},
		Containers: []corev1.Container{{Name: "vllm"}, {Name: "sidecar", VolumeMounts: []corev1.VolumeMount{
			{Name: cacheDirVolumeName, MountPath: "/side"}}}},
	}}
	if p := m.cacheDirPatches(pod); len(p) != 0 {
		t.Errorf("capture cachedir injected: %v", p)
	}
	if p := m.cacheDirVolumeOnly(pod, &pod.Spec.Containers[0]); len(p) != 0 {
		t.Errorf("cachedir volume injected: %v", p)
	}
}

// A cachedir restore the restore refuses (the workload mounts its own
// volume at <cachedir>/cache) stays refused through the whole admission:
// it does not fall through to the L1 path, which would mount the capture
// read-only at the cachedir.
func TestMutate_RefusedCachedirRestoreDoesNotFallThroughToL1(t *testing.T) {
	b := newBackend(t)
	hash := "c1656e2e36d50f26b5dad10f151faef45ced9cc80f9ff6cdb4f8140eb03860da"
	manifest := checkpointstore.Manifest{CaptureMethod: "cachedir",
		SourcePodMeta: map[string]string{checkpointstore.SourceNamespaceMetaKey: "ns"},
		Volumes:       []checkpointstore.VolumeMeta{{Name: cacheDirVolumeName, MountPath: "/opt/nvsnap", Type: "emptyDir", FileCount: 1, SizeBytes: 1}}}
	if _, err := b.Put(context.Background(), hash, []checkpointstore.CaptureSource{{SrcPath: srcForManifest(t, manifest)}}, manifest); err != nil {
		t.Fatal(err)
	}
	m := &Mutator{Backend: b, CacheDir: "/opt/nvsnap", L2Backend: &stubL2Backend{mountResult: checkpointstore.PodMount{
		Volume: corev1.Volume{Name: "x", VolumeSource: corev1.VolumeSource{
			PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "rox-abc"}}},
	}}}
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "r", Namespace: "ns", Annotations: map[string]string{RestoreFromAnnotation: hash}},
		Spec: corev1.PodSpec{
			Volumes:    []corev1.Volume{{Name: "own", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}},
			Containers: []corev1.Container{{Name: "vllm", VolumeMounts: []corev1.VolumeMount{{Name: "own", MountPath: "/opt/nvsnap/cache"}}}},
		}}
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, patches)
	assertPodSpecValid(t, got)
	for _, vm := range got.Spec.Containers[0].VolumeMounts {
		if path.Clean(vm.MountPath) == "/opt/nvsnap" {
			t.Errorf("the refused restore mounted the capture at the cachedir: %+v", vm)
		}
	}
}

// A model-volume fallback pod whose workload declares its own
// nvsnap-cachedir volume, mounted only by a sidecar, gets no cachedir env
// in main (main has no cachedir mounted) and no seed into the sidecar's
// volume; the model landing's own patches stay.
func TestCRIUFallbackSidecarOwnsTheCachedirName(t *testing.T) {
	id := FallbackCaptureID("k", 0)
	m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id, Generation: testFallbackGen}, true)
	pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: cacheDirVolumeName, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
	pod.Spec.Containers = append(pod.Spec.Containers, corev1.Container{Name: "sidecar", Image: "busybox",
		VolumeMounts: []corev1.VolumeMount{{Name: cacheDirVolumeName, MountPath: "/side"}}})
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, patches)
	assertPodSpecValid(t, got)
	if initNamed(got, fallbackSeedInit) != nil {
		t.Error("a seed copies the capture into the sidecar's volume")
	}
	env := fbEnv(got.Spec.Containers[0])
	for _, name := range []string{"TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "HF_MODULES_CACHE"} {
		if v, ok := env[name]; ok {
			t.Errorf("main has %s=%s, under a cachedir it does not mount", name, v)
		}
	}
	claim := false
	for _, v := range got.Spec.Volumes {
		claim = claim || v.PersistentVolumeClaim != nil
	}
	if !claim {
		t.Errorf("the model landing's own patches were dropped too: %v", got.Spec.Volumes)
	}
}
