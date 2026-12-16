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

package webhook

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// patchInto applies one JSON-patch op (add, replace or remove) at parts
// below node and returns the updated node. Arrays support appending ("-"),
// inserting at an index (add) and addressing an element by index.
func patchInto(t *testing.T, node any, parts []string, op string, v any) any {
	t.Helper()
	key := parts[0]
	switch c := node.(type) {
	case map[string]any:
		if len(parts) == 1 {
			_, exists := c[key]
			switch {
			case op == "add" && exists:
				t.Fatalf("add would overwrite existing member %q", key)
			case op != "add" && !exists:
				t.Fatalf("%s of missing member %q", op, key)
			case op == "remove":
				delete(c, key)
			default:
				c[key] = v
			}
			return c
		}
		child, ok := c[key]
		if !ok {
			t.Fatalf("no member %q", key)
		}
		c[key] = patchInto(t, child, parts[1:], op, v)
		return c
	case []any:
		if key == "-" {
			if len(parts) != 1 || op != "add" {
				t.Fatalf("'-' only valid as the last token of an add")
			}
			return append(c, v)
		}
		i, err := strconv.Atoi(key)
		insert := len(parts) == 1 && op == "add"
		if err != nil || i < 0 || i > len(c) || (i == len(c) && !insert) {
			t.Fatalf("bad array index %q", key)
		}
		if len(parts) == 1 {
			switch op {
			case "add":
				return append(c[:i], append([]any{v}, c[i:]...)...)
			case "remove":
				return append(c[:i], c[i+1:]...)
			}
			c[i] = v
			return c
		}
		c[i] = patchInto(t, c[i], parts[1:], op, v)
		return c
	default:
		t.Fatalf("cannot descend into %T at %q", node, key)
	}
	return nil
}

func applyPatches(t *testing.T, pod *corev1.Pod, ops []PatchOp) *corev1.Pod {
	t.Helper()
	raw, err := json.Marshal(pod)
	if err != nil {
		t.Fatal(err)
	}
	var doc any
	if uerr := json.Unmarshal(raw, &doc); uerr != nil {
		t.Fatal(uerr)
	}
	for _, op := range ops {
		vraw, merr := json.Marshal(op.Value)
		if merr != nil {
			t.Fatal(merr)
		}
		var v any
		if uerr := json.Unmarshal(vraw, &v); uerr != nil {
			t.Fatal(uerr)
		}
		parts := strings.Split(strings.TrimPrefix(op.Path, "/"), "/")
		for i := range parts { // RFC 6901: "~1" is "/", "~0" is "~"
			parts[i] = strings.ReplaceAll(strings.ReplaceAll(parts[i], "~1", "/"), "~0", "~")
		}
		doc = patchInto(t, doc, parts, op.Op, v)
	}
	out, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	var res corev1.Pod
	if err := json.Unmarshal(out, &res); err != nil {
		t.Fatal(err)
	}
	return &res
}

func gpushareTestPod(annotated bool, gpuEnv []corev1.EnvVar) *corev1.Pod {
	p := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "vllm", Namespace: "ns"},
		Spec: corev1.PodSpec{Containers: []corev1.Container{
			{Name: "sidecar", Image: "proxy"},
			{
				Name: "engine", Image: "vllm", Env: gpuEnv,
				Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("4")}},
			},
		}},
	}
	if annotated {
		p.Annotations = map[string]string{GPUShareAnnotation: "true"}
	}
	return p
}

func envOf(c corev1.Container, name string) *corev1.EnvVar {
	for i := range c.Env {
		if c.Env[i].Name == name {
			return &c.Env[i]
		}
	}
	return nil
}

func mountAt(c corev1.Container, path string) *corev1.VolumeMount {
	for i := range c.VolumeMounts {
		if c.VolumeMounts[i].MountPath == path {
			return &c.VolumeMounts[i]
		}
	}
	return nil
}

func TestGPUSharePatches_NotAnnotated(t *testing.T) {
	m := &Mutator{}
	if p := m.gpusharePatches(context.Background(), gpushareTestPod(false, nil)); p != nil {
		t.Fatalf("pod without %s must be left alone, got %v", GPUShareAnnotation, p)
	}
}

// An annotated pod's GPU container gets the per-pod store, the node bundle
// and the library in LD_PRELOAD; the sidecar is untouched.
func TestGPUSharePatches_PlacesLibraryAndStore(t *testing.T) {
	m := &Mutator{HostBundleRoot: "/bundle", GPUShareHostRoot: "/ckpt/gpushare-pods"}
	pod := gpushareTestPod(true, nil)
	got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))

	vols := map[string]corev1.Volume{}
	for _, v := range got.Spec.Volumes {
		vols[v.Name] = v
	}
	if v := vols[gpushareStoreVolume]; v.HostPath == nil || v.HostPath.Path != "/ckpt/gpushare-pods" ||
		v.HostPath.Type == nil || *v.HostPath.Type != corev1.HostPathDirectoryOrCreate {
		t.Errorf("store volume = %+v", v)
	}
	if v := vols[gpushareLibVolume]; v.HostPath == nil || v.HostPath.Path != "/bundle/nvsnap" {
		t.Errorf("library volume = %+v", v)
	}

	engine := got.Spec.Containers[1]
	store := mountAt(engine, GPUShareStorePath)
	if store == nil || store.Name != gpushareStoreVolume || store.SubPathExpr != "$("+gpusharePodUIDEnv+")" {
		t.Errorf("store mount = %+v; want a per-pod subPathExpr", store)
	}
	if lib := mountAt(engine, nvsnapToolsMountPath); lib == nil || !lib.ReadOnly {
		t.Errorf("library mount = %+v; want read-only at %s", lib, nvsnapToolsMountPath)
	}
	if e := envOf(engine, "LD_PRELOAD"); e == nil || e.Value != GPUShareLibPath {
		t.Errorf("LD_PRELOAD = %+v", e)
	}
	if e := envOf(engine, gpusharePodUIDEnv); e == nil || e.ValueFrom == nil || e.ValueFrom.FieldRef == nil ||
		e.ValueFrom.FieldRef.FieldPath != "metadata.uid" {
		t.Errorf("%s = %+v; want the pod uid from the downward API", gpusharePodUIDEnv, e)
	}

	side := got.Spec.Containers[0]
	if len(side.Env) != 0 || len(side.VolumeMounts) != 0 {
		t.Errorf("non-GPU container was modified: %+v", side)
	}
}

// An existing LD_PRELOAD keeps its libraries; the shim is appended once.
func TestGPUSharePatches_AppendsToExistingPreload(t *testing.T) {
	m := &Mutator{}
	pod := gpushareTestPod(true, []corev1.EnvVar{{Name: "A", Value: "1"}, {Name: "LD_PRELOAD", Value: "/usr/lib/libjemalloc.so"}})
	got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
	if e := envOf(got.Spec.Containers[1], "LD_PRELOAD"); e == nil || e.Value != "/usr/lib/libjemalloc.so:"+GPUShareLibPath {
		t.Errorf("LD_PRELOAD = %+v", e)
	}
	if n := len(got.Spec.Containers[1].Env); n != 4 {
		t.Errorf("env has %d entries, want 4 (A, LD_PRELOAD replaced in place, %s, %s)", n, gpusharePodUIDEnv, ncclIBVerbsLibEnv)
	}

	again := applyPatches(t, got, (&Mutator{}).gpusharePatches(context.Background(), got))
	if e := envOf(again.Spec.Containers[1], "LD_PRELOAD"); e.Value != "/usr/lib/libjemalloc.so:"+GPUShareLibPath {
		t.Errorf("re-admission changed LD_PRELOAD to %q", e.Value)
	}
}

// An LD_PRELOAD from a ConfigMap reference cannot be extended without
// dropping its value: that container is left alone, and with no other GPU
// container the pod is admitted unchanged.
func TestGPUSharePatches_PreloadFromReference(t *testing.T) {
	m := &Mutator{}
	pod := gpushareTestPod(true, []corev1.EnvVar{{Name: "LD_PRELOAD", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "cm"}, Key: "k"},
	}}})
	if p := m.gpusharePatches(context.Background(), pod); p != nil {
		t.Fatalf("want no patches, got %v", p)
	}
}

// The node bundle already mounted at /nvsnap (rootfs restore) is reused.
func TestGPUSharePatches_ReusesMountedBundle(t *testing.T) {
	m := &Mutator{}
	pod := gpushareTestPod(true, nil)
	pod.Spec.Volumes = []corev1.Volume{{Name: nvsnapToolsVolumeName}}
	pod.Spec.Containers[1].VolumeMounts = []corev1.VolumeMount{{Name: nvsnapToolsVolumeName, MountPath: nvsnapToolsMountPath, ReadOnly: true}}
	got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
	for _, v := range got.Spec.Volumes {
		if v.Name == gpushareLibVolume {
			t.Fatalf("library volume added although the bundle is already mounted")
		}
	}
	n := 0
	for _, vm := range got.Spec.Containers[1].VolumeMounts {
		if vm.MountPath == nvsnapToolsMountPath {
			n++
		}
	}
	if n != 1 {
		t.Fatalf("%d mounts at %s, want 1", n, nvsnapToolsMountPath)
	}
}

// The store volume is the node's directory of every pod's saved GPU
// memory; only the per-pod mount gpushare places may reach it. A pod that
// brings its own reference to it (a sidecar or init mounting the volume
// name without the per-pod subPath, its own volume under that name, a
// second pod-uid variable that would win over the placed one) is not
// given the store at all.
func TestGPUSharePatches_ConfinesTheStoreToThePod(t *testing.T) {
	ownUID := corev1.EnvVar{Name: gpusharePodUIDEnv, ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.uid"}}}
	perPod := corev1.VolumeMount{Name: gpushareStoreVolume, MountPath: GPUShareStorePath, SubPathExpr: "$(" + gpusharePodUIDEnv + ")"}
	cases := map[string]func(*corev1.Pod){
		"a sidecar mounting the store root": func(p *corev1.Pod) {
			p.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{{Name: gpushareStoreVolume, MountPath: "/all-pods"}}
		},
		"a sidecar mounting another pod's directory": func(p *corev1.Pod) {
			p.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{{Name: gpushareStoreVolume, MountPath: "/other", SubPath: "another-pod-uid"}}
		},
		"the GPU container mounting the store root": func(p *corev1.Pod) {
			p.Spec.Containers[1].VolumeMounts = []corev1.VolumeMount{{Name: gpushareStoreVolume, MountPath: "/all-pods"}}
		},
		"an init container mounting the store": func(p *corev1.Pod) {
			p.Spec.InitContainers = []corev1.Container{{Name: "copy", Image: "busybox", VolumeMounts: []corev1.VolumeMount{{Name: gpushareStoreVolume, MountPath: "/all-pods"}}}}
		},
		"an ephemeral container mounting the store": func(p *corev1.Pod) {
			p.Spec.EphemeralContainers = []corev1.EphemeralContainer{{EphemeralContainerCommon: corev1.EphemeralContainerCommon{
				Name: "debug", Image: "busybox", VolumeMounts: []corev1.VolumeMount{{Name: gpushareStoreVolume, MountPath: "/all-pods"}}}}}
		},
		"the pod's own volume under the store name": func(p *corev1.Pod) {
			p.Spec.Volumes = []corev1.Volume{{Name: gpushareStoreVolume, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}
		},
		"a placed-looking mount whose pod uid is another pod's": func(p *corev1.Pod) {
			dirOrCreate := corev1.HostPathDirectoryOrCreate
			p.Spec.Volumes = []corev1.Volume{{Name: gpushareStoreVolume, VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{Path: DefaultGPUShareHostRoot, Type: &dirOrCreate}}}}
			p.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{perPod}
			p.Spec.Containers[0].Env = []corev1.EnvVar{{Name: gpusharePodUIDEnv, Value: "another-pod-uid"}}
		},
		"the pod uid variable set twice": func(p *corev1.Pod) {
			p.Spec.Containers[1].Env = []corev1.EnvVar{{Name: gpusharePodUIDEnv, Value: "x"}, {Name: gpusharePodUIDEnv, Value: "another-pod-uid"}}
		},
	}
	for name, mutate := range cases {
		pod := gpushareTestPod(true, nil)
		mutate(pod)
		if p := (&Mutator{}).gpusharePatches(context.Background(), pod); p != nil {
			got := applyPatches(t, pod, p)
			t.Errorf("%s: the store was placed: volumes=%+v", name, got.Spec.Volumes)
		}
	}

	// A manifest written from an admitted pod carries the placement itself,
	// a sidecar's own per-pod mount included: nothing is placed twice.
	placed := applyPatches(t, gpushareTestPod(true, nil), (&Mutator{}).gpusharePatches(context.Background(), gpushareTestPod(true, nil)))
	placed.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{perPod}
	placed.Spec.Containers[0].Env = []corev1.EnvVar{ownUID}
	if p := (&Mutator{}).gpusharePatches(context.Background(), placed); p != nil {
		t.Errorf("an intact placement must be left as it is, got %v", p)
	}
	// One pod-uid variable of the pod's own is replaced in place, as before.
	pod := gpushareTestPod(true, []corev1.EnvVar{{Name: gpusharePodUIDEnv, Value: "x"}})
	got := applyPatches(t, pod, (&Mutator{}).gpusharePatches(context.Background(), pod))
	if !podUIDFromDownwardAPI(got.Spec.Containers[1].Env) || mountAt(got.Spec.Containers[1], GPUShareStorePath) == nil {
		t.Errorf("a single pod-uid variable must become the pod's own: env=%+v", got.Spec.Containers[1].Env)
	}
}

// Through Mutate, a sidecar mount of the store root brought by the pod
// does not end up beside an injected store volume.
func TestMutate_GPUShareSidecarCannotReachTheStoreRoot(t *testing.T) {
	m := &Mutator{Backend: newBackend(t)}
	pod := gpushareTestPod(true, nil)
	pod.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{{Name: gpushareStoreVolume, MountPath: "/all-pods"}}
	ops, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, ops)
	for _, v := range got.Spec.Volumes {
		if v.Name == gpushareStoreVolume {
			t.Fatalf("the store volume was injected beside the sidecar's root mount: %+v", v)
		}
	}
}

// Through Mutate: gpushare placement rides along with an otherwise plain
// admission (no restore, no model volume, no election).
func TestMutate_GPUShareOnly(t *testing.T) {
	m := &Mutator{Backend: newBackend(t)}
	pod := gpushareTestPod(true, nil)
	ops, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, ops)
	if mountAt(got.Spec.Containers[1], GPUShareStorePath) == nil || envOf(got.Spec.Containers[1], "LD_PRELOAD") == nil {
		t.Fatalf("gpushare placement missing from Mutate's patches: %v", ops)
	}
}

// The store path must be a single top-level directory: the agent reaches it
// through /proc/<pid>/root, where an absolute symlink on the way (/var/run
// is one in the vLLM image) resolves against the agent's root, and the
// capture then reports the store missing.
func TestGPUShareStorePathIsTopLevel(t *testing.T) {
	if !strings.HasPrefix(GPUShareStorePath, "/") || strings.Count(GPUShareStorePath, "/") != 1 {
		t.Fatalf("GPUShareStorePath %q must be a top-level directory", GPUShareStorePath)
	}
}

// A pod annotated for multi-node sharing gets fabric handles switched on,
// unless it sets the variable itself; without the annotation it is unset.
func TestGPUSharePatches_FabricAnnotation(t *testing.T) {
	m := &Mutator{}
	pod := gpushareTestPod(true, nil)
	got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
	if e := envOf(got.Spec.Containers[1], gpushareFabricEnv); e != nil {
		t.Errorf("unannotated pod got %s=%q", gpushareFabricEnv, e.Value)
	}

	pod = gpushareTestPod(true, nil)
	pod.Annotations[GPUShareFabricAnnotation] = "true"
	got = applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
	if e := envOf(got.Spec.Containers[1], gpushareFabricEnv); e == nil || e.Value != "1" {
		t.Errorf("%s = %+v, want 1", gpushareFabricEnv, e)
	}

	pod = gpushareTestPod(true, []corev1.EnvVar{{Name: gpushareFabricEnv, Value: "0"}})
	pod.Annotations[GPUShareFabricAnnotation] = "true"
	got = applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
	if e := envOf(got.Spec.Containers[1], gpushareFabricEnv); e == nil || e.Value != "0" {
		t.Errorf("the pod's own %s was overridden: %+v", gpushareFabricEnv, e)
	}
}

// nvsnap.io/nixl-pause adds the opt-in marker and the early control
// socket to the GPU containers only when the cluster honors it, never to a
// sidecar, never to a pod that is not under gpushare, and never over a
// value the pod sets itself.
func TestGPUSharePatches_NIXLPause(t *testing.T) {
	both := []string{nixlPauseEnv, gpushareCtlOnCUDAUseEnv}
	annotated := func(gpushare bool, env []corev1.EnvVar) *corev1.Pod {
		p := gpushareTestPod(gpushare, env)
		if p.Annotations == nil {
			p.Annotations = map[string]string{}
		}
		p.Annotations[NIXLPauseAnnotation] = "true"
		return p
	}
	for _, tc := range []struct {
		name    string
		enabled bool
		pod     *corev1.Pod
		want    map[string]string // env on the GPU container; "" = absent
	}{
		{"on, annotated", true, annotated(true, nil), map[string]string{nixlPauseEnv: "1", gpushareCtlOnCUDAUseEnv: "1"}},
		{"off, annotated", false, annotated(true, nil), map[string]string{nixlPauseEnv: "", gpushareCtlOnCUDAUseEnv: ""}},
		{"on, not annotated", true, gpushareTestPod(true, nil), map[string]string{nixlPauseEnv: "", gpushareCtlOnCUDAUseEnv: ""}},
		{"on, annotated, own value kept", true,
			annotated(true, []corev1.EnvVar{{Name: gpushareCtlOnCUDAUseEnv, Value: "0"}}),
			map[string]string{nixlPauseEnv: "1", gpushareCtlOnCUDAUseEnv: "0"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &Mutator{NIXLPause: tc.enabled}
			got := applyPatches(t, tc.pod, m.gpusharePatches(context.Background(), tc.pod))
			for _, name := range both {
				e, want := envOf(got.Spec.Containers[1], name), tc.want[name]
				switch {
				case want == "" && e != nil:
					t.Errorf("%s = %q, want unset", name, e.Value)
				case want != "" && (e == nil || e.Value != want):
					t.Errorf("%s = %+v, want %q", name, e, want)
				}
				if e := envOf(got.Spec.Containers[0], name); e != nil {
					t.Errorf("sidecar got %s=%q", name, e.Value)
				}
			}
		})
	}

	// An opt-in added to a pod that already carries the placement (a
	// manifest written from an admitted pod) adds only the env.
	placed := applyPatches(t, gpushareTestPod(true, nil), (&Mutator{}).gpusharePatches(context.Background(), gpushareTestPod(true, nil)))
	placed.Annotations[NIXLPauseAnnotation] = "true"
	m0 := &Mutator{NIXLPause: true}
	got := applyPatches(t, placed, m0.gpusharePatches(context.Background(), placed))
	if e := envOf(got.Spec.Containers[1], nixlPauseEnv); e == nil || e.Value != "1" {
		t.Errorf("placed pod: %s = %+v, want 1", nixlPauseEnv, e)
	}
	if len(got.Spec.Volumes) != len(placed.Spec.Volumes) || len(got.Spec.Containers[1].VolumeMounts) != len(placed.Spec.Containers[1].VolumeMounts) {
		t.Errorf("placed pod: the placement was repeated: %d volumes (was %d)", len(got.Spec.Volumes), len(placed.Spec.Volumes))
	}
	if ops := m0.gpusharePatches(context.Background(), got); len(ops) != 0 {
		t.Errorf("placed pod with the env: patched again: %+v", ops)
	}

	// A pod opted out of gpushare gets nothing, annotation or not.
	m := &Mutator{NIXLPause: true, GPUShareByDefault: true}
	pod := annotated(false, nil)
	pod.Annotations[GPUShareAnnotation] = "false"
	if ops := m.gpusharePatches(context.Background(), pod); len(ops) != 0 {
		t.Errorf("a pod opted out of gpushare was patched: %+v", ops)
	}
}

// With the cluster's switch off, a pod that sets NVSNAP_NIXL_PAUSE=1
// itself does not keep it: the GPU container's value is replaced with "0",
// annotated or not, placed or not, so the agent does not see an opt-in the
// cluster did not grant. With the switch on and the annotation, the pod's
// own value stands, as before.
func TestGPUSharePatches_NIXLPauseEnvWithTheSwitchOff(t *testing.T) {
	own := func(v string) []corev1.EnvVar { return []corev1.EnvVar{{Name: nixlPauseEnv, Value: v}} }
	annotate := func(p *corev1.Pod) *corev1.Pod { p.Annotations[NIXLPauseAnnotation] = "true"; return p }
	for _, tc := range []struct {
		name string
		on   bool
		pod  *corev1.Pod
		want string
	}{
		{"off, not annotated", false, gpushareTestPod(true, own("1")), "0"},
		{"off, annotated", false, annotate(gpushareTestPod(true, own("1"))), "0"},
		{"off, from a reference", false, gpushareTestPod(true, []corev1.EnvVar{{Name: nixlPauseEnv,
			ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}}}}), "0"},
		{"on, annotated", true, annotate(gpushareTestPod(true, own("1"))), "1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &Mutator{NIXLPause: tc.on}
			got := applyPatches(t, tc.pod, m.gpusharePatches(context.Background(), tc.pod))
			if e := envOf(got.Spec.Containers[1], nixlPauseEnv); e == nil || e.Value != tc.want || e.ValueFrom != nil {
				t.Errorf("%s = %+v, want %q", nixlPauseEnv, e, tc.want)
			}
			// Admitted again (a manifest written from the admitted pod): unchanged.
			if ops := m.gpusharePatches(context.Background(), got); len(ops) != 0 {
				t.Errorf("admitted again: patched: %+v", ops)
			}
		})
	}

	// A pod that already carries the placement is corrected too.
	placed := applyPatches(t, gpushareTestPod(true, nil), (&Mutator{}).gpusharePatches(context.Background(), gpushareTestPod(true, nil)))
	placed.Spec.Containers[1].Env = append(placed.Spec.Containers[1].Env, own("1")...)
	got := applyPatches(t, placed, (&Mutator{}).gpusharePatches(context.Background(), placed))
	if e := envOf(got.Spec.Containers[1], nixlPauseEnv); e == nil || e.Value != "0" {
		t.Errorf("placed pod: %s = %+v, want 0", nixlPauseEnv, e)
	}
}

// ibvLibEnv is whichever variable gives container c the bundled verbs
// library: NCCL_IBVERBS_LIB, or NVSNAP_IBV_LIB (the unannotated default,
// which the preloaded library applies); nil when neither is set.
func ibvLibEnv(c corev1.Container) *corev1.EnvVar {
	if e := envOf(c, ncclIBVerbsLibEnv); e != nil {
		return e
	}
	return envOf(c, gpushareIBVLibEnv)
}

// Every pod under the library gets NCCL pointed at the bundled verbs
// library, with no cluster switch: only GPU containers, and not where the
// pod names a library itself or is annotated nvsnap.io/gpushare-ibv:
// "false". Unannotated, through NVSNAP_IBV_LIB; annotated "true", through
// NCCL_IBVERBS_LIB. A pod outside the library gets nothing.
func TestGPUSharePatches_IBV(t *testing.T) {
	m := &Mutator{}
	for _, annotation := range []string{"", "true"} {
		pod := gpushareTestPod(true, nil)
		want := gpushareIBVLibEnv
		if annotation != "" {
			pod.Annotations[GPUShareIBVAnnotation] = annotation
			want = ncclIBVerbsLibEnv
		}
		got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
		if e := ibvLibEnv(got.Spec.Containers[1]); e == nil || e.Name != want || e.Value != GPUShareIBVLibPath {
			t.Errorf("annotation %q: %+v, want %s=%s", annotation, e, want, GPUShareIBVLibPath)
		}
		if e := ibvLibEnv(got.Spec.Containers[0]); e != nil {
			t.Errorf("annotation %q: a container without GPUs got %s=%q", annotation, e.Name, e.Value)
		}

		pod = gpushareTestPod(true, []corev1.EnvVar{{Name: ncclIBVerbsLibEnv, Value: "/opt/my/libibverbs.so"}})
		if annotation != "" {
			pod.Annotations[GPUShareIBVAnnotation] = annotation
		}
		got = applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
		if e := envOf(got.Spec.Containers[1], ncclIBVerbsLibEnv); e == nil || e.Value != "/opt/my/libibverbs.so" {
			t.Errorf("annotation %q: the pod's own %s was overridden: %+v", annotation, ncclIBVerbsLibEnv, e)
		}
		if e := envOf(got.Spec.Containers[1], gpushareIBVLibEnv); e != nil {
			t.Errorf("annotation %q: the pod names its own library, yet %s=%q", annotation, e.Name, e.Value)
		}
	}

	pod := gpushareTestPod(true, nil)
	pod.Annotations[GPUShareIBVAnnotation] = "false"
	got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
	if e := ibvLibEnv(got.Spec.Containers[1]); e != nil {
		t.Errorf("pod annotated false got %s=%q", e.Name, e.Value)
	}

	pod = gpushareTestPod(true, nil)
	pod.Annotations[GPUShareAnnotation] = "false"
	if p := m.gpusharePatches(context.Background(), pod); len(p) != 0 {
		t.Errorf("a pod outside the library was patched: %v", p)
	}
}

// A verbs library the operator configured for the pod through DebugEnv
// wins over the bundled default, through Mutate's full admission patch
// plan; a pod DebugEnv does not match still gets the bundled library.
func TestMutate_GPUShareIBVDebugEnvWins(t *testing.T) {
	m := &Mutator{Backend: newBackend(t), DebugEnv: []DebugEnv{{Label: "app", Values: []string{"w"},
		Env: map[string]string{ncclIBVerbsLibEnv: "/opt/custom.so"}}}}
	admitted := func(app string) *corev1.Pod {
		pod := gpushareTestPod(true, nil)
		pod.Labels = map[string]string{"app": app}
		ops, err := m.Mutate(context.Background(), pod)
		if err != nil {
			t.Fatal(err)
		}
		return applyPatches(t, pod, ops)
	}
	got := admitted("w")
	if envOf(got.Spec.Containers[1], "LD_PRELOAD") == nil {
		t.Fatalf("gpushare placement missing from Mutate's patches")
	}
	if e := envOf(got.Spec.Containers[1], ncclIBVerbsLibEnv); e == nil || e.Value != "/opt/custom.so" {
		t.Errorf("%s = %+v, want the DebugEnv value /opt/custom.so", ncclIBVerbsLibEnv, e)
	}
	if e := envOf(got.Spec.Containers[1], gpushareIBVLibEnv); e != nil {
		t.Errorf("DebugEnv names a library, yet %s=%q", e.Name, e.Value)
	}
	if e := ibvLibEnv(admitted("x").Spec.Containers[1]); e == nil || e.Name != gpushareIBVLibEnv || e.Value != GPUShareIBVLibPath {
		t.Errorf("a pod DebugEnv does not match: %+v, want %s=%s", e, gpushareIBVLibEnv, GPUShareIBVLibPath)
	}
}

// A verbs library the pod may bring through envFrom wins when the pod is
// not annotated; only the annotation "true" overrides what admission
// cannot read. An
// envFrom whose prefix cannot form the name brings none.
func TestGPUSharePatches_IBVEnvFrom(t *testing.T) {
	m := &Mutator{}
	withEnvFrom := func(prefix string) *corev1.Pod {
		pod := gpushareTestPod(true, nil)
		pod.Spec.Containers[1].EnvFrom = []corev1.EnvFromSource{{Prefix: prefix,
			ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "nccl"}}}}
		return pod
	}
	for _, tc := range []struct {
		name, prefix, annotation string
		want                     string // the variable that carries the path, "" for none
	}{
		{"default, envFrom may set it", "", "", ""},
		{"default, envFrom prefix NCCL_", "NCCL_", "", ""},
		{"default, envFrom prefix cannot form it", "APP_", "", gpushareIBVLibEnv},
		{"annotated true, envFrom may set it", "", "true", ncclIBVerbsLibEnv},
		{"annotated false", "APP_", "false", ""},
	} {
		pod := withEnvFrom(tc.prefix)
		if tc.annotation != "" {
			pod.Annotations[GPUShareIBVAnnotation] = tc.annotation
		}
		got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
		e := ibvLibEnv(got.Spec.Containers[1])
		if tc.want == "" && e != nil {
			t.Errorf("%s: %s=%q, want none", tc.name, e.Name, e.Value)
		}
		if tc.want != "" && (e == nil || e.Name != tc.want || e.Value != GPUShareIBVLibPath) {
			t.Errorf("%s: %+v, want %s=%s", tc.name, e, tc.want, GPUShareIBVLibPath)
		}
	}
}

// The library path is injected only where the bundle that has it is
// mounted: a container that already mounts something else at the bundle's
// path keeps NCCL's own verbs (a path that is not there would turn NCCL's
// RDMA off), annotated or not. The current node bundle, already placed,
// still gets it.
func TestGPUSharePatches_IBVNeedsTheBundle(t *testing.T) {
	m := &Mutator{BundleID: "v7"}
	other := func(path string) *corev1.Pod {
		pod := gpushareTestPod(true, nil)
		pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: "tools",
			VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{Path: path}}})
		pod.Spec.Containers[1].VolumeMounts = append(pod.Spec.Containers[1].VolumeMounts,
			corev1.VolumeMount{Name: "tools", MountPath: nvsnapToolsMountPath})
		return pod
	}
	for _, annotation := range []string{"", "true"} {
		pod := other("/opt/old-tools")
		if annotation != "" {
			pod.Annotations[GPUShareIBVAnnotation] = annotation
		}
		got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
		if e := ibvLibEnv(got.Spec.Containers[1]); e != nil {
			t.Errorf("annotation %q: another mount at %s, yet %s=%q", annotation, nvsnapToolsMountPath, e.Name, e.Value)
		}
		if e := envOf(got.Spec.Containers[1], "LD_PRELOAD"); e == nil {
			t.Errorf("annotation %q: the preload was dropped with the verbs library", annotation)
		}
	}
	pod := other(m.bundleDir(m.BundleID))
	got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
	if e := ibvLibEnv(got.Spec.Containers[1]); e == nil || e.Name != gpushareIBVLibEnv || e.Value != GPUShareIBVLibPath {
		t.Errorf("the current bundle at %s: %+v, want %s=%s", nvsnapToolsMountPath, e, gpushareIBVLibEnv, GPUShareIBVLibPath)
	}
	// A directory inside the current bundle is not its root.
	for name, set := range map[string]func(*corev1.VolumeMount){
		"subPath":     func(vm *corev1.VolumeMount) { vm.SubPath = "old" },
		"subPathExpr": func(vm *corev1.VolumeMount) { vm.SubPathExpr = "$(POD_NAME)" },
	} {
		pod := other(m.bundleDir(m.BundleID))
		mounts := pod.Spec.Containers[1].VolumeMounts
		set(&mounts[len(mounts)-1])
		got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
		if e := ibvLibEnv(got.Spec.Containers[1]); e != nil {
			t.Errorf("the current bundle with a %s at %s: %s=%q", name, nvsnapToolsMountPath, e.Name, e.Value)
		}
	}
}

// Debug variables land on the GPU containers of the matching pods only,
// next to the gpushare library, and never override the pod's own values.
func TestDebugEnv(t *testing.T) {
	m := &Mutator{GPUShareByDefault: true, DebugEnv: []DebugEnv{{
		Label: "function-id", Values: []string{"fn-a"},
		Env: map[string]string{"NVSNAP_GPUSHARE_DEBUG": "1", "NCCL_DEBUG": "INFO"},
	}}}
	pod := gpushareTestPod(false, []corev1.EnvVar{{Name: "NCCL_DEBUG", Value: "WARN"}})
	pod.Labels = map[string]string{"function-id": "fn-a"}
	got := applyPatches(t, pod, mergePatchPlan(append(m.gpusharePatches(context.Background(), pod), m.debugEnvPatches(pod)...)))
	engine := got.Spec.Containers[1]
	if e := envOf(engine, "NVSNAP_GPUSHARE_DEBUG"); e == nil || e.Value != "1" {
		t.Error("debug variable not set")
	}
	if e := envOf(engine, "NCCL_DEBUG"); e == nil || e.Value != "WARN" {
		t.Error("the pod's own value was overridden")
	}
	if envOf(engine, "LD_PRELOAD") == nil {
		t.Error("gpushare library lost next to the debug variables")
	}
	if envOf(got.Spec.Containers[0], "NVSNAP_GPUSHARE_DEBUG") != nil {
		t.Error("debug variable set on a container without GPUs")
	}
	other := gpushareTestPod(false, nil)
	other.Labels = map[string]string{"function-id": "fn-b"}
	if p := m.debugEnvPatches(other); p != nil {
		t.Error("non-matching pod patched")
	}
}

// Two patchers adding env to a container that has none must both land.
func TestDebugEnv_ContainerWithoutEnv(t *testing.T) {
	m := &Mutator{GPUShareByDefault: true, DebugEnv: []DebugEnv{{
		Label: "function-id", Values: []string{"fn-a"}, Env: map[string]string{"NVSNAP_GPUSHARE_DEBUG": "1"},
	}}}
	pod := gpushareTestPod(false, nil)
	pod.Labels = map[string]string{"function-id": "fn-a"}
	got := applyPatches(t, pod, mergePatchPlan(append(m.gpusharePatches(context.Background(), pod), m.debugEnvPatches(pod)...)))
	engine := got.Spec.Containers[1]
	if envOf(engine, "LD_PRELOAD") == nil || envOf(engine, "NVSNAP_GPUSHARE_DEBUG") == nil {
		t.Errorf("env lost: %v", engine.Env)
	}
}

// A gpushare container carries the restore's work volume, empty: a tree
// restored from it keeps that mountpoint, where its placeholder binds its
// own work volume, and the group restore's GPU resume and the restored
// processes meet there. A pod that brings a volume of that name, or a
// mount at that path, is left as it is.
func TestGPUSharePatches_RestoreWorkMount(t *testing.T) {
	m := &Mutator{HostBundleRoot: "/bundle", GPUShareHostRoot: "/ckpt/gpushare-pods"}
	pod := gpushareTestPod(true, nil)
	got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
	work := 0
	for _, v := range got.Spec.Volumes {
		if v.Name == restoreWorkVolume {
			work++
			if v.EmptyDir == nil {
				t.Errorf("restore work volume %+v, want an emptyDir", v)
			}
		}
	}
	if work != 1 {
		t.Fatalf("%d restore work volumes, want 1", work)
	}
	if wm := mountAt(got.Spec.Containers[1], RestoreWorkMountPath); wm == nil || wm.Name != restoreWorkVolume || wm.ReadOnly {
		t.Errorf("engine work mount %+v, want %s writable at %s", wm, restoreWorkVolume, RestoreWorkMountPath)
	}
	if wm := mountAt(got.Spec.Containers[0], RestoreWorkMountPath); wm != nil {
		t.Errorf("the container without GPUs got the work mount: %+v", wm)
	}

	own := gpushareTestPod(true, nil)
	own.Spec.Volumes = append(own.Spec.Volumes, corev1.Volume{Name: restoreWorkVolume})
	got = applyPatches(t, own, m.gpusharePatches(context.Background(), own))
	if wm := mountAt(got.Spec.Containers[1], RestoreWorkMountPath); wm != nil {
		t.Errorf("work mount added beside the pod's own %s volume: %+v", restoreWorkVolume, wm)
	}
}

// GPUShareMounted reports the library or the store mounted in the named
// container, or in any container when no name is given.
func TestGPUShareMounted(t *testing.T) {
	pod := func(mounts ...string) *corev1.Pod {
		var vms []corev1.VolumeMount
		for _, m := range mounts {
			vms = append(vms, corev1.VolumeMount{Name: "v", MountPath: m})
		}
		return &corev1.Pod{Spec: corev1.PodSpec{Containers: []corev1.Container{
			{Name: "utils", VolumeMounts: []corev1.VolumeMount{{Name: "x", MountPath: "/var/inf"}}},
			{Name: "inference", VolumeMounts: vms},
		}}}
	}
	for _, tc := range []struct {
		name      string
		pod       *corev1.Pod
		container string
		want      bool
	}{
		{"library", pod("/var/inf", nvsnapToolsMountPath), "inference", true},
		{"store", pod(GPUShareStorePath), "inference", true},
		{"any container", pod(nvsnapToolsMountPath), "", true},
		{"other container", pod(nvsnapToolsMountPath), "utils", false},
		{"neither", pod("/var/inf", "/nvsnap-restore-work"), "inference", false},
		{"nil pod", nil, "", false},
	} {
		if got := GPUShareMounted(tc.pod, tc.container); got != tc.want {
			t.Errorf("%s: GPUShareMounted = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// EngineSpansPods reads the pod's spec only: the fabric annotation "true",
// a multi-node engine flag, or a group size above one.
func TestEngineSpansPods(t *testing.T) {
	for _, tc := range []struct {
		name  string
		edit  func(*corev1.Pod)
		spans bool
	}{
		{"single pod", func(*corev1.Pod) {}, false},
		{"fabric annotated true", func(p *corev1.Pod) { p.Annotations[GPUShareFabricAnnotation] = "true" }, true},
		{"fabric false, group of two", func(p *corev1.Pod) {
			p.Annotations[GPUShareFabricAnnotation] = "false"
			p.Annotations[lwsSizeAnnotation] = "2"
		}, true},
		{"group of one", func(p *corev1.Pod) { p.Annotations[lwsSizeAnnotation] = "1" }, false},
		{"headless engine", func(p *corev1.Pod) { p.Spec.Containers[1].Args = []string{"serve", "m", "--headless"} }, true},
		{"scaling group", func(p *corev1.Pod) {
			p.Spec.Containers[1].Env = append(p.Spec.Containers[1].Env, corev1.EnvVar{Name: groveScalingGroupSizeEnv, Value: "2"})
		}, true},
		{"scaling group size from a reference", func(p *corev1.Pod) {
			p.Spec.Containers[1].Env = append(p.Spec.Containers[1].Env, corev1.EnvVar{Name: groveScalingGroupSizeEnv,
				ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.annotations['n']"}}})
		}, true},
		{"Ray cluster pod", func(p *corev1.Pod) { p.Labels = map[string]string{"ray.io/node-type": "worker"} }, true},
		{"--num-nodes 2", func(p *corev1.Pod) { p.Spec.Containers[1].Args = []string{"serve", "m", "--num-nodes", "2"} }, true},
		{"--nnodes=1", func(p *corev1.Pod) { p.Spec.Containers[1].Args = []string{"serve", "m", "--nnodes=1"} }, false},
		{"--node-rank 1", func(p *corev1.Pod) { p.Spec.Containers[1].Args = []string{"serve", "m", "--node-rank", "1"} }, true},
		{"data-parallel leader of an engine spanning nodes", func(p *corev1.Pod) {
			p.Spec.Containers[1].Args = []string{"serve", "m", "--data-parallel-size", "4", "--data-parallel-size-local=2", "--data-parallel-address", "10.0.0.1"}
		}, true},
		{"data-parallel node after the first", func(p *corev1.Pod) {
			p.Spec.Containers[1].Args = []string{"serve", "m", "--data-parallel-start-rank", "2"}
		}, true},
		{"single node data-parallel engine", func(p *corev1.Pod) {
			p.Spec.Containers[1].Args = []string{"serve", "m", "--data-parallel-size", "2", "--data-parallel-size-local", "2", "--data-parallel-start-rank=0"}
		}, false},
		{"single node, data-parallel address", func(p *corev1.Pod) {
			p.Spec.Containers[1].Args = []string{"serve", "m", "--data-parallel-address", "127.0.0.1"}
		}, false},
		{"single node, master address", func(p *corev1.Pod) {
			p.Spec.Containers[1].Command = []string{"/bin/sh", "-c", "torchrun --master-addr=127.0.0.1 serve.py"}
		}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := gpushareTestPod(true, nil)
			tc.edit(p)
			if why := EngineSpansPods(p); (why != "") != tc.spans {
				t.Errorf("EngineSpansPods = %q, want spans %v", why, tc.spans)
			}
		})
	}
}

// An image may set NCCL_IBVERBS_LIB in its own environment, which
// admission cannot see and which any value in the pod's env replaces. So an
// unannotated pod gets no NCCL_IBVERBS_LIB, only the bundled library's path
// in NVSNAP_IBV_LIB, which the preloaded library reads for NCCL's dlopen of
// the default verbs names (gpushare.c ibv_redirect); it never sets
// NCCL_IBVERBS_LIB, so the image's value wins. Only the annotation "true", the pod owner's own choice, sets
// NCCL_IBVERBS_LIB itself.
func TestGPUSharePatches_IBVDefaultKeepsTheImagesLib(t *testing.T) {
	m := &Mutator{}
	pod := gpushareTestPod(true, nil)
	got := applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
	if e := envOf(got.Spec.Containers[1], ncclIBVerbsLibEnv); e != nil {
		t.Errorf("unannotated pod: %s=%q in the pod's env replaces one the image sets", ncclIBVerbsLibEnv, e.Value)
	}
	if e := envOf(got.Spec.Containers[1], gpushareIBVLibEnv); e == nil || e.Value != GPUShareIBVLibPath {
		t.Errorf("unannotated pod: %s = %+v, want %s", gpushareIBVLibEnv, e, GPUShareIBVLibPath)
	}
	if e := envOf(got.Spec.Containers[0], gpushareIBVLibEnv); e != nil {
		t.Errorf("a container without GPUs got %s=%q", gpushareIBVLibEnv, e.Value)
	}

	pod = gpushareTestPod(true, nil)
	pod.Annotations[GPUShareIBVAnnotation] = "true"
	got = applyPatches(t, pod, m.gpusharePatches(context.Background(), pod))
	if e := envOf(got.Spec.Containers[1], ncclIBVerbsLibEnv); e == nil || e.Value != GPUShareIBVLibPath {
		t.Errorf("annotated \"true\": %s = %+v, want %s", ncclIBVerbsLibEnv, e, GPUShareIBVLibPath)
	}
	if e := envOf(got.Spec.Containers[1], gpushareIBVLibEnv); e != nil {
		t.Errorf("annotated \"true\": %s=%q as well", gpushareIBVLibEnv, e.Value)
	}
}
