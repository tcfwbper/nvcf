// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/election"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelid"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

func gpuRank(name string, owner metav1.OwnerReference) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "sr-fn", OwnerReferences: []metav1.OwnerReference{owner}},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "engine", Image: "vllm/vllm-openai:v0.11.0",
			Args:      []string{"--model", "Qwen/Qwen3-8B"},
			Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("4")}}}}},
	}
}

func ptrTrue() *bool { t := true; return &t }

// dynamoReplica is gpuRank for a Dynamo worker with no multi-node flag: a
// whole engine, so its StatefulSet's replicas are independent.
func dynamoReplica(name string, owner metav1.OwnerReference) *corev1.Pod {
	p := gpuRank(name, owner)
	p.Spec.Containers[0].Command = []string{"sh", "-c"}
	p.Spec.Containers[0].Args = []string{"exec python3 -m dynamo.vllm --model Qwen/Qwen3-8B"}
	return p
}

// engineRank is gpuRank for an engine that spans its StatefulSet's pods:
// every pod of the template carries the multi-node flag (ranks other than 0
// run with --headless, chosen in the shell from the pod's ordinal).
func engineRank(name string, owner metav1.OwnerReference) *corev1.Pod {
	p := gpuRank(name, owner)
	p.Spec.Containers[0].Args = append(p.Spec.Containers[0].Args, "--nnodes", "4")
	return p
}

// With CRIU capture every GPU rank carries the identity the instance
// capture keys on, from the configuration hash and the group's shape
// alone: no model volume, no cache set (review: the cache set was the only
// writer, and a stock install, model volume off, never captured an instance).
func TestCRIUIdentityPatches(t *testing.T) {
	kc := fake.NewSimpleClientset()
	four := int32(4)
	if _, err := kc.AppsV1().StatefulSets("sr-fn").Create(context.Background(), &appsv1.StatefulSet{
		ObjectMeta: metav1.ObjectMeta{Name: "engine", Namespace: "sr-fn"}, Spec: appsv1.StatefulSetSpec{Replicas: &four}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	m := &Mutator{Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610}, CRIUCapture: true, Kube: kc}
	pod := engineRank("engine-2", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine", Controller: ptrTrue()})
	got := applyPatches(t, pod, mergePatchPlan(m.criuIdentityPatches(context.Background(), pod)))
	want, _ := m.cacheURI(pod)
	for k, v := range map[string]string{CacheURIAnnotation: want, modelvolume.CacheOrdinalAnnotation: "2", modelvolume.CacheGroupSizeAnnotation: "4"} {
		if got.Annotations[k] != v {
			t.Errorf("%s = %q, want %q", k, got.Annotations[k], v)
		}
	}

	// The same StatefulSet of Dynamo workers with no multi-node flag (each a
	// whole engine): every pod is an instance of its own, rank 0 of 1. A
	// StatefulSet whose pods declare nothing stays ranks (the next block).
	replica := dynamoReplica("engine-2", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine", Controller: ptrTrue()})
	got = applyPatches(t, replica, mergePatchPlan(m.criuIdentityPatches(context.Background(), replica)))
	for k, v := range map[string]string{modelvolume.CacheOrdinalAnnotation: "0", modelvolume.CacheGroupSizeAnnotation: "1"} {
		if got.Annotations[k] != v {
			t.Errorf("independent replica: %s = %q, want %q", k, got.Annotations[k], v)
		}
	}

	// Pods that declare nothing (a chart's start script) stay ranks: the
	// script may run one engine across them.
	plain := gpuRank("engine-2", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine", Controller: ptrTrue()})
	got = applyPatches(t, plain, mergePatchPlan(m.criuIdentityPatches(context.Background(), plain)))
	if o, sz := got.Annotations[modelvolume.CacheOrdinalAnnotation], got.Annotations[modelvolume.CacheGroupSizeAnnotation]; o != "2" || sz != "4" {
		t.Errorf("undeclared StatefulSet: ordinal %q size %q, want 2 of 4", o, sz)
	}

	if p := (&Mutator{Composer: m.Composer, Kube: kc}).criuIdentityPatches(context.Background(), pod); p != nil {
		t.Errorf("not a CRIU cluster: stamped %v", p)
	}
	cpu := pod.DeepCopy()
	cpu.Spec.Containers[0].Resources = corev1.ResourceRequirements{}
	if p := m.criuIdentityPatches(context.Background(), cpu); p != nil {
		t.Errorf("a pod without GPUs is a companion, not a rank: stamped %v", p)
	}
}

// A StatefulSet's size comes from the agent's client whether or not the
// cache volume is on (review: without it, a multi-pod StatefulSet counted as
// one pod and its group restore was refused for a size mismatch).
func TestGroupSizeWithoutCacheVolume(t *testing.T) {
	kc := fake.NewSimpleClientset()
	two := int32(2)
	if _, err := kc.AppsV1().StatefulSets("sr-fn").Create(context.Background(), &appsv1.StatefulSet{
		ObjectMeta: metav1.ObjectMeta{Name: "engine", Namespace: "sr-fn"}, Spec: appsv1.StatefulSetSpec{Replicas: &two}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	pod := engineRank("engine-1", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine", Controller: ptrTrue()})
	if n := (&Mutator{Kube: kc}).groupSize(context.Background(), pod); n != 2 {
		t.Errorf("group size %d, want the StatefulSet's 2", n)
	}
	// Independent replicas: the replica count is not a group size. Before,
	// 48 independent workers of one StatefulSet were one instance of 48.
	replica := dynamoReplica("engine-1", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine", Controller: ptrTrue()})
	if n := (&Mutator{Kube: kc}).groupSize(context.Background(), replica); n != 1 {
		t.Errorf("independent replicas: group size %d, want 1", n)
	}
	if n := (&Mutator{}).groupSize(context.Background(), pod); n != 0 {
		t.Errorf("no client: group size %d, want unknown", n)
	}
}

// Under CRIU capture a model reader gets its read-only landing and the
// instance identity, and none of the cachedir machinery: the caches stay in
// the writable layer the capture carries, HOME stays, no compile-cache set
// is collected or seeded (review: the cachedir ran on the CRIU path for no
// reason the restore needs).
func TestCRIUModelReaderHasNoCachedir(t *testing.T) {
	kc := fake.NewSimpleClientset()
	m, _ := mvMutatorReader(t, modelvolume.ModeBlock, "", election.RoleFollower, kc)
	m.CRIUCapture = true
	m.Kube = kc
	completeModelPV(t, kc, scoped("sr-fn", ngcFunctionKey))
	pod := ngcFunctionPod()
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, patches)
	landing := false
	for _, v := range got.Spec.Volumes {
		switch {
		case v.Name == "ngc-models" && v.PersistentVolumeClaim != nil:
			landing = true
		case v.Name == cacheDirVolumeName || v.Name == cacheSeedVolumeName:
			t.Errorf("CRIU reader got the cache volume %s", v.Name)
		}
	}
	if !landing {
		t.Errorf("CRIU reader lacks its model landing: %v", got.Spec.Volumes)
	}
	for _, e := range got.Spec.Containers[0].Env {
		switch e.Name {
		case "HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "CUDA_CACHE_PATH":
			t.Errorf("CRIU reader's %s moved to %q", e.Name, e.Value)
		}
	}
	for _, c := range got.Spec.InitContainers {
		if c.Name == cacheSeedInitName {
			t.Error("CRIU reader seeded from a compile-cache set")
		}
	}
	for _, l := range []string{CacheCaptureLabel, modelvolume.CacheKeyLabel} {
		if _, ok := got.Labels[l]; ok {
			t.Errorf("CRIU reader labelled %s", l)
		}
	}
	if got.Annotations[CacheURIAnnotation] == "" || got.Annotations[modelvolume.CacheGroupSizeAnnotation] == "" {
		t.Errorf("CRIU reader lacks the instance identity: %v", got.Annotations)
	}
}

// The model landing at the Hugging Face default path still gets HF_HOME
// pinned and its module sources kept off the read-only view, in the
// writable layer.
func TestCRIUModelEnvKeepsModulesOffTheLanding(t *testing.T) {
	m := &Mutator{CRIUCapture: true}
	main := &corev1.Container{Name: "engine"}
	land := modelid.Landing{Path: modelid.DefaultHFHome}
	pod := &corev1.Pod{Spec: corev1.PodSpec{Containers: []corev1.Container{*main}}}
	got := applyPatches(t, pod, m.criuModelEnvPatches(main, land))
	env := map[string]string{}
	for _, e := range got.Spec.Containers[0].Env {
		env[e.Name] = e.Value
	}
	if env["HF_HOME"] != modelid.DefaultHFHome || env["HF_MODULES_CACHE"] != criuHFModulesCache {
		t.Errorf("env %v", env)
	}
}

// Under CRIU there is no election and no label-driven cachedir capture.
func TestCRIUHasNoCachedirCapture(t *testing.T) {
	m := &Mutator{CRIUCapture: true, CacheDir: "/opt/nvsnap"}
	pod := gpuRank("engine-0", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine"})
	pod.Labels = map[string]string{CaptureLabel: "true"}
	if p := m.cacheDirCapturePatches(context.Background(), pod); p != nil {
		t.Errorf("cachedir capture under CRIU: %v", p)
	}
	if p, err := m.electionPatches(context.Background(), pod); p != nil || err != nil {
		t.Errorf("election under CRIU: %v %v", p, err)
	}
}

// The production shape this rule is for: one StatefulSet of 48 independent
// Dynamo TRT-LLM workers (2 GPUs each, no multi-node flag) on a shared etcd.
// Each replica is rank 0 of 1, and gpushare fabric stays off: before, the
// replica count made it one 48-rank instance with fabric forced on. A
// multi-node StatefulSet (every pod carries the flag) keeps both.
func TestStatefulSetReplicasAreNotRanks(t *testing.T) {
	kc := fake.NewSimpleClientset()
	n := int32(48)
	if _, err := kc.AppsV1().StatefulSets("sr-fn").Create(context.Background(), &appsv1.StatefulSet{
		ObjectMeta: metav1.ObjectMeta{Name: "dynamo-worker", Namespace: "sr-fn"},
		Spec:       appsv1.StatefulSetSpec{Replicas: &n, PodManagementPolicy: appsv1.ParallelPodManagement}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	owner := metav1.OwnerReference{Kind: "StatefulSet", Name: "dynamo-worker", Controller: ptrTrue()}
	worker := func(name string) *corev1.Pod {
		p := gpuRank(name, owner)
		p.Annotations = map[string]string{GPUShareAnnotation: "true"}
		p.Spec.Containers[0].Command = []string{"sh", "-c"}
		p.Spec.Containers[0].Args = []string{"python3 -m dynamo.trtllm --model /config/models/m --extra-engine-args /config/engine/engine_config.yaml --publish-kv-events --request-plane tcp"}
		return p
	}
	m := &Mutator{Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610}, CRIUCapture: true, Kube: kc}
	for _, name := range []string{"dynamo-worker-0", "dynamo-worker-17"} {
		p := worker(name)
		got := applyPatches(t, p, mergePatchPlan(m.criuIdentityPatches(context.Background(), p)))
		if o, s := got.Annotations[modelvolume.CacheOrdinalAnnotation], got.Annotations[modelvolume.CacheGroupSizeAnnotation]; o != "0" || s != "1" {
			t.Errorf("%s: ordinal %q size %q, want 0 of 1", name, o, s)
		}
		if _, fabric := m.gpushareMode(context.Background(), p); fabric {
			t.Errorf("%s: gpushare fabric on for an independent replica", name)
		}
	}

	ranked := worker("dynamo-worker-17")
	ranked.Spec.Containers[0].Args[0] += " --num-nodes 48"
	got := applyPatches(t, ranked, mergePatchPlan(m.criuIdentityPatches(context.Background(), ranked)))
	if o, s := got.Annotations[modelvolume.CacheOrdinalAnnotation], got.Annotations[modelvolume.CacheGroupSizeAnnotation]; o != "17" || s != "48" {
		t.Errorf("multi-node StatefulSet: ordinal %q size %q, want 17 of 48", o, s)
	}
	if _, fabric := m.gpushareMode(context.Background(), ranked); !fabric {
		t.Error("multi-node StatefulSet: gpushare fabric off")
	}
}
