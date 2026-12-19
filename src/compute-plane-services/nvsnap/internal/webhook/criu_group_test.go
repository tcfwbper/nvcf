// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"reflect"
	"slices"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/election"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

// lwsRank is rank i of a two-pod LeaderWorkerSet instance.
func lwsRank(i string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "kimi-0-" + i, Namespace: "fn",
			Labels:      map[string]string{lwsWorkerIndexLabel: i},
			Annotations: map[string]string{lwsSizeAnnotation: "2"}},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name: "engine", Image: "vllm", Command: []string{"vllm"}, Args: []string{"serve", "m"},
			Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("4")}},
		}}},
	}
}

func groupMutator(t *testing.T, g CRIUGroup, blocked string) (*Mutator, *string) {
	var asked string
	m := &Mutator{Backend: newBackend(t), Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610},
		CheckpointHostRoot: "/var/lib/containerd/nvsnap-checkpoints",
		CRIUGroups: func(_ context.Context, ns, uri, _ string) (CRIUGroup, bool) {
			asked = "key-of/" + ns + "/" + uri
			g.Key = asked
			return g, uri != ""
		},
		CRIURestoreBlocked: func(_ context.Context, id string) bool { return id == blocked },
	}
	return m, &asked
}

func TestCRIUGroupRestore_EachRankRestoresItsCheckpoint(t *testing.T) {
	g := CRIUGroup{Checkpoints: []string{"r0__1", "r1__1"}, Nodes: []string{"n0", "n1"}, GPUShare: true}
	m, asked := groupMutator(t, g, "")
	for i, want := range g.Checkpoints {
		pod := lwsRank([]string{"0", "1"}[i])
		patches, err := m.Mutate(context.Background(), pod)
		if err != nil {
			t.Fatal(err)
		}
		got := applyPatches(t, pod, patches)
		a := got.Annotations
		if a[CRIURestoreAnnotation] != want || a[CRIUGroupOrdinalAnnotation] != []string{"0", "1"}[i] || a[CRIUGroupSizeAnnotation] != "2" || a[CRIUGroupAnnotation] != *asked {
			t.Fatalf("rank %d annotations: %v", i, a)
		}
		// Labelled too, for nvsnap-server's watch of a restore's pods; the
		// pod's own labels are kept.
		if got.Labels[CRIUGroupLabel] != *asked || len(got.Labels) != len(pod.Labels)+1 {
			t.Fatalf("rank %d labels: %v (pod's own: %v)", i, got.Labels, pod.Labels)
		}
		if c := got.Spec.Containers[0]; !reflect.DeepEqual(c.Command, []string{IdleBin}) || (len(c.Args) > 0 && c.Args[0] != "--cold-start") {
			t.Errorf("rank %d engine not idled: %v %v", i, c.Command, c.Args)
		}
		var store string
		for _, v := range got.Spec.Volumes {
			if v.Name == gpushareStoreVolume {
				store = v.HostPath.Path
			}
		}
		if store != "/var/lib/containerd/nvsnap-checkpoints/"+want+"/gpushare" {
			t.Errorf("rank %d chunk store = %q, want the checkpoint's", i, store)
		}
	}
}

func TestCRIUGroupRestore_ColdStarts(t *testing.T) {
	two := CRIUGroup{Checkpoints: []string{"r0__1", "r1__1"}}
	three := CRIUGroup{Checkpoints: []string{"r0__1", "r1__1", "r2__1"}}
	for name, tc := range map[string]struct {
		g       CRIUGroup
		blocked string
	}{
		"different instance size": {three, ""},
		"a blocked checkpoint":    {two, "r1__1"},
	} {
		t.Run(name, func(t *testing.T) {
			m, _ := groupMutator(t, tc.g, tc.blocked)
			if p := m.criuGroupRestorePatches(context.Background(), lwsRank("0")); p != nil {
				t.Errorf("want a cold start, got %d patches", len(p))
			}
		})
	}
}

func TestGroveRankAndSize(t *testing.T) {
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "k3-0-vllmworker-7-vllmworker-wkr-x6xtx",
			Labels: map[string]string{GroveScalingGroupLabel: "k3-0-vllmworker", GroveScalingGroupReplicaLabel: "7", GroveScalingGroupPodLabel: "1"}},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Env: []corev1.EnvVar{{Name: "GROVE_PCSG_TEMPLATE_NUM_PODS", Value: "2"}}}}},
	}
	m := &Mutator{}
	if o, s := podOrdinal(pod), m.groupSize(context.Background(), pod); o != 1 || s != 2 {
		t.Errorf("ordinal %d size %d, want 1 and 2", o, s)
	}
}

// A pod whose instance cannot restore as a group (one rank replaced while
// the others run, or ranks created in order) is not a placeholder: it
// starts cold, with the reason logged.
func TestCRIUGroupRestore_RefusedInstanceStartsCold(t *testing.T) {
	g := CRIUGroup{Checkpoints: []string{"r0__1", "r1__1"}, Nodes: []string{"n0", "n1"}, Leaving: []string{"uid-0"}}
	m, _ := groupMutator(t, g, "")
	var asked string
	m.CRIUGroupAdmits = func(_ context.Context, pod *corev1.Pod, got CRIUGroup) (bool, string) {
		asked = pod.Name
		// The record the pod would restore from, with the pods it lists
		// as leaving.
		if !slices.Equal(got.Leaving, g.Leaving) || !slices.Equal(got.Checkpoints, g.Checkpoints) {
			t.Errorf("admission asked with group %+v, want the record's %+v", got, g)
		}
		return false, "pod kimi-0-0 of the instance already runs"
	}
	pod := lwsRank("1")
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	if asked != pod.Name {
		t.Fatalf("admission check not consulted for %s", pod.Name)
	}
	if got := applyPatches(t, pod, patches); got.Annotations[CRIURestoreAnnotation] != "" || got.Annotations[CRIUGroupAnnotation] != "" {
		t.Errorf("refused pod must start cold, got annotations %v", got.Annotations)
	}
}

// A single-pod instance restores alone: the group admission check, which
// is about ranks arriving together, is not consulted, so an ordered
// StatefulSet of one pod still restores.
func TestCRIUGroupRestore_SinglePodSkipsGroupAdmission(t *testing.T) {
	g := CRIUGroup{Checkpoints: []string{"r0__1"}, Nodes: []string{"n0"}}
	m, _ := groupMutator(t, g, "")
	m.CRIUGroupAdmits = func(context.Context, *corev1.Pod, CRIUGroup) (bool, string) {
		t.Error("group admission consulted for a single pod")
		return false, "ordered"
	}
	pod := lwsRank("0")
	pod.Annotations[lwsSizeAnnotation] = "1"
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	if got := applyPatches(t, pod, patches); got.Annotations[CRIURestoreAnnotation] != "r0__1" {
		t.Errorf("single pod must restore, got annotations %v", got.Annotations)
	}
}

// A rank's restore placeholder gets the model landing its captured pod had
// (the restored engine's mounts are bound from it) and the configuration
// stamp the agent's trust check reads, but nothing a fresh engine needs to
// start: no download, no prewarm, no cache seed, no capture labels
// (review: it re-ran the whole cold-start pipeline before every restore).
func TestCRIUGroupRestore_PlaceholderGetsOnlyTheLanding(t *testing.T) {
	kc := fake.NewSimpleClientset()
	m, _ := mvMutatorReader(t, modelvolume.ModeBlock, "", election.RoleFollower, kc)
	m.CRIUCapture = true
	m.CheckpointHostRoot = "/var/lib/containerd/nvsnap-checkpoints"
	m.CRIUGroups = func(_ context.Context, ns, uri, _ string) (CRIUGroup, bool) {
		return CRIUGroup{Key: "key-of/" + ns + "/" + uri, Checkpoints: []string{"r0__1"}, GPUShare: true}, true
	}
	completeModelPV(t, kc, scoped("sr-fn", ngcFunctionKey))
	pod := ngcFunctionPod()
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, patches)
	if got.Annotations[CRIURestoreAnnotation] != "r0__1" {
		t.Fatalf("not admitted as the restore placeholder: %v", got.Annotations)
	}
	if want, _ := m.cacheURI(pod); got.Annotations[CacheURIAnnotation] != want {
		t.Errorf("cache-uri %q, want the pod's configuration %q", got.Annotations[CacheURIAnnotation], want)
	}
	landing := false
	for _, v := range got.Spec.Volumes {
		if v.Name == "ngc-models" && v.PersistentVolumeClaim != nil && v.PersistentVolumeClaim.ClaimName == modelvolume.ReadOnlyClaimName(scoped("sr-fn", ngcFunctionKey)) {
			landing = true
		}
		if v.Name == cacheSeedVolumeName || v.Name == cacheDirVolumeName {
			t.Errorf("placeholder got the cache volume %s", v.Name)
		}
	}
	if !landing {
		t.Errorf("placeholder lacks the model's read-only view at the captured landing: %v", got.Spec.Volumes)
	}
	for _, c := range got.Spec.InitContainers {
		switch c.Name {
		case injectedDownloadInit, modelPrewarmName, cacheSeedInitName, "nvsnap-prewarm":
			t.Errorf("placeholder got the cold-start init %s", c.Name)
		}
	}
	for _, l := range []string{modelvolume.CaptureLabel, CacheCaptureLabel, modelvolume.CacheKeyLabel, modelvolume.PendingLabel} {
		if _, ok := got.Labels[l]; ok {
			t.Errorf("placeholder labelled %s", l)
		}
	}
	if jobs, _ := kc.BatchV1().Jobs("sr-fn").List(context.Background(), metav1.ListOptions{}); len(jobs.Items) != 0 {
		t.Errorf("admitting a placeholder created %d download Job(s)", len(jobs.Items))
	}
}

// The model the captured pod read is gone (retired, never completed): the
// instance starts cold rather than downloading it before a restore.
func TestCRIUGroupRestore_PlaceholderWithoutTheModelStartsCold(t *testing.T) {
	kc := fake.NewSimpleClientset()
	m, _ := mvMutatorReader(t, modelvolume.ModeBlock, "", election.RoleFollower, kc)
	m.CRIUCapture = true
	m.CRIUGroups = func(_ context.Context, ns, uri, _ string) (CRIUGroup, bool) {
		return CRIUGroup{Key: "k", Checkpoints: []string{"r0__1"}, GPUShare: true}, true
	}
	pod := ngcFunctionPod()
	if p := m.criuGroupRestorePatches(context.Background(), pod); p != nil {
		t.Errorf("admitted as a placeholder without its model landing: %v", p)
	}
	if jobs, _ := kc.BatchV1().Jobs("sr-fn").List(context.Background(), metav1.ListOptions{}); len(jobs.Items) != 0 {
		t.Errorf("created %d download Job(s) for a restore", len(jobs.Items))
	}
}

// A one-pod capture restores alone: its placeholder runs its init
// containers like a lone placeholder's, and gets the entrypoint the capture
// recorded, with its own args, to start cold in place. A rank of a larger
// group still skips the init containers that only wait on its peers.
func TestCRIUGroupRestore_OnePodGroupStartsLikeALonePod(t *testing.T) {
	withInits := func(p *corev1.Pod) *corev1.Pod {
		p.Spec.Containers[0].Command = nil
		p.Spec.Containers[0].Args = []string{"--port", "$(PORT)"}
		p.Spec.InitContainers = []corev1.Container{{Name: "wait-for-leader", Image: "busybox", Command: []string{"sh", "-c", "until nc leader 80; do sleep 1; done"}}}
		return p
	}
	entry := `["/opt/start.sh"]`

	one := CRIUGroup{Checkpoints: []string{"r0__1"}, Nodes: []string{"n0"}, ColdEntrypoints: []string{entry}}
	m, _ := groupMutator(t, one, "")
	pod := withInits(lwsRank("0"))
	pod.Annotations[lwsSizeAnnotation] = "1"
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, patches)
	if got.Annotations[CRIURestoreAnnotation] != "r0__1" {
		t.Fatalf("not admitted as the restore placeholder: %v", got.Annotations)
	}
	want := []string{"--cold-start", ColdStartMarker, "--", "/opt/start.sh", "--port", "$(PORT)"}
	if c := got.Spec.Containers[0]; !reflect.DeepEqual(c.Args, want) {
		t.Errorf("args = %v, want %v", c.Args, want)
	}
	if c := got.Spec.InitContainers[0]; len(c.Command) > 0 && c.Command[0] == HelperBin {
		t.Error("a one-pod group skipped its init container")
	}

	two := CRIUGroup{Checkpoints: []string{"r0__1", "r1__1"}, Nodes: []string{"n0", "n1"}, ColdEntrypoints: []string{entry, entry}}
	m, _ = groupMutator(t, two, "")
	pod = withInits(lwsRank("1"))
	patches, err = m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got = applyPatches(t, pod, patches)
	if c := got.Spec.InitContainers[0]; len(c.Command) == 0 || c.Command[0] != HelperBin {
		t.Errorf("a rank of a two-pod group runs its wait on its leader: %v", c.Command)
	}
}

// A group placeholder gets what the read-only model landing needs in the
// engine's environment, as the captured pod had: a restored engine keeps its
// own, but one started cold in place runs with the container's. Its
// Hugging Face home under the landing would otherwise have it write module
// sources onto the read-only volume.
func TestCRIUGroupRestore_PlaceholderGetsTheLandingsEnvironment(t *testing.T) {
	kc := fake.NewSimpleClientset()
	m, _ := mvMutatorReader(t, modelvolume.ModeBlock, "", election.RoleFollower, kc)
	m.CRIUCapture = true
	m.CheckpointHostRoot = "/var/lib/containerd/nvsnap-checkpoints"
	m.CRIUGroups = func(_ context.Context, ns, uri, _ string) (CRIUGroup, bool) {
		return CRIUGroup{Key: "key-of/" + ns + "/" + uri, Checkpoints: []string{"r0__1"}, GPUShare: true}, true
	}
	completeModelPV(t, kc, scoped("sr-fn", ngcFunctionKey))
	pod := ngcFunctionPod()
	pod.Spec.Containers[0].Env = append(pod.Spec.Containers[0].Env, corev1.EnvVar{Name: "HF_HOME", Value: "/config/models"})
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, patches)
	if got.Annotations[CRIURestoreAnnotation] != "r0__1" {
		t.Fatalf("not admitted as the restore placeholder: %v", got.Annotations)
	}
	modules := ""
	for _, e := range got.Spec.Containers[0].Env {
		if e.Name == "HF_MODULES_CACHE" {
			modules = e.Value
		}
	}
	if modules != criuHFModulesCache {
		t.Errorf("HF_MODULES_CACHE = %q, want %q off the read-only landing", modules, criuHFModulesCache)
	}
}

// A rank that names its own namespace in its configuration (its etcd's
// address) is admitted only from a capture that holds its etcd identity,
// taken in that namespace: the agent's identity restore restores it as
// itself. With identity restore off the agent does not look such a
// record up, so IdentityNamespace is empty and the pod starts cold; a
// capture from another namespace of the tenant is refused too.
func TestCRIUGroupRestore_OwnInstanceAdmittedForItsIdentity(t *testing.T) {
	for _, tc := range []struct {
		name, identityNS string
		admitted         bool
	}{
		{"identity restore off (no identity namespace)", "", false},
		{"identity captured in the pod's namespace", "fn", true},
		{"identity captured in another namespace", "fn-other", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := CRIUGroup{Checkpoints: []string{"r0__1", "r1__1"}, Nodes: []string{"n0", "n1"}, IdentityNamespace: tc.identityNS}
			m, _ := groupMutator(t, g, "")
			pod := lwsRank("0")
			pod.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_NAMESPACE", Value: "pool"}, {Name: "ETCD_ENDPOINTS", Value: "http://etcd.fn.svc.cluster.local:2379"}}
			if NamesOwnInstance(pod) == "" {
				t.Fatal("the test pod does not name its own instance")
			}
			patches, err := m.Mutate(context.Background(), pod)
			if err != nil {
				t.Fatal(err)
			}
			got := applyPatches(t, pod, patches)
			if admitted := got.Annotations[CRIURestoreAnnotation] != ""; admitted != tc.admitted {
				t.Fatalf("admitted %v; want %v", admitted, tc.admitted)
			}
		})
	}
}

// A CRIU record is of a process: prefill and decode, which share a cache
// URI, never share a record; a pod of no role keeps its key.
func TestCRIUURIRole(t *testing.T) {
	pod := func(mode string) *corev1.Pod {
		args := []string{"--model", "m"}
		if mode != "" {
			args = append(args, "--disaggregation-mode", mode)
		}
		return &corev1.Pod{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main",
			Command: []string{"python3", "-m", "dynamo.vllm"}, Args: args}}}}
	}
	p, d := CRIUURI("cache://abc", pod("prefill")), CRIUURI("cache://abc", pod("decode"))
	if p == d || p != "cache://abc/role=prefill" || d != "cache://abc/role=decode" {
		t.Fatalf("prefill %q decode %q", p, d)
	}
	if got := CRIUURI("cache://abc", pod("")); got != "cache://abc" {
		t.Fatalf("no role: %q, want the cache URI unchanged", got)
	}
	if got := CRIUURI("", pod("decode")); got != "" {
		t.Fatalf("no configuration: %q, want \"\"", got)
	}
}

// A single-rank record that restores companions is checked by the group
// admission guard too; one without companions restores alone.
func TestHasCompanion(t *testing.T) {
	if hasCompanion(CRIUGroup{Companion: []bool{false}}) || hasCompanion(CRIUGroup{}) {
		t.Error("a record of ranks only has companions")
	}
	if !hasCompanion(CRIUGroup{Companion: []bool{false, true}}) {
		t.Error("a record with a companion slot has none")
	}
}

func TestCRIUGroupRestoreUnknownStatefulSetSize(t *testing.T) {
	for _, ids := range [][]string{{"r0__1"}, {"r0__1", "r1__1"}} {
		for _, missing := range []bool{true, false} {
			m, _ := groupMutator(t, CRIUGroup{Checkpoints: ids, Nodes: []string{"n0", "n1"}, GPUShare: true}, "")
			owner := metav1.OwnerReference{Kind: "StatefulSet", Name: "engine", Controller: ptrTrue()}
			pod := engineRank("engine-0", owner)
			m.Kube = fake.NewSimpleClientset()
			if !missing {
				_, err := m.Kube.AppsV1().StatefulSets(pod.Namespace).Create(context.Background(), &appsv1.StatefulSet{ObjectMeta: metav1.ObjectMeta{Name: owner.Name, Namespace: pod.Namespace}}, metav1.CreateOptions{})
				if err != nil {
					t.Fatal(err)
				}
			}
			patches, err := m.Mutate(context.Background(), pod)
			if err != nil {
				t.Fatal(err)
			}
			if got := applyPatches(t, pod, patches).Annotations[CRIURestoreAnnotation]; got != "" {
				t.Errorf("missing=%v ids=%v: restored %s with unknown size", missing, ids, got)
			}
		}
	}
}

// singleRankController gives cache fixtures a known singleton controller.
func singleRankController(pod *corev1.Pod) *fake.Clientset {
	one := int32(1)
	for _, o := range pod.OwnerReferences {
		if o.Kind == "StatefulSet" {
			return fake.NewSimpleClientset(&appsv1.StatefulSet{ObjectMeta: metav1.ObjectMeta{Name: o.Name, Namespace: pod.Namespace, UID: o.UID}, Spec: appsv1.StatefulSetSpec{Replicas: &one}})
		}
	}
	return fake.NewSimpleClientset()
}
