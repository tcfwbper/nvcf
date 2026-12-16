// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"strings"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
	"github.com/sirupsen/logrus"
	appsv1 "k8s.io/api/apps/v1"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
)

// dynamoWorker is a Dynamo GPU worker pod of controller ctrl, without
// Grove labels (a single-node prefill or decode worker, say).
func dynamoWorker(name string, ctrl types.UID) corev1.Pod {
	yes := true
	return corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "fn", UID: types.UID("uid-" + name),
			OwnerReferences: []metav1.OwnerReference{{Kind: "StatefulSet", Name: string(ctrl), UID: ctrl, Controller: &yes}}},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{
			Name: "main",
			Env:  []corev1.EnvVar{{Name: "DYN_NAMESPACE", Value: "dynamo"}},
			Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{
				"nvidia.com/gpu": resource.MustParse("4")}},
		}}},
	}
}

// Fail closed: a Dynamo GPU rank without Grove labels shares the
// namespace's etcd, NATS and frontend with any other Dynamo GPU worker of
// another controller there (a prefill beside a decode). Capturing it as a
// group would freeze what the other uses.
func TestSharedCompanionsReasonWithoutGroveLabels(t *testing.T) {
	a := &Agent{}
	prefill := dynamoWorker("prefill-0", "sts-prefill")
	decode := dynamoWorker("decode-0", "sts-decode")
	peer := dynamoWorker("prefill-1", "sts-prefill") // same instance
	why, err := a.sharedCompanionsReason(context.Background(), &prefill, []corev1.Pod{prefill, peer, decode})
	if err != nil || !strings.Contains(why, "decode-0") {
		t.Fatalf("prefill beside a decode: why %q err %v; want refused, naming the other worker", why, err)
	}
	if why, _ := a.sharedCompanionsReason(context.Background(), &prefill, []corev1.Pod{prefill, peer}); why != "" {
		t.Fatalf("one instance alone in its namespace: refused (%q)", why)
	}
	// A worker going away, or a pod with no GPU, is not a sharer.
	gone := decode.DeepCopy()
	now := metav1.Now()
	gone.DeletionTimestamp = &now
	cpu := dynamoWorker("router-0", "sts-router")
	cpu.Spec.Containers[0].Resources = corev1.ResourceRequirements{}
	if why, _ := a.sharedCompanionsReason(context.Background(), &prefill, []corev1.Pod{prefill, *gone, cpu}); why != "" {
		t.Fatalf("a deleted worker and a CPU pod: refused (%q)", why)
	}
}

// A LeaderWorkerSet instance's leader and workers have different
// controllers but one group key: one instance, not two.
func TestSharedCompanionsReasonKeepsAnLWSInstanceTogether(t *testing.T) {
	a := &Agent{}
	leader := dynamoWorker("eng-0", "sts-leader")
	worker := dynamoWorker("eng-0-1", "sts-worker")
	for _, p := range []*corev1.Pod{&leader, &worker} {
		p.Labels = map[string]string{lwsGroupKeyLabel: "g1"}
	}
	if why, _ := a.sharedCompanionsReason(context.Background(), &leader, []corev1.Pod{leader, worker}); why != "" {
		t.Fatalf("one LWS instance refused: %q", why)
	}
	other := dynamoWorker("eng-1", "sts-leader")
	other.Labels = map[string]string{lwsGroupKeyLabel: "g2"}
	if why, _ := a.sharedCompanionsReason(context.Background(), &leader, []corev1.Pod{leader, worker, other}); why == "" {
		t.Fatal("a second LWS group in the namespace is not refused")
	}
}

// Two replicas of a Deployment share their controller but are each an
// instance of one pod: they share the companions.
func TestSharedCompanionsReasonSeparatesDeploymentReplicas(t *testing.T) {
	a := &Agent{}
	r1 := dynamoWorker("dep-a", "rs-1")
	r2 := dynamoWorker("dep-b", "rs-1")
	for _, p := range []*corev1.Pod{&r1, &r2} {
		p.Annotations = map[string]string{modelvolume.CacheOrdinalAnnotation: "0", modelvolume.CacheGroupSizeAnnotation: "1"}
	}
	if why, _ := a.sharedCompanionsReason(context.Background(), &r1, []corev1.Pod{r1, r2}); why == "" {
		t.Fatal("two single-pod replicas sharing companions are not refused")
	}
}

// The checks that pass no pod list (the one just before the instance is
// held, the one before a group restore) read the namespace's pods: a
// Dynamo worker of another instance that started after the capture's first
// list still refuses it.
func TestSharedCompanionsReasonListsPodsWhenGivenNone(t *testing.T) {
	prefill := dynamoWorker("prefill-0", "sts-prefill")
	decode := dynamoWorker("decode-0", "sts-decode")
	a := &Agent{kubeClient: fake.NewSimpleClientset(&prefill, &decode)}
	why, err := a.sharedCompanionsReason(context.Background(), &prefill, nil)
	if err != nil || !strings.Contains(why, "decode-0") {
		t.Fatalf("no pods given, a decode worker in the namespace: why %q err %v; want refused, naming it", why, err)
	}
	alone := &Agent{kubeClient: fake.NewSimpleClientset(&prefill)}
	if why, err := alone.sharedCompanionsReason(context.Background(), &prefill, nil); err != nil || why != "" {
		t.Fatalf("no pods given, alone in its namespace: why %q err %v", why, err)
	}
}

// kubeWorker is dynamoWorker registering through Kubernetes.
func kubeWorker(name string, ctrl types.UID) corev1.Pod {
	p := dynamoWorker(name, ctrl)
	p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, corev1.EnvVar{Name: "DYN_DISCOVERY_BACKEND", Value: "kubernetes"})
	return p
}

// A disaggregated deployment that registers through Kubernetes: its
// prefill and decode workers share no etcd or NATS, so each is captured
// and restored alone, unless its capture took companions another worker
// may use.
func TestSharedCompanionsKubernetesDiscovery(t *testing.T) {
	prefill := kubeWorker("prefill-0", "dep-prefill")
	decode := kubeWorker("decode-0", "dep-decode")
	pods := []corev1.Pod{prefill, decode}
	a := &Agent{kubeClient: fake.NewSimpleClientset(&prefill, &decode)}
	if why, err := a.sharedCompanionsReason(context.Background(), &prefill, pods); err != nil || why != "" {
		t.Fatalf("prefill beside a decode, Kubernetes discovery: why %q err %v; want allowed", why, err)
	}
	if why, err := a.kubeSharedCompanions(context.Background(), &prefill, pods, false); err != nil || why != "" {
		t.Fatalf("no companions: why %q err %v; want allowed", why, err)
	}
	why, err := a.kubeSharedCompanions(context.Background(), &prefill, pods, true)
	if err != nil || !strings.Contains(why, "decode-0") {
		t.Fatalf("companions beside a decode: why %q err %v; want refused, naming the other worker", why, err)
	}
	// Listed when not given: a restore checks the namespace as it is now.
	if why, err := a.kubeSharedCompanions(context.Background(), &prefill, nil, true); err != nil || !strings.Contains(why, "decode-0") {
		t.Fatalf("listed pods: why %q err %v; want refused", why, err)
	}
	// Alone in its namespace, companions or not.
	if why, err := a.kubeSharedCompanions(context.Background(), &prefill, []corev1.Pod{prefill}, true); err != nil || why != "" {
		t.Fatalf("alone with companions: why %q err %v; want allowed", why, err)
	}
	// An etcd worker is unchanged: still refused beside another instance.
	etcd := dynamoWorker("prefill-0", "dep-prefill")
	if why, _ := a.sharedCompanionsReason(context.Background(), &etcd, []corev1.Pod{etcd, dynamoWorker("decode-0", "dep-decode")}); why == "" {
		t.Fatal("etcd prefill beside a decode: allowed; want refused")
	}
	if why, _ := a.kubeSharedCompanions(context.Background(), &etcd, []corev1.Pod{etcd, decode}, true); why != "" {
		t.Fatalf("kubeSharedCompanions on an etcd worker: %q; want \"\" (sharedCompanionsReason decides)", why)
	}
}

func TestRecordHasCompanions(t *testing.T) {
	if recordHasCompanions(map[string]string{"checkpoint.0": "x", "size": "1"}) {
		t.Fatal("ranks only: has companions")
	}
	if !recordHasCompanions(map[string]string{"checkpoint.0": "x", "companion.1": "true"}) {
		t.Fatal("companion.1: none")
	}
}

// A one-pod instance (rank 0 of 1) with companions is not captured or
// restored while other GPU pods use, or will use, the namespace's
// companions. It does not depend on recognizing Dynamo (no DYN_NAMESPACE,
// as MiniMax's production workers). Review cases:
//   - siblings not created yet: the controller's desired replicas count;
//   - a terminating sibling: counted for a capture (its engine may still
//     run), not for a restore (replacements are admitted in any order);
//   - a Deployment rollout: a pod of another ReplicaSet counts;
//   - a controller that cannot be read: an error, nothing goes ahead.
func TestReplicasShareCompanions(t *testing.T) {
	ctx := context.Background()
	one, two := int32(1), int32(2)
	sts := func(name string, n *int32) *appsv1.StatefulSet {
		return &appsv1.StatefulSet{ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "fn"}, Spec: appsv1.StatefulSetSpec{Replicas: n}}
	}
	rs := func(name string, n *int32) *appsv1.ReplicaSet {
		return &appsv1.ReplicaSet{ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "fn"}, Spec: appsv1.ReplicaSetSpec{Replicas: n}}
	}
	worker := func(name, kind, ctrl string) corev1.Pod {
		p := dynamoWorker(name, types.UID(ctrl))
		p.OwnerReferences[0].Kind, p.OwnerReferences[0].Name = kind, ctrl
		p.Spec.Containers[0].Env = nil // not recognized as a Dynamo component
		p.Status.Phase = corev1.PodRunning
		return p
	}
	self := worker("worker-0", "StatefulSet", "w")
	capture := func(a *Agent, pods ...corev1.Pod) (string, error) {
		return a.replicasShareCompanions(ctx, &self, append([]corev1.Pod{self}, pods...), true, true, false)
	}

	a := &Agent{kubeClient: fake.NewSimpleClientset(sts("w", &one))}
	if why, err := capture(a); why != "" || err != nil {
		t.Fatalf("one replica, nothing else: %q %v", why, err)
	}
	if why, _ := a.replicasShareCompanions(ctx, &self, []corev1.Pod{self}, true, false, false); why != "" {
		t.Errorf("no companions: refused %q", why)
	}
	if why, _ := a.replicasShareCompanions(ctx, &self, []corev1.Pod{self, worker("x", "StatefulSet", "x")}, false, true, false); why != "" {
		t.Errorf("a rank of a multi-pod instance: refused %q", why)
	}

	// Siblings not created yet: the StatefulSet wants two.
	a = &Agent{kubeClient: fake.NewSimpleClientset(sts("w", &two))}
	if why, err := capture(a); err != nil || !strings.Contains(why, "runs 2 replicas") {
		t.Errorf("StatefulSet of 2, sibling not created yet: %q %v, want a refusal", why, err)
	}
	// A controller that cannot be read: an error, not a go-ahead.
	a = &Agent{kubeClient: fake.NewSimpleClientset()}
	if why, err := capture(a); err == nil {
		t.Errorf("unreadable StatefulSet: %q, want an error", why)
	}

	// Another GPU pod of the namespace, whatever its controller: a
	// Deployment's pod of another ReplicaSet (a rollout), another workload.
	a = &Agent{kubeClient: fake.NewSimpleClientset(sts("w", &one), rs("web-new", &one))}
	newRev, oldRev := worker("web-new-a", "ReplicaSet", "web-new"), worker("web-old-b", "ReplicaSet", "web-old")
	if why, err := a.replicasShareCompanions(ctx, &newRev, []corev1.Pod{newRev, oldRev}, true, true, false); err != nil || !strings.Contains(why, "web-old-b") {
		t.Errorf("rollout: the old revision's pod runs: %q %v, want a refusal", why, err)
	}
	if why, _ := capture(a, worker("other-0", "StatefulSet", "other")); !strings.Contains(why, "other-0") {
		t.Errorf("another workload's GPU pod: %q, want a refusal", why)
	}

	// A terminating GPU pod: a capture counts it, a restore does not.
	gone := worker("worker-1", "StatefulSet", "w")
	now := metav1.Now()
	gone.DeletionTimestamp = &now
	if why, _ := capture(a, gone); !strings.Contains(why, "worker-1") {
		t.Errorf("capture beside a terminating sibling: %q, want a refusal", why)
	}
	if why, _ := a.replicasShareCompanions(ctx, &self, []corev1.Pod{self, gone}, true, true, true); why != "" {
		t.Errorf("restore beside a terminating pod: refused %q", why)
	}

	// Ended pods and pods without GPUs (companions) do not count.
	failed := worker("worker-1", "StatefulSet", "w")
	failed.Status.Phase = corev1.PodFailed
	cpu := worker("etcd-0", "StatefulSet", "etcd")
	cpu.Spec.Containers[0].Resources = corev1.ResourceRequirements{}
	for name, p := range map[string]corev1.Pod{"failed": failed, "no GPU (a companion)": cpu} {
		if why, _ := capture(a, p); why != "" {
			t.Errorf("%s: refused %q", name, why)
		}
	}

	// With no pods given, the namespace is listed.
	other := worker("other-0", "StatefulSet", "other")
	a = &Agent{kubeClient: fake.NewSimpleClientset(sts("w", &one), &self, &other)}
	if why, err := a.replicasShareCompanions(ctx, &self, nil, true, true, true); err != nil || why == "" {
		t.Errorf("listed: %q %v, want a refusal", why, err)
	}
}

// The restore gate on a real placeholder: it carries the CRIU group
// annotations the webhook gives a group placeholder (group, ordinal, and a
// size that counts the companions), not the cache rank stamps, so the
// record's GPU rank count says it is a one-pod instance. With companions
// in the record and another GPU pod running, the restore is refused; alone
// it goes on.
func TestMayRestoreSharedLoneReplica(t *testing.T) {
	ctx := context.Background()
	one := int32(1)
	key := "0123456789abcdef"
	record := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: "nvsnap-system"},
		// As the capture writes it: size counts every member, the worker
		// and its three companions (etcd, NATS, frontend).
		Data: map[string]string{"state": criuGroupStateComplete, "size": "4", "companion.1": "true", "companion.2": "true", "companion.3": "true"}}
	stsW := &appsv1.StatefulSet{ObjectMeta: metav1.ObjectMeta{Name: "w", Namespace: "fn"}, Spec: appsv1.StatefulSetSpec{Replicas: &one}}
	placeholder := dynamoWorker("worker-0", "w")
	placeholder.OwnerReferences[0].Name = "w"
	placeholder.Spec.Containers[0].Env = nil
	placeholder.Annotations = map[string]string{webhook.CRIUGroupAnnotation: key, webhook.CRIUGroupOrdinalAnnotation: "0", webhook.CRIUGroupSizeAnnotation: "4"}
	other := dynamoWorker("other-0", "other")
	other.Spec.Containers[0].Env = nil
	other.Status.Phase = corev1.PodRunning
	log := logrus.NewEntry(logrus.New())

	c := (&Agent{kubeClient: fake.NewSimpleClientset(record, stsW, &placeholder, &other), log: log.Logger}).criuRestorer()
	if c.mayRestoreShared(ctx, &placeholder, key, nil, log) {
		t.Error("another GPU pod runs beside a one-pod instance with companions: the restore went on")
	}
	c = (&Agent{kubeClient: fake.NewSimpleClientset(record, stsW, &placeholder), log: log.Logger}).criuRestorer()
	if !c.mayRestoreShared(ctx, &placeholder, key, nil, log) {
		t.Error("alone: the restore was refused")
	}
	noComp := record.DeepCopy()
	noComp.Data = map[string]string{"state": criuGroupStateComplete, "size": "1"}
	c = (&Agent{kubeClient: fake.NewSimpleClientset(noComp, stsW, &placeholder, &other), log: log.Logger}).criuRestorer()
	if !c.mayRestoreShared(ctx, &placeholder, key, nil, log) {
		t.Error("no companions in the record: the restore was refused")
	}
	// Two GPU ranks and their companions: a multi-pod instance, not this
	// guard's.
	ranks2 := record.DeepCopy()
	ranks2.Data["size"] = "5"
	c = (&Agent{kubeClient: fake.NewSimpleClientset(ranks2, stsW, &placeholder, &other), log: log.Logger}).criuRestorer()
	if !c.mayRestoreShared(ctx, &placeholder, key, nil, log) {
		t.Error("two GPU ranks with companions: refused as a one-pod instance")
	}
}

func TestRecordGPURanks(t *testing.T) {
	for _, tc := range []struct {
		d    map[string]string
		want int
	}{
		{map[string]string{"size": "4", "companion.1": "true", "companion.2": "true", "companion.3": "true"}, 1},
		{map[string]string{"size": "1"}, 1},
		{map[string]string{"size": "5", "companion.2": "true", "companion.3": "true", "companion.4": "true"}, 2},
		{map[string]string{"size": "3", "companion.1": "false"}, 3},
		{map[string]string{}, 0},
	} {
		if got := recordGPURanks(tc.d); got != tc.want {
			t.Errorf("%v: %d, want %d", tc.d, got, tc.want)
		}
	}
}
