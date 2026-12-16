// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Fixtures of the group restore attempt fence tests (ported from #4171's
// restored_rank_review_test.go, restored_rank_watched_test.go and
// criu_group_lifecycle_test.go).

import (
	"context"
	"errors"
	"strconv"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// uidDeleteKube rejects a pod delete whose UID precondition names another
// pod than the one under that name, as the API server does.
func uidDeleteKube(kc *k8sfake.Clientset) {
	kc.PrependReactor("delete", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		d := action.(k8stesting.DeleteAction)
		pc := d.GetDeleteOptions().Preconditions
		if pc == nil || pc.UID == nil {
			return false, nil, nil
		}
		o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("pods"), d.GetNamespace(), d.GetName())
		if err != nil {
			return false, nil, nil
		}
		if o.(*corev1.Pod).UID != *pc.UID {
			return true, nil, apierrors.NewConflict(corev1.Resource("pods"), d.GetName(), errors.New("Precondition failed: UID"))
		}
		return false, nil, nil
	})
}

// replaceRanks deletes the named pods of namespace fn and creates
// same-named replacements with new UIDs ("b-"+name), as a rollout does:
// the replacements are placeholders not yet restored.
func replaceRanks(t *testing.T, kc *k8sfake.Clientset, names ...string) map[string]types.UID {
	t.Helper()
	ctx := context.Background()
	uids := map[string]types.UID{}
	for _, n := range names {
		p, err := kc.CoreV1().Pods("fn").Get(ctx, n, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		if err := kc.CoreV1().Pods("fn").Delete(ctx, n, metav1.DeleteOptions{}); err != nil {
			t.Fatal(err)
		}
		b := p.DeepCopy()
		b.UID, b.ResourceVersion = types.UID("b-"+n), ""
		delete(b.Annotations, webhook.CRIURestoredAnnotation)
		delete(b.Annotations, restoreClaimAnnotation)
		if _, err := kc.CoreV1().Pods("fn").Create(ctx, b, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		uids[n] = b.UID
	}
	return uids
}

func rev4171Restored(t *testing.T) (*criuAutoRestorer, *k8sfake.Clientset, func(string) bool) {
	c, kc, leader, _ := kubeGroupRestoreFixture(t)
	ctx := context.Background()
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		return &GroupRestoreResult{}, nil
	}
	rctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	c.restoreGroup(rctx, leader, "k1", 2)
	f, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{})
	if err != nil || f.Annotations[webhook.CRIURestoredAnnotation] == "" {
		t.Fatalf("follower not marked restored (%v)", err)
	}
	return c, kc, func(string) bool {
		f, _ := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{})
		_, ok, _ := c.restoredBy(ctx, f)
		return ok
	}
}

// kubeGroupRestoreFixture is groupFixture with both ranks registering
// through Kubernetes in container mode (the leader probed), their
// capture's registrations in the record, and a fast group record retry.
func kubeGroupRestoreFixture(t *testing.T) (*criuAutoRestorer, *k8sfake.Clientset, *corev1.Pod, *dynamicfake.FakeDynamicClient) {
	t.Helper()
	noServiceAccount(t)
	oldR := groupRecordRetry
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Millisecond, time.Millisecond, 50*time.Millisecond
	t.Cleanup(func() { groupRecordRetry = oldR })
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	dynEnv := []corev1.EnvVar{{Name: "DYN_NAMESPACE", Value: "qwen"}, {Name: "DYN_DISCOVERY_BACKEND", Value: "kubernetes"}, {Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"}}
	ips := []string{"10.0.1.5", "10.0.1.6"}
	srcDyn := fakeDyn()
	sources := make([]*corev1.Pod, 0, 2)
	for i, name := range []string{"kimi-0", "kimi-1"} {
		p, err := kc.CoreV1().Pods("fn").Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		p.Spec.Containers[1].Env = dynEnv
		if i == 0 {
			p.Spec.Containers[1].ReadinessProbe = &corev1.Probe{}
		}
		p.Annotations[webhook.CRIURestoreContainerAnnotation] = "engine"
		p.Annotations[webhook.CRIUGroupOrdinalAnnotation] = strconv.Itoa(i)
		p.Annotations[webhook.CRIUGroupSizeAnnotation] = "2"
		p.Spec.NodeName = "node-" + name
		p.Status.Phase, p.Status.PodIP = corev1.PodRunning, ips[i]
		p.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine", State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}}}
		if p, err = kc.CoreV1().Pods("fn").Update(ctx, p, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			leader = p
		}
		src := p.DeepCopy()
		src.Namespace, src.UID, src.Status.PodIP = "src", types.UID("src-"+name), "10.0.0."+strconv.Itoa(i+5)
		sources = append(sources, src)
		if _, err := srcDyn.Resource(dynamoWorkerMetadata).Namespace("src").Create(ctx,
			workerCR("src", name, name, string(src.UID), true, workerSpecID(src.Status.PodIP, int64(1000+i))), metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	data, err := (&Agent{kubeClient: noServices(), dynClient: srcDyn}).recordRegistrations(ctx, sources)
	if err != nil {
		t.Fatal(err)
	}
	setRecord(t, kc, data)
	dyn := fakeDyn()
	c.a.dynClient = dyn
	return c, kc, leader, dyn
}

// namedPods reads pods names of namespace ns, in that order.
func namedPods(t *testing.T, kc *k8sfake.Clientset, ns string, names ...string) []*corev1.Pod {
	t.Helper()
	out := make([]*corev1.Pod, 0, len(names))
	for _, n := range names {
		p, err := kc.CoreV1().Pods(ns).Get(context.Background(), n, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, p)
	}
	return out
}
