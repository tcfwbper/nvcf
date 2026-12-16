// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"errors"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/election"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

// The external review of 63c0ec0e4 (election leaves a leader unable to
// capture). The leader's HF_MODULES_CACHE comes from a ConfigMap. The read
// that judges the capture decoration before the election succeeds; a read
// after the Lease is won fails. The leader must get the decoration that was
// judged, not one read again: labelled for capture, its main container
// mounts the cachedir the capturer reads. No read after the election
// decides anything, so the ConfigMap is read before it only.
func TestElectionLeaderGetsTheDecorationJudgedBeforeTheElection(t *testing.T) {
	el := &fakeElector{role: election.RoleLeader}
	m := electionMutator(t, el, &pendingStub{pendingOK: true})
	cs := fake.NewClientset(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: "engine-env", Namespace: "fn-ns"},
		Data: map[string]string{"modules": "/opt/nvsnap/hf_modules"}})
	reads, readsAtElection := 0, -1
	cs.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.GetAction).GetName() != "engine-env" {
			return false, nil, nil
		}
		reads++
		if readsAtElection >= 0 {
			return true, nil, errors.New("etcdserver: request timed out")
		}
		return false, nil, nil
	})
	m.Kube = cs
	el.onElect = func() { readsAtElection = reads }
	pod := dynamoWorker()
	pod.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "HF_MODULES_CACHE", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-env"}, Key: "modules"}}}}
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	if el.called != 1 || readsAtElection < 1 {
		t.Fatalf("elected %d times; the ConfigMap was read %d times before the election", el.called, readsAtElection)
	}
	if reads != readsAtElection {
		t.Errorf("the ConfigMap was read %d times after the election", reads-readsAtElection)
	}
	v := viewPatches(patches)
	if v.labels[CaptureLabel] != "true" {
		t.Fatalf("the leader is not labelled for capture: %v", v.labels)
	}
	got, err := applyPatchOps(pod, patches)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := rootfsonly.CachedirVolume(&got.Spec, m.MainContainer, m.CacheDir); !ok {
		t.Error("the leader is labelled for capture, and its main container does not mount the cachedir the capturer reads")
	}
}
