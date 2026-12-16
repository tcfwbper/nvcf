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

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/tenant"
)

// The admitted configuration folds in the namespace's tenant, read from the
// API; a failed read takes the namespace as the tenant. A member captured
// while the read worked, and its verify placeholder (same namespace, same
// spec) admitted during one failed read, carry different values. That is
// no drift: the verify restores. A placeholder without the annotation, or
// with another process configuration, still is.
func TestTenantReadFailureDoesNotFailTheVerify(t *testing.T) {
	kc := fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-a", Labels: map[string]string{"nca-id": "acct"}}})
	fail := false
	kc.PrependReactor("get", "namespaces", func(k8stesting.Action) (bool, runtime.Object, error) {
		if fail {
			return true, nil, errors.New("etcdserver: request timed out")
		}
		return false, nil, nil
	})
	r := &tenant.Resolver{Kube: kc, Label: "nca-id", TTL: 1}
	m := &Mutator{CRIUCapture: true, Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610,
		Tenant: func(ns string) string { return r.Scope(context.Background(), ns) }}}
	pod := realPod(t, "decode-leader", "sr-a")
	identity := func() *corev1.Pod {
		return applyPatches(t, pod, mergePatchPlan(append(m.admittedConfigPatches(pod), m.processConfigPatches(pod)...)))
	}
	captured := identity()
	fail = true
	ph := identity()
	ph.Name = "ph"
	if captured.Annotations[AdmittedConfigAnnotation] == ph.Annotations[AdmittedConfigAnnotation] {
		t.Fatal("the bed is wrong: the failed read did not change the admitted configuration")
	}
	rec := nscapture.Record{State: nscapture.StateVerifying, SourceNamespace: "sr-a", Identity: []map[string]string{{
		AdmittedConfigAnnotation: captured.Annotations[AdmittedConfigAnnotation],
		ProcessConfigAnnotation:  captured.Annotations[ProcessConfigAnnotation]}}}
	values := nscapture.DefaultConfig().IdentityValues
	if why := nscapture.IdentityDrift(rec, "sr-a", values, []*corev1.Pod{ph}); why != "" {
		t.Fatalf("one failed namespace read fails the verify: %s", why)
	}
	ph.Annotations[ProcessConfigAnnotation] = "v1 main/args=other"
	if why := nscapture.IdentityDrift(rec, "sr-a", values, []*corev1.Pod{ph}); why == "" {
		t.Fatal("another process configuration is not drift")
	}
	delete(ph.Annotations, AdmittedConfigAnnotation)
	ph.Annotations[ProcessConfigAnnotation] = captured.Annotations[ProcessConfigAnnotation]
	if why := nscapture.IdentityDrift(rec, "sr-a", values, []*corev1.Pod{ph}); why == "" {
		t.Fatal("a placeholder without its admitted configuration is not drift")
	}
}
