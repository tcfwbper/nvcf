// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"testing"

	corev1 "k8s.io/api/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

// withIdentity gives m what makes an admission identity non-empty: a
// configuration hash (nvsnap.io/admitted-config), CRIU capture
// (nvsnap.io/process-config), a debug variable on GPU containers, and
// every pod a capture candidate (GODEBUG multipathtcp=0).
func withIdentity(m *Mutator) *Mutator {
	if m.Composer == nil {
		m.Composer = &rootfsonly.HashInputComposer{CUDADriverMajor: 610}
	}
	m.CRIUCapture = true
	m.CaptureCandidate = func(context.Context, *corev1.Pod) bool { return true }
	m.DebugEnv = []DebugEnv{{Env: map[string]string{"NVSNAP_TEST_DEBUG": "1"}}}
	return m
}

// assertIdentity fails unless placeholder carries every annotation and
// container env value a cold admission of pod's identity sets.
func assertIdentity(t *testing.T, m *Mutator, pod, placeholder *corev1.Pod) {
	t.Helper()
	want := applyPatches(t, pod, mergePatchPlan(m.admissionIdentityPatches(context.Background(), pod)))
	if want.Annotations[AdmittedConfigAnnotation] == "" {
		t.Fatalf("the cold identity has no %s: the bed is wrong", AdmittedConfigAnnotation)
	}
	for k, v := range want.Annotations {
		if pod.Annotations[k] == v {
			continue // the pod's own
		}
		if placeholder.Annotations[k] != v {
			t.Errorf("annotation %s: placeholder %q, cold admission %q", k, placeholder.Annotations[k], v)
		}
	}
	for i, c := range want.Spec.Containers {
		got := map[string]string{}
		for _, e := range placeholder.Spec.Containers[i].Env {
			got[e.Name] = e.Value
		}
		for _, e := range c.Env {
			if g, ok := got[e.Name]; !ok || g != e.Value {
				t.Errorf("container %s env %s: placeholder %q (set %v), cold admission %q", c.Name, e.Name, g, ok, e.Value)
			}
		}
	}
}

// Every path of Mutate that admits a restore placeholder gives it the
// admission identity a cold admission of the same pod gets.
func TestPlaceholderAdmissionIdentityMatchesColdAdmission(t *testing.T) {
	t.Run("namespace capture v2 placeholder", func(t *testing.T) {
		b := newNSBed(t)
		withIdentity(b.m)
		b.labels["sr-b"] = nsFnLabels
		sh := nsShapes[0]
		rec := recordOf(t, sh, "sr-src", b.scale)
		b.records[rec.Key] = rec
		for _, p := range sh.pods("sr-b", "2") {
			got := b.admit(t, p)
			if got.Annotations[nscapture.SessionAnnotation] != rec.Key {
				t.Fatalf("%s not a placeholder: %v", got.Name, got.Annotations)
			}
			assertIdentity(t, b.m, p, got)
		}
	})
	t.Run("v1 group placeholder", func(t *testing.T) {
		m, _ := groupMutator(t, CRIUGroup{Checkpoints: []string{"r0__1", "r1__1"}, Nodes: []string{"n0", "n1"}}, "")
		withIdentity(m)
		pod := lwsRank("0")
		patches, err := m.Mutate(context.Background(), pod)
		if err != nil {
			t.Fatal(err)
		}
		got := applyPatches(t, pod, patches)
		if got.Annotations[CRIURestoreAnnotation] == "" {
			t.Fatalf("not a placeholder: %v", got.Annotations)
		}
		assertIdentity(t, m, pod, got)
	})
	t.Run("v1 single CRIU placeholder", func(t *testing.T) {
		m := withIdentity(criuMutator(t, criuCaptureRecord()))
		pod := podWithAnnotation("abc123")
		pod.Spec = criuFunctionPod().Spec
		patches, err := m.Mutate(context.Background(), pod)
		if err != nil {
			t.Fatal(err)
		}
		got := applyPatches(t, pod, patches)
		if got.Annotations[CRIURestoreAnnotation] == "" {
			t.Fatalf("not a placeholder: %v", got.Annotations)
		}
		assertIdentity(t, m, pod, got)
	})
}

// The annotations namespace capture records as a member's admission
// identity are the ones admissionIdentityPatches stamps.
func TestIdentityAnnotationsAreTheWebhooks(t *testing.T) {
	want := []string{AdmittedConfigAnnotation, ProcessConfigAnnotation}
	got := nscapture.DefaultConfig().IdentityAnnotations
	if len(got) != len(want) || got[0] != want[0] || got[1] != want[1] {
		t.Fatalf("nscapture records %v, the webhook stamps %v", got, want)
	}
}
