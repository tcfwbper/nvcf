// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

// fallbackPinGolden holds the admission patches of the v1 fallback paths,
// and of v2 pods on a cluster whose webhook has no cachedir seed callback,
// as the webhook wrote them before cold v2 GPU pods got the cachedir. The
// v1 output must not change by one byte. Regenerate only on purpose:
// NVSNAP_UPDATE_GOLDEN=1 go test -run TestFallbackAdmissionPinned.
const fallbackPinGolden = "testdata/fallback_admission_pin.json"

// sessionCreatedAt matches the creation time that ends a placeholder's
// session id annotation (nscapture.SessionIDAnnotation) in an encoded patch.
var sessionCreatedAt = regexp.MustCompile(`(ns-session-id","value":"[^"@]*)@[^"]*"`)

// sidecarFirst is gpuRank with a CPU sidecar ahead of the engine, so the
// GPU container is not container 0.
func sidecarFirst() *corev1.Pod {
	p := gpuRank("engine-0", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine"})
	p.Spec.Containers = append([]corev1.Container{{Name: "proxy", Image: "registry.example/proxy:1",
		Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{"cpu": resource.MustParse("1")}}}}, p.Spec.Containers...)
	return p
}

// v1FallbackMutator is a CRIU cluster's mutator without a model volume
// whose configurations fall back as fb says.
func v1FallbackMutator(t *testing.T, fb CRIUFallback) *Mutator {
	t.Helper()
	return &Mutator{Backend: newBackend(t), CacheDir: "/opt/nvsnap", Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610}, CRIUCapture: true,
		CheckpointHostRoot: fbCheckpoints, GPUShareByDefault: true,
		CRIUFallback: func(context.Context, string, string, int, string) (CRIUFallback, bool) { return fb, fb.Reason != "" }}
}

// nsColdBed is an nsBed on a CRIU cluster with a cachedir whose v1
// fallback says nothing (no v1 group record), and a structural refusal
// recorded for the namespace's function version: every member starts
// cold with a record found.
func nsColdBed(t *testing.T) *nsBed {
	t.Helper()
	b := newNSBed(t)
	b.labels["sr-b"] = nsFnLabels
	rec := recordOf(t, nsShapes[0], "sr-src", b.scale)
	rec.Refused = "transport"
	b.records[rec.Key] = rec
	b.m.CRIUCapture, b.m.CacheDir, b.m.GPUShareByDefault = true, "/opt/nvsnap", true
	b.m.CRIUFallback = func(context.Context, string, string, int, string) (CRIUFallback, bool) { return CRIUFallback{}, false }
	return b
}

func fallbackPinScenarios(t *testing.T) map[string][]PatchOp {
	t.Helper()
	mutate := func(m *Mutator, pod *corev1.Pod) []PatchOp {
		m.Kube = singleRankController(pod)
		ops, err := m.Mutate(context.Background(), pod)
		if err != nil {
			t.Fatal(err)
		}
		return ops
	}
	out := map[string][]PatchOp{}
	id := FallbackCaptureID("k", 0)
	for name, fb := range map[string]CRIUFallback{
		"model-volume/gpushare-failed+capture": {Reason: FallbackGPUShareFailed, Capture: id, Generation: testFallbackGen},
		"model-volume/failed":                  {Reason: "failed"},
		"model-volume/driver":                  {Reason: FallbackDriver},
		"model-volume/restore-failed+capture":  {Reason: "restore-failed", Capture: id, Generation: testFallbackGen},
	} {
		m, pod, _ := fallbackModelMutator(t, fb, true)
		out[name] = mutate(m, pod)
	}
	for name, fb := range map[string]CRIUFallback{
		"cachedir/restore-failed+capture": {Reason: "restore-failed", Capture: id, Generation: testFallbackGen},
		"cachedir/failed":                 {Reason: "failed"},
		"cachedir/gpushare-failed":        {Reason: FallbackGPUShareFailed, Capture: id, Generation: testFallbackGen},
		"cachedir/driver+capture":         {Reason: FallbackDriver, Capture: id, Generation: testFallbackGen},
		"cachedir/none":                   {},
	} {
		out[name] = mutate(v1FallbackMutator(t, fb), gpuRank("engine-0", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine"}))
	}
	// v1 keeps MainContainer, even when the GPU container is another.
	out["cachedir/sidecar-first/failed+capture"] = mutate(v1FallbackMutator(t, CRIUFallback{Reason: "failed", Capture: id, Generation: testFallbackGen}), sidecarFirst())
	// v2 members admitted cold with a record found, on a webhook without
	// the cachedir seed callback: as before.
	b := nsColdBed(t)
	for _, p := range nsShapes[0].pods("sr-b", "2") {
		out["v2-cold-no-callback/"+p.Name] = mutate(b.m, p)
	}
	// A v1 reason on a v2 cold pod.
	b = nsColdBed(t)
	b.m.CRIUFallback = func(context.Context, string, string, int, string) (CRIUFallback, bool) {
		return CRIUFallback{Reason: FallbackGPUShareFailed, Capture: id, Generation: testFallbackGen}, true
	}
	out["v2-cold-v1-reason/worker-0"] = mutate(b.m, nsShapes[0].pods("sr-b", "2")[0])
	// v2 placeholders.
	b = newNSBed(t)
	b.labels["sr-b"] = nsFnLabels
	rec := recordOf(t, nsShapes[0], "sr-src", b.scale)
	b.records[rec.Key] = rec
	b.m.CRIUCapture, b.m.CacheDir, b.m.GPUShareByDefault = true, "/opt/nvsnap", true
	b.m.CRIUFallback = func(context.Context, string, string, int, string) (CRIUFallback, bool) { return CRIUFallback{}, false }
	for _, p := range nsShapes[0].pods("sr-b", "2") {
		out["v2-placeholder/"+p.Name] = mutate(b.m, p)
	}
	return out
}

// The v1 fallback admission, and v2 admission without the seed callback,
// are byte-identical to the output before cold v2 GPU pods got the
// cachedir.
func TestFallbackAdmissionPinned(t *testing.T) {
	got := fallbackPinScenarios(t)
	enc := map[string]json.RawMessage{}
	for k, v := range got {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		// A placeholder's session id ends in its claim's creation time,
		// which is the test's clock: pinned without it.
		enc[k] = sessionCreatedAt.ReplaceAll(b, []byte("${1}@CREATED_AT\""))
	}
	if os.Getenv("NVSNAP_UPDATE_GOLDEN") == "1" {
		b, err := json.MarshalIndent(enc, "", " ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Dir(fallbackPinGolden), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(fallbackPinGolden, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	raw, err := os.ReadFile(fallbackPinGolden)
	if err != nil {
		t.Fatal(err)
	}
	var want map[string]json.RawMessage
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	names := make([]string, 0, len(want))
	for k := range want {
		names = append(names, k)
	}
	sort.Strings(names)
	if len(want) != len(enc) {
		t.Errorf("%d scenarios, the golden has %d", len(enc), len(want))
	}
	for _, k := range names {
		gb, ok := enc[k]
		if !ok {
			t.Errorf("%s: no longer produced", k)
			continue
		}
		var wc bytes.Buffer
		if err := json.Compact(&wc, want[k]); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(wc.Bytes(), gb) {
			t.Errorf("%s: the admission changed\n got: %s\nwant: %s", k, gb, wc.Bytes())
		}
	}
}
