// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"testing"

	corev1 "k8s.io/api/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// A configuration refused for capture by a structural refusal that still
// holds (a quiesce refused by name for what its code holds): its next
// instance is neither held for a capture (no readiness gate, no worker
// hold) nor admitted as placeholders. Its pods are stamped and start
// cold. The same record without the refusal (a failed capture) holds the
// edge for a capture, as before.
func TestNSCaptureRefusedConfigurationIsNotHeld(t *testing.T) {
	for _, refused := range []string{"quiesce-refused: UCX cannot be released: /opt/hpcx/ompi/lib/./libopen-pal.so.80 calls ucp_worker_flush_nb, which this library does not handle (pod sr-a/decode-0)", ""} {
		b := newNSBed(t)
		scope, _ := b.m.NamespaceCapture.Config.Scope(nsFnLabels)
		b.records["k"] = nscapture.Record{Key: "k", Scope: scope, State: nscapture.StateFailed, Refused: refused}
		b.labels["sr-b"] = nsFnLabels
		b.svcs["sr-b"] = []corev1.Service{edgeService("sr-b", map[string]string{"app": "frontend"})}
		pods := nsShapes[1].pods("sr-b", "1")
		pods[len(pods)-1] = withNSWorker(pods[len(pods)-1])
		anyHeld := false
		for _, p := range append(pods, utilsPod("sr-b")) {
			got := b.admit(t, p)
			_, workerHeld := got.Annotations[nscapture.HoldAnnotation]
			anyHeld = anyHeld || gates(got) > 0 || workerHeld
			if got.Annotations[nscapture.SessionAnnotation] != "" {
				t.Fatalf("refused %v: %s admitted as a placeholder", refused != "", got.GenerateName)
			}
			if p.Labels["app"] != "" && got.Annotations[nscapture.FingerprintAnnotation] == "" {
				t.Fatalf("refused %v: %s not stamped", refused != "", got.GenerateName)
			}
		}
		if want := refused == ""; anyHeld != want {
			t.Fatalf("refused %v: a pod held %v, want %v", refused != "", anyHeld, want)
		}
	}
}
