// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// A v1 group record written when no dumped process had a file open in the
// model volume (the engine loaded its base model and closed the files)
// named the volume unused, and every placeholder skipped the init that
// downloads the model. The engine reads the volume again later (a lazily
// loaded adapter) and found it empty. A group placeholder runs the init
// that writes a volume its containers read, whatever the dump saw open.
func TestGroupPlaceholderRunsTheModelDownloadWhateverTheDumpSaw(t *testing.T) {
	data := map[string]string{"state": criuGroupStateComplete, "checkpoint.0": "r0__1", "checkpoint.1": "r1__1",
		"node.0": "n0", "node.1": "n1", "size": "2", "unusedVolumes": "ngc-models"}
	g, ok := parseCRIUGroup("key", data)
	if !ok {
		t.Fatalf("record not parsed: %+v", data)
	}
	be, err := checkpointstore.NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	m := &webhook.Mutator{Backend: be, Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610}, CheckpointHostRoot: "/var/lib/containerd/nvsnap-checkpoints",
		CRIUGroups: func(context.Context, string, string, string) (webhook.CRIUGroup, bool) { return g, true }}
	yes := true
	empty := corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "kimi-0-1", Namespace: "fn",
			Labels:          map[string]string{"leaderworkerset.sigs.k8s.io/worker-index": "1"},
			Annotations:     map[string]string{"leaderworkerset.sigs.k8s.io/size": "2"},
			OwnerReferences: []metav1.OwnerReference{{Kind: "PodClique", Name: "w", Controller: &yes}}},
		Spec: corev1.PodSpec{
			Volumes: []corev1.Volume{{Name: "ngc-models", VolumeSource: empty}},
			InitContainers: []corev1.Container{{Name: "download-ngc-model", Command: []string{"download"},
				VolumeMounts: []corev1.VolumeMount{{Name: "ngc-models", MountPath: "/config/models"}}}},
			Containers: []corev1.Container{{Name: "main", Image: "vllm", Command: []string{"vllm"},
				VolumeMounts: []corev1.VolumeMount{{Name: "ngc-models", MountPath: "/config/models"}},
				Resources:    corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("4")}}}},
		},
	}
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	restore := false
	for _, p := range patches {
		if p.Path == "/spec/initContainers/0/command" {
			t.Fatalf("the model download was replaced: %+v", p)
		}
		if v, ok := p.Value.(map[string]string); ok && v[webhook.CRIURestoreAnnotation] != "" {
			restore = true
		}
		if p.Path == "/metadata/annotations/"+jsonEscape(webhook.CRIURestoreAnnotation) {
			restore = true
		}
	}
	if !restore {
		t.Fatalf("not admitted as a placeholder: %+v", patches)
	}
}

func jsonEscape(s string) string {
	out := ""
	for _, r := range s {
		switch r {
		case '~':
			out += "~0"
		case '/':
			out += "~1"
		default:
			out += string(r)
		}
	}
	return out
}
