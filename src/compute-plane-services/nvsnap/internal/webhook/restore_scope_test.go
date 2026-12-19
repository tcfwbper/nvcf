// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"errors"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
)

const scopeTestHash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

func testRestoreScope(_ context.Context, ns string) (checkpointstore.FilesystemScope, error) {
	return checkpointstore.FilesystemScope{Namespace: ns, UID: ns + "-uid"}, nil
}

func testSourceIdentity(ns string) map[string]string {
	scope, _ := testRestoreScope(context.Background(), ns)
	meta := map[string]string{}
	scope.Stamp(meta)
	return meta
}

func TestMutate_RestoreFromScope(t *testing.T) {
	for _, tc := range []struct {
		name string
		meta map[string]string
		want bool
	}{
		{"same namespace", testSourceIdentity("default"), true},
		{"another namespace", testSourceIdentity("other"), false},
		{"legacy record", map[string]string{checkpointstore.SourceNamespaceMetaKey: "default"}, false},
		{"no namespace", nil, false},
		{"recreated", map[string]string{checkpointstore.SourceNamespaceMetaKey: "default", checkpointstore.SourceNamespaceUIDMetaKey: "prior"}, false},
		{"same tenant", map[string]string{checkpointstore.SourceNamespaceMetaKey: "sibling", checkpointstore.SourceNamespaceUIDMetaKey: "src", checkpointstore.SourceTenantMetaKey: "tenant:org=A"}, true},
		{"no resolver", testSourceIdentity("default"), false},
		{"lookup failure", testSourceIdentity("default"), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newBackend(t)
			m := checkpointstore.Manifest{SourcePodMeta: tc.meta, CapturedOnNodes: []string{"holder"}, Volumes: []checkpointstore.VolumeMeta{{Name: "nim-cache", MountPath: "/opt/nim/.cache", Type: "emptyDir", SizeBytes: 1, FileCount: 1}}}
			if _, err := b.Put(t.Context(), scopeTestHash, []checkpointstore.CaptureSource{{SrcPath: srcForManifest(t, m)}}, m); err != nil {
				t.Fatal(err)
			}
			mut := &Mutator{Backend: b, RestoreScope: testRestoreScope}
			switch tc.name {
			case "no resolver":
				mut.RestoreScope = nil
			case "lookup failure":
				mut.RestoreScope = func(context.Context, string) (checkpointstore.FilesystemScope, error) {
					return checkpointstore.FilesystemScope{}, errors.New("namespace read failed")
				}
			case "same tenant":
				mut.RestoreScope = func(context.Context, string) (checkpointstore.FilesystemScope, error) {
					return checkpointstore.FilesystemScope{Namespace: "default", UID: "current", Tenant: "tenant:org=A"}, nil
				}
			}
			patches, err := mut.Mutate(t.Context(), podWithAnnotation(scopeTestHash))
			if err != nil || (len(patches) > 0) != tc.want {
				t.Fatalf("want restore=%v, patches=%d: %v", tc.want, len(patches), err)
			}
		})
	}
}

// The check runs before the L2 path too: a rootfs capture of another
// namespace is not mounted from its reader PVC either.
func TestMutate_RestoreFromScope_L2RootfsRefused(t *testing.T) {
	manifest := buildRootfsManifest(1)
	manifest.SourcePodMeta = map[string]string{checkpointstore.SourceNamespaceMetaKey: "other-tenant"}
	m, pod := newRootfsOverlayMutator(t, manifest)
	patches, err := m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	if len(patches) != 0 {
		t.Fatalf("a capture of another namespace must not be mounted; got %+v", patches)
	}
}
