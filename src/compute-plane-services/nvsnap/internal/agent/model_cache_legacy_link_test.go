// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelcache"
)

// A link an earlier build made to a sibling's copy, without the "linked"
// field, is marked Linked when the agent starts (run): from then on a seed
// checks its owners, a stream does not copy it, and a pod's own download
// replaces it.
func TestModelCacheMarksAnEarlierBuildsLinksAtStart(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := newMCNode(t, kube, "a", map[string]string{})
	src := t.TempDir()
	for p, b := range modelFiles {
		write(t, src, p, b)
	}
	sibling, worker := "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", "ffffffffffffffffffffffffffffffff"
	sgen, err := a.c.store.Harvest(sibling, src, modelcache.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	sm, err := modelcache.ReadManifest(sgen)
	if err != nil {
		t.Fatal(err)
	}
	lgen, err := a.c.store.Link(worker, sgen, sm, modelcache.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	// The manifest as the earlier build wrote it: no "linked".
	p := filepath.Join(lgen, modelcache.ManifestFile)
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]any
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatal(err)
	}
	delete(raw, "linked")
	if b, err = json.Marshal(raw); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}

	startAgent(a)

	m, err := modelcache.ReadManifest(lgen)
	if err != nil {
		t.Fatal(err)
	}
	if !m.Linked {
		t.Fatal("an earlier build's link to a sibling's copy is still read as the key's own copy")
	}
	if _, lm, ok := a.c.store.Latest(worker); !ok || !lm.Linked {
		t.Fatalf("the key's latest copy: servable %v, linked %v", ok, lm.Linked)
	}
}
