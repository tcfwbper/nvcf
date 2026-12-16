// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelcache"
)

// A published copy that is a link to a sibling's (Manifest.Linked) holds
// the sibling download's owners, not the ones this key's download writes.
// The agent runs as root: copying it into a waiting pod's volume would
// chown the volume to them. A stream that loses its holder does not copy
// such a copy; the pod downloads.
func TestSingleFlightAStreamDoesNotCopyALinkedPublishedCopy(t *testing.T) {
	kube := fake.NewSimpleClientset()
	urls := map[string]string{}
	a, b := newFlightNode(t, kube, "a", urls), newFlightNode(t, kube, "b", urls)
	pa, pb := flightPod(t, "pa", "a", "ua"), flightPod(t, "pb", "b", "ub")
	addPod(t, kube, pa)
	addPod(t, kube, pb)
	emptyVolumes(t, map[*mcNode]*corev1.Pod{a: pa, b: pb})
	tickAll(a, b)
	if a.plan(pa) != modelcache.PlanDownload || b.plan(pb) != modelcache.PlanWait {
		t.Fatalf("plans %q %q", a.plan(pa), b.plan(pb))
	}
	a.downloadedLive(t, pa, map[string]string{"model/w-1.bin": "weights one"})
	mcEventually(t, "b streams", func() bool {
		tickAll(a, b)
		_, err := os.Stat(filepath.Join(b.volume(pb, "ngc-models"), "model", "w-1.bin"))
		return err == nil
	})
	// a's only published copy of the key is a link to a sibling key's
	// copy of the same tree; then a's pod leaves before b's stream has
	// the final manifest.
	a.downloadedLive(t, pa, map[string]string{"model/w-2.bin": "weights two"})
	key, sibling := keyOf(pa), "ffffffffffffffffffffffffffffffff"
	sgen, err := a.c.store.Harvest(sibling, a.volume(pa, "ngc-models"), modelcache.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	sm, err := modelcache.ReadManifest(sgen)
	if err != nil {
		t.Fatal(err)
	}
	gen, err := a.c.store.Link(key, sgen, sm, modelcache.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	if m, err := modelcache.ReadManifest(gen); err != nil || !m.Linked {
		t.Fatalf("fixture: the published copy is not linked (%v)", err)
	}
	if err := a.c.register(context.Background(), key, filepath.Base(gen)); err != nil {
		t.Fatal(err)
	}
	if err := kube.CoreV1().Pods(pa.Namespace).Delete(context.Background(), pa.Name, metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	tickAll(a)
	mcEventually(t, "b's stream ended", func() bool {
		tickAll(b)
		return !b.marker(pb, modelcache.StreamingFileOf(string(pb.UID)))
	})
	if b.marker(pb, modelcache.DoneFile(string(pb.UID))) {
		t.Fatal("b's volume was filled from a linked copy, with a sibling download's owners; its helper should download")
	}
}

// The streamer itself never applies a linked manifest's owners: finish
// refuses it before writing anything.
func TestStreamFinishRefusesALinkedManifest(t *testing.T) {
	dst := t.TempDir()
	s := &streamer{dst: dst, timing: fastStream()}
	root, err := os.OpenRoot(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	m := modelcache.Manifest{Version: modelcache.ManifestVersion, Linked: true,
		Entries: []modelcache.Entry{{Path: "model", Type: modelcache.TypeDir, Mode: 0o755}}}
	if err := s.finish(context.Background(), root, m); err == nil {
		t.Fatal("finish applied a linked manifest")
	}
	if ents, _ := os.ReadDir(dst); len(ents) != 0 {
		t.Fatalf("finish wrote %d entries before refusing", len(ents))
	}
}
