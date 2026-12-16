// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// The review's reproduction of P2-1 (b3fc0b64b), through the real capture
// code and the real helper binary: a relative link whose path runs through
// another captured link and then "..". The capture pod read the triton
// cache's y through it; after the seed the link must read that same file,
// not the inductor cache's y a lexical join of "s/.." names.
func TestS4RealCaptureRealHelperLinkThroughLink(t *testing.T) {
	helper := seedHelper(t)
	src := cacheTree(t)
	ti := filepath.Join(src, "cache", "torchinductor")
	tr := filepath.Join(src, "cache", ".triton", "cache")
	for p, b := range map[string]string{filepath.Join(tr, "dir", "f"): "f", filepath.Join(tr, "y"): "triton-y", filepath.Join(ti, "y"): "inductor-y"} {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(b), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink("../.triton/cache/dir", filepath.Join(ti, "s")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("s/../y", filepath.Join(ti, "p")); err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(filepath.Join(ti, "p"))
	if err != nil || string(before) != "triton-y" {
		t.Fatalf("the capture pod reads %q (%v)", before, err)
	}
	a := newTestAgent(t, t.TempDir())
	id := webhook.FallbackCaptureID("k", 0)
	// The engine mounts the cachedir where the test has it: src.
	if _, err := a.captureCachedir(src, src, id, nil); err != nil {
		t.Fatalf("capture: %v", err)
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	gen, err := cachedirGeneration(dir)
	if err != nil {
		t.Fatal(err)
	}
	// A new pod at the same path: its compile caches are not there yet.
	if err := os.RemoveAll(filepath.Join(src, "cache")); err != nil {
		t.Fatal(err)
	}
	out, err := exec.CommandContext(t.Context(), helper, "seed", "--from", filepath.Join(dir, webhook.FallbackCaptureTree), "--to", src, //nolint:gosec // the test's own helper
		"--label", "fb", "--index", ".nvsnap-seeded", "--marker", filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile),
		"--deadline", "1", "--links", filepath.Join(dir, cachedirManifestFile), "--generation", gen).CombinedOutput()
	if err != nil {
		t.Fatalf("seed: %v\n%s", err, out)
	}
	after, err := os.ReadFile(filepath.Join(ti, "p"))
	tgt, _ := os.Readlink(filepath.Join(ti, "p"))
	if string(after) != string(before) {
		t.Errorf("link p read %q in the capture pod, %q (%v) after the seed (target written %q)\n%s", before, after, err, tgt, out)
	}
	if got, err := os.ReadFile(filepath.Join(ti, "y")); err != nil || string(got) != "inductor-y" {
		t.Errorf("the inductor cache's own y reads %q (%v)", got, err)
	}
}

// A capture resolves links where the engine sees the cachedir: the GPU
// container's whole mount of it, else the first container's whole mount;
// with none, no link is resolved (none is read through the cachedir).
func TestCachedirMountRootIsTheEnginesWholeMount(t *testing.T) {
	gpu := corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}
	mount := func(at, sub string) corev1.VolumeMount {
		return corev1.VolumeMount{Name: webhook.CacheDirVolumeName, MountPath: at, SubPath: sub}
	}
	pod := func(cs ...corev1.Container) *corev1.Pod { return &corev1.Pod{Spec: corev1.PodSpec{Containers: cs}} }
	for name, tc := range map[string]struct {
		pod  *corev1.Pod
		want string
	}{
		"the GPU container's": {pod(
			corev1.Container{Name: "side", VolumeMounts: []corev1.VolumeMount{mount("/side", "")}},
			corev1.Container{Name: "engine", Resources: corev1.ResourceRequirements{Limits: gpu},
				VolumeMounts: []corev1.VolumeMount{mount("/opt/nvsnap/cache/x", "cache/x"), mount("/opt/nvsnap/", "")}},
		), "/opt/nvsnap"},
		"no GPU container: the first whole mount": {pod(
			corev1.Container{Name: "a", VolumeMounts: []corev1.VolumeMount{mount("/a/sub", "sub")}},
			corev1.Container{Name: "b", VolumeMounts: []corev1.VolumeMount{mount("/b", "")}},
		), "/b"},
		"no whole mount": {pod(corev1.Container{Name: "a", VolumeMounts: []corev1.VolumeMount{mount("/a", "sub")}}), ""},
	} {
		if got := cachedirMountRoot(tc.pod); got != tc.want {
			t.Errorf("%s: %q, want %q", name, got, tc.want)
		}
	}
}

// A relative link out of the compile caches into the rest of the
// volume, through the real capture and the real helper: the capture
// records where the kernel resolved it, so after the seed it reads the
// same file. Copied as written it would climb inside the generation's
// private tree instead, where the volume's other files are not.
func TestS4RealCaptureRealHelperLinkOutOfTheCaches(t *testing.T) {
	helper := seedHelper(t)
	src := cacheTree(t)
	ti := filepath.Join(src, "cache", "torchinductor")
	if err := os.Symlink("../../model/blobs/b1", filepath.Join(ti, "weights")); err != nil {
		t.Fatal(err)
	}
	before, err := os.ReadFile(filepath.Join(ti, "weights"))
	if err != nil || string(before) != "weights" {
		t.Fatalf("the capture pod reads %q (%v)", before, err)
	}
	a := newTestAgent(t, t.TempDir())
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := a.captureCachedir(src, src, id, nil); err != nil {
		t.Fatalf("capture: %v", err)
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	gen, err := cachedirGeneration(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.RemoveAll(filepath.Join(src, "cache")); err != nil {
		t.Fatal(err)
	}
	out, err := exec.CommandContext(t.Context(), helper, "seed", "--from", filepath.Join(dir, webhook.FallbackCaptureTree), "--to", src, //nolint:gosec // the test's own helper
		"--label", "fb", "--index", ".nvsnap-seeded", "--marker", filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile),
		"--deadline", "1", "--links", filepath.Join(dir, cachedirManifestFile), "--generation", gen).CombinedOutput()
	if err != nil {
		t.Fatalf("seed: %v\n%s", err, out)
	}
	after, err := os.ReadFile(filepath.Join(ti, "weights"))
	tgt, _ := os.Readlink(filepath.Join(ti, "weights"))
	if string(after) != string(before) {
		t.Errorf("link weights read %q in the capture pod, %q (%v) after the seed (target written %q)\n%s", before, after, err, tgt, out)
	}
}
