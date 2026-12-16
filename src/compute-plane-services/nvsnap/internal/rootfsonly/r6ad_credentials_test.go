// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package rootfsonly

import (
	"context"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"testing"

	corev1 "k8s.io/api/core/v1"
)

// Re-sweep of 6ad102c28 (P1-1): the cachedir capture takes the whole
// volume, model subtree and root included, and a follower mounts it with
// HF_HOME in its model subtree. A login at run time writes the token
// there with no env to judge. No credential file a tool keeps is
// captured, wherever it is; everything else is.
func TestCachedirCaptureLeavesOutCredentialFiles(t *testing.T) {
	env := newOrchTestEnv(t)
	env.addProc(t, env.upperdirMountinfo())
	creds := []string{"model/token", "model/stored_tokens", "model/hf/token", "token", "cache/.netrc", ".git-credentials",
		"cache/.cache/huggingface/token", ".docker/config.json", ".aws/credentials",
		".config/gcloud/application_default_credentials.json",
		"model/home/.ssh/id_ed25519", "model/home/.config/gh/hosts.yml", "model/home/.kube/config",
		"model/home/.aws/sso/cache/a.json", "model/home/.config/gcloud/access_tokens.db",
		"model/home/.config/git/credentials", "model/home/.npmrc", "model/home/.pypirc"}
	kept := []string{"cache/torchinductor/k.py", "model/hub/models--x/config.json", "hf_modules/mod.py", "cache/.triton/cache/x/token.json"}
	files := map[string]string{}
	for _, p := range append(slices.Clone(creds), kept...) {
		files[p] = "x"
	}
	env.addEmptyDirVolume(t, "nvsnap-cachedir", files)
	c := env.capturer()
	c.CacheDir = "/opt/nvsnap"
	spec := &corev1.PodSpec{
		Volumes: []corev1.Volume{{Name: "nvsnap-cachedir", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}},
		Containers: []corev1.Container{{Name: "main", Image: "vllm/vllm-openai:v0.11.2",
			VolumeMounts: []corev1.VolumeMount{{Name: "nvsnap-cachedir", MountPath: "/opt/nvsnap"}}}},
	}
	if _, err := c.Capture(context.Background(), CaptureRequest{PodUID: env.podUID, Namespace: "ns-a", Name: "leader", Spec: spec, Hash: "credhash"}); err != nil {
		t.Fatalf("capture: %v", err)
	}
	var tree string
	_ = filepath.WalkDir(env.backendRoot, func(p string, d fs.DirEntry, err error) error {
		if err == nil && d.IsDir() && d.Name() == "tree" && tree == "" {
			tree = p
		}
		return nil
	})
	if tree == "" {
		t.Fatal("no capture tree")
	}
	got := map[string]bool{}
	_ = filepath.WalkDir(tree, func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			rel, _ := filepath.Rel(tree, p)
			got[filepath.ToSlash(rel)] = true
		}
		return nil
	})
	for _, p := range creds {
		if got[p] {
			t.Errorf("the capture holds the credential file %s", p)
		}
	}
	for _, p := range kept {
		if !got[p] {
			t.Errorf("the capture lost %s", p)
		}
	}
}

// A cache may contain only a login before the first compilation. Publishing
// that tree consumes the hash. The later copy then sees ErrExists forever.
func TestCachedirRetryAfterFilteringAllCredentials(t *testing.T) {
	env := newOrchTestEnv(t)
	env.addProc(t, env.upperdirMountinfo())
	const volume = "nvsnap-cachedir"
	env.addEmptyDirVolume(t, volume, map[string]string{"model/token": "login"})
	c := env.capturer()
	c.CacheDir = "/opt/nvsnap"
	req := CaptureRequest{PodUID: env.podUID, Namespace: "ns-a", Name: "leader", Hash: "same", Spec: &corev1.PodSpec{
		Volumes:    []corev1.Volume{{Name: volume, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}},
		Containers: []corev1.Container{{Name: "main", VolumeMounts: []corev1.VolumeMount{{Name: volume, MountPath: c.CacheDir}}}},
	}}
	if m, err := c.Capture(t.Context(), req); err == nil {
		t.Errorf("committed the hash before the cache had data: %d files, %d bytes", m.FileCount, m.TotalSizeBytes)
	}
	// A marker alone is still unusable (usableCapture requires bytes),
	// but it must be included once useful content arrives.
	env.addEmptyDirVolume(t, volume, map[string]string{"model/empty": ""})
	if _, err := c.Capture(t.Context(), req); err == nil {
		t.Error("accepted a cache with just a zero-byte marker")
	}
	env.addEmptyDirVolume(t, volume, map[string]string{"model/weights": "data"})
	got, err := c.Capture(t.Context(), req)
	if err != nil || got.TotalSizeBytes != 4 || got.FileCount != 2 {
		t.Fatalf("same-hash retry: got %d bytes, %d files, err=%v", got.TotalSizeBytes, got.FileCount, err)
	}
	for _, file := range []string{"weights", "empty"} {
		if _, err := fs.Stat(os.DirFS(env.backendRoot), "same/tree/model/"+file); err != nil {
			t.Error(err)
		}
	}
}
