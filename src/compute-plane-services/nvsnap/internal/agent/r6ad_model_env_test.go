// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// Re-sweep of 6ad102c28 (P1-1) and of 13c2799fb (P2-1): the rootfs
// watcher captures the whole cachedir volume, model subtree included. An
// env that names a credential file may not point into the model subtree
// (the credential would be captured under a name of the pod's choosing);
// a cache location may (an HF cache derived from HF_HOME, say): a
// credential file a tool keeps there is left out by name. Admission, the
// watcher's precheck and the CRIU fallback judge with the one rule, so a
// pod admission elects is never one the watcher refuses for its env.
func TestCachedirEnvIntoTheModelSubtreeIsJudgedAlike(t *testing.T) {
	defer func(r, p string) { cachedirPodsRoot, cachedirProcRoot = r, p }(cachedirPodsRoot, cachedirProcRoot)
	injected := []string{"TORCHINDUCTOR_CACHE_DIR=/opt/nvsnap/cache/torchinductor", "HF_HOME=/opt/nvsnap/model", "NIM_CACHE_PATH=/opt/nvsnap/model", "HF_MODULES_CACHE=/opt/nvsnap/hf_modules"}
	cm := []corev1.EnvFromSource{{ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "hf"}}}}
	literal := func(kv string) []corev1.EnvVar {
		k, v, _ := strings.Cut(kv, "=")
		return []corev1.EnvVar{{Name: k, Value: v}}
	}
	cases := []struct {
		extra   string
		envFrom bool // from a ConfigMap (the process shows it) or literal in the spec
		refused bool
	}{
		{extra: "HOME=/opt/nvsnap/model/home", refused: true},
		{extra: "XDG_CONFIG_HOME=/opt/nvsnap/model/cfg", refused: true},
		{extra: "GH_CONFIG_DIR=/opt/nvsnap/model/gh", envFrom: true, refused: true},
		{extra: "KUBECONFIG=/etc/k:/opt/nvsnap/model/kube", refused: true},
		{extra: "AWS_CONFIG_FILE=opt/nvsnap/model/awscfg", envFrom: true, refused: true},
		{extra: "NGC_CLI_HOME=/opt/nvsnap/model/ngc", refused: true},
		{extra: "CUSTOM_LOGIN=/opt/nvsnap/model/unknown", envFrom: true, refused: true},
		{extra: "MODEL_PATH=/opt/nvsnap/model/weights", envFrom: true},
		{extra: "HF_TOKEN_PATH=/opt/nvsnap/model/token", envFrom: true, refused: true},
		{extra: "HF_TOKEN_PATH=/opt/nvsnap/model/token", refused: true},
		{extra: "HF_TOKEN_PATH=/opt/nvsnap/model/x/mytoken", refused: true},
		{extra: "NETRC=/opt/nvsnap/model/n", envFrom: true, refused: true},
		// External review of 13c2799fb (P1): a relative value is a path
		// from the working directory (/ here), as the process opens it.
		{extra: "HF_TOKEN_PATH=opt/nvsnap/cache/torchinductor/hf_login", envFrom: true, refused: true},
		{extra: "HF_TOKEN_PATH=opt/nvsnap/cache/torchinductor/hf_login", refused: true},
		{extra: "HF_HUB_CACHE=/opt/nvsnap/model/hub"},
		{extra: "HUGGINGFACE_HUB_CACHE=/opt/nvsnap/model/hub", envFrom: true},
		{extra: "TRANSFORMERS_CACHE=/opt/nvsnap/model/hub"},
		{extra: "HF_DATASETS_CACHE=/opt/nvsnap/model/datasets", envFrom: true},
		{extra: "HF_HOME=/opt/nvsnap/model/huggingface", envFrom: true},
		{extra: ""},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("%s envFrom=%v", tc.extra, tc.envFrom), func(t *testing.T) {
			a, _ := fallbackAgent(t)
			a.config.RootfsCapture.PodCacheDir = "/opt/nvsnap"
			var spec []corev1.EnvVar
			if tc.extra != "" && !tc.envFrom {
				spec = literal(tc.extra)
			}
			pod := hostilePod(t, spec, func(vol string) { plant(t, filepath.Join(vol, "model", "hub", "w"), "weights") })
			if tc.envFrom {
				pod.Spec.Containers[0].EnvFrom = cm
				key, value, _ := strings.Cut(tc.extra, "=")
				config := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: "hf", Namespace: pod.Namespace}, Data: map[string]string{key: value}}
				if _, err := a.kubeClient.CoreV1().ConfigMaps(pod.Namespace).Create(t.Context(), config, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
			}
			proc := slices.Clone(injected)
			if tc.extra != "" {
				proc = append(proc, tc.extra)
			}
			fakeProcs(t, pod, proc)
			servePod(t, a, pod)
			if !tc.envFrom {
				if admitted := len(webhook.CachedirEnvDenied(pod)) == 0; admitted == tc.refused {
					t.Errorf("admission: admitted=%v, want %v", admitted, !tc.refused)
				}
			}
			_, err := a.cachedirCapturePrecheck(context.Background(), pod)
			if refused := err != nil; refused != tc.refused {
				t.Errorf("watcher precheck: refused=%v, want %v (err=%v)", refused, tc.refused, err)
			}
			denied, err := a.cachedirDenials(context.Background(), pod)
			if err != nil {
				t.Fatal(err)
			}
			if refused := len(denied) > 0; refused != tc.refused {
				t.Errorf("fallback judge: refused=%v, want %v (%v)", refused, tc.refused, denied)
			}
		})
	}
}

// The CRIU fallback copies the compile caches; a credential file a tool
// keeps in one (a .netrc a runtime login writes, say) is left out.
func TestFallbackCaptureLeavesOutCredentialFiles(t *testing.T) {
	a := bundleAgent(t)
	src := cacheTree(t)
	plant(t, filepath.Join(src, "cache", "torchinductor", ".netrc"), hostileToken)
	plant(t, filepath.Join(src, "cache", "torchinductor", ".ssh", "id_ed25519"), hostileToken)
	plant(t, filepath.Join(src, "cache", ".triton", "cache", ".git-credentials"), hostileToken)
	plant(t, filepath.Join(src, "cache", "torchinductor", "kept.py"), "code")
	id := webhook.FallbackCaptureID("k", 0)
	man, err := a.writeCachedirCapture(src, src, id, nil)
	if err != nil {
		t.Fatal(err)
	}
	kept := false
	for _, f := range man.Files {
		switch f.Path {
		case "cache/torchinductor/.netrc", "cache/.triton/cache/.git-credentials", "cache/torchinductor/.ssh/id_ed25519":
			t.Errorf("captured %s", f.Path)
		case "cache/torchinductor/kept.py":
			kept = true
		}
	}
	if !kept {
		t.Error("the compile cache was not captured")
	}
	for _, p := range []string{"cache/torchinductor/.netrc", "cache/.triton/cache/.git-credentials", "cache/torchinductor/.ssh/id_ed25519"} {
		if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree, p)); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("%s is in the capture, or cannot be checked: %v", p, err)
		}
	}
}
