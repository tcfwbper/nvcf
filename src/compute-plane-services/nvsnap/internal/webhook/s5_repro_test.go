package webhook

import (
	"context"
	"errors"
	"path"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
)

const s5Modules = "/opt/nvsnap/hf_modules"

func s5Mutator(objs ...corev1.ConfigMap) *Mutator {
	cs := fake.NewSimpleClientset()
	for i := range objs {
		_, _ = cs.CoreV1().ConfigMaps(objs[i].Namespace).Create(context.Background(), &objs[i], metav1.CreateOptions{})
	}
	return &Mutator{
		CacheDir: "/opt/nvsnap",
		Kube:     cs,
		L2Backend: &stubL2Backend{mountResult: checkpointstore.PodMount{
			Volume: corev1.Volume{Name: "x", VolumeSource: corev1.VolumeSource{
				PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "rox-abc"}}},
		}},
	}
}

func s5Pod(c corev1.Container) *corev1.Pod {
	c.Name = "vllm"
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "p", Namespace: "ns", Labels: map[string]string{CaptureLabel: "true"}},
		Spec: corev1.PodSpec{Containers: []corev1.Container{c},
			Volumes: []corev1.Volume{{Name: "own", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}},
	}
}

func s5ConfigMap(data map[string]string) corev1.ConfigMap {
	return corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: "engine-env", Namespace: "ns"}, Data: data}
}

func s5Restore(t *testing.T, m *Mutator, pod *corev1.Pod) ([]PatchOp, error) {
	t.Helper()
	return m.tryL2CacheDir(context.Background(), pod, "abc", checkpointstore.Manifest{Hash: "abc", CaptureMethod: "cachedir",
		CacheEnv: map[string]string{"TORCHINDUCTOR_CACHE_DIR": "/opt/nvsnap/cache/torchinductor"}})
}

// writableAt reports whether main of the restored pod has a writable
// emptyDir mounted at p.
func writableAt(t *testing.T, pod *corev1.Pod, patches []PatchOp, p string) bool {
	t.Helper()
	got := applyPatches(t, pod, patches)
	for _, vm := range got.Spec.Containers[0].VolumeMounts {
		if path.Clean(vm.MountPath) != p || vm.ReadOnly {
			continue
		}
		if v := volumeNamed(got, vm.Name); v != nil && v.EmptyDir != nil {
			return true
		}
	}
	return false
}

// HF_MODULES_CACHE in the cachedir's scratch place, from a ConfigMap (a
// configMapKeyRef, or an envFrom configMapRef): the engine wrote there at
// capture, where the whole cachedir is writable, so the restore makes it
// writable too, not read-only from the rox.
func TestS5ConfigMapHFModulesCacheIsWritableAtRestore(t *testing.T) {
	cm := s5ConfigMap(map[string]string{"modules": s5Modules, "HF_MODULES_CACHE": s5Modules})
	for name, c := range map[string]corev1.Container{
		"configMapKeyRef": {Env: []corev1.EnvVar{{Name: "HF_MODULES_CACHE", ValueFrom: &corev1.EnvVarSource{
			ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-env"}, Key: "modules"}}}}},
		"envFrom configMapRef": {EnvFrom: []corev1.EnvFromSource{{ConfigMapRef: &corev1.ConfigMapEnvSource{
			LocalObjectReference: corev1.LocalObjectReference{Name: "engine-env"}}}}},
	} {
		t.Run(name, func(t *testing.T) {
			m, pod := s5Mutator(cm), s5Pod(c)
			if captureDecoration(m, pod) == nil {
				t.Fatal("the capture was not decorated")
			}
			patches, err := s5Restore(t, m, pod)
			if err != nil {
				t.Fatal(err)
			}
			if !writableAt(t, pod, patches, s5Modules) {
				t.Errorf("HF_MODULES_CACHE=%s from a ConfigMap is read-only at restore", s5Modules)
			}
		})
	}
}

// A scratch path from a Secret cannot be read (no secrets RBAC): the pod is
// not a cachedir candidate, at capture and at restore alike, and says why.
// An envFrom secretRef may bind the scratch name (its keys are never
// read): the scratch place is mounted writable, at capture and at
// restore, unless a binding after it decides the value (cacheScratchFor).
func TestS5SecretScratchPathSkipsTheCachedir(t *testing.T) {
	m, pod := s5Mutator(), s5Pod(corev1.Container{Env: []corev1.EnvVar{{Name: "HF_MODULES_CACHE", ValueFrom: &corev1.EnvVarSource{
		SecretKeyRef: &corev1.SecretKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-secrets"}, Key: "modules"}}}}})
	if p := captureDecoration(m, pod); p != nil {
		t.Errorf("a pod whose scratch path is in a Secret was decorated for capture (%d patches)", len(p))
	}
	if _, err := s5Restore(t, m, pod); !errors.Is(err, errCachedirNotDecorated) || !strings.Contains(err.Error(), "scratch-path-from-secret") {
		t.Errorf("restore of a pod whose scratch path is in a Secret: %v", err)
	}
	secretRef := corev1.EnvFromSource{SecretRef: &corev1.SecretEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-secrets"}}}
	prefixed := corev1.EnvFromSource{Prefix: "APP_", SecretRef: &corev1.SecretEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-secrets"}}}
	for name, tc := range map[string]struct {
		c        corev1.Container
		skip     bool
		writable bool
	}{
		"envFrom secretRef alone":              {c: corev1.Container{EnvFrom: []corev1.EnvFromSource{secretRef}}, writable: true},
		"a literal outside after it":           {c: corev1.Container{EnvFrom: []corev1.EnvFromSource{secretRef}, Env: []corev1.EnvVar{{Name: "HF_MODULES_CACHE", Value: "/elsewhere"}}}},
		"explicit after it":                    {c: corev1.Container{EnvFrom: []corev1.EnvFromSource{secretRef}, Env: []corev1.EnvVar{{Name: "HF_MODULES_CACHE", Value: s5Modules}}}, writable: true},
		"a prefix no scratch name starts with": {c: corev1.Container{EnvFrom: []corev1.EnvFromSource{prefixed}}},
	} {
		m, pod := s5Mutator(), s5Pod(tc.c)
		if got := captureDecoration(m, pod) == nil; got != tc.skip {
			t.Errorf("%s: skipped at capture %v, want %v", name, got, tc.skip)
		}
		patches, err := s5Restore(t, m, pod)
		if tc.skip {
			if !errors.Is(err, errCachedirNotDecorated) || !strings.Contains(err.Error(), "scratch-path-from-secret") {
				t.Errorf("%s: restore %v, want skipped with scratch-path-from-secret", name, err)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if writableAt(t, pod, patches, s5Modules) != tc.writable {
			t.Errorf("%s: scratch writable %v, want %v", name, !tc.writable, tc.writable)
		}
	}
}

// A ConfigMap that cannot be read skips the pod with its own code; an
// optional one that is missing binds nothing, as the kubelet does.
func TestS5UnreadableConfigMapScratchPath(t *testing.T) {
	ref := func(optional bool) corev1.Container {
		return corev1.Container{Env: []corev1.EnvVar{{Name: "HF_MODULES_CACHE", ValueFrom: &corev1.EnvVarSource{
			ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-env"}, Key: "modules", Optional: &optional}}}}}
	}
	m, pod := s5Mutator(), s5Pod(ref(false))
	if captureDecoration(m, pod) != nil {
		t.Error("a pod whose scratch ConfigMap is missing was decorated for capture")
	}
	if _, err := s5Restore(t, m, pod); !errors.Is(err, errCachedirNotDecorated) || !strings.Contains(err.Error(), "scratch-path-unresolved") {
		t.Errorf("restore with a missing scratch ConfigMap: %v", err)
	}
	noKube := s5Mutator()
	noKube.Kube = nil
	if captureDecoration(noKube, s5Pod(ref(false))) != nil {
		t.Error("a ConfigMap-sourced scratch path was decorated without a client to read it")
	}
	m, pod = s5Mutator(), s5Pod(ref(true))
	if captureDecoration(m, pod) == nil {
		t.Error("an optional missing ConfigMap skipped the pod")
	}
	patches, err := s5Restore(t, m, pod)
	if err != nil {
		t.Fatal(err)
	}
	if writableAt(t, pod, patches, s5Modules) {
		t.Error("a scratch place nothing names was mounted")
	}
}
