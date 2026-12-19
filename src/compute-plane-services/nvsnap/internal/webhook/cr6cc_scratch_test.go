package webhook

import (
	"errors"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// An envFrom source admission cannot read may bind a name over an earlier
// source's binding. ConfigMap "base" sets BASE=/outside; a later source
// that is not read (a ConfigMap the mutator may not get, or a Secret) may
// set BASE=/opt/nvsnap, and the kubelet gives the engine
// HF_MODULES_CACHE=$(BASE)/hf_modules from the later one: under the
// read-only cachedir. The scratch decision is not taken from BASE as the
// earlier source left it: the pod is skipped with the code of the source
// it could not read, at capture and at restore. A literal binding after
// the sources resolves it again. The code is scratch-path-unresolved for
// both: the scratch value is a $(NAME) of a name not known here.
func TestCachedirScratchUnreadSourceOverridesAnEarlierBinding(t *testing.T) {
	base := corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: "base", Namespace: "ns"}, Data: map[string]string{"BASE": "/outside"}}
	from := func(name string) corev1.EnvFromSource {
		return corev1.EnvFromSource{ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: name}}}
	}
	secret := corev1.EnvFromSource{SecretRef: &corev1.SecretEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-secrets"}}}
	expanded := corev1.EnvVar{Name: "HF_MODULES_CACHE", Value: "$(BASE)/hf_modules"}
	for name, later := range map[string]corev1.EnvFromSource{"unreadable ConfigMap": from("override"), "Secret": secret} {
		t.Run(name, func(t *testing.T) {
			mut := func() *Mutator {
				m := s5Mutator(base)
				m.Kube.(*fake.Clientset).PrependReactor("get", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
					if a.(k8stesting.GetAction).GetName() == "override" {
						return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "configmaps"}, "override", errors.New("denied"))
					}
					return false, nil, nil
				})
				return m
			}
			c := corev1.Container{EnvFrom: []corev1.EnvFromSource{from("base"), later}, Env: []corev1.EnvVar{expanded}}
			m, pod := mut(), s5Pod(c)
			if p := captureDecoration(m, pod); p != nil {
				t.Errorf("decorated for capture with HF_MODULES_CACHE from an unread BASE (%d patches)", len(p))
			}
			if _, err := s5Restore(t, m, pod); !errors.Is(err, errCachedirNotDecorated) || !strings.Contains(err.Error(), ScratchSkipUnresolved) {
				t.Errorf("restore: %v, want skipped with %s", err, ScratchSkipUnresolved)
			}
			// A literal after the sources decides it.
			c.Env = append(c.Env, corev1.EnvVar{Name: "HF_MODULES_CACHE", Value: s5Modules})
			m, pod = mut(), s5Pod(c)
			if captureDecoration(m, pod) == nil {
				t.Fatal("a literal scratch binding after the sources was not decorated")
			}
			patches, err := s5Restore(t, m, pod)
			if err != nil {
				t.Fatal(err)
			}
			if !writableAt(t, pod, patches, s5Modules) {
				t.Errorf("HF_MODULES_CACHE=%s is read-only at restore", s5Modules)
			}
		})
	}
}

func TestCachedirScratchRelativeToEngineWorkingDir(t *testing.T) {
	for _, tc := range []struct {
		cwd   string
		value string
		want  bool
	}{
		{"/opt/nvsnap/model", "../hf_modules", true},
		{"/opt/nvsnap", "hf_modules/subdir", true},
		{"/elsewhere", "hf_modules", false},
		{"/opt/nvsnap/model", "../hf_modules_other", false},
	} {
		pod := s5Pod(corev1.Container{WorkingDir: tc.cwd, Env: []corev1.EnvVar{{Name: "HF_MODULES_CACHE", Value: tc.value}}})
		patches, err := s5Restore(t, s5Mutator(), pod)
		if err != nil {
			t.Fatal(err)
		}
		if got := writableAt(t, pod, patches, s5Modules); got != tc.want {
			t.Errorf("WorkingDir %q value %q: writable=%v, want %v", tc.cwd, tc.value, got, tc.want)
		}
	}
}

func TestCachedirScratchCandidateBeforeUnknownOverlay(t *testing.T) {
	cm := s5ConfigMap(map[string]string{"APP_MODULES": s5Modules + "/subdir"})
	c := corev1.Container{EnvFrom: []corev1.EnvFromSource{
		{ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: cm.Name}}},
		{Prefix: "APP_", SecretRef: &corev1.SecretEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-secrets"}}},
	}}
	for _, want := range []bool{true, false} {
		pod := s5Pod(c)
		patches, err := s5Restore(t, s5Mutator(cm), pod)
		if err != nil {
			t.Fatal(err)
		}
		if got := writableAt(t, pod, patches, s5Modules); got != want {
			t.Errorf("after overlay with explicit env %v: writable=%v, want %v", c.Env, got, want)
		}
		c.Env = []corev1.EnvVar{{Name: "APP_MODULES", Value: "/outside"}}
	}
}

func TestCachedirLauncherCandidateBeforeUnknownOverlay(t *testing.T) {
	const loginPath = "/opt/nvsnap/model/custom"
	cm := s5ConfigMap(map[string]string{"HF_TOKEN_PATH": loginPath})
	m := s5Mutator(cm)
	c := corev1.Container{VolumeMounts: []corev1.VolumeMount{{Name: cacheDirVolumeName, MountPath: "/opt/nvsnap"}}, EnvFrom: []corev1.EnvFromSource{
		{ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: cm.Name}}},
		{Prefix: "HF_", SecretRef: &corev1.SecretEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-secrets"}}},
	}}
	if got := m.CachedirConfigDenials(t.Context(), "ns", &c); len(got) == 0 || got[0].Name != "HF_TOKEN_PATH" || got[0].Path != "model/custom" {
		t.Errorf("a Secret without TOKEN_PATH leaves the launcher using the ConfigMap, got %v", got)
	}
	c.Env = []corev1.EnvVar{{Name: "HF_TOKEN_PATH", Value: "/outside"}}
	if got := m.CachedirConfigDenials(t.Context(), "ns", &c); len(got) == 0 {
		t.Error("the Secret may still bind HF_HOME and HF_STORED_TOKENS_PATH")
	}
	c.EnvFrom[1].Prefix = "HF_TOKEN_"
	if got := m.CachedirConfigDenials(t.Context(), "ns", &c); len(got) != 0 {
		t.Errorf("a later explicit binding should win, got %v", got)
	}
}

// A possible earlier value is a path worth checking. It cannot establish
// where a volume mount points if the Secret also sets APP_AREA.
func TestCachedirUnknownOverlayNeverResolvesSubPath(t *testing.T) {
	cm := s5ConfigMap(map[string]string{"APP_AREA": "model", "USE": "/opt/nvsnap/weights"})
	c := corev1.Container{VolumeMounts: []corev1.VolumeMount{{Name: cacheDirVolumeName, MountPath: "/opt/nvsnap", SubPathExpr: "$(APP_AREA)"}}, EnvFrom: []corev1.EnvFromSource{
		{ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: cm.Name}}},
		{Prefix: "APP_", SecretRef: &corev1.SecretEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "engine-secrets"}}},
	}}
	if got := s5Mutator(cm).CachedirConfigDenials(t.Context(), "ns", &c); len(got) != 1 || got[0].Name != "USE" || got[0].Path != "(subtree unresolved)" {
		t.Errorf("a fallback must leave APP_AREA unresolved, got %v", got)
	}
}
