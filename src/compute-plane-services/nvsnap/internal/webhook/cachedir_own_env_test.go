package webhook

import (
	"context"
	"path"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/election"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelid"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

// The webhook never points an env var it sets at a place in the cachedir
// the capture refuses (CachedirJudge): the agent would deny every such pod
// and the configuration would start cold for good (#4151 put
// HF_MODULES_CACHE at cache/hf_modules). The pods here point nothing into
// the cachedir themselves, so any denial is the webhook's own.
func TestCachedir_WebhookOwnEnvNeverDenied(t *testing.T) {
	onLanding := func(p *corev1.Pod) *corev1.Pod {
		p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, corev1.EnvVar{Name: "HF_HOME", Value: "/config/models"})
		return p
	}
	plainFallback := func(t *testing.T) *Mutator {
		return &Mutator{Backend: newBackend(t), CacheDir: "/opt/nvsnap", Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610}, CRIUCapture: true,
			CheckpointHostRoot: fbCheckpoints,
			CRIUFallback: func(context.Context, string, string, int, string) (CRIUFallback, bool) {
				return CRIUFallback{Reason: "restore-failed", Capture: FallbackCaptureID("k", 0), Generation: testFallbackGen}, true
			}}
	}
	for name, tc := range map[string]struct {
		admit   func(t *testing.T) *corev1.Pod
		modules bool // the webhook sets HF_MODULES_CACHE on this path
	}{
		"plain cachedir": {admit: func(t *testing.T) *corev1.Pod {
			return admit(t, &Mutator{Backend: newBackend(t), CacheDir: "/opt/nvsnap"}, cacheDirPod())
		}},
		"plain cachedir, CRIU fallback": {admit: func(t *testing.T) *corev1.Pod {
			return admit(t, plainFallback(t), gpuRank("engine-0", metav1.OwnerReference{Kind: "StatefulSet", Name: "engine"}))
		}},
		"model volume, HF_HOME pinned": {modules: true, admit: func(t *testing.T) *corev1.Pod {
			m, _ := mvMutatorReader(t, modelvolume.ModeBlock, modelvolume.ReaderPVC, election.RoleFollower, fake.NewSimpleClientset())
			return admit(t, m, stockVLLMPod())
		}},
		"model volume, HF_HOME on the landing": {modules: true, admit: func(t *testing.T) *corev1.Pod {
			m, _ := mvMutatorReader(t, modelvolume.ModeBlock, modelvolume.ReaderPVC, election.RoleFollower, fake.NewSimpleClientset())
			return admit(t, m, onLanding(ngcFunctionPod()))
		}},
		"model volume, HF_HOME on the landing, CRIU fallback": {modules: true, admit: func(t *testing.T) *corev1.Pod {
			m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: FallbackGPUShareFailed, Capture: FallbackCaptureID("k", 0), Generation: testFallbackGen}, true)
			return admit(t, m, onLanding(pod))
		}},
		"model volume, HF_HOME on the landing, CRIU fallback, read-only root filesystem": {modules: true, admit: func(t *testing.T) *corev1.Pod {
			m, pod, _ := fallbackModelMutator(t, CRIUFallback{Reason: FallbackGPUShareFailed, Capture: FallbackCaptureID("k", 0), Generation: testFallbackGen}, true)
			ro := true
			pod.Spec.Containers[0].SecurityContext = &corev1.SecurityContext{ReadOnlyRootFilesystem: &ro}
			return admit(t, m, onLanding(pod))
		}},
		// The branch alone, as the review reproduced it: the model mounted
		// where HF_HOME is pinned, so HF_HOME itself is not a hit.
		"model volume, HF_HOME pinned, CRIU fallback": {modules: true, admit: func(t *testing.T) *corev1.Pod {
			m, _ := mvMutatorReader(t, modelvolume.ModeBlock, modelvolume.ReaderPVC, election.RoleFollower, fake.NewSimpleClientset())
			m.CRIUCapture, m.CheckpointHostRoot = true, fbCheckpoints
			pod := stockVLLMPod()
			pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{Name: "model", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
			pod.Spec.Containers[0].VolumeMounts = append(pod.Spec.Containers[0].VolumeMounts, corev1.VolumeMount{Name: "model", MountPath: modelid.NVSnapHFHome})
			land := modelid.Landing{Path: modelid.NVSnapHFHome, VolumeName: "model", MountPath: modelid.NVSnapHFHome}
			ctx := withCRIUFallback(context.Background(), CRIUFallback{Reason: "restore-failed", Capture: FallbackCaptureID("k", 0), Generation: testFallbackGen})
			return applyPatches(t, pod, m.modelCacheEnvPatches(ctx, pod, &pod.Spec.Containers[0], land, "hf://Qwen/Qwen2.5-32B-Instruct"))
		}},
	} {
		t.Run(name, func(t *testing.T) {
			pod := tc.admit(t)
			if volumeNamed(pod, cacheDirVolumeName) == nil {
				t.Fatalf("no cachedir given: the path under test was not taken")
			}
			got := fbEnv(pod.Spec.Containers[0])["HF_MODULES_CACHE"]
			if tc.modules && got == "" {
				t.Fatalf("HF_MODULES_CACHE not set: the path under test was not taken (env %v)", fbEnv(pod.Spec.Containers[0]))
			}
			// A pod with a read-only root filesystem writes only to its
			// volumes: the module cache is on a writable one.
			if got != "" && !onWritableMount(pod.Spec.Containers[0], got) {
				t.Errorf("HF_MODULES_CACHE=%s is on the root filesystem, read-only for a pod with readOnlyRootFilesystem (mounts %v)", got, pod.Spec.Containers[0].VolumeMounts)
			}
			if denied := CachedirEnvDenied(pod); len(denied) > 0 {
				t.Errorf("the webhook's own env is refused by the capture: %v", denied)
			}
			// Each scratch place exists in the volume (a subPath mount makes
			// it), so a read-only restore of a capture has its mount point.
			for _, d := range CachedirScratchDirs {
				made := false
				for _, vm := range pod.Spec.Containers[0].VolumeMounts {
					made = made || vm.Name == cacheDirVolumeName && vm.SubPath == d
				}
				if !made {
					t.Errorf("the cachedir holds no %s (mounts %v)", d, pod.Spec.Containers[0].VolumeMounts)
				}
			}
		})
	}
}

// onWritableMount reports whether p is on a volume c mounts writable: the
// deepest mount holding it is not read-only.
func onWritableMount(c corev1.Container, p string) bool {
	p = path.Clean(p)
	var deepest *corev1.VolumeMount
	for i := range c.VolumeMounts {
		mp := path.Clean(c.VolumeMounts[i].MountPath)
		if (p == mp || strings.HasPrefix(p, mp+"/")) && (deepest == nil || len(mp) >= len(path.Clean(deepest.MountPath))) {
			deepest = &c.VolumeMounts[i]
		}
	}
	return deepest != nil && !deepest.ReadOnly
}

// HF_MODULES_CACHE, a name nvsnap sets, may point at its own place in the
// cachedir beside the captured subtree: the capture never reads it. Any
// other name there, or the module cache inside the captured subtree, is
// refused as before.
func TestCachedirJudge_ModulesCacheBesideTheCapture(t *testing.T) {
	mounts := []corev1.VolumeMount{{Name: cacheDirVolumeName, MountPath: "/opt/nvsnap"}}
	for _, tc := range []struct {
		env    corev1.EnvVar
		denied bool
	}{
		{corev1.EnvVar{Name: "HF_MODULES_CACHE", Value: "/opt/nvsnap/hf_modules"}, false},
		{corev1.EnvVar{Name: "HF_MODULES_CACHE", Value: "/opt/nvsnap/hf_modules/x"}, false},
		{corev1.EnvVar{Name: "HF_MODULES_CACHE", Value: "/opt/nvsnap/cache/hf_modules"}, true},
		{corev1.EnvVar{Name: "HF_MODULES_CACHE", Value: "/opt/nvsnap/hf_modules2"}, true},
		{corev1.EnvVar{Name: "HF_TOKEN_PATH", Value: "/opt/nvsnap/hf_modules/token"}, true},
		{corev1.EnvVar{Name: "TORCHINDUCTOR_CACHE_DIR", Value: "/opt/nvsnap/hf_modules"}, true},
	} {
		if got := CachedirJudge(mounts, []corev1.EnvVar{tc.env}, ""); (len(got) > 0) != tc.denied {
			t.Errorf("%s=%s: denials %v, want denied %v", tc.env.Name, tc.env.Value, got, tc.denied)
		}
	}
}

// A cachedir restore replays the capture's stamped env verbatim, and
// mounts the captured tree read-only with only cache/ made writable. Every
// scratch place beside the captured subtree (CachedirScratchDirs) gets a
// writable mount from the same table, so an engine writing there at the
// restore (transformers' module cache for a trust_remote_code model) does
// not fail on a read-only filesystem.
func TestCachedirRestore_ScratchDirsWritable(t *testing.T) {
	m := &Mutator{
		CacheDir: "/opt/nvsnap",
		L2Backend: &stubL2Backend{mountResult: checkpointstore.PodMount{
			Volume: corev1.Volume{Name: "x", VolumeSource: corev1.VolumeSource{
				PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "rox-abc"}}},
		}},
	}
	stamped := map[string]string{"TORCHINDUCTOR_CACHE_DIR": "/opt/nvsnap/cache/torchinductor", "HF_HOME": "/opt/nvsnap/model"}
	for name, d := range CachedirScratchDirs {
		stamped[name] = path.Join(m.CacheDir, d)
	}
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "r", Namespace: "ns"},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "vllm"}},
			Volumes: []corev1.Volume{{Name: "dshm", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}}}
	patches, err := m.tryL2CacheDir(context.Background(), pod, "abc", checkpointstore.Manifest{Hash: "abc", CaptureMethod: "cachedir", CacheEnv: stamped})
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, patches)
	c := got.Spec.Containers[0]
	env := fbEnv(c)
	for name := range CachedirScratchDirs {
		if env[name] != stamped[name] {
			t.Fatalf("%s not replayed: %v", name, env)
		}
		if !onWritableMount(c, env[name]) || onWritableMount(c, path.Join(m.CacheDir, "model")) {
			t.Errorf("%s=%s is not on a writable mount, or the model became writable (mounts %v)", name, env[name], c.VolumeMounts)
		}
	}
}

// A restore whose replayed env names no scratch place (a capture taken
// before the place was made at capture) mounts none: the read-only rox
// may have no mount point for it.
func TestCachedirRestore_NoScratchMountUnlessNamed(t *testing.T) {
	m := &Mutator{CacheDir: "/opt/nvsnap"}
	for _, vm := range m.cacheScratchFor(context.Background(), "ns", &corev1.Container{}, []corev1.EnvVar{{Name: "TORCHINDUCTOR_CACHE_DIR", Value: "/opt/nvsnap/cache/torchinductor"}}).mounts {
		t.Errorf("scratch mount without a stamped name: %v", vm)
	}
}

// A scratch place the app's own env names gets its writable mount even
// when the env set here does not name it; an env set here binds last.
func TestCachedirRestore_ScratchFollowsTheAppsOwnEnv(t *testing.T) {
	m := &Mutator{CacheDir: "/opt/nvsnap"}
	main := &corev1.Container{Env: []corev1.EnvVar{{Name: "HF_MODULES_CACHE", Value: "/opt/nvsnap/hf_modules"}}}
	defaults := []corev1.EnvVar{{Name: "TORCHINDUCTOR_CACHE_DIR", Value: "/opt/nvsnap/cache/torchinductor"}}
	if got := m.cacheScratchFor(context.Background(), "ns", main, defaults).mounts; len(got) != 1 || got[0].MountPath != "/opt/nvsnap/hf_modules" {
		t.Errorf("the app's HF_MODULES_CACHE in the cachedir got %v", got)
	}
	over := append(defaults, corev1.EnvVar{Name: "HF_MODULES_CACHE", Value: "/elsewhere"})
	if got := m.cacheScratchFor(context.Background(), "ns", main, over).mounts; len(got) != 0 {
		t.Errorf("an env set here did not bind last: %v", got)
	}
	// A value referring to an earlier binding is judged expanded, as the
	// kubelet hands it to the engine.
	ref := &corev1.Container{Env: []corev1.EnvVar{{Name: "BASE", Value: "/opt/nvsnap"}, {Name: "HF_MODULES_CACHE", Value: "$(BASE)/hf_modules"}}}
	if got := m.cacheScratchFor(context.Background(), "ns", ref, defaults).mounts; len(got) != 1 || got[0].MountPath != "/opt/nvsnap/hf_modules" {
		t.Errorf("HF_MODULES_CACHE=$(BASE)/hf_modules got %v", got)
	}
}

// A workload that mounts its own volume at a scratch place keeps it: the
// restore adds no second mount there (a duplicate mountPath is rejected by
// the API server) and no scratch volume nothing mounts.
func TestCachedirRestore_ScratchKeepsTheWorkloadsMount(t *testing.T) {
	m := &Mutator{
		CacheDir: "/opt/nvsnap",
		L2Backend: &stubL2Backend{mountResult: checkpointstore.PodMount{
			Volume: corev1.Volume{Name: "x", VolumeSource: corev1.VolumeSource{
				PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: "rox-abc"}}},
		}},
	}
	stamped := map[string]string{"TORCHINDUCTOR_CACHE_DIR": "/opt/nvsnap/cache/torchinductor"}
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "r", Namespace: "ns"},
		Spec: corev1.PodSpec{Volumes: []corev1.Volume{{Name: "own", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}}}
	c := corev1.Container{Name: "vllm"}
	for name, d := range CachedirScratchDirs {
		stamped[name] = path.Join(m.CacheDir, d)
		c.VolumeMounts = append(c.VolumeMounts, corev1.VolumeMount{Name: "own", MountPath: path.Join(m.CacheDir, d) + "/", SubPath: d})
	}
	pod.Spec.Containers = []corev1.Container{c}
	patches, err := m.tryL2CacheDir(context.Background(), pod, "abc", checkpointstore.Manifest{Hash: "abc", CaptureMethod: "cachedir", CacheEnv: stamped})
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, patches)
	seen := map[string]bool{}
	for _, vm := range got.Spec.Containers[0].VolumeMounts {
		mp := path.Clean(vm.MountPath)
		if seen[mp] {
			t.Errorf("duplicate mountPath %s: %v", mp, got.Spec.Containers[0].VolumeMounts)
		}
		seen[mp] = true
		if vm.Name == cacheScratchVolumeName {
			t.Errorf("a scratch mount over the workload's own: %v", vm)
		}
	}
	if volumeNamed(got, cacheScratchVolumeName) != nil {
		t.Errorf("a scratch volume nothing mounts: %v", got.Spec.Volumes)
	}
}
