package webhook

import (
	"context"
	"errors"
	"maps"
	"path"
	"path/filepath"
	"slices"
	"strings"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// Codes a cachedir pod is skipped with when the value a scratch name
// (CachedirScratchDirs) ends with cannot be read at admission.
const (
	// ScratchSkipSecret: the value comes from a Secret (a secretKeyRef, or
	// a $(NAME) of a name an envFrom secretRef may bind).
	// The agent has no secrets RBAC, and none is added.
	ScratchSkipSecret = "scratch-path-from-secret"
	// ScratchSkipUnresolved: the value comes from a ConfigMap that cannot
	// be read, a field or resource reference, or a $(NAME) of a name not
	// known here.
	ScratchSkipUnresolved = "scratch-path-unresolved"
)

// cacheScratch is the one writable-scratch decision of a cachedir pod:
// the scratch places its engine's env points into, or why it cannot be
// known. Capture admission (cacheDirCapturePatchesFor) and restore
// admission (cacheDirRestorePatches) both read it, so a restore never
// mounts read-only a place the engine wrote at capture.
type cacheScratch struct {
	mounts []corev1.VolumeMount // one per place, Name left to the caller
	skip   string               // a ScratchSkip code; the pod is not a cachedir candidate
	name   string               // the env name skip is about
}

// envBinding is the value an env name ends with, as far as admission can
// read it.
type envBinding struct {
	value    string
	known    bool
	code     string // why the value is not known
	fallback string // earlier binding if an unread envFrom source omits this name
}

// A possible path is still relevant for writable mounts and for the
// launcher's credential check. Never expand references from a fallback.
func (b envBinding) pathValue() string {
	if b.known {
		return b.value
	}
	return b.fallback
}

// errNoKube: the mutator has no client to read a ConfigMap with.
var errNoKube = errors.New("no kube client")

// cacheScratchFor makes the scratch decision for main in namespace ns with
// envs (the env nvsnap sets, binding last). The environment is built as
// the kubelet builds it: envFrom in order, then main's env in order, then
// envs, a later binding winning; a literal value expanded from the
// bindings before it. A ConfigMap-sourced value (configMapKeyRef, or an
// envFrom configMapRef) is read from the cluster. A scratch name whose
// final binding cannot be read (a secretKeyRef, an unreadable ConfigMap,
// a field reference) skips the pod with a code. Any other name's unread
// value is not judged, but an earlier path a later source may leave
// in effect still gets its writable mount.
//
// An envFrom source admission cannot read (an envFrom secretRef, whose
// keys are never read, or a ConfigMap that cannot be read) may bind any
// name with its prefix, over an earlier binding. Every name already bound
// with that prefix is then not known: a scratch value expanded from one
// skips the pod with a code. A scratch name such a ConfigMap may bind
// skips the pod too. A scratch name an envFrom secretRef may bind gets
// its scratch place mounted writable instead: the engine may write there,
// an unused writable place costs nothing, and skipping every pod that
// takes its keys from a Secret would take the cachedir from most of them.
// A later binding of the name (main's env, or the env set here) decides
// it again. A pod never gets a scratch decision from a value the kubelet
// may not give the engine.
//
// A place main mounts itself keeps the pod's mount, as at capture
// (cacheDirSubdirMounts): a second mount there is rejected. Only a place
// the env names is mounted: a capture taken before the place was made at
// capture (cachedirSubdirs) has no mount point for it in the read-only
// rox.
func (m *Mutator) cacheScratchFor(ctx context.Context, ns string, main *corev1.Container, envs []corev1.EnvVar) cacheScratch {
	eff, mayBind := m.cachedirBindings(ctx, ns, main, envs)
	for _, n := range slices.Sorted(maps.Keys(CachedirScratchDirs)) {
		if b, ok := eff[n]; ok && !b.known && !mayBind[n] {
			return cacheScratch{skip: b.code, name: n}
		}
	}
	var out cacheScratch
	for _, d := range slices.Sorted(maps.Values(CachedirScratchDirs)) {
		at := path.Join(path.Clean(m.CacheDir), d)
		if slices.ContainsFunc(main.VolumeMounts, func(vm corev1.VolumeMount) bool { return path.Clean(vm.MountPath) == at }) {
			continue // the pod mounts its own volume there
		}
		for _, n := range slices.Sorted(maps.Keys(eff)) {
			uses := slices.ContainsFunc(filepath.SplitList(eff[n].pathValue()), func(p string) bool {
				return p != "" && pathUnder(cachedirEnvPath(p, main.WorkingDir), at)
			})
			if uses || mayBind[n] && CachedirScratchDirs[n] == d {
				out.mounts = append(out.mounts, corev1.VolumeMount{Name: cacheScratchVolumeName, MountPath: at, SubPath: d})
				break
			}
		}
	}
	return out
}

// CachedirConfigDenials checks paths that a launcher could have used
// before exec replaced its environment. The live process check still
// covers image defaults and values changed since startup. An unresolved
// credential destination is unsafe even if no process still sets it.
func (m *Mutator) CachedirConfigDenials(ctx context.Context, ns string, c *corev1.Container) []CachedirDenial {
	denied, _ := m.CachedirLauncherPaths(ctx, ns, c)
	return denied
}

// CachedirLauncherPaths checks the container's launch environment and
// returns the same bindings for resolving aliases in its process roots.
// A fallback is a possible path, never a source for expanding references.
// The values are for local checks only and must never be logged.
func (m *Mutator) CachedirLauncherPaths(ctx context.Context, ns string, c *corev1.Container) ([]CachedirDenial, []corev1.EnvVar) {
	eff, _ := m.cachedirBindings(ctx, ns, c, nil)
	var env, possible []corev1.EnvVar
	var unresolved []CachedirDenial
	for _, n := range slices.Sorted(maps.Keys(eff)) {
		if b := eff[n]; b.known {
			env = append(env, corev1.EnvVar{Name: n, Value: b.value})
		} else {
			if _, login := cachedirLoginFiles[n]; login {
				// A surviving process cannot prove what the launcher
				// used before exec replaced its environment.
				unresolved = append(unresolved, CachedirDenial{Name: n, Path: "(launcher credential path unresolved)"})
			}
			if b.fallback != "" {
				possible = append(possible, corev1.EnvVar{Name: n, Value: b.fallback})
			}
		}
	}
	denied := cachedirJudge(c.VolumeMounts, env, c.WorkingDir, possible)
	return append(denied, unresolved...), append(env, possible...)
}

func (m *Mutator) cachedirBindings(ctx context.Context, ns string, main *corev1.Container, envs []corev1.EnvVar) (eff map[string]envBinding, mayBind map[string]bool) {
	eff, defined := map[string]envBinding{}, map[string]string{}
	// mayBind: scratch names an envFrom secretRef may have bound last.
	mayBind = map[string]bool{}
	set := func(n string, b envBinding) {
		delete(mayBind, n)
		eff[n] = b
		if b.known {
			defined[n] = b.value
		} else {
			delete(defined, n)
		}
	}
	// unknownFrom: an envFrom source whose keys cannot be read may bind
	// any name with its prefix, over an earlier binding: every scratch
	// name and every name already bound with that prefix is not known
	// (a $(NAME) of one then expands to an unknown value). A later
	// binding of the name resolves it again.
	unknownFrom := func(prefix, code string) {
		for n := range cachedirLoginFiles {
			if _, known := eff[n]; !known && strings.HasPrefix(n, prefix) {
				eff[n] = envBinding{}
			}
		}
		for _, n := range slices.Sorted(maps.Keys(eff)) {
			if strings.HasPrefix(n, prefix) {
				set(n, envBinding{code: code, fallback: eff[n].pathValue()})
			}
		}
		for n := range CachedirScratchDirs {
			if strings.HasPrefix(n, prefix) {
				set(n, envBinding{code: code, fallback: eff[n].pathValue()})
			}
		}
	}
	cms := map[string]*corev1.ConfigMap{}
	errs := map[string]error{}
	configMap := func(name string) (*corev1.ConfigMap, error) {
		if cm, ok := cms[name]; ok {
			return cm, errs[name]
		}
		var cm *corev1.ConfigMap
		err := errNoKube
		if m.Kube != nil && ns != "" {
			cm, err = m.Kube.CoreV1().ConfigMaps(ns).Get(ctx, name, metav1.GetOptions{})
		}
		cms[name], errs[name] = cm, err
		return cm, err
	}
	for _, f := range main.EnvFrom {
		switch {
		case f.ConfigMapRef != nil:
			cm, err := configMap(f.ConfigMapRef.Name)
			if err != nil {
				if apierrors.IsNotFound(err) && f.ConfigMapRef.Optional != nil && *f.ConfigMapRef.Optional {
					continue // the kubelet binds nothing from it
				}
				unknownFrom(f.Prefix, ScratchSkipUnresolved)
				continue
			}
			for _, k := range slices.Sorted(maps.Keys(cm.Data)) {
				set(f.Prefix+k, envBinding{value: cm.Data[k], known: true})
			}
		case f.SecretRef != nil:
			// Its keys are not read (no secrets RBAC, and none is
			// added): what it binds is not known. A scratch name it may
			// bind gets its scratch place mounted writable, unless a
			// later binding decides it.
			unknownFrom(f.Prefix, ScratchSkipSecret)
			for n := range CachedirScratchDirs {
				if strings.HasPrefix(n, f.Prefix) {
					mayBind[n] = true
				}
			}
		}
	}
	for _, e := range append(slices.Clone(main.Env), envs...) {
		switch v := e.ValueFrom; {
		case v == nil:
			val, missing := expandEnv(e.Value, defined)
			b := envBinding{value: val, known: true}
			if missing {
				b = envBinding{value: val, code: ScratchSkipUnresolved}
			}
			set(e.Name, b)
		case v.ConfigMapKeyRef != nil:
			optional := v.ConfigMapKeyRef.Optional != nil && *v.ConfigMapKeyRef.Optional
			cm, err := configMap(v.ConfigMapKeyRef.Name)
			switch {
			case err == nil:
				if val, ok := cm.Data[v.ConfigMapKeyRef.Key]; ok {
					set(e.Name, envBinding{value: val, known: true})
				} else if !optional {
					set(e.Name, envBinding{code: ScratchSkipUnresolved})
				}
			case apierrors.IsNotFound(err) && optional:
			default:
				set(e.Name, envBinding{code: ScratchSkipUnresolved})
			}
		case v.SecretKeyRef != nil:
			b := envBinding{code: ScratchSkipSecret}
			if v.SecretKeyRef.Optional != nil && *v.SecretKeyRef.Optional {
				b.fallback = eff[e.Name].pathValue()
			}
			set(e.Name, b)
		default:
			set(e.Name, envBinding{code: ScratchSkipUnresolved})
		}
	}

	return eff, mayBind
}
