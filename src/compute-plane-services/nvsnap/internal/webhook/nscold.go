// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

// The cold namespace cachedir (FallbackNSCold). A GPU pod that namespace
// capture admits cold due to a record or incomplete driver reports gets
// its own compile-cache volume at a path only nvsnap uses, the four
// compile-cache variables pointing into it, and, when its rank has a
// capture and the identity its engine runs as is known, a seed from that
// capture. Anything in the way, or anything unknown, leaves the pod as it
// would be without this: it starts cold, never broken.
//
// Invariants (docs/design/V2-CACHEDIR-FALLBACK.md, cold namespace
// cachedir):
//   - I2: admission adds one emptyDir volume, one mount of it in the GPU
//     container at NSColdRoot, and only the names of NSColdEnv the
//     container does not set itself; a pod with any mount at, under or
//     above NSColdRoot, or the volume name taken, is left plain.
//   - I1: the seed is given the target identity (nscoldTarget) and copies
//     only what that identity could read in the source pod.
//   - I3: a capture is named by its content (NSColdCaptureID), so a name
//     the seed waits for is one content forever.

import (
	"context"
	"path"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/fsaccess"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
)

const (
	// NSColdRoot is where a cold namespace pod's compile caches live: a
	// path only nvsnap uses.
	NSColdRoot = "/nvsnap-compile-cache"
	// NSColdVolumeName is the emptyDir mounted there.
	NSColdVolumeName = "nvsnap-ns-cold"
	// NSColdCapturePrefix starts every cold namespace capture's name:
	// cachedir-ns-<key>-<rank>-<generation>. A v1 capture never has it.
	NSColdCapturePrefix = FallbackCapturePrefix + "ns-"
	// nsColdSeedBase and nsColdSeedRate bound the wait of a cold
	// namespace pod's seed by its capture's bytes (nsColdSeedDeadline):
	// the base, plus the bytes at the rate in bytes per second. The rate
	// is a placeholder until the gate measures the fetch rate.
	nsColdSeedBase = 60
	nsColdSeedRate = 100 << 20
)

// NSColdEnv are the only names a cold namespace pod is given, each at its
// subtree of NSColdRoot (NSColdSubtrees). A name is allowed only when it
// is a pure compile cache: its value can change how long the engine takes
// to start, never what it loads or where it finds its model, data, home
// or credentials. The webhook cannot see the image's ENV, so a moved HOME,
// HF_HOME or model path would hide what an offline image depends on; those
// are never set.
var NSColdEnv = []struct{ Name, Subtree string }{
	{"TORCHINDUCTOR_CACHE_DIR", "cache/torchinductor"},
	{"TRITON_CACHE_DIR", "cache/.triton/cache"},
	{"VLLM_CACHE_ROOT", "cache/.cache/vllm"},
	{"CUDA_CACHE_PATH", "cache/.nv/ComputeCache"},
}

// NSColdSubtrees are the subtrees of the volume a capture holds, relative
// to its root: those NSColdEnv points at, and nothing else.
func NSColdSubtrees() []string {
	out := make([]string, len(NSColdEnv))
	for i, e := range NSColdEnv {
		out[i] = e.Subtree
	}
	return out
}

// NSColdCaptureID is the name of the cold namespace capture of rank
// ordinal of configuration key whose manifest hashes to gen.
func NSColdCaptureID(key string, ordinal int, gen string) string {
	return NSColdCapturePrefix + key + "-" + strconv.Itoa(ordinal) + "-" + gen
}

// ParseNSColdCaptureID splits a cold namespace capture's name; ok is
// false for any other name.
func ParseNSColdCaptureID(id string) (key string, ordinal int, gen string, ok bool) {
	rest, found := strings.CutPrefix(id, NSColdCapturePrefix)
	if !found || strings.ContainsAny(id, "/\x00") {
		return "", 0, "", false
	}
	i := strings.LastIndexByte(rest, '-')
	if i <= 0 {
		return "", 0, "", false
	}
	rest, gen = rest[:i], rest[i+1:]
	j := strings.LastIndexByte(rest, '-')
	if j <= 0 {
		return "", 0, "", false
	}
	n, err := strconv.Atoi(rest[j+1:])
	if err != nil || n < 0 || strconv.Itoa(n) != rest[j+1:] || !validGen(gen) {
		return "", 0, "", false
	}
	return rest[:j], n, gen, true
}

// validGen reports a generation: 32 lowercase hex digits.
func validGen(gen string) bool {
	if len(gen) != 32 {
		return false
	}
	for _, c := range gen {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// NSColdSpec is what a pod's spec says of the identity its GPU container
// runs as, and the image it runs.
type NSColdSpec struct {
	RunAsUser          *int64   `json:"runAsUser,omitempty"`
	RunAsGroup         *int64   `json:"runAsGroup,omitempty"`
	FSGroup            *int64   `json:"fsGroup,omitempty"`
	SupplementalGroups []int64  `json:"supplementalGroups,omitempty"`
	CapAdd             []string `json:"capAdd,omitempty"`
	CapDrop            []string `json:"capDrop,omitempty"`
	HostUsers          *bool    `json:"hostUsers,omitempty"`
	// Privileged is the container's securityContext.privileged: a
	// privileged container holds every capability whatever it drops.
	Privileged *bool `json:"privileged,omitempty"`
	// SupplementalGroupsPolicy is the pod's: Strict leaves out the
	// groups the image's /etc/group gives, Merge (the default) keeps them.
	SupplementalGroupsPolicy string `json:"supplementalGroupsPolicy,omitempty"`
	Image                    string `json:"image"`
}

// NSColdSpecOf is the identity spec of container ci of pod: the
// container's security context over the pod's.
func NSColdSpecOf(pod *corev1.Pod, ci int) NSColdSpec {
	var s NSColdSpec
	if ci < 0 || ci >= len(pod.Spec.Containers) {
		return s
	}
	c := pod.Spec.Containers[ci]
	s.Image = c.Image
	s.HostUsers = pod.Spec.HostUsers
	if psc := pod.Spec.SecurityContext; psc != nil {
		s.RunAsUser, s.RunAsGroup, s.FSGroup = psc.RunAsUser, psc.RunAsGroup, psc.FSGroup
		s.SupplementalGroups = slices.Clone(psc.SupplementalGroups)
		slices.Sort(s.SupplementalGroups)
		if psc.SupplementalGroupsPolicy != nil {
			s.SupplementalGroupsPolicy = string(*psc.SupplementalGroupsPolicy)
		}
	}
	if csc := c.SecurityContext; csc != nil {
		if csc.RunAsUser != nil {
			s.RunAsUser = csc.RunAsUser
		}
		if csc.RunAsGroup != nil {
			s.RunAsGroup = csc.RunAsGroup
		}
		s.Privileged = csc.Privileged
		if caps := csc.Capabilities; caps != nil {
			for _, c := range caps.Add {
				s.CapAdd = append(s.CapAdd, strings.ToUpper(string(c)))
			}
			for _, c := range caps.Drop {
				s.CapDrop = append(s.CapDrop, strings.ToUpper(string(c)))
			}
			slices.Sort(s.CapAdd)
			slices.Sort(s.CapDrop)
		}
	}
	return s
}

// NSColdEngine is the identity the source engine was seen running as: its
// fsuid, fsgid, groups, and whether it reads past permissions.
type NSColdEngine struct {
	UID        int   `json:"uid"`
	GID        int   `json:"gid"`
	Groups     []int `json:"groups,omitempty"`
	Privileged bool  `json:"privileged,omitempty"`
}

// NSColdSource is what a capture records of its source: the spec and the
// identity its engine ran as.
type NSColdSource struct {
	Spec   NSColdSpec   `json:"spec"`
	Engine NSColdEngine `json:"engine"`
}

// CachedirSeed is a cold namespace pod's capture (Mutator.CachedirSeed):
// its name, the bytes it recorded and its source; a zero value for none.
type CachedirSeed struct {
	Capture string
	Bytes   int64
	Source  *NSColdSource
}

// NSColdSeed is what a cold namespace pod's seed is given: the capture's
// bytes, the identity its engine runs as (the target), and the group the
// copy belongs to.
type NSColdSeed struct {
	Bytes  int64
	Target fsaccess.Principal
	GID    int
}

// dropsDAC reports a capability set that takes reading past permissions
// away from root.
func dropsDAC(drop []string) bool {
	for _, c := range drop {
		switch strings.TrimPrefix(c, "CAP_") {
		case "ALL", "DAC_OVERRIDE", "DAC_READ_SEARCH":
			return true
		}
	}
	return false
}

// unsharedUsers reports a pod in its own user namespace: its uids are not
// the node's, so who reads what cannot be judged.
func unsharedUsers(s NSColdSpec) bool { return s.HostUsers != nil && !*s.HostUsers }

// digestPinned reports an image named by its digest.
func digestPinned(image string) bool { return strings.Contains(image, "@sha256:") }

// nscoldTarget is the identity a pod of spec tgt runs its engine as, given
// the capture's source; ok is false when it cannot be known, and the pod
// then gets no seed. Either:
//   - both specs state runAsUser and the source engine ran as its own
//     (no switch of user inside the container): the target's runAsUser;
//   - the specs are equal, image included, and the image is pinned by
//     digest: the same entrypoint runs as the same user, the source's.
//
// The copy's group is fsGroup when stated, else the target's primary
// group. Groups the image's /etc/group gives are not visible and left out:
// that only withholds files, never grants them.
func nscoldTarget(src NSColdSource, tgt NSColdSpec) (p fsaccess.Principal, gid int, ok bool) {
	if unsharedUsers(src.Spec) || unsharedUsers(tgt) {
		return p, 0, false
	}
	var groups []int
	switch {
	case tgt.RunAsUser != nil && src.Spec.RunAsUser != nil && int(*src.Spec.RunAsUser) == src.Engine.UID:
		p.UID = int(*tgt.RunAsUser)
		p.Privileged = p.UID == 0 && !dropsDAC(tgt.CapDrop)
		if tgt.RunAsGroup != nil {
			gid = int(*tgt.RunAsGroup)
			groups = append(groups, gid)
		}
	case digestPinned(tgt.Image) && reflect.DeepEqual(src.Spec, tgt):
		p.UID, p.Privileged, gid = src.Engine.UID, src.Engine.Privileged, src.Engine.GID
		groups = append(groups, src.Engine.GID)
		groups = append(groups, src.Engine.Groups...)
	default:
		return p, 0, false
	}
	if tgt.FSGroup != nil {
		gid = int(*tgt.FSGroup)
		groups = append(groups, gid)
	}
	for _, g := range tgt.SupplementalGroups {
		groups = append(groups, int(g))
	}
	slices.Sort(groups)
	p.Groups = slices.Compact(groups)
	return p, gid, true
}

// nsColdFallback is the fallback of a cold namespace GPU pod with no v1
// reason: FallbackNSCold, seeded when its rank has a capture and its
// target identity is known. ok is false (the pod stays plain) without the
// callback or when the scope cannot be read.
func (m *Mutator) nsColdFallback(ctx context.Context, pod *corev1.Pod, uri string) (CRIUFallback, bool) {
	if m.CachedirSeed == nil {
		return CRIUFallback{}, false
	}
	seed, ok := m.CachedirSeed(ctx, pod.Namespace, uri, podOrdinal(pod))
	if !ok {
		return CRIUFallback{}, false
	}
	fb := CRIUFallback{Reason: FallbackNSCold}
	if _, _, _, valid := ParseNSColdCaptureID(seed.Capture); !valid || seed.Source == nil {
		return fb, true
	}
	target, gid, known := nscoldTarget(*seed.Source, NSColdSpecOf(pod, gpuContainerIndex(pod, m.MainContainer)))
	if !known {
		m.logger().WithField("pod", pod.Namespace+"/"+pod.Name).
			Info("CRIU fallback: the cold namespace pod's engine identity cannot be known; it gets the cachedir unseeded")
		metrics.CountNSColdSeedSkip("target-unknown")
		return fb, true
	}
	fb.Capture, fb.NSCold = seed.Capture, &NSColdSeed{Bytes: seed.Bytes, Target: target, GID: gid}
	return fb, true
}

// mountsOverlap reports whether one path is the other or lies under it.
func mountsOverlap(a, b string) bool {
	a, b = filepath.Clean(a), filepath.Clean(b)
	return a == b || a == "/" || b == "/" || strings.HasPrefix(a, b+"/") || strings.HasPrefix(b, a+"/")
}

// nsColdInTheWay reports a pod that already has a volume of a name the
// cold namespace cachedir adds, or the seed's init, or any container (init
// and ephemeral included) mounting a path at, under or above NSColdRoot.
func nsColdInTheWay(pod *corev1.Pod) bool {
	for _, v := range []string{NSColdVolumeName, fallbackCaptureVolume, fallbackReadyVolume} {
		if podHasVolume(pod, v) {
			return true
		}
	}
	for _, c := range pod.Spec.InitContainers {
		if c.Name == fallbackSeedInit {
			return true
		}
	}
	related := func(ms []corev1.VolumeMount) bool {
		for _, vm := range ms {
			if mountsOverlap(vm.MountPath, NSColdRoot) {
				return true
			}
		}
		return false
	}
	for _, c := range pod.Spec.InitContainers {
		if related(c.VolumeMounts) {
			return true
		}
	}
	for _, c := range pod.Spec.Containers {
		if related(c.VolumeMounts) {
			return true
		}
	}
	for _, c := range pod.Spec.EphemeralContainers {
		if related(c.VolumeMounts) {
			return true
		}
	}
	return false
}

// nsColdPatches decorates a cold namespace GPU pod (I2) and, when fb
// carries a seed, adds it; nil (the pod admitted plain) when anything is
// in the way.
func (m *Mutator) nsColdPatches(pod *corev1.Pod, fb CRIUFallback) []PatchOp {
	ci := gpuContainerIndex(pod, m.MainContainer)
	if ci < 0 || ci >= len(pod.Spec.Containers) || nsColdInTheWay(pod) {
		return nil
	}
	main := pod.Spec.Containers[ci]
	patches := []PatchOp{{Op: "add", Path: "/spec/volumes/-", Value: corev1.Volume{
		Name: NSColdVolumeName, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}}
	if pod.Spec.Volumes == nil {
		patches = append([]PatchOp{{Op: "add", Path: "/spec/volumes", Value: []any{}}}, patches...)
	}
	if main.VolumeMounts == nil {
		patches = append(patches, PatchOp{Op: "add", Path: "/spec/containers/" + strconv.Itoa(ci) + "/volumeMounts", Value: []any{}})
	}
	patches = append(patches, PatchOp{Op: "add", Path: "/spec/containers/" + strconv.Itoa(ci) + "/volumeMounts/-",
		Value: corev1.VolumeMount{Name: NSColdVolumeName, MountPath: NSColdRoot}})
	if main.Env == nil {
		patches = append(patches, PatchOp{Op: "add", Path: "/spec/containers/" + strconv.Itoa(ci) + "/env", Value: []any{}})
	}
	for _, e := range NSColdEnv {
		if !hasEnv(&main, e.Name) {
			patches = append(patches, appendEnv(ci, corev1.EnvVar{Name: e.Name, Value: path.Join(NSColdRoot, e.Subtree)}))
		}
	}
	mp := newMetaPatcher(pod)
	patches = append(patches, mp.annotation(CaptureMethodAnnotation, "cachedir")...)
	patches = append(patches, mp.annotation(FallbackReasonAnnotation, FallbackNSCold)...)
	_, _, gen, ok := ParseNSColdCaptureID(fb.Capture)
	if !ok || fb.NSCold == nil || m.CheckpointHostRoot == "" {
		return patches
	}
	patches = append(patches, mp.annotation(FallbackCaptureAnnotation, fb.Capture)...)
	orCreate := corev1.HostPathDirectoryOrCreate
	for _, v := range []corev1.Volume{
		{Name: fallbackCaptureVolume, VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{
			Path: path.Join(m.CheckpointHostRoot, fb.Capture), Type: &orCreate}}},
		{Name: fallbackReadyVolume, VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{
			Path: path.Join(m.CheckpointHostRoot, FallbackReadySubdir, fb.Capture), Type: &orCreate}}},
	} {
		patches = append(patches, PatchOp{Op: "add", Path: "/spec/volumes/-", Value: v})
	}
	// Root reads the capture and gives each copy to the target identity,
	// only what that identity could read in the source pod (--strict).
	seed := seedStep(fallbackSeedInit, &main, volumeAt{Volume: fallbackCaptureVolume, Path: fallbackCaptureMount}, FallbackCaptureTree,
		volumeAt{Volume: NSColdVolumeName, Path: NSColdRoot}, "", "cold namespace cache "+fb.Capture, rootPosture, false)
	t := fb.NSCold.Target
	groups := make([]string, len(t.Groups))
	for i, g := range t.Groups {
		groups[i] = strconv.Itoa(g)
	}
	seed.Command = append(seed.Command, "--marker", path.Join(fallbackReadyMount, FallbackReadyFile),
		"--deadline", strconv.Itoa(nsColdSeedDeadline(fb.NSCold.Bytes)), "--links", path.Join(fallbackCaptureMount, FallbackManifestFile),
		"--strict", "--gen", gen, "--uid", strconv.Itoa(t.UID), "--gid", strconv.Itoa(fb.NSCold.GID), "--groups", strings.Join(groups, ","))
	if t.Privileged {
		seed.Command = append(seed.Command, "--privileged")
	}
	seed.VolumeMounts = append(seed.VolumeMounts, corev1.VolumeMount{Name: fallbackReadyVolume, MountPath: fallbackReadyMount, ReadOnly: true})
	return m.withHelperVolume(pod, appendInits(pod, patches, seed))
}

// nsColdSeedDeadline is the seed wait of a cold namespace pod whose
// capture recorded bytes, in seconds: nsColdSeedBase plus the bytes at
// nsColdSeedRate, at most fallbackSeedDeadline. Past it the engine starts
// compiling, as a v1 pod does past its 900 s.
func nsColdSeedDeadline(bytes int64) int {
	if bytes <= 0 {
		return nsColdSeedBase
	}
	if bytes/nsColdSeedRate >= fallbackSeedDeadline-nsColdSeedBase {
		return fallbackSeedDeadline
	}
	return nsColdSeedBase + int(bytes/nsColdSeedRate)
}
