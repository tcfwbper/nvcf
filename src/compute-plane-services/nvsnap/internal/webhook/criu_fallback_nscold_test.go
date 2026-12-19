// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"encoding/json"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// seedCall is one call of Mutator.CachedirSeed.
type seedCall struct {
	ns, uri string
	ordinal int
}

// withSeed gives b's webhook a cachedir seed callback that answers with
// the capture of the asked rank of configuration "k", of bytes, whose
// engine ran as uid 1000 by its stated runAsUser; or ok false. It returns
// the calls made. A pod is seeded from it only when it states its own
// runAsUser (asUser).
func withSeed(b *nsBed, bytes int64, capture, ok bool) *[]seedCall {
	var calls []seedCall
	b.m.CachedirSeed = func(_ context.Context, ns, uri string, ordinal int) (CachedirSeed, bool) {
		calls = append(calls, seedCall{ns, uri, ordinal})
		if !capture {
			return CachedirSeed{}, ok
		}
		return CachedirSeed{Capture: NSColdCaptureID("k", ordinal, testSeedGen), Bytes: bytes, Source: &NSColdSource{
			Spec: NSColdSpec{RunAsUser: ptrTo(int64(1000)), Image: "registry.example/engine:1"}, Engine: NSColdEngine{UID: 1000, GID: 1000}}}, ok
	}
	return &calls
}

// testSeedGen is the generation withSeed's captures are named by.
const testSeedGen = "0123456789abcdef0123456789abcdef"

func ptrTo[T any](v T) *T { return &v }

// asUser states that p's containers run as uid 1001, group 2000.
func asUser(p *corev1.Pod) *corev1.Pod {
	p.Spec.SecurityContext = &corev1.PodSecurityContext{RunAsUser: ptrTo(int64(1001)), RunAsGroup: ptrTo(int64(2000))}
	return p
}

const testTriton = NSColdRoot + "/cache/.triton/cache"

// nsColdCases are the ways a member of a namespace whose function
// version has a record starts cold.
var nsColdCases = map[string]func(b *nsBed, rec *nscapture.Record){
	"refused": func(_ *nsBed, rec *nscapture.Record) { rec.Refused = "transport" },
	"blocked": func(b *nsBed, rec *nscapture.Record) { b.blocked = rec.Checkpoints[1] },
	"admit-cold (scale mismatch)": func(b *nsBed, _ *nscapture.Record) {
		b.scale["worker"] = 3
	},
}

// coldCaseBed is nsColdBed with the record set up for one cold case.
func coldCaseBed(t *testing.T, set func(b *nsBed, rec *nscapture.Record)) *nsBed {
	t.Helper()
	b := nsColdBed(t)
	for k := range b.records {
		rec := b.records[k]
		rec.Refused = ""
		set(b, &rec)
		b.records[k] = rec
	}
	return b
}

func hasLibrary(c corev1.Container) bool {
	return strings.Contains(fbEnv(c)["LD_PRELOAD"], GPUShareLibPath)
}

// R1, R2, R5: a GPU member admitted cold with a record found gets the
// cold namespace cachedir on its GPU container, the ns-cold stamp, and the
// seed for its own identity with a deadline scaled to the capture's bytes;
// it keeps the library and is not held. Every cold case.
func TestNSColdGPUPodGetsTheCachedir(t *testing.T) {
	const bytes = 3 << 30 // 60 s + 3 GiB at 100 MiB/s = 90 s
	for name, set := range nsColdCases {
		t.Run(name, func(t *testing.T) {
			b := coldCaseBed(t, set)
			calls := withSeed(b, bytes, true, true)
			before := admissions(t, metrics.AdmitFallback, FallbackNSCold)
			gpu := 0
			for _, p := range nsShapes[0].pods("sr-b", "2") {
				got := b.admit(t, asUser(p))
				if got.Annotations[CRIURestoreAnnotation] != "" {
					t.Fatalf("%s restored", p.Name)
				}
				if gpuRequest(p) == 0 {
					continue
				}
				gpu++
				id := NSColdCaptureID("k", podOrdinal(p), testSeedGen)
				a := got.Annotations
				if a[FallbackReasonAnnotation] != FallbackNSCold || a[CaptureMethodAnnotation] != "cachedir" || a[FallbackCaptureAnnotation] != id {
					t.Fatalf("%s: annotations %v", p.Name, a)
				}
				main := got.Spec.Containers[0]
				// Only the compile caches: never HOME or a model path.
				env := fbEnv(main)
				if env["TRITON_CACHE_DIR"] != testTriton || env["HOME"] != "" || env["HF_HOME"] != "" || env["NIM_CACHE_PATH"] != "" {
					t.Errorf("%s: env %v", p.Name, fbEnv(main))
				}
				if v := volumeNamed(got, NSColdVolumeName); v == nil || v.EmptyDir == nil {
					t.Errorf("%s: no cachedir emptyDir", p.Name)
				}
				seed := initNamed(got, fallbackSeedInit)
				if seed == nil {
					t.Fatalf("%s: no seed", p.Name)
				}
				cmd := strings.Join(seed.Command, " ") + " "
				for _, want := range []string{"--deadline 90 ", "--strict --gen " + testSeedGen + " --uid 1001 --gid 2000 --groups 2000 ",
					"--marker " + fallbackReadyMount + "/" + FallbackReadyFile + " ", "--to " + NSColdRoot + " "} {
					if !strings.Contains(cmd, want) {
						t.Errorf("%s: seed %q, want %q", p.Name, cmd, want)
					}
				}
				if strings.Contains(cmd, "--privileged") || strings.Contains(cmd, "--keep-owners") {
					t.Errorf("%s: seed %q", p.Name, cmd)
				}
				if !hasLibrary(main) {
					t.Errorf("%s: the gpushare library was dropped", p.Name)
				}
				if held(got) {
					t.Errorf("%s: held for a capture", p.Name)
				}
			}
			if len(*calls) != gpu || gpu == 0 {
				t.Fatalf("seed asked %d times for %d GPU pods", len(*calls), gpu)
			}
			for _, c := range *calls {
				if c.ns != "sr-b" || !strings.HasPrefix(c.uri, "cache://") {
					t.Errorf("seed asked for %+v", c)
				}
			}
			if got := admissions(t, metrics.AdmitFallback, FallbackNSCold) - before; got != float64(gpu) {
				t.Errorf("counted %v ns-cold admissions, want %d", got, gpu)
			}
		})
	}
	t.Run("offline model on a claim", checkOfflineModelFromPVC)
}

// R2: a CPU member of a cold namespace (etcd) is admitted exactly as
// without the callback, and the callback is never asked for it.
func TestNSColdCPUMemberUnchanged(t *testing.T) {
	etcd := func() *corev1.Pod { return nsShapes[0].pods("sr-b", "2")[2] }
	if gpuRequest(etcd()) != 0 {
		t.Fatal("the shape's etcd has GPUs")
	}
	plain := nsColdBed(t)
	want, err := plain.m.Mutate(context.Background(), etcd())
	if err != nil {
		t.Fatal(err)
	}
	b := nsColdBed(t)
	calls := withSeed(b, 1<<20, true, true)
	got, err := b.m.Mutate(context.Background(), etcd())
	if err != nil {
		t.Fatal(err)
	}
	wb, _ := json.Marshal(want)
	gb, _ := json.Marshal(got)
	if !slices.Equal(wb, gb) {
		t.Errorf("the CPU member's admission changed\n got: %s\nwant: %s", gb, wb)
	}
	if len(*calls) != 0 {
		t.Errorf("the seed was asked for a CPU member: %+v", *calls)
	}
}

// R2: without the callback a cold GPU member stays plain.
func TestNSColdNilCallbackStaysPlain(t *testing.T) {
	b := nsColdBed(t)
	got := b.admit(t, nsShapes[0].pods("sr-b", "2")[0])
	if got.Annotations[FallbackReasonAnnotation] != "" || volumeNamed(got, NSColdVolumeName) != nil {
		t.Fatalf("decorated without a callback: %v", got.Annotations)
	}
}

// R1: a placeholder and a held member (no record) are never stamped, and
// the callback is never asked for them.
func TestNSColdNotForPlaceholdersOrHeldPods(t *testing.T) {
	b := newNSBed(t)
	b.labels["sr-b"] = nsFnLabels
	rec := recordOf(t, nsShapes[0], "sr-src", b.scale)
	b.records[rec.Key] = rec
	b.m.CRIUCapture, b.m.CacheDir, b.m.GPUShareByDefault = true, "/opt/nvsnap", true
	b.m.CRIUFallback = func(context.Context, string, string, int, string) (CRIUFallback, bool) { return CRIUFallback{}, false }
	calls := withSeed(b, 1<<20, true, true)
	for _, p := range nsShapes[0].pods("sr-b", "2") {
		got := b.admit(t, p)
		if got.Annotations[CRIURestoreAnnotation] == "" {
			t.Fatalf("%s is not a placeholder", p.Name)
		}
		if got.Annotations[FallbackReasonAnnotation] != "" || volumeNamed(got, NSColdVolumeName) != nil || initNamed(got, fallbackSeedInit) != nil {
			t.Fatalf("placeholder %s carries a cachedir: %v", p.Name, got.Annotations)
		}
	}
	// Held: no record of the function version yet.
	h := newNSBed(t)
	h.labels["sr-c"] = nsFnLabels
	h.m.CRIUCapture, h.m.CacheDir, h.m.GPUShareByDefault = true, "/opt/nvsnap", true
	h.m.CRIUFallback = b.m.CRIUFallback
	hcalls := withSeed(h, 1<<20, true, true)
	plain := newNSBed(t)
	plain.labels["sr-c"] = nsFnLabels
	plain.m.CRIUCapture, plain.m.CacheDir, plain.m.GPUShareByDefault = true, "/opt/nvsnap", true
	plain.m.CRIUFallback = b.m.CRIUFallback
	plain.m.NamespaceCapture.Now = func() time.Time { return time.Unix(1e9, 0) }
	h.m.NamespaceCapture.Now = plain.m.NamespaceCapture.Now
	for _, p := range nsShapes[0].pods("sr-c", "2") {
		want, err := plain.m.Mutate(context.Background(), p.DeepCopy())
		if err != nil {
			t.Fatal(err)
		}
		got, err := h.m.Mutate(context.Background(), p.DeepCopy())
		if err != nil {
			t.Fatal(err)
		}
		// Review finding 15: a held pod's admission is byte-identical.
		wb, _ := json.Marshal(want)
		gb, _ := json.Marshal(got)
		if !slices.Equal(wb, gb) {
			t.Fatalf("held pod %s: the admission changed\n got: %s\nwant: %s", p.Name, gb, wb)
		}
		if strings.Contains(string(gb), FallbackReasonAnnotation) {
			t.Fatalf("held pod %s stamped", p.Name)
		}
	}
	if len(*calls)+len(*hcalls) != 0 {
		t.Fatalf("the seed was asked: %+v %+v", *calls, *hcalls)
	}
}

// R2: a v1 reason decides first; gpushare-failed still withholds the
// library, and the seed is not asked.
func TestNSColdV1ReasonWins(t *testing.T) {
	b := nsColdBed(t)
	calls := withSeed(b, 1<<20, true, true)
	b.m.CRIUFallback = func(context.Context, string, string, int, string) (CRIUFallback, bool) {
		return CRIUFallback{Reason: FallbackGPUShareFailed}, true
	}
	got := b.admit(t, nsShapes[0].pods("sr-b", "2")[0])
	if got.Annotations[FallbackReasonAnnotation] != FallbackGPUShareFailed {
		t.Fatalf("annotations %v", got.Annotations)
	}
	if hasLibrary(got.Spec.Containers[0]) {
		t.Error("gpushare-failed kept the library")
	}
	if len(*calls) != 0 {
		t.Errorf("the seed was asked: %+v", *calls)
	}
}

// R2: a scope the agent cannot read leaves the pod plain; a record it
// cannot read stamps the pod with no seed.
func TestNSColdReadErrors(t *testing.T) {
	b := nsColdBed(t)
	withSeed(b, 0, false, false)
	got := b.admit(t, nsShapes[0].pods("sr-b", "2")[0])
	if got.Annotations[FallbackReasonAnnotation] != "" || volumeNamed(got, NSColdVolumeName) != nil {
		t.Fatalf("scope unreadable, yet decorated: %v", got.Annotations)
	}
	b = nsColdBed(t)
	withSeed(b, 0, false, true)
	got = b.admit(t, asUser(nsShapes[0].pods("sr-b", "2")[0]))
	if got.Annotations[FallbackReasonAnnotation] != FallbackNSCold || volumeNamed(got, NSColdVolumeName) == nil {
		t.Fatalf("record unreadable: want stamped with the cachedir: %v", got.Annotations)
	}
	if got.Annotations[FallbackCaptureAnnotation] != "" || initNamed(got, fallbackSeedInit) != nil {
		t.Fatalf("record unreadable: seeded anyway: %v", got.Annotations)
	}
}

// R2 (review 4 P2-7): the template goes on the GPU container, not on
// container 0, and the seed runs in the GPU container's image.
func TestNSColdTargetsTheGPUContainer(t *testing.T) {
	b := nsColdBed(t)
	withSeed(b, 1<<20, true, true)
	p := asUser(nsShapes[0].pods("sr-b", "2")[0])
	p.Spec.Containers = append([]corev1.Container{{Name: "proxy", Image: "registry.example/proxy:1",
		Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{"cpu": resource.MustParse("1")}}}}, p.Spec.Containers...)
	got := b.admit(t, p)
	if got.Annotations[FallbackReasonAnnotation] != FallbackNSCold {
		t.Fatalf("annotations %v", got.Annotations)
	}
	if env := fbEnv(got.Spec.Containers[0]); env["TRITON_CACHE_DIR"] != "" {
		t.Errorf("the sidecar got the template: %v", env)
	}
	gpu := got.Spec.Containers[1]
	if fbEnv(gpu)["TRITON_CACHE_DIR"] != testTriton {
		t.Errorf("the GPU container lacks the template: %v", fbEnv(gpu))
	}
	mounted := false
	for _, vm := range gpu.VolumeMounts {
		mounted = mounted || (vm.Name == NSColdVolumeName && vm.MountPath == NSColdRoot)
	}
	if !mounted {
		t.Errorf("the GPU container does not mount the cachedir: %v", gpu.VolumeMounts)
	}
	if seed := initNamed(got, fallbackSeedInit); seed == nil || seed.Image != gpu.Image {
		t.Errorf("seed %+v, want the GPU container's image", seed)
	}
}

// R5: the seed waits 60 s plus the bytes at 100 MiB/s, at most 900 s.
func TestNSColdSeedDeadline(t *testing.T) {
	for _, tc := range []struct {
		bytes int64
		want  int
	}{{0, 60}, {-1, 60}, {100 << 20, 61}, {3 << 30, 90}, {840 * (100 << 20), 900}, {1 << 40, 900}} {
		if got := nsColdSeedDeadline(tc.bytes); got != tc.want {
			t.Errorf("%d bytes: %d s, want %d", tc.bytes, got, tc.want)
		}
	}
	if strconv.Itoa(fallbackSeedDeadline) != "900" {
		t.Error("the v1 deadline moved")
	}
}

// I1: the target identity is known only from what the specs state.
// Matching image strings are not enough: the image must be pinned by
// digest, or both sides must state runAsUser (and the source engine ran
// as its own). Otherwise the pod is not seeded.
func TestNSColdTargetIdentity(t *testing.T) {
	const pinned = "registry.example/engine@sha256:0123"
	engine := NSColdEngine{UID: 1000, GID: 1000, Groups: []int{44}}
	for name, c := range map[string]struct {
		src     NSColdSource
		tgt     NSColdSpec
		ok      bool
		uid     int
		gid     int
		groups  []int
		privile bool
	}{
		"both state runAsUser": {src: NSColdSource{Spec: NSColdSpec{RunAsUser: ptrTo(int64(1000)), Image: "e:1"}, Engine: engine},
			tgt: NSColdSpec{RunAsUser: ptrTo(int64(1001)), RunAsGroup: ptrTo(int64(2000)), Image: "e:2"}, ok: true, uid: 1001, gid: 2000, groups: []int{2000}},
		"fsGroup and supplemental groups": {src: NSColdSource{Spec: NSColdSpec{RunAsUser: ptrTo(int64(1000))}, Engine: engine},
			tgt: NSColdSpec{RunAsUser: ptrTo(int64(1001)), FSGroup: ptrTo(int64(3000)), SupplementalGroups: []int64{5, 7}}, ok: true, uid: 1001, gid: 3000, groups: []int{5, 7, 3000}},
		"the source engine switched user": {src: NSColdSource{Spec: NSColdSpec{RunAsUser: ptrTo(int64(0))}, Engine: engine},
			tgt: NSColdSpec{RunAsUser: ptrTo(int64(0))}},
		"only the target states runAsUser": {src: NSColdSource{Spec: NSColdSpec{Image: "e:1"}, Engine: engine},
			tgt: NSColdSpec{RunAsUser: ptrTo(int64(1000)), Image: "e:1"}},
		"same spec, tag image": {src: NSColdSource{Spec: NSColdSpec{Image: "e:1"}, Engine: engine}, tgt: NSColdSpec{Image: "e:1"}},
		"same spec, digest image": {src: NSColdSource{Spec: NSColdSpec{Image: pinned}, Engine: engine}, tgt: NSColdSpec{Image: pinned},
			ok: true, uid: 1000, gid: 1000, groups: []int{44, 1000}},
		"digest image, other capabilities": {src: NSColdSource{Spec: NSColdSpec{Image: pinned}, Engine: engine},
			tgt: NSColdSpec{Image: pinned, CapDrop: []string{"ALL"}}},
		"digest image, privileged engine": {src: NSColdSource{Spec: NSColdSpec{Image: pinned}, Engine: NSColdEngine{Privileged: true}},
			tgt: NSColdSpec{Image: pinned}, ok: true, groups: []int{0}, privile: true},
		"target in its own user namespace": {src: NSColdSource{Spec: NSColdSpec{RunAsUser: ptrTo(int64(1000))}, Engine: engine},
			tgt: NSColdSpec{RunAsUser: ptrTo(int64(1000)), HostUsers: ptrTo(false)}},
		"source in its own user namespace": {src: NSColdSource{Spec: NSColdSpec{RunAsUser: ptrTo(int64(1000)), HostUsers: ptrTo(false)}, Engine: engine},
			tgt: NSColdSpec{RunAsUser: ptrTo(int64(1000))}},
		"root target": {src: NSColdSource{Spec: NSColdSpec{RunAsUser: ptrTo(int64(1000))}, Engine: engine},
			tgt: NSColdSpec{RunAsUser: ptrTo(int64(0))}, ok: true, privile: true},
		"root target without DAC": {src: NSColdSource{Spec: NSColdSpec{RunAsUser: ptrTo(int64(1000))}, Engine: engine},
			tgt: NSColdSpec{RunAsUser: ptrTo(int64(0)), CapDrop: []string{"DAC_OVERRIDE"}}, ok: true},
	} {
		p, gid, ok := nscoldTarget(c.src, c.tgt)
		if ok != c.ok {
			t.Errorf("%s: ok %v, want %v", name, ok, c.ok)
			continue
		}
		if ok && (p.UID != c.uid || gid != c.gid || p.Privileged != c.privile || !slices.Equal(p.Groups, c.groups)) {
			t.Errorf("%s: %+v gid %d, want uid %d gid %d groups %v privileged %v", name, p, gid, c.uid, c.gid, c.groups, c.privile)
		}
	}
}

// A pod whose identity cannot be known gets the cachedir, unseeded: it
// starts cold.
func TestNSColdUnknownIdentityStartsCold(t *testing.T) {
	b := nsColdBed(t)
	withSeed(b, 1<<20, true, true)
	skips := seedSkips(t)
	got := b.admit(t, nsShapes[0].pods("sr-b", "2")[0]) // no runAsUser
	if d := seedSkips(t) - skips; d != 1 {
		t.Errorf("counted %v target-unknown skips, want 1", d)
	}
	if got.Annotations[FallbackReasonAnnotation] != FallbackNSCold || volumeNamed(got, NSColdVolumeName) == nil {
		t.Fatalf("not decorated: %v", got.Annotations)
	}
	if initNamed(got, fallbackSeedInit) != nil || got.Annotations[FallbackCaptureAnnotation] != "" || volumeNamed(got, fallbackCaptureVolume) != nil {
		t.Errorf("seeded with an unknown identity: %v", got.Annotations)
	}
}

// A capture that is not a cold namespace capture's name (a v1 name, a
// generation that is not one) is never seeded.
func TestNSColdSeedsOnlyContentNamedCaptures(t *testing.T) {
	for _, id := range []string{FallbackCaptureID("k", 0), NSColdCapturePrefix + "k-0-../x", NSColdCaptureID("k", 0, "0123")} {
		b := nsColdBed(t)
		b.m.CachedirSeed = func(context.Context, string, string, int) (CachedirSeed, bool) {
			return CachedirSeed{Capture: id, Bytes: 1, Source: &NSColdSource{Spec: NSColdSpec{RunAsUser: ptrTo(int64(1000))}, Engine: NSColdEngine{UID: 1000}}}, true
		}
		got := b.admit(t, asUser(nsShapes[0].pods("sr-b", "2")[0]))
		if initNamed(got, fallbackSeedInit) != nil || got.Annotations[FallbackCaptureAnnotation] != "" {
			t.Errorf("%s: seeded: %v", id, got.Annotations)
		}
	}
}

// A name the cachedir adds already in the pod: admitted plain, never a
// second volume or init of the name (the API server would refuse the pod).
func TestNSColdNamesInTheWay(t *testing.T) {
	for _, name := range []string{NSColdVolumeName, fallbackCaptureVolume, fallbackReadyVolume, fallbackSeedInit} {
		b := nsColdBed(t)
		withSeed(b, 1<<20, true, true)
		p := asUser(nsShapes[0].pods("sr-b", "2")[0])
		if name == fallbackSeedInit {
			p.Spec.InitContainers = append(p.Spec.InitContainers, corev1.Container{Name: name, Image: "registry.example/init:1"})
		} else {
			p.Spec.Volumes = append(p.Spec.Volumes, corev1.Volume{Name: name, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
		}
		got := b.admit(t, p)
		seen := map[string]int{}
		for _, v := range got.Spec.Volumes {
			seen[v.Name]++
		}
		for _, c := range got.Spec.InitContainers {
			seen[c.Name]++
		}
		if seen[name] != 1 || got.Annotations[FallbackReasonAnnotation] != "" {
			t.Errorf("%s: %d of the name, annotations %v", name, seen[name], got.Annotations)
		}
	}
}

// seedSkips is the count of cold namespace pods left unseeded because
// their identity could not be known.
func seedSkips(t *testing.T) float64 {
	t.Helper()
	reg := prometheus.NewRegistry()
	reg.MustRegister(metrics.NSColdSeedSkips)
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatal(err)
	}
	for _, mf := range mfs {
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "reason" && l.GetValue() == "target-unknown" {
					return m.GetCounter().GetValue()
				}
			}
		}
	}
	return 0
}

// Missing driver reports must not redirect a model bundled in the image
// or put the engine's compile cache on an injected sidecar.
func TestNSColdIncompleteDriverView(t *testing.T) {
	b := nsColdBed(t)
	clear(b.records)
	b.m.NamespaceCapture.HoldGate = func(context.Context) string { return "peer not reported" }
	withSeed(b, 1<<20, true, true)
	p := asUser(nsShapes[0].pods("sr-b", "2")[0])
	p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env,
		corev1.EnvVar{Name: "HF_HOME", Value: "/bundled/model"}, corev1.EnvVar{Name: "HF_HUB_OFFLINE", Value: "1"})
	p.Spec.Containers = append([]corev1.Container{{Name: "proxy", Image: "registry.example/proxy:1"}}, p.Spec.Containers...)
	got := b.admit(t, p)
	proxy, gpu := got.Spec.Containers[0], got.Spec.Containers[1]
	if got.Annotations[FallbackReasonAnnotation] != FallbackNSCold || got.Annotations[FallbackCaptureAnnotation] == "" ||
		fbEnv(proxy)["TRITON_CACHE_DIR"] != "" || fbEnv(gpu)["TRITON_CACHE_DIR"] != testTriton ||
		fbEnv(gpu)["HF_HOME"] != "/bundled/model" || fbEnv(gpu)["NIM_CACHE_PATH"] != "" || !hasLibrary(gpu) {
		t.Error("an incomplete view must preserve the offline model and give the GPU container the compile cache and library")
	}
}
