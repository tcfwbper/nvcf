// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Cold namespace cachedir (#4140 redesign): unit tests, and the reviewer
// scenarios of passes 9 to 13 kept as regression tests. The class tests
// are in criu_fallback_nscold_hostile_test.go.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8sruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/fsaccess"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// writeFiles writes files (path: body) under dir.
func writeFiles(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for p, body := range files {
		if err := os.MkdirAll(filepath.Join(dir, filepath.Dir(p)), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, p), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// fastCapture runs captures without the warm-up and settle waits, with the
// pods' emptyDirs under a temporary directory, a cap of maxBytes, and the
// engine running as the test's own identity.
func fastCapture(t *testing.T, maxBytes int64) string {
	t.Helper()
	pods := t.TempDir()
	w, s, r, m, id := cachedirWarmup, cachedirSettle, cachedirPodsRoot, nsColdMaxBytes, nsColdEngineIdentity
	t.Cleanup(func() {
		cachedirWarmup, cachedirSettle, cachedirPodsRoot, nsColdMaxBytes, nsColdEngineIdentity = w, s, r, m, id
	})
	me := self()
	cachedirWarmup, cachedirSettle, cachedirPodsRoot, nsColdMaxBytes = 0, 0, pods, maxBytes
	nsColdEngineIdentity = func(*Agent, context.Context, *corev1.Pod) (webhook.NSColdEngine, error) {
		return webhook.NSColdEngine{UID: me.uid, GID: os.Getgid(), Groups: me.gids}, nil
	}
	return pods
}

// stampedPod is a Ready rank 0 of cache://cfg stamped with reason, its
// cachedir emptyDir holding files.
func stampedPod(t *testing.T, pods, uid, reason string, files map[string]string) (pod *corev1.Pod, vol string) {
	t.Helper()
	pod = ready(enginePod(0))
	pod.UID = types.UID(uid)
	pod.Annotations[webhook.FallbackReasonAnnotation] = reason
	name := webhook.CacheDirVolumeName
	if reason == webhook.FallbackNSCold {
		name = webhook.NSColdVolumeName
	}
	pod.Spec.Volumes = []corev1.Volume{{Name: name, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}
	vol = filepath.Join(pods, uid, "volumes", "kubernetes.io~empty-dir", name)
	writeFiles(t, vol, files)
	return pod, vol
}

// helperBin is the real nvsnap-helper: the one bazel builds for the test
// (NVSNAP_HELPER_BIN), or one go builds.
func helperBin(t *testing.T) string {
	t.Helper()
	if p := os.Getenv("NVSNAP_HELPER_BIN"); p != "" {
		if abs, err := filepath.Abs(p); err == nil {
			if _, err := os.Stat(abs); err == nil { //nolint:gosec // path from the test env
				return abs
			}
		}
		if rf := os.Getenv("TEST_SRCDIR"); rf != "" {
			for _, base := range []string{filepath.Join(rf, os.Getenv("TEST_WORKSPACE")), filepath.Join(rf, "_main")} {
				if _, err := os.Stat(filepath.Join(base, p)); err == nil { //nolint:gosec // path from the test env
					return filepath.Join(base, p)
				}
			}
		}
		t.Fatalf("NVSNAP_HELPER_BIN=%s not found", p)
	}
	_, me, _, _ := runtime.Caller(0)
	pkg := filepath.Join(filepath.Dir(me), "..", "..", "cmd", "nvsnap-helper")
	bin := filepath.Join(t.TempDir(), "nvsnap-helper")
	cmd := exec.CommandContext(t.Context(), "go", "build", "-o", bin, ".") //nolint:gosec // builds the helper under test
	cmd.Dir = pkg
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build the seed helper: %v\n%s", err, out)
	}
	return bin
}

// captured captures pod's rank on a and returns what the record offers.
func captured(t *testing.T, a *Agent, pod *corev1.Pod) webhook.CachedirSeed {
	t.Helper()
	ctx := context.Background()
	if again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err != nil || again {
		t.Fatalf("capture: %v again %v", err, again)
	}
	s, ok := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0)
	if !ok {
		t.Fatal("scope unreadable")
	}
	return s
}

// treeOf is a capture's tree, files by body.
func treeOf(t *testing.T, a *Agent, id string) map[string]string {
	t.Helper()
	root := filepath.Join(a.config.CheckpointDir, id, webhook.FallbackCaptureTree)
	got := map[string]string{}
	_ = filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		rel, _ := filepath.Rel(root, p)
		b, _ := os.ReadFile(p) //nolint:gosec // the test's own tree
		got[filepath.ToSlash(rel)] = string(b)
		return nil
	})
	return got
}

// Ninth pass: credentials, the model and the Hugging Face cache under
// HOME never leave the pod; only the compile caches are captured.
func TestNSColdCaptureCarriesOnlyCompileCaches(t *testing.T) {
	a, _ := fallbackAgent(t)
	pods := fastCapture(t, 1<<20)
	pod, _ := stampedPod(t, pods, "uid-only", webhook.FallbackNSCold, map[string]string{
		"cache/torchinductor/a.py":                 "code",
		"cache/.triton/cache/k.so":                 "kernel",
		"cache/.cache/vllm/plan":                   "plan",
		"cache/.nv/ComputeCache/index":             "ptx",
		"cache/.netrc":                             "machine x login y password z",
		"cache/torchinductor/.netrc":               hostileNetrc,
		"cache/.triton/cache/.aws/sso/cache/login": hostileToken,
		"cache/.cache/huggingface/token":           "hf_token",
		"cache/.cache/huggingface/hub/m/weights":   "weights",
		"model/blobs/b1":                           "weights",
		"cache/.ssh/id_ed25519":                    "key",
	})
	pod.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{{Name: webhook.NSColdVolumeName, MountPath: webhook.NSColdRoot}}
	const login = "cache/torchinductor/.netrc"
	pod.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "NETRC", Value: webhook.NSColdRoot + "/" + login}}
	servePod(t, a, pod)
	s := captured(t, a, pod)
	if s.Capture == "" {
		t.Fatal("nothing captured")
	}
	if code, body := peerFileGet(a, s.Capture, webhook.FallbackCaptureTree+"/"+login); code == http.StatusOK || body == hostileNetrc {
		t.Errorf("peer served a login under a compile cache (HTTP %d)", code)
	}
	got := treeOf(t, a, s.Capture)
	want := map[string]string{"cache/torchinductor/a.py": "code", "cache/.triton/cache/k.so": "kernel", "cache/.cache/vllm/plan": "plan", "cache/.nv/ComputeCache/index": "ptx"}
	if len(got) != len(want) {
		t.Errorf("captured %v, want %v", got, want)
	}
	for p, b := range want {
		if got[p] != b {
			t.Errorf("%s = %q, want %q", p, got[p], b)
		}
	}
	if s.Bytes != int64(len("code")+len("kernel")+len("plan")+len("ptx")) || s.Source == nil || s.Source.Engine.UID != os.Getuid() {
		t.Errorf("the record: %+v", s)
	}
}

// Ninth pass: of a configuration whose ranks differ (one v1, one cold
// namespace), only the cold namespace rank is seeded from a cold
// namespace capture, and a v1 capture of the same key never seeds a cold
// namespace pod.
func TestNSColdSeedsOnlyFromColdNamespaceCaptures(t *testing.T) {
	a, cs := fallbackAgent(t)
	key := fnKey(t, a)
	ctx := context.Background()
	// A v1 capture of rank 0, complete, with its files here.
	v1 := record(cachedirRecordName(key), map[string]string{"rank.0": "complete", "bytes.0": "7"})
	v1.Namespace = a.criuFailedNamespace()
	if _, err := cs.CoreV1().ConfigMaps(v1.Namespace).Create(ctx, &v1, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	writeFiles(t, filepath.Join(a.config.CheckpointDir, webhook.FallbackCaptureID(key, 0), webhook.FallbackCaptureTree), map[string]string{"cache/torchinductor/a.py": "v1"})
	if s, ok := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0); !ok || s.Capture != "" {
		t.Fatalf("a cold namespace pod is offered %+v (ok %v)", s, ok)
	}
	pods := fastCapture(t, 1<<20)
	pod, _ := stampedPod(t, pods, "uid-mixed", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/a.py": "cold"})
	s := captured(t, a, pod)
	if !strings.HasPrefix(s.Capture, webhook.NSColdCapturePrefix) || treeOf(t, a, s.Capture)["cache/torchinductor/a.py"] != "cold" {
		t.Fatalf("rank 0: %+v %v", s, treeOf(t, a, s.Capture))
	}
	if s1, _ := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 1); s1.Capture != "" {
		t.Errorf("rank 1, never captured, is offered %s", s1.Capture)
	}
	// The v1 record is untouched.
	if d := getRecord(t, a, cachedirRecordName(key)); d["rank.0"] != "complete" || len(d) != 2 {
		t.Errorf("the v1 record changed: %v", d)
	}
}

// R2: the seed lookup resolves the scope and key itself. An unreadable
// scope says no (the pod stays plain); a missing or unreadable record, or
// one without a generation or source, says yes with no capture.
func TestCachedirSeedFor(t *testing.T) {
	a, cs := fallbackAgent(t)
	key := fnKey(t, a)
	ctx := context.Background()
	if s, ok := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0); !ok || s.Capture != "" {
		t.Fatalf("no record: %+v %v", s, ok)
	}
	gen := strings.Repeat("a", 32)
	src, _ := json.Marshal(webhook.NSColdSource{Engine: webhook.NSColdEngine{UID: 1000}})
	r := record(nsColdRecordName(key), map[string]string{"rank.0": "complete", "bytes.0": "7", "gen.0": gen, "source.0": string(src),
		"rank.1": "complete", "bytes.1": "7", "source.1": string(src), // no generation
		"rank.2": "complete", "bytes.2": "7", "gen.2": gen, // no source
		"rank.3": "capturing", "gen.3": gen, "source.3": string(src),
		"rank.4": "complete", "bytes.4": strconv.FormatInt(nsColdMaxBytes+1, 10), "gen.4": gen, "source.4": string(src)})
	r.Namespace = a.criuFailedNamespace()
	if _, err := cs.CoreV1().ConfigMaps(r.Namespace).Create(ctx, &r, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if s, ok := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0); !ok || s.Capture != webhook.NSColdCaptureID(key, 0, gen) || s.Bytes != 7 || s.Source == nil || s.Source.Engine.UID != 1000 {
		t.Fatalf("complete: %+v %v", s, ok)
	}
	for ord := 1; ord <= 4; ord++ {
		if s, ok := a.cachedirSeedFor(ctx, "fn", "cache://cfg", ord); !ok || s.Capture != "" {
			t.Errorf("rank %d: %+v %v", ord, s, ok)
		}
	}
	if _, ok := a.cachedirSeedFor(ctx, "no-such-namespace", "cache://cfg", 0); ok {
		t.Fatal("an unreadable scope said yes")
	}
	cs.PrependReactor("get", "configmaps", func(k8stesting.Action) (bool, k8sruntime.Object, error) {
		return true, nil, apierrors.NewForbidden(schema.GroupResource{Resource: "configmaps"}, "x", nil)
	})
	if s, ok := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0); !ok || s.Capture != "" {
		t.Fatalf("unreadable record: %+v %v", s, ok)
	}
}

// The agent's webhook asks cachedirSeedFor for cold namespace pods.
func TestWireCRIUAdmissionSetsTheSeed(t *testing.T) {
	t.Setenv("NVSNAP_DEFAULT_CAPTURE_PATH", "criu")
	a, _ := fallbackAgent(t)
	mut := &webhook.Mutator{}
	a.wireCRIUAdmission(mut)
	if mut.CRIUFallback == nil || mut.CachedirSeed == nil {
		t.Fatal("the webhook has no cachedir seed lookup")
	}
	if _, ok := mut.CachedirSeed(context.Background(), "no-such-namespace", "cache://cfg", 0); ok {
		t.Fatal("the wired lookup is not cachedirSeedFor")
	}
}

// A claim holds the rank for this node; another node's fresh claim is
// left alone and a stale one is taken. Oversize is terminal.
func TestClaimNSColdRank(t *testing.T) {
	a, _ := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	now := time.Now()
	first, err := c.claimNSColdRank(ctx, "k", 0, now)
	if err != nil || first == "" {
		t.Fatal(first, err)
	}
	d := getRecord(t, a, nsColdRecordName("k"))
	if d["rank.0"] != "capturing" || d["node.0"] != a.config.NodeName || d["startedAt.0"] == "" {
		t.Fatalf("record %v", d)
	}
	oa := bundleAgent(t)
	oa.kubeClient, oa.config.NodeName, oa.config.RootfsCapture, oa.log = a.kubeClient, "n-other", a.config.RootfsCapture, a.log
	other := &criuAutoRestorer{a: oa}
	if token, _ := other.claimNSColdRank(ctx, "k", 0, now); token != "" {
		t.Fatal("another node took a fresh claim")
	}
	second, err := other.claimNSColdRank(ctx, "k", 0, now.Add(cachedirCaptureStale+time.Minute))
	if err != nil || second == "" {
		t.Fatal("a stale claim was not taken")
	}
	// The first node's end is not its own any more.
	if ours, err := c.endNSColdRank(ctx, "k", 0, first, cachedirComplete, strings.Repeat("a", 32), 1, nil); err != nil || ours {
		t.Fatalf("an end of a taken-over rank: %v %v", ours, err)
	}
	if ok, _ := other.endNSColdRank(ctx, "k", 0, second, nsColdOversize, "", 99, nil); !ok {
		t.Fatal("the new owner's end")
	}
	for _, at := range []time.Time{now, now.Add(cachedirCaptureStale + time.Minute), now.Add(6 * 24 * time.Hour)} {
		if token, _ := c.claimNSColdRank(ctx, "k", 0, at); token != "" {
			t.Fatalf("an oversize rank was claimed at %v", at)
		}
	}
}

// A cachedir larger than a capture may be ends the rank oversize, before
// anything is copied, and nothing is offered.
func TestNSColdOversize(t *testing.T) {
	a, _ := fallbackAgent(t)
	pods := fastCapture(t, 8)
	pod, _ := stampedPod(t, pods, "uid-big", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/a.py": "0123456789"})
	if _, err := (&criuAutoRestorer{a: a}).captureFallbackRank(context.Background(), pod); err == nil {
		t.Error("an oversize capture reported no error")
	}
	d := getRecord(t, a, nsColdRecordName(fnKey(t, a)))
	if d["rank.0"] != nsColdOversize || d["bytes.0"] != "10" {
		t.Errorf("record %v", d)
	}
	ents, _ := os.ReadDir(a.config.CheckpointDir)
	for _, e := range ents {
		if strings.HasPrefix(e.Name(), webhook.NSColdCapturePrefix) || strings.HasPrefix(e.Name(), nsColdTmpPrefix) {
			t.Errorf("an oversize capture left %s", e.Name())
		}
	}
}

// A cachedir with no compile cache yet publishes nothing and leaves the
// rank open for the next pod.
func TestNSColdEmptyCaptureLeavesTheRankOpen(t *testing.T) {
	a, _ := fallbackAgent(t)
	pods := fastCapture(t, 1<<20)
	pod, _ := stampedPod(t, pods, "uid-empty", webhook.FallbackNSCold, map[string]string{"model/x": "weights"})
	if s := captured(t, a, pod); s.Capture != "" {
		t.Fatalf("an empty capture was offered: %s", s.Capture)
	}
	if d := getRecord(t, a, nsColdRecordName(fnKey(t, a))); d["rank.0"] != "" {
		t.Errorf("the rank was left %v", d)
	}
}

// The copy follows no link: a link inside a subtree is carried as a link
// (when it stays in its subtree) and never read through; a link to a
// directory outside is not followed into.
func TestNSColdCopyFollowsNoLinks(t *testing.T) {
	a, _ := fallbackAgent(t)
	pods := fastCapture(t, 1<<20)
	secret := filepath.Join(t.TempDir(), "secret")
	writeFiles(t, filepath.Dir(secret), map[string]string{"secret": "s3cr3t"})
	pod, vol := stampedPod(t, pods, "uid-links", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/a.py": "a"})
	ti := filepath.Join(vol, "cache", "torchinductor")
	for name, target := range map[string]string{"cur": "a.py", "out": secret, "dir": filepath.Dir(secret)} {
		if err := os.Symlink(target, filepath.Join(ti, name)); err != nil {
			t.Fatal(err)
		}
	}
	s := captured(t, a, pod)
	for p, b := range treeOf(t, a, s.Capture) {
		if strings.Contains(b, "s3cr3t") {
			t.Errorf("%s carries the secret", p)
		}
	}
	m := readNSColdManifest(t, a, s.Capture)
	links := map[string]string{}
	for _, e := range m.Entries {
		if e.Type == fsaccess.TypeLink {
			links[e.Path] = e.Target
		}
	}
	if len(links) != 1 || links["cache/torchinductor/cur"] != "a.py" {
		t.Errorf("links carried: %v", links)
	}
}

func readNSColdManifest(t *testing.T, a *Agent, id string) nsColdManifest {
	t.Helper()
	var m nsColdManifest
	if err := json.Unmarshal([]byte(manifestBytes(t, a, id)), &m); err != nil {
		t.Fatal(err)
	}
	return m
}

// procIdentity reads the filesystem identity: fsuid and fsgid (the
// fourth field), groups, and CAP_DAC_OVERRIDE or CAP_DAC_READ_SEARCH.
func TestProcIdentity(t *testing.T) {
	dir := t.TempDir()
	for name, c := range map[string]struct {
		status string
		want   webhook.NSColdEngine
		err    bool
	}{
		"plain":   {"Name:\tpython\nUid:\t1000\t1000\t1000\t1000\nGid:\t100\t100\t100\t100\nGroups:\t44 10 \nCapEff:\t0000000000000000\n", webhook.NSColdEngine{UID: 1000, GID: 100, Groups: []int{10, 44}}, false},
		"fsuid":   {"Uid:\t0\t0\t0\t1000\nGid:\t0\t0\t0\t100\nGroups:\nCapEff:\t0000000000000000\n", webhook.NSColdEngine{UID: 1000, GID: 100}, false},
		"root":    {"Uid:\t0\t0\t0\t0\nGid:\t0\t0\t0\t0\nGroups:\t0\nCapEff:\t00000000a80425fb\n", webhook.NSColdEngine{Groups: []int{0}, Privileged: true}, false},
		"dropped": {"Uid:\t0\t0\t0\t0\nGid:\t0\t0\t0\t0\nGroups:\nCapEff:\t00000000a80425f9\n", webhook.NSColdEngine{}, false},
		"search":  {"Uid:\t5\t5\t5\t5\nGid:\t5\t5\t5\t5\nGroups:\nCapEff:\t0000000000000004\n", webhook.NSColdEngine{UID: 5, GID: 5, Privileged: true}, false},
		"no caps": {"Uid:\t5\t5\t5\t5\nGid:\t5\t5\t5\t5\nGroups:\n", webhook.NSColdEngine{}, true},
		"short":   {"Uid:\t5\t5\nGid:\t5\t5\t5\t5\nCapEff:\t0\n", webhook.NSColdEngine{}, true},
	} {
		p := filepath.Join(dir, strings.ReplaceAll(name, " ", "-"))
		if err := os.WriteFile(p, []byte(c.status), 0o600); err != nil {
			t.Fatal(err)
		}
		got, err := procIdentity(p)
		if (err != nil) != c.err {
			t.Errorf("%s: err %v", name, err)
			continue
		}
		if !c.err && (got.UID != c.want.UID || got.GID != c.want.GID || got.Privileged != c.want.Privileged || strconv.Itoa(len(got.Groups)) != strconv.Itoa(len(c.want.Groups))) {
			t.Errorf("%s: %+v, want %+v", name, got, c.want)
		}
		for i := range c.want.Groups {
			if !c.err && got.Groups[i] != c.want.Groups[i] {
				t.Errorf("%s: groups %v, want %v", name, got.Groups, c.want.Groups)
			}
		}
	}
}

// A capture that cannot tell its engine's identity captures nothing.
func TestNSColdUnknownEngineCapturesNothing(t *testing.T) {
	a, _ := fallbackAgent(t)
	pods := fastCapture(t, 1<<20)
	nsColdEngineIdentity = (*Agent).nsColdEngine // the real one: no runtime here
	pod, _ := stampedPod(t, pods, "uid-unknown", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/a.py": "a"})
	if _, err := (&criuAutoRestorer{a: a}).captureFallbackRank(context.Background(), pod); err == nil {
		t.Error("a capture with no engine identity reported no error")
	}
	if s, _ := a.cachedirSeedFor(context.Background(), "fn", "cache://cfg", 0); s.Capture != "" {
		t.Errorf("offered %s", s.Capture)
	}
}

// verifyNSColdCapture holds a capture to its name: the manifest's hash,
// every listed file's sha256, no unlisted file, nothing outside the
// compile caches.
func TestVerifyNSColdCapture(t *testing.T) {
	a, _ := fallbackAgent(t)
	pods := fastCapture(t, 1<<20)
	pod, _ := stampedPod(t, pods, "uid-verify", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/a.py": "a", "cache/.triton/cache/k": "k"})
	s := captured(t, a, pod)
	dir := filepath.Join(a.config.CheckpointDir, s.Capture)
	gen := nsColdGenOf(s.Capture)
	if err := verifyNSColdCapture(dir, gen); err != nil {
		t.Fatalf("the published capture: %v", err)
	}
	for name, spoil := range map[string]func(t *testing.T, d string) string{
		"another generation": func(*testing.T, string) string { return strings.Repeat("0", 32) },
		"changed bytes": func(t *testing.T, d string) string {
			writeFiles(t, filepath.Join(d, webhook.FallbackCaptureTree), map[string]string{"cache/torchinductor/a.py": "b"})
			return gen
		},
		"an unlisted file": func(t *testing.T, d string) string {
			writeFiles(t, filepath.Join(d, webhook.FallbackCaptureTree), map[string]string{"cache/torchinductor/extra": "x"})
			return gen
		},
		"a missing file": func(t *testing.T, d string) string {
			if err := os.Remove(filepath.Join(d, webhook.FallbackCaptureTree, "cache", ".triton", "cache", "k")); err != nil {
				t.Fatal(err)
			}
			return gen
		},
		"a path outside the caches": func(t *testing.T, d string) string {
			m := readNSColdManifest(t, a, s.Capture)
			m.Entries = append(m.Entries, fsaccess.Entry{Path: "cache/.netrc", Type: fsaccess.TypeFile, Sha256: sha256Of("x")})
			writeFiles(t, filepath.Join(d, webhook.FallbackCaptureTree), map[string]string{"cache/.netrc": "x"})
			b, _ := json.Marshal(m)
			if err := os.WriteFile(filepath.Join(d, cachedirManifestFile), b, 0o644); err != nil {
				t.Fatal(err)
			}
			return nsColdGen(b)
		},
	} {
		t.Run(name, func(t *testing.T) {
			d := filepath.Join(t.TempDir(), "c")
			if out, err := exec.CommandContext(t.Context(), "cp", "-a", dir, d).CombinedOutput(); err != nil { //nolint:gosec // test paths
				t.Fatalf("%v %s", err, out)
			}
			if err := verifyNSColdCapture(d, spoil(t, d)); err == nil {
				t.Error("verified")
			}
		})
	}
}

// Thirteenth pass: a capture published under its content name is never
// removed while its rank names it, and a replacement capture of the rank
// is kept when the old one is swept.
func TestReaperKeepsTheNamedCapture(t *testing.T) {
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	pods := fastCapture(t, 1<<20)
	p1, _ := stampedPod(t, pods, "uid-r1", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/a.py": "one"})
	s1 := captured(t, a, p1)
	// The rank is released (its files were thought lost) and captured
	// again with other content.
	if ok, err := a.releaseNSColdRank(ctx, fnKey(t, a), 0, nsColdGenOf(s1.Capture)); err != nil || !ok {
		t.Fatal(ok, err)
	}
	p2, _ := stampedPod(t, pods, "uid-r2", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/a.py": "two"})
	s2 := captured(t, a, p2)
	if s2.Capture == "" || s2.Capture == s1.Capture {
		t.Fatalf("the recapture: %q after %q", s2.Capture, s1.Capture)
	}
	// A peer has requested the first generation. Its manifest identity
	// and served file list must leave with it.
	oldDir := filepath.Join(a.config.CheckpointDir, s1.Capture)
	if serves, _ := a.cachedirServed(s1.Capture, true); serves == nil {
		t.Fatal("the old capture is not served")
	}
	// Both look old; only the unnamed one goes.
	old := time.Now().Add(-checkpointRetireAge - time.Hour)
	for _, id := range []string{s1.Capture, s2.Capture} {
		if err := os.Chtimes(filepath.Join(a.config.CheckpointDir, id), old, old); err != nil {
			t.Fatal(err)
		}
	}
	a.reapCheckpoints(ctx, nil, time.Now())
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, s1.Capture)); err == nil {
		t.Error("the unnamed capture was kept")
	}
	if _, err := os.Stat(a.cachedirReadyDir(s1.Capture)); err == nil {
		t.Error("the unnamed capture's marker was kept")
	}
	if _, ok := cachedirGenerations.Load(oldDir); ok {
		t.Error("the retired generation's digest was kept")
	}
	if _, ok := cachedirServeSets.Load(oldDir); ok {
		t.Error("the retired generation's peer file list was kept")
	}
	if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(s2.Capture), webhook.FallbackReadyFile)); err != nil {
		t.Errorf("the named capture was removed: %v", err)
	}
	if s, _ := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0); s.Capture != s2.Capture {
		t.Errorf("the rank offers %q, want %q", s.Capture, s2.Capture)
	}
}

// A capture a pod here is seeded from is kept, named or not, old or not,
// and a leftover temporary directory goes once old.
func TestReaperKeepsWhatAPodSeedsFrom(t *testing.T) {
	a, _ := fallbackAgent(t)
	ctx := context.Background()
	id := webhook.NSColdCaptureID("k", 0, strings.Repeat("c", 32))
	tmp := nsColdTmpPrefix + "0123"
	old := time.Now().Add(-checkpointRetireAge - time.Hour)
	for _, d := range []string{id, tmp} {
		writeFiles(t, filepath.Join(a.config.CheckpointDir, d), map[string]string{"x": "x"})
		if err := os.Chtimes(filepath.Join(a.config.CheckpointDir, d), old, old); err != nil {
			t.Fatal(err)
		}
	}
	seeding := enginePod(0)
	seeding.Annotations[webhook.FallbackCaptureAnnotation] = id
	a.reapNSCold(ctx, []corev1.Pod{*seeding}, time.Now())
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, id)); err != nil {
		t.Errorf("a capture a pod seeds from was removed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, tmp)); err == nil {
		t.Error("an old temporary directory was kept")
	}
	a.reapNSCold(ctx, nil, time.Now())
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, id)); err == nil {
		t.Error("an old unnamed capture no pod seeds from was kept")
	}
}

// A record idle for idleRecordAge is retired; a fresh one is kept.
func TestReaperRetiresIdleRecords(t *testing.T) {
	now := time.Now()
	a, _ := fallbackAgent(t,
		record(nsColdRecordName("idle"), map[string]string{"rank.0": "oversize", "startedAt.0": now.Add(-idleRecordAge - time.Hour).UTC().Format(time.RFC3339)}),
		record(nsColdRecordName("fresh"), map[string]string{"rank.0": "oversize", "startedAt.0": now.Add(-time.Hour).UTC().Format(time.RFC3339)}))
	ctx := context.Background()
	for _, n := range []string{"idle", "fresh"} {
		cm, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, nsColdRecordName(n), metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		cm.Labels = map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}
		if _, err := a.kubeClient.CoreV1().ConfigMaps(cm.Namespace).Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	a.reapNSCold(ctx, nil, now)
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, nsColdRecordName("idle"), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("the idle record: %v", err)
	}
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, nsColdRecordName("fresh"), metav1.GetOptions{}); err != nil {
		t.Errorf("the fresh record: %v", err)
	}
}

// --- Fetch (eleventh pass): a capture is trusted for its bytes, never
// its sizes or markers.

const kernelRel = "cache/torchinductor/kernel.so"

// coldCaptureOn writes, under checkpointDir, a capture of rank 0 of key
// whose manifest lists body as the kernel and whose tree holds served (a
// peer holding other bytes than its manifest says when they differ). It
// returns the capture's name and generation.
func coldCaptureOn(t *testing.T, checkpointDir, key, body, served string) (id, gen string) {
	t.Helper()
	k := strings.Repeat(body, 4096/len(body))
	man := nsColdManifest{Version: nsColdManifestVersion, Roots: webhook.NSColdSubtrees(), Bytes: int64(len(k)), Entries: []fsaccess.Entry{
		{Path: ".", Type: fsaccess.TypeDir, Mode: 0o755},
		{Path: "cache", Type: fsaccess.TypeDir, Mode: 0o755},
		{Path: "cache/torchinductor", Type: fsaccess.TypeDir, Mode: 0o755},
		{Path: kernelRel, Type: fsaccess.TypeFile, Mode: 0o644, Size: int64(len(k)), Sha256: sha256Of(k)},
	}}
	b, err := json.Marshal(man)
	if err != nil {
		t.Fatal(err)
	}
	gen = nsColdGen(b)
	id = webhook.NSColdCaptureID(key, 0, gen)
	writeFiles(t, filepath.Join(checkpointDir, id), map[string]string{
		cachedirManifestFile: string(b),
		filepath.Join(webhook.FallbackCaptureTree, kernelRel): strings.Repeat(served, 4096/len(served)),
	})
	return id, gen
}

// peerServer serves checkpointDir with the agent's real peer handlers.
func peerServer(t *testing.T, checkpointDir string) string {
	t.Helper()
	p := &Agent{log: quietLog(), config: Config{CheckpointDir: checkpointDir}}
	r := mux.NewRouter()
	r.HandleFunc("/v1/checkpoints/{id}/manifest", p.checkpointManifestHandler).Methods("GET")
	r.HandleFunc("/v1/checkpoints/{id}/file", p.readCheckpointFileHandler).Methods("GET")
	srv := httptest.NewServer(r)
	t.Cleanup(srv.Close)
	return srv.URL
}

// coldReceiver is a fetching agent.
func coldReceiver(t *testing.T) (a *Agent, key string) {
	t.Helper()
	a, _ = fallbackAgent(t)
	key = fnKey(t, a)
	a.log = logrus.New()
	a.log.SetOutput(io.Discard)
	a.config.NodeIP, a.config.ListenAddr = "10.0.0.99", ":8081"
	a.peerURLCheck = func(context.Context, string, string) string { return "" }
	return a, key
}

// listPeers points a's catalog at peers, in order; onAdd runs on each
// peer-add a posts.
func listPeers(t *testing.T, a *Agent, id string, peers []string, onAdd func()) {
	t.Helper()
	list := make([]map[string]string, len(peers))
	for i, u := range peers {
		list[i] = map[string]string{"node_name": "peer-" + strconv.Itoa(i), "agent_url": u}
	}
	catalog := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/sources"):
			_ = json.NewEncoder(w).Encode(map[string]any{"checkpoint_id": id, "peers": list})
		case strings.HasSuffix(r.URL.Path, "/peer-add"):
			onAdd()
			w.WriteHeader(http.StatusNoContent)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(catalog.Close)
	a.config.CatalogURL = catalog.URL
}

// kernelOf is the receiver's copy of the kernel, "" when it has none.
func kernelOf(dir string) string {
	b, _ := os.ReadFile(filepath.Join(dir, webhook.FallbackCaptureTree, filepath.FromSlash(kernelRel))) //nolint:gosec // test path
	return string(b)
}

func sha256Of(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

// A peer serves generation A's manifest with other bytes of the same
// size. The capture is never marked ready, and the receiver never
// advertises it.
func TestNSColdFetchNeverMarksAManifestReadyWithOtherBytes(t *testing.T) {
	a, key := coldReceiver(t)
	pdir := t.TempDir()
	id, gen := coldCaptureOn(t, pdir, key, "A", "B")
	var adds atomic.Int32
	listPeers(t, a, id, []string{peerServer(t, pdir)}, func() { adds.Add(1) })
	if err := a.readyNSColdCapture(context.Background(), key, 0, id, gen); err == nil {
		t.Error("readyNSColdCapture accepted A's manifest with B's kernel")
	}
	if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err == nil {
		t.Errorf("marked ready with kernel %.8q...", kernelOf(filepath.Join(a.config.CheckpointDir, id)))
	}
	if n := adds.Load(); n != 0 {
		t.Errorf("the receiver advertised the bad copy %d times", n)
	}
}

// A bad peer is listed first, a healthy one second. The receiver skips
// the bad copy, fetches the good one, and advertises itself only once that
// copy is in place.
func TestNSColdFetchSkipsABadPeerAndAdvertisesOnlyTheGoodCopy(t *testing.T) {
	a, key := coldReceiver(t)
	bad, healthy := t.TempDir(), t.TempDir()
	id, gen := coldCaptureOn(t, healthy, key, "B", "B")
	if id2, _ := coldCaptureOn(t, bad, key, "B", "X"); id2 != id {
		t.Fatal("the bad peer's capture is not the same name")
	}
	var mu sync.Mutex
	var adds []string
	listPeers(t, a, id, []string{peerServer(t, bad), peerServer(t, healthy)}, func() {
		mu.Lock()
		defer mu.Unlock()
		adds = append(adds, kernelOf(filepath.Join(a.config.CheckpointDir, id)))
	})
	if err := a.readyNSColdCapture(context.Background(), key, 0, id, gen); err != nil {
		t.Errorf("readyNSColdCapture: %v", err)
	}
	if got := kernelOf(filepath.Join(a.config.CheckpointDir, id)); got != strings.Repeat("B", 4096) {
		t.Errorf("the receiver holds %.8q..., want the good kernel", got)
	}
	if _, err := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err != nil {
		t.Errorf("not marked ready: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(adds) == 0 {
		t.Error("the receiver never advertised itself")
	}
	for _, k := range adds {
		if k != strings.Repeat("B", 4096) {
			t.Errorf("the receiver advertised itself holding %.8q...", k)
		}
	}
}

// A pod may fetch only a capture of its own rank.
func TestNSColdFetchOnlyOwnRank(t *testing.T) {
	a, _ := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	var fetched atomic.Int32
	f := cachedirFetch
	t.Cleanup(func() { cachedirFetch = f })
	cachedirFetch = func(context.Context, *Agent, string) error { fetched.Add(1); return nil }
	pod := ready(enginePod(0))
	pod.UID = "uid-other-rank"
	pod.Annotations[webhook.FallbackReasonAnnotation] = webhook.FallbackNSCold
	pod.Annotations[webhook.FallbackCaptureAnnotation] = webhook.NSColdCaptureID(fnKey(t, a), 3, strings.Repeat("a", 32))
	c.considerFallbackFetch(context.Background(), pod)
	time.Sleep(50 * time.Millisecond)
	if n := fetched.Load(); n != 0 {
		t.Errorf("fetched another rank's capture %d times", n)
	}
}

// The next capture of the rank can run on this node too. A stalled
// writer loses its claim even when no node name changes.
func TestNSColdCaptureLosesToSameNodeTakeover(t *testing.T) {
	ctx := context.Background()
	for _, end := range []string{"complete", "release"} {
		t.Run(end, func(t *testing.T) {
			a, _ := fallbackAgent(t)
			pods := fastCapture(t, 1<<20)
			pod, vol := stampedPod(t, pods, "uid-old", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/a.py": "code"})
			key, ordinal, err := a.podFallbackKey(ctx, pod)
			if err != nil {
				t.Fatal(err)
			}
			c := &criuAutoRestorer{a: a}
			old := cachedirBeforeCopy
			t.Cleanup(func() { cachedirBeforeCopy = old })
			later := time.Now().Add(cachedirCaptureStale + time.Minute).UTC().Truncate(time.Second)
			cachedirBeforeCopy = func(_ string) {
				if token, claimErr := c.claimNSColdRank(ctx, key, ordinal, later); claimErr != nil || token == "" {
					t.Fatalf("takeover: %v %v", token, claimErr)
				}
				if end == "release" {
					writeFiles(t, vol, map[string]string{"cache/torchinductor/b.py": "changed"})
				}
			}
			again, err := c.captureFallbackRank(ctx, pod)
			r, getErr := a.nsColdRank(ctx, key, ordinal)
			if getErr != nil || r.state != cachedirCapturing || !r.started.Equal(later) || r.gen != "" {
				t.Fatalf("stale writer changed the new claim: %+v (%v), capture returned %v, %v", r, getErr, again, err)
			}
			if end == "complete" && err == nil {
				t.Error("stale writer reported a completed capture")
			}
		})
	}
}

// Cold capture names already bind the manifest digest. Their generation
// must survive the cachedir peer protocol without looking up a v1 rank,
// and an old ready marker cannot vouch for a damaged local tree.
func TestNSColdEnsureLocalPinsTheAdmittedGeneration(t *testing.T) {
	a, key := coldReceiver(t)
	pdir := t.TempDir()
	id, gen := coldCaptureOn(t, pdir, key, "A", "A")
	if localID, _ := coldCaptureOn(t, a.config.CheckpointDir, key, "A", "X"); localID != id {
		t.Fatal("local and peer ids differ")
	}
	marker := filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)
	writeFiles(t, a.cachedirReadyDir(id), map[string]string{webhook.FallbackReadyFile: gen})
	var advertised atomic.Int32
	listPeers(t, a, id, []string{peerServer(t, pdir)}, func() { advertised.Add(1) })
	if err := a.EnsureLocal(context.Background(), id); err != nil {
		t.Fatal(err)
	}
	if got, err := readCachedirMarker(marker); err != nil || got != gen {
		t.Fatalf("marker %q, %v; want %q", got, err, gen)
	}
	if err := verifyNSColdCapture(filepath.Join(a.config.CheckpointDir, id), gen); err != nil {
		t.Fatalf("invalid local tree after fetch: %v", err)
	}
	if advertised.Load() != 1 {
		t.Fatalf("peer advertisements: %d, want one", advertised.Load())
	}
}

func TestNSColdRefusesCredentialAliases(t *testing.T) {
	for _, kind := range []string{"hardlink", "symlink"} {
		t.Run(kind, func(t *testing.T) {
			a, _ := fallbackAgent(t)
			pods := fastCapture(t, 1<<20)
			pod, vol := stampedPod(t, pods, "uid-link", webhook.FallbackNSCold, map[string]string{
				"cache/torchinductor/login.bin": hostileNetrc,
				"cache/torchinductor/kernel":    "kernel",
			})
			base := filepath.Join(vol, "cache", "torchinductor")
			name := filepath.Join(base, ".netrc")
			var err error
			if kind == "hardlink" {
				err = os.Link(filepath.Join(base, "login.bin"), name)
			} else {
				err = os.Symlink("login.bin", name)
			}
			if err != nil {
				t.Fatal(err)
			}
			if _, err = (&criuAutoRestorer{a: a}).captureFallbackRank(t.Context(), pod); err == nil {
				t.Error("accepted credential alias")
			}
			if found := secretsIn(t, a.config.CheckpointDir); len(found) != 0 {
				t.Errorf("credential captured at %v", found)
			}
		})
	}
}

func TestNSColdRefusesCustomLauncherLogin(t *testing.T) {
	a, _ := fallbackAgent(t)
	pods := fastCapture(t, 1<<20)
	pod, _ := stampedPod(t, pods, "uid-launcher", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/kernel": "safe", "cache/torchinductor/login.bin": hostileNetrc})
	pod.Spec.Containers[0].VolumeMounts = []corev1.VolumeMount{{Name: webhook.NSColdVolumeName, MountPath: webhook.NSColdRoot}}
	pod.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "NETRC", Value: webhook.NSColdRoot + "/cache/torchinductor/login.bin"}}
	servePod(t, a, pod)
	if s := captured(t, a, pod); s.Capture != "" {
		t.Fatal("published a custom login path")
	}
}
