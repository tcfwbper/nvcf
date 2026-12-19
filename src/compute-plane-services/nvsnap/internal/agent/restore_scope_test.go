// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

func TestSameRestoreTenant(t *testing.T) {
	ns := func(name string, labels map[string]string) *corev1.Namespace {
		return &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: name, UID: types.UID(name + "-uid"), Labels: labels}}
	}
	kube := fake.NewSimpleClientset(
		ns("rs-team-a", map[string]string{"org": "acme"}),
		ns("rs-team-b", map[string]string{"org": "acme"}),
		ns("rs-other", map[string]string{"org": "globex"}),
		ns("rs-fn-1", map[string]string{"function-version-id": "fv-1"}),
		ns("rs-fn-2", map[string]string{"function-version-id": "fv-1"}),
		ns("rs-fn-3", map[string]string{"function-version-id": "fv-2"}),
		ns("rs-plain-1", nil),
		ns("rs-plain-2", nil),
	)
	a := &Agent{log: logrus.New(), kubeClient: kube, config: Config{TenantLabel: "org"}}
	a.bindTenants(kube)
	for _, tc := range []struct {
		podNS, captureNS string
		want             bool
	}{
		{"rs-plain-1", "rs-plain-1", true},
		{"rs-plain-1", "rs-plain-2", false},
		{"rs-team-a", "rs-team-b", true},
		{"rs-team-a", "rs-other", false},
		{"rs-fn-1", "rs-fn-2", true},
		{"rs-fn-1", "rs-fn-3", false},
		{"rs-fn-1", "rs-plain-1", false},
		{"rs-plain-1", "", false},
		{"", "rs-plain-1", false},
	} {
		src, _ := a.filesystemScope(t.Context(), tc.captureNS)
		dst, _ := a.filesystemScope(t.Context(), tc.podNS)
		meta := map[string]string{}
		src.Stamp(meta)
		got := dst.Allows(meta)
		if got != tc.want {
			t.Errorf("%s <- %s: same tenant = %v, want %v", tc.podNS, tc.captureNS, got, tc.want)
		}
	}
}

// A namespace that cannot be read is not known to share a tenant.
func TestSameRestoreTenantFailsClosedOnUnreadableNamespace(t *testing.T) {
	kube := fake.NewSimpleClientset()
	a := &Agent{log: logrus.New(), kubeClient: kube}
	if _, err := a.filesystemScope(t.Context(), "rs-missing-1"); err == nil {
		t.Fatal("unreadable namespaces must not be treated as one tenant")
	}
}

// scopedBackend is a capture store whose every capture was taken in
// namespace ns.
type scopedBackend struct {
	checkpointstore.Backend
	ns     string
	uid    string
	tenant string
	method string
}

func (b scopedBackend) Stat(_ context.Context, hash string) (checkpointstore.Manifest, error) {
	meta := map[string]string{checkpointstore.SourceNamespaceMetaKey: b.ns, checkpointstore.SourceNamespaceUIDMetaKey: b.uid, checkpointstore.SourceTenantMetaKey: b.tenant}
	return checkpointstore.Manifest{Hash: hash, CaptureMethod: b.method, SourcePodMeta: meta, Volumes: []checkpointstore.VolumeMeta{{Name: "vol", MountPath: "/cache", Type: "emptyDir", FileCount: 1}}}, nil
}

func (b scopedBackend) Mount(context.Context, string, checkpointstore.VolumeMeta) (checkpointstore.PodMount, error) {
	return checkpointstore.PodMount{Volume: corev1.Volume{Name: "vol", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}, nil
}

// The overlay and prep APIs take the pod and the capture from their
// caller, and what they prepare is what that pod's restore mounts: a
// capture of another tenant is refused, as at admission.
func TestRestoreOverlayAPIsRefuseAnotherTenantsCapture(t *testing.T) {
	hash := "abc123def4567890abc123def4567890abc123def4567890abc123def4567890"
	newAgent := func() *Agent {
		log := logrus.New()
		log.SetOutput(io.Discard)
		a := &Agent{log: log, captureBackend: scopedBackend{ns: "tenant-a"}}
		a.kubeClient = fake.NewSimpleClientset(
			&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "tenant-a"}},
			&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "tenant-b"}},
			&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "tenant-b", Name: "p", UID: "tenant-b-uid"}},
		)
		a.config.RootfsCapture.CacheDir = t.TempDir()
		if err := os.MkdirAll(filepath.Join(a.config.RootfsCapture.CacheDir, hash, "tree", "volumes", "v"), 0o755); err != nil {
			t.Fatal(err)
		}
		a.prepJobs = NewPrepJobManager(&fakePreparer{}, nil)
		a.overlay, _, _ = newTestManager(t)
		return a
	}
	a := newAgent()
	if _, err := a.PrepareOverlay("tenant-b_p", hash, checkpointstore.VolumeMeta{Name: "v", Type: "emptyDir", MountPath: "/cache"}, ""); !errors.Is(err, webhook.ErrRestoreScope) {
		t.Errorf("inline prepare accepted foreign capture: %v", err)
	}
	for _, tc := range []struct {
		name, path string
		body       any
		handler    func(*Agent) http.HandlerFunc
	}{
		{"overlay by UID", "/v1/restore/overlay", PrepareOverlayRequest{PodUID: "tenant-b-uid", CaptureHash: hash,
			Volume: checkpointstore.VolumeMeta{Name: "v", MountPath: "/v", Type: "emptyDir"}},
			func(a *Agent) http.HandlerFunc { return a.prepareRestoreOverlayHandler }},
		{"overlay by admission key", "/v1/restore/overlay", PrepareOverlayRequest{PodUID: "tenant-b_p", CaptureHash: hash,
			Volume: checkpointstore.VolumeMeta{Name: "v", MountPath: "/v", Type: "emptyDir"}},
			func(a *Agent) http.HandlerFunc { return a.prepareRestoreOverlayHandler }},
		{"prep", "/v1/restore/prep", PrepRequest{PodUID: "tenant-b-uid", CaptureHash: hash},
			func(a *Agent) http.HandlerFunc { return a.startRestorePrepHandler }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := newAgent()
			body, _ := json.Marshal(tc.body)
			rr := httptest.NewRecorder()
			tc.handler(a)(rr, httptest.NewRequestWithContext(t.Context(), http.MethodPost, tc.path, bytes.NewReader(body)))
			if rr.Code != http.StatusForbidden {
				t.Fatalf("status %d, want 403: %s", rr.Code, rr.Body.String())
			}
		})
	}
}

// A capture's tree holds its workload's symlinks. The overlay's lower
// directory is resolved before it is authorized and mounted: one that
// leads into another capture's tree, or out of the cache, is refused, and
// a lowerDir hint is authorized as the capture it really reaches.
func TestOverlayLowerDirFollowsSymlinksBeforeAuthorizing(t *testing.T) {
	root := t.TempDir()
	a, b := "aaaa", "bbbb"
	for _, d := range []string{
		filepath.Join(root, a, "tree", "volumes", "real"),
		filepath.Join(root, b, "tree", "volumes", "secret"),
	} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(filepath.Join(root, b, "tree", "volumes", "secret"), filepath.Join(root, a, "tree", "volumes", "tob")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(t.TempDir(), filepath.Join(root, a, "tree", "volumes", "host")); err != nil {
		t.Fatal(err)
	}
	ag := &Agent{}
	ag.config.RootfsCapture.CacheDir = root
	req := func(name string) PrepareOverlayRequest {
		return PrepareOverlayRequest{PodUID: "ns_p", CaptureHash: a,
			Volume: checkpointstore.VolumeMeta{Name: name, MountPath: "/" + name, Type: "emptyDir"}}
	}

	if _, err := ag.resolveOverlayLowerDir(t.Context(), req("real")); err != nil {
		t.Fatalf("a capture's own directory: %v", err)
	}
	for _, name := range []string{"tob", "host"} {
		if lower, err := ag.resolveOverlayLowerDir(t.Context(), req(name)); err == nil {
			t.Fatalf("%s: lowerDir resolved to %s, want refused", name, lower)
		}
	}
	hint := PrepareOverlayRequest{PodUID: "ns_p", LowerDirHint: filepath.Join(root, a, "tree", "volumes", "tob"),
		Volume: checkpointstore.VolumeMeta{Name: "x", MountPath: "/x"}}
	lower, err := ag.resolveOverlayLowerDir(t.Context(), hint)
	if err != nil {
		t.Fatal(err)
	}
	if got := ag.overlayCaptureHash(hint, lower); got != b {
		t.Fatalf("a hint through a link is authorized as capture %q, want %q", got, b)
	}
}

func TestFilesystemRestoreRechecksNamespaceLifetime(t *testing.T) {
	ctx := t.Context()
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "tenant-a", UID: "original", Labels: map[string]string{"org": "A"}}}
	sibling := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sibling", UID: "other", Labels: map[string]string{"org": "B"}}}
	kc := fake.NewSimpleClientset(ns, sibling)
	a := &Agent{kubeClient: kc, log: quietLog(), config: Config{TenantLabel: "org"}}
	hash := strings.Repeat("a", 64)
	backend := scopedBackend{ns: ns.Name, uid: string(ns.UID), tenant: "tenant:org=A"}
	a.captureBackend = backend
	if why := a.overlayScopeMismatch(ctx, "tenant-a_p", hash); why != "" {
		t.Fatal(why)
	}
	mut := &webhook.Mutator{Backend: backend, Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 580}}
	a.wireCRIUAdmission(mut)
	for _, tc := range []struct {
		uid    types.UID
		tenant string
	}{{"original", "B"}, {"new", "A"}, {"new", "B"}} {
		ns.UID, ns.Labels["org"] = tc.uid, tc.tenant
		if _, err := kc.CoreV1().Namespaces().Update(ctx, ns, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{ns.Name, sibling.Name} {
			if why := a.overlayScopeMismatch(ctx, name+"_p", hash); why == "" {
				t.Errorf("%s prepared overlay for old capture after %v", name, tc)
			}
			for _, method := range []string{"rootfs", "cachedir"} {
				backend.method = method
				mut.Backend = backend
				for _, selection := range []string{hash, "auto"} {
					p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: name, Name: "p", Annotations: map[string]string{webhook.RestoreFromAnnotation: selection}}, Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "engine:1"}}}}
					ops, err := mut.Mutate(ctx, p)
					if err != nil {
						t.Fatal(err)
					}
					for _, op := range ops {
						if !strings.HasPrefix(op.Path, "/metadata/annotations/") {
							t.Errorf("stale %s admission in %s, %s: unexpected patch %s", method, name, selection, op.Path)
						}
					}
				}
			}
		}
	}
	a.captureBackend = scopedBackend{ns: ns.Name}
	if why := a.overlayScopeMismatch(ctx, "tenant-a_p", hash); why == "" {
		t.Fatal("legacy manifest accepted")
	}
}

func TestAgentCapturerRequiresLiveSourceIdentity(t *testing.T) {
	ctx := t.Context()
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "source", UID: "active", Labels: map[string]string{"org": "A", "function-version-id": "fn"}}}
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns.Name, Name: "pod", UID: "original"}}
	kc := fake.NewSimpleClientset(ns, pod)
	a := &Agent{kubeClient: kc, log: quietLog(), config: Config{TenantLabel: "org"}}
	for _, dir := range []string{"", "/cache"} {
		w := a.rootfsWatcher(nil, kc, RootfsCaptureConfig{PodCacheDir: dir})
		if w.Capturer.SourceScope == nil {
			t.Fatal("source scope not wired")
		}
		req := rootfsonly.CaptureRequest{Namespace: ns.Name, Name: pod.Name, PodUID: string(pod.UID)}
		scope, err := w.Capturer.SourceScope(ctx, req)
		if err != nil || scope.UID != "active" || scope.Function != "fn" || scope.Tenant != "tenant:org=A" {
			t.Fatalf("source %+v: %v", scope, err)
		}
		req.PodUID = "stale"
		if _, err = w.Capturer.SourceScope(ctx, req); err == nil {
			t.Fatal("old pod authorized with current namespace labels")
		}
	}
}
