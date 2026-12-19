// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package server

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/db"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// tokenAgent is an agent that requires the token and serves one
// checkpoint file, counting the requests it authorized.
func tokenAgent(t *testing.T, s *Server, token string) *atomic.Int32 {
	t.Helper()
	var authorized atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+token {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		authorized.Add(1)
		switch r.URL.Path {
		case "/v1/checkpoints":
			_, _ = w.Write([]byte(`{"checkpoints":[{"id":"demo","podNamespace":"tenant-a","catalogInfo":{"engineFlags":["--api-key","ArgumentCanary"]}}]}`))
		case "/v1/checkpoints/demo/file":
			_, _ = w.Write([]byte("CANARY"))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	host, port, _ := splitHostPort(strings.TrimPrefix(srv.URL, "http://"))
	s.config.AgentPort = mustAtoi(port)
	addReadyAgent(t, s, "worker", host)
	if _, err := s.kubeClient.CoreV1().Nodes().Create(t.Context(), &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "worker",
		Labels: map[string]string{"nvidia.com/gpu.present": "true"}},
		Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: host}}}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	return &authorized
}

// With agent auth on, a caller without the agent token cannot read a
// checkpoint file through the server, which would otherwise forward the
// read with its own token (review F15). With the token it can.
func TestCheckpointFileNeedsTheAgentToken(t *testing.T) {
	s := newTestServerWithCatalog(t)
	s.config.AgentToken = "synthetic"
	s.config.RequireCallerToken = true
	authorized := tokenAgent(t, s, "synthetic")

	for _, hdr := range []string{"", "Bearer wrong", "Bearer synthetic-and-more", "synthetic"} {
		w := httptest.NewRecorder()
		r := httptest.NewRequest(http.MethodGet, "/api/v1/checkpoints/demo/file?path=state", nil)
		if hdr != "" {
			r.Header.Set("Authorization", hdr)
		}
		s.Handler().ServeHTTP(w, r)
		if w.Code != http.StatusUnauthorized || strings.Contains(w.Body.String(), "CANARY") {
			t.Errorf("Authorization %q: status %d body %q, want 401 without the file", hdr, w.Code, w.Body.String())
		}
	}
	if n := authorized.Load(); n != 0 {
		t.Errorf("the server reached the agent with its token %d times for callers without it", n)
	}

	w := httptest.NewRecorder()
	r := httptest.NewRequest(http.MethodGet, "/api/v1/checkpoints/demo/file?path=state", nil)
	r.Header.Set("Authorization", "bearer synthetic") // the scheme is case-insensitive
	s.Handler().ServeHTTP(w, r)
	if w.Code != http.StatusOK || w.Body.String() != "CANARY" {
		t.Errorf("with the token: status %d body %q, want 200 CANARY", w.Code, w.Body.String())
	}
}

// The other routes that act on the agents with their token on the
// caller's behalf refuse a caller without it too.
func TestAgentCredentialRoutesNeedTheToken(t *testing.T) {
	s := newTestServerWithCatalog(t)
	s.config.AgentToken = "synthetic"
	s.config.RequireCallerToken = true
	for _, rt := range []struct{ method, path string }{
		{http.MethodGet, "/api/v1/checkpoints/demo/files"},
		{http.MethodPost, "/api/v1/restores"},
		{http.MethodGet, "/api/v1/demo/checkpoint/files"},
		{http.MethodGet, "/api/v1/demo/checkpoint/file?path=state"},
		{http.MethodPost, "/api/v1/demo/checkpoint"},
		{http.MethodPost, "/api/v1/demo/restore"},
		{http.MethodPost, "/api/v1/demo/scale-out"},
	} {
		w := httptest.NewRecorder()
		s.Handler().ServeHTTP(w, httptest.NewRequest(rt.method, rt.path, strings.NewReader("{}")))
		if w.Code != http.StatusUnauthorized {
			t.Errorf("%s %s without the token: status %d, want 401", rt.method, rt.path, w.Code)
		}
	}
}

// With agent auth off, or permissive, the agents serve anyone, and the
// routes stay open.
func TestCheckpointFileOpenWithoutAgentAuth(t *testing.T) {
	for _, token := range []string{"", "synthetic"} {
		t.Run("token="+token, func(t *testing.T) { checkpointFileOpen(t, token) })
	}
}

func checkpointFileOpen(t *testing.T, token string) {
	s := newTestServerWithCatalog(t)
	s.config.AgentToken = token // permissive: RequireCallerToken false
	tokenAgentOpen := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/checkpoints":
			_, _ = w.Write([]byte(`{"checkpoints":[{"id":"demo"}]}`))
		case "/v1/checkpoints/demo/file":
			_, _ = w.Write([]byte("CANARY"))
		}
	}))
	t.Cleanup(tokenAgentOpen.Close)
	host, port, _ := splitHostPort(strings.TrimPrefix(tokenAgentOpen.URL, "http://"))
	s.config.AgentPort = mustAtoi(port)
	addReadyAgent(t, s, "worker", host)
	if _, err := s.kubeClient.CoreV1().Nodes().Create(t.Context(), &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "worker",
		Labels: map[string]string{"nvidia.com/gpu.present": "true"}},
		Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: host}}}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	s.Handler().ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/v1/checkpoints/demo/file?path=state", nil))
	if w.Code != http.StatusOK || w.Body.String() != "CANARY" {
		t.Errorf("auth off: status %d body %q, want 200 CANARY", w.Code, w.Body.String())
	}
}

// The server reads the agents' auth mode fail-closed: only an exact mode
// is taken, a token without a mode or required without a token is
// refused, and the server stops rather than lend the token to anyone.
// A mode from a values file with trailing whitespace left the server
// open while the agents ran required (review of #4276, F15).
func TestCallerTokenRequired(t *testing.T) {
	for _, tc := range []struct {
		mode, token string
		want        bool
		err         bool
	}{
		{mode: "required", token: "synthetic", want: true},
		{mode: "permissive", token: "synthetic"},
		{mode: "disabled", token: "synthetic"},
		{mode: "", token: ""},
		{mode: "permissive", token: ""},
		{mode: "required ", token: "synthetic", err: true},
		{mode: "required\n", token: "synthetic", err: true},
		{mode: "Required", token: "synthetic", err: true},
		{mode: "bogus", token: "synthetic", err: true},
		{mode: "", token: "synthetic", err: true},
		{mode: "required", token: "", err: true},
	} {
		got, err := CallerTokenRequired(tc.mode, tc.token)
		if (err != nil) != tc.err || (err == nil && got != tc.want) {
			t.Errorf("mode %q token set %v: required %v err %v; want %v err %v", tc.mode, tc.token != "", got, err, tc.want, tc.err)
		}
	}
}

// Required without a token to check against lets nobody through, an
// empty bearer token included, and serves nothing local either.
func TestRequiredWithoutTokenRefusesEveryone(t *testing.T) {
	s := newTestServerWithCatalog(t)
	s.config.RequireCallerToken = true
	for _, rt := range []struct{ method, path string }{
		{http.MethodGet, "/api/v1/checkpoints/demo/files"},
		{http.MethodGet, "/api/v1/checkpoints/demo/file?path=state"},
		{http.MethodPost, "/api/v1/restores"},
		{http.MethodGet, "/api/v1/demo/checkpoint/files"},
		{http.MethodGet, "/api/v1/demo/checkpoint/file?path=state"},
		{http.MethodPost, "/api/v1/demo/checkpoint"},
		{http.MethodPost, "/api/v1/demo/restore"},
		{http.MethodPost, "/api/v1/demo/scale-out"},
	} {
		for _, hdr := range []string{"", "Bearer ", "Bearer x"} {
			w := httptest.NewRecorder()
			r := httptest.NewRequest(rt.method, rt.path, strings.NewReader("{}"))
			if hdr != "" {
				r.Header.Set("Authorization", hdr)
			}
			s.Handler().ServeHTTP(w, r)
			if w.Code != http.StatusUnauthorized {
				t.Errorf("%s %s with Authorization %q: status %d, want 401", rt.method, rt.path, hdr, w.Code)
			}
		}
	}
}

func TestDemoRejectsCheckpointOutsideSession(t *testing.T) {
	for _, id := range []string{"foreign", "../host", "demo\"\n        - name: EXTRA\n          value: \"benign"} {
		s := newTestServerWithCatalog(t)
		s.demo.state = DemoState{Phase: PhaseCheckpointed, Checkpoints: []DemoCheckpoint{{ID: "demo"}, {ID: "../host"}}}
		w := httptest.NewRecorder()
		req := httptest.NewRequestWithContext(t.Context(), http.MethodPost, "/api/v1/demo/restore", strings.NewReader(fmt.Sprintf(`{"checkpointId":%q}`, id)))
		s.Handler().ServeHTTP(w, req)
		if w.Code != http.StatusBadRequest {
			t.Fatalf("accepted %q, HTTP %d", id, w.Code)
		}
	}
}

func TestCallerAuthPreflight(t *testing.T) {
	s := newTestServerWithCatalog(t)
	w := httptest.NewRecorder()
	r := httptest.NewRequestWithContext(t.Context(), "OPTIONS", "/api/v1/checkpoints/demo/file", http.NoBody)
	r.Header.Set("Origin", "https://client.example")
	r.Header.Set("Access-Control-Request-Headers", "authorization")
	s.Handler().ServeHTTP(w, r)
	if w.Code != 200 || !strings.Contains(strings.ToLower(w.Header().Get("Access-Control-Allow-Headers")), "authorization") {
		t.Fatalf("missing bearer support: %d %v", w.Code, w.Header())
	}
}

func TestCatalogHidesLegacyArgumentsAndFiltersNamespace(t *testing.T) {
	s := newTestServerWithCatalog(t)
	s.config.AgentToken = "synthetic"
	s.config.RequireCallerToken = true
	tokenAgent(t, s, "synthetic")
	seedLookupRow(t, s, "from-db", db.Checkpoint{Namespace: "tenant-a", EngineFlags: []string{"--api-key", "ArgumentCanary"}})
	for _, path := range []string{"demo", "?namespace=tenant-b", "?namespace=tenant-a", "?source=db", "from-db"} {
		w := httptest.NewRecorder()
		url := "/api/v1/checkpoints"
		if !strings.HasPrefix(path, "?") {
			url += "/"
		}
		s.Handler().ServeHTTP(w, httptest.NewRequestWithContext(t.Context(), "GET", url+path, http.NoBody))
		if w.Code != 200 || strings.Contains(w.Body.String(), "ArgumentCanary") {
			t.Errorf("%s returned status %d or confidential arguments", path, w.Code)
		}
		if strings.Contains(path, "tenant-") && strings.Contains(w.Body.String(), `"id":"demo"`) != strings.Contains(path, "tenant-a") {
			t.Errorf("bad namespace filter for %s", path)
		}
	}
}

func TestBindRestorePod(t *testing.T) {
	const manifest = `
spec:
  nodeName: __NODE_NAME__
  containers:
  - name: restore
    env:
    - name: CHECKPOINT_ID
      value: "__CHECKPOINT_ID__"
  volumes:
  - name: gpu
    hostPath:
      path: /snapshots/__CHECKPOINT_ID__/gpushare
`
	var p corev1.Pod
	if err := bindRestorePod(manifest, "worker", "a__20261217-010203", &p); err != nil {
		t.Fatal(err)
	}
	if p.Spec.NodeName != "worker" || p.Spec.Containers[0].Env[0].Value != "a__20261217-010203" || p.Spec.Volumes[0].HostPath.Path != "/snapshots/a__20261217-010203/gpushare" {
		t.Fatal("incorrect restore pod bindings")
	}
}
