// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestPrepUsesOnlyTheScopedToken(t *testing.T) {
	t.Setenv("NVSNAP_AGENT_TOKEN", "broad")
	t.Setenv("NVSNAP_PREP_TOKEN", "job")
	t.Setenv("NVSNAP_PREP_NAME", "worker")
	t.Setenv("NVSNAP_PREP_UID", "pod-uid")
	var hits atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer job" || r.Header.Get("X-NVSnap-Pod-Name") != "worker" || r.Header.Get("X-NVSnap-Pod-UID") != "pod-uid" {
			t.Error("missing prep authorization")
		}
		hits.Add(1)
		if r.Method == http.MethodPost {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		_, _ = io.WriteString(w, `{"state":"ready"}`)
	}))
	defer server.Close()
	if err := startWithRetry(server.URL, prepRequest{PodUID: "tenant_job"}); err != nil {
		t.Fatal(err)
	}
	if _, err := getStatus(server.URL, "tenant_job"); err != nil || hits.Load() != 2 {
		t.Fatal("prep poll failed")
	}
	t.Setenv("NVSNAP_PREP_TOKEN", "")
	req := httptest.NewRequestWithContext(t.Context(), http.MethodGet, "/", http.NoBody)
	setAgentAuth(req)
	if req.Header.Get("Authorization") != "" {
		t.Error("used unrelated agent key")
	}
}

func TestPrepDoesNotFollowRedirects(t *testing.T) {
	t.Setenv("NVSNAP_PREP_TOKEN", "job")
	var leaked atomic.Bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/other" {
			leaked.Store(true)
			return
		}
		http.Redirect(w, r, "/other", http.StatusTemporaryRedirect)
	}))
	defer server.Close()
	if _, err := getStatus(server.URL, "tenant_job"); err == nil || leaked.Load() {
		t.Fatal("followed polling redirect")
	}
}

func TestAgentAddress(t *testing.T) {
	for raw, want := range map[string]string{
		"http://10.0.0.1:8081":                   "http://10.0.0.1:8081",
		"http://2001:db8::1:8081":                "http://[2001:db8::1]:8081",
		"http://[2001:db8::1]:8081":              "http://[2001:db8::1]:8081",
		"http://nvsnap-agent-local.ns.svc:8081/": "http://nvsnap-agent-local.ns.svc:8081",
	} {
		if got := agentAddress(raw); got != want {
			t.Errorf("got %q want %q", got, want)
		}
	}
}
