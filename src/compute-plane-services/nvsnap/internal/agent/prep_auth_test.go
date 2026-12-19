// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

func TestPrepCapabilityOnlyStartsAndPollsItsOwnAdmission(t *testing.T) {
	const secret = "synthetic-agent-key"
	const start = "/v1/restore/prep"
	p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "tenant", Name: "worker", UID: "pod-uid"}, Spec: corev1.PodSpec{NodeName: "node"}}
	req := PrepRequest{PodUID: "tenant__" + strings.Repeat("a", 32), CaptureHash: strings.Repeat("b", 64), CaptureNode: "node", Mounts: []checkpointstore.VolumeMeta{{Name: "source", MountPath: "/work"}}}
	body, _ := json.Marshal(req)
	a := &Agent{config: Config{AuthMode: AuthRequired, AuthToken: secret, NodeName: "node"}, log: quietLog(), captureBackend: scopedBackend{ns: p.Namespace, uid: "ns-uid"}}
	a.prepJobs = NewPrepJobManager(&fakePreparer{}, a.log)
	atAdmission := p.DeepCopy()
	atAdmission.UID = "" // assigned only after admission
	tok, err := a.mountPrepToken(atAdmission, req.PodUID, req.CaptureHash, req.CaptureNode, req.Mounts)
	if err != nil || tok == "" || strings.Contains(tok, secret) {
		t.Fatal("missing or overprivileged credential")
	}
	p.Spec.InitContainers = []corev1.Container{{Name: webhook.MountPrepContainerName, Env: []corev1.EnvVar{{Name: "NVSNAP_PREP_TOKEN", Value: tok}}}}
	a.kubeClient = fake.NewSimpleClientset(p, &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: p.Namespace, UID: "ns-uid"}})
	router := a.newRouter()
	t.Cleanup(func() { SetOutboundToken("") })
	do := func(method, path, token, uid string, data []byte, want int) {
		t.Helper()
		r := httptest.NewRequestWithContext(t.Context(), method, path, bytes.NewReader(data))
		r.Header.Set("Authorization", "Bearer "+token)
		r.Header.Set("X-NVSnap-Pod-Name", p.Name)
		r.Header.Set("X-NVSnap-Pod-UID", uid)
		w := httptest.NewRecorder()
		router.ServeHTTP(w, r)
		if w.Code != want {
			t.Errorf("%s %s got %d want %d. %s", method, path, w.Code, want, w.Body.String())
		}
	}
	poll := start + "/" + req.PodUID
	for _, route := range []struct{ method, path string }{
		{"DELETE", poll}, {"GET", start + "/different"}, {"POST", "/v1/restore/overlay"},
		{"GET", "/v1/checkpoints"}, {"DELETE", "/v1/checkpoints/example"}, {"POST", "/v1/checkpoint"}, {"POST", "/v1/restore"},
	} {
		do(route.method, route.path, tok, string(p.UID), body, http.StatusUnauthorized)
	}
	expired, err := signPrep(secret, atAdmission, req, time.Now().Add(-time.Minute))
	if err != nil {
		t.Fatal(err)
	}
	do("POST", start, expired, string(p.UID), body, http.StatusUnauthorized)
	do("GET", poll, expired, string(p.UID), nil, http.StatusUnauthorized)
	do("POST", start, tok+"x", string(p.UID), body, http.StatusUnauthorized)
	do("POST", start, tok, "old-pod", body, http.StatusUnauthorized)
	for _, field := range []string{req.CaptureNode, req.CaptureHash, req.PodUID, "/work"} {
		changed := bytes.Replace(body, []byte(field), []byte("other"), 1)
		do("POST", start, tok, string(p.UID), changed, http.StatusUnauthorized)
	}
	if _, ok := a.prepJobs.Status(req.PodUID); ok {
		t.Fatal("unauthorized call started prep")
	}
	do("POST", start, tok, string(p.UID), body, http.StatusAccepted)
	do("GET", poll, tok, string(p.UID), nil, http.StatusOK)
	do("POST", start, tok, string(p.UID), body, http.StatusAccepted)
	// A second AdmissionReview can ask for the same operation and job
	// name. Its token must not grant access to the original job.
	other, err := a.mountPrepToken(atAdmission, req.PodUID, req.CaptureHash, req.CaptureNode, req.Mounts)
	if err != nil {
		t.Fatal(err)
	}
	do("GET", poll, other, string(p.UID), nil, http.StatusUnauthorized)
	do("POST", start, other, string(p.UID), body, http.StatusUnauthorized)

	// A replacement may carry a copy of the original pod spec and token.
	replacement := p.DeepCopy()
	replacement.UID = "new-uid"
	if _, err = a.kubeClient.CoreV1().Pods(p.Namespace).Update(t.Context(), replacement, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	do("POST", start, tok, string(replacement.UID), body, http.StatusUnauthorized)
	do("GET", poll, tok, string(replacement.UID), nil, http.StatusUnauthorized)
	// Even on first use a key derived from a supplied pod UID must
	// match the actual pod on this node.
	withUID := req
	withUID.PodUID = string(p.UID)
	bound, err := a.mountPrepToken(p, withUID.PodUID, req.CaptureHash, req.CaptureNode, req.Mounts)
	if err != nil {
		t.Fatal(err)
	}
	replacement.Spec.InitContainers[0].Env[0].Value = bound
	if _, err = a.kubeClient.CoreV1().Pods(p.Namespace).Update(t.Context(), replacement, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(withUID)
	do("POST", start, bound, string(replacement.UID), raw, http.StatusUnauthorized)
	for _, field := range []string{"different node", "different admission", "terminating"} {
		cp := p.DeepCopy()
		switch field {
		case "different node":
			cp.Spec.NodeName = "other"
		case "different admission":
			cp.Spec.InitContainers[0].Env[0].Value = "other"
		case "terminating":
			now := metav1.Now()
			cp.DeletionTimestamp = &now
		}
		if _, err := a.kubeClient.CoreV1().Pods(cp.Namespace).Update(t.Context(), cp, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		do("POST", start, tok, string(p.UID), body, http.StatusUnauthorized)
	}
}

func TestPrepCapabilityRejectsForeignJobKeys(t *testing.T) {
	// AdmissionReview itself is not proof of identity. An arbitrary
	// supplied pod UID must not alias a different namespace's key.
	const job = "victim__11111111111111111111111111111111"
	p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "tenant", Name: "worker"}}
	a := &Agent{config: Config{AuthToken: "synthetic"}}
	for _, uid := range []string{"", job} {
		p.UID = types.UID(uid)
		if token, err := a.mountPrepToken(p, job, strings.Repeat("a", 64), "node", nil); err == nil || token != "" {
			t.Error("signed another namespace's job key")
		}
	}
}

// An authorization check can race cleanup and another first POST.
// LoadOrStore and the status read must check the actual job they see.
func TestPrepJobReplacementRechecksGrant(t *testing.T) {
	m := NewPrepJobManager(&fakePreparer{}, quietLog())
	req := PrepRequest{PodUID: "key", CaptureHash: strings.Repeat("c", 64)}
	first := context.WithValue(t.Context(), prepOwnerKey{}, prepOwner{1})
	second := context.WithValue(t.Context(), prepOwnerKey{}, prepOwner{2})
	if st := m.Start(first, req); st.State != PrepStateReady {
		t.Fatal(st)
	}
	if err := m.Cleanup(req.PodUID); err != nil {
		t.Fatal(err)
	}
	if st := m.Start(second, req); st.State != PrepStateReady {
		t.Fatal(st)
	}
	if st := m.Start(first, req); st.State != PrepStateFailed {
		t.Fatal("stale grant reused a replacement job")
	}
	if _, ok := m.statusFor(req.PodUID, ownerFromContext(first)); ok {
		t.Fatal("stale grant read a replacement job")
	}
	if _, ok := m.statusFor(req.PodUID, ownerFromContext(second)); !ok {
		t.Fatal("current grant lost access to its job")
	}
}
