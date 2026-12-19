// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// A restore pod may start its exact admission request and poll that
// one job. It never receives the key that can authorize other routes.
type prepGrant struct {
	Namespace, Name, Job, UID string
	Nonce                     string
	Expires                   int64
	Body                      [sha256.Size]byte
}

const prepPrefix = "prep1."

// A job is bound on first use to one grant and the verified live pod.
// A second AdmissionReview with identical input gets its own nonce.
type prepOwner [sha256.Size]byte
type prepOwnerKey struct{}

func ownerFromContext(ctx context.Context) prepOwner {
	owner, _ := ctx.Value(prepOwnerKey{}).(prepOwner)
	return owner
}

func prepMAC(key, payload string) []byte {
	h := hmac.New(sha256.New, []byte(key))
	_, _ = io.WriteString(h, prepPrefix+payload)
	return h.Sum(nil)
}

func signPrep(key string, pod *corev1.Pod, req PrepRequest, expires time.Time) (string, error) {
	if key == "" || pod.Namespace == "" || req.PodUID == "" || req.CaptureHash == "" {
		return "", errors.New("missing mount-prep identity or key")
	}
	// The admission request is not proof of a pod UID. Keep supplied
	// UIDs disjoint from generated namespace-prefixed overlay keys.
	ns, _, generated := strings.Cut(req.PodUID, "_")
	if pod.UID != "" {
		if generated || req.PodUID != string(pod.UID) {
			return "", errors.New("invalid mount-prep UID")
		}
	} else if !generated || ns != pod.Namespace {
		return "", errors.New("invalid mount-prep namespace")
	}
	body, err := json.Marshal(req)
	if err != nil {
		return "", err
	}
	grant, err := json.Marshal(prepGrant{
		Namespace: pod.Namespace, Name: pod.Name, Job: req.PodUID, UID: string(pod.UID),
		Nonce: rand.Text(), Expires: expires.Unix(), Body: sha256.Sum256(body),
	})
	if err != nil {
		return "", err
	}
	b64 := base64.RawURLEncoding
	payload := b64.EncodeToString(grant)
	return prepPrefix + payload + "." + b64.EncodeToString(prepMAC(key, payload)), nil
}

func (a *Agent) mountPrepToken(pod *corev1.Pod, job, hash, node string, mounts []checkpointstore.VolumeMeta) (string, error) {
	// Allow for scheduling and image pulls before the 15-minute prep deadline.
	return signPrep(a.config.AuthToken, pod, PrepRequest{PodUID: job, CaptureHash: hash, CaptureNode: node, Mounts: mounts}, time.Now().Add(time.Hour))
}

// checkMountPrep runs before pathVarGuard. Only two exact methods and
// paths are eligible. A GET cannot start work, so status polls need no
// Kubernetes round trip.
func (a *Agent) checkMountPrep(r *http.Request) bool {
	const path = "/v1/restore/prep"
	if a.config.AuthToken == "" || r.URL.RawQuery != "" || r.URL.RawPath != "" {
		return false
	}
	header, token, ok := strings.Cut(r.Header.Get(authHeader), " ")
	if !ok || !strings.EqualFold(header, "Bearer") || !strings.HasPrefix(token, prepPrefix) || len(token) > 4096 {
		return false
	}
	payload, sig, ok := strings.Cut(token[len(prepPrefix):], ".")
	b64 := base64.RawURLEncoding.Strict()
	mac, err := b64.DecodeString(sig)
	if !ok || err != nil || !hmac.Equal(mac, prepMAC(a.config.AuthToken, payload)) {
		return false
	}
	raw, err := b64.DecodeString(payload)
	var grant prepGrant
	if err != nil || json.Unmarshal(raw, &grant) != nil || grant.Expires <= time.Now().Unix() || grant.Job == "" || grant.Namespace == "" || grant.Nonce == "" {
		return false
	}
	name, uid := r.Header.Get("X-NVSnap-Pod-Name"), r.Header.Get("X-NVSnap-Pod-UID")
	if name == "" || uid == "" || grant.Name != "" && name != grant.Name || grant.UID != "" && uid != grant.UID {
		return false
	}
	owner := prepOwner(sha256.Sum256([]byte(token + "\x00" + uid)))
	if a.prepJobs != nil {
		if v, ok := a.prepJobs.jobs.Load(grant.Job); ok && v.(*prepJob).owner != owner {
			return false
		}
	}
	*r = *r.WithContext(context.WithValue(r.Context(), prepOwnerKey{}, owner))
	if r.Method == http.MethodGet {
		return r.URL.Path == path+"/"+grant.Job
	}
	if r.Method != http.MethodPost || r.URL.Path != path || a.kubeClient == nil || a.config.NodeName == "" {
		return false
	}
	// Only an authenticated request reaches the body read. Preserve the
	// original bytes for the handler, which performs the tenant check.
	const limit = 2 << 20
	body, err := io.ReadAll(io.LimitReader(r.Body, limit+1))
	r.Body = io.NopCloser(bytes.NewReader(body))
	if err != nil || len(body) > limit || sha256.Sum256(body) != grant.Body {
		return false
	}
	// On CREATE the UID may first become available via the downward
	// API. Verify it and the token in the immutable init container spec.
	p, err := a.kubeClient.CoreV1().Pods(grant.Namespace).Get(r.Context(), name, metav1.GetOptions{})
	if err != nil || string(p.UID) != uid || p.DeletionTimestamp != nil || p.Spec.NodeName != a.config.NodeName {
		return false
	}
	for i := range p.Spec.InitContainers {
		c := &p.Spec.InitContainers[i]
		if c.Name == webhook.MountPrepContainerName {
			for _, e := range c.Env {
				if e.Name == "NVSNAP_PREP_TOKEN" && e.Value == token {
					return true
				}
			}
		}
	}
	return false
}
