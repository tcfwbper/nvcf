// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// nvsnap#59: content-addressed checkpoint lookup endpoint.

package server

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/db"
)

// lookupCheckpointRequest is the JSON body for POST /lookup. Callers
// describe the workload they're about to run (image + model + flags +
// driver) and ask if any catalog row matches. Used by NVCA's Hook A
// to dedup checkpoints across function-version-IDs.
//
// namespace and imageRef are both required. An unscoped query could
// scan the entire catalog. Other fields narrow the match; an empty
// modelID or driverMajor means "match anything for that field". An
// empty engineFlags slice means "only match rows that also have no
// flags" (because we don't want to accidentally restore from a flag
// superset that the requesting workload isn't compatible with).
type lookupCheckpointRequest struct {
	Namespace   string   `json:"namespace"`
	ImageRef    string   `json:"imageRef"`
	ModelID     string   `json:"modelId,omitempty"`
	EngineFlags []string `json:"engineFlags,omitempty"`
	DriverMajor int      `json:"driverMajor,omitempty"`
	Limit       int      `json:"limit,omitempty"` // 0 = default 10, max 100
}

// lookupCheckpointMatch is one row of the lookup response. Just the
// fields NVCA actually needs to decide "restore from this" — the rest
// of CatalogInfo is accessible via GET /api/v1/checkpoints/{id}.
type lookupCheckpointMatch struct {
	// Namespace is the live destination authorized for this match.
	Namespace      string    `json:"namespace"`
	Hash           string    `json:"hash"`
	CheckpointID   string    `json:"checkpointId"`
	CapturedAt     time.Time `json:"capturedAt"`
	CapturedOnNode string    `json:"capturedOnNode"`
	ImageRef       string    `json:"imageRef"`
	ImageDigest    string    `json:"imageDigest,omitempty"`
	ModelID        string    `json:"modelId,omitempty"`
	GPUType        string    `json:"gpuType,omitempty"`
	DriverVersion  string    `json:"driverVersion,omitempty"`
}

type lookupCheckpointResponse struct {
	Matches []lookupCheckpointMatch `json:"matches"`
}

// lookupCheckpoint serves POST /api/v1/checkpoints/lookup. Returns
// matching catalog rows sorted by capturedAt descending (freshest
// first). Empty response is 200 with matches=[] — a 404 would be
// wrong (the query succeeded, there just isn't a hit).
func (s *Server) lookupCheckpoint(w http.ResponseWriter, r *http.Request) {
	var req lookupCheckpointRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		s.writeError(w, http.StatusBadRequest, "invalid json: "+err.Error())
		return
	}
	if req.ImageRef == "" {
		s.writeError(w, http.StatusBadRequest, "imageRef is required")
		return
	}

	if req.Namespace == "" {
		s.writeError(w, http.StatusBadRequest, "namespace is required")
		return
	}
	if s.catalog == nil {
		s.writeError(w, http.StatusServiceUnavailable, "checkpoint lookup unavailable")
		return
	}
	limit := req.Limit
	if limit <= 0 {
		limit = 10
	}
	limit = min(limit, 100)
	dest, err := s.lookupDestination(r.Context(), req.Namespace)
	if err != nil {
		s.writeError(w, http.StatusServiceUnavailable, "checkpoint scope unavailable")
		return
	}
	resp := lookupCheckpointResponse{Matches: make([]lookupCheckpointMatch, 0, limit)}
	// An older capture may belong to a deployment whose namespace has
	// gone away. Filter by content in SQL and authorize each result against
	// the destination, continuing past ineligible pages.
	const page = 100
	criteria := db.LookupCriteria{
		ImageRef: req.ImageRef, ModelID: req.ModelID, EngineFlags: req.EngineFlags,
		DriverMajor: req.DriverMajor, Limit: page,
	}
	var authorized map[string]string
	for offset := 0; dest.UID != "" && len(resp.Matches) < limit; offset += page {
		rows, listErr := s.catalog.LookupCheckpointPage(r.Context(), criteria, offset)
		if listErr != nil {
			s.writeError(w, http.StatusInternalServerError, "lookup failed: "+listErr.Error())
			return
		}
		for i := range rows {
			if len(resp.Matches) >= limit {
				break
			}
			// The first hit costs one GET. If a common image needs a
			// longer search, avoid a separate API call per candidate.
			if i == 1 && len(rows) > 4 && authorized == nil {
				authorized, err = s.lookupManifestSources(r.Context(), dest)
				if err != nil {
					s.writeError(w, http.StatusServiceUnavailable, "checkpoint scope unavailable")
					return
				}
			}
			row := &rows[i]
			ok, scopeErr := s.lookupScopeMatches(r.Context(), dest, row, authorized)
			if scopeErr != nil {
				s.writeError(w, http.StatusServiceUnavailable, "checkpoint scope unavailable")
				return
			}
			if !ok {
				continue
			}
			// CapturedAt is the time the checkpoint completed — use
			// CompletedAt when present, fall back to CreatedAt.
			capturedAt := row.CreatedAt
			if row.CompletedAt != nil {
				capturedAt = *row.CompletedAt
			}
			resp.Matches = append(resp.Matches, lookupCheckpointMatch{
				Namespace:      dest.Namespace,
				Hash:           row.Hash,
				CheckpointID:   row.ID,
				CapturedAt:     capturedAt,
				CapturedOnNode: row.NodeName,
				ImageRef:       row.ImageRef,
				ImageDigest:    row.ImageDigest,
				ModelID:        row.ModelID,
				GPUType:        row.GPUType,
				DriverVersion:  row.DriverVersion,
			})
		}
		if len(rows) < page {
			break
		}
	}
	s.writeJSON(w, http.StatusOK, resp)
}

// checkWarmHash authorizes the exact hash NVCA saved for a function.
// Do not fall back to the detail endpoint's agent or CRD views. Existence
// alone does not establish that a restore would be admitted.
func (s *Server) checkWarmHash(w http.ResponseWriter, r *http.Request, hash string) {
	ns := r.URL.Query().Get("namespace")
	if ns == "" || hash == "" {
		s.writeError(w, http.StatusBadRequest, "namespace and hash are required")
		return
	}
	if s.catalog == nil {
		s.writeError(w, http.StatusServiceUnavailable, "checkpoint lookup unavailable")
		return
	}
	rows, err := s.catalog.ListByHash(hash)
	if err != nil {
		s.writeError(w, http.StatusServiceUnavailable, "checkpoint lookup unavailable")
		return
	}
	dest, err := s.lookupDestination(r.Context(), ns)
	if err != nil {
		s.writeError(w, http.StatusServiceUnavailable, "checkpoint scope unavailable")
		return
	}
	for i := range rows {
		row := &rows[i]
		if dest.UID == "" || row.Status != "Completed" || row.WorkloadType == checkpointstore.InstanceCaptureWorkloadType ||
			(row.PVCPromoteState != "" && row.PVCPromoteState != db.PVCPromoteStateReady) {
			continue
		}
		ok, scopeErr := s.lookupScopeMatches(r.Context(), dest, row, nil)
		if scopeErr != nil {
			s.writeError(w, http.StatusServiceUnavailable, "checkpoint scope unavailable")
			return
		}
		if ok {
			s.writeJSON(w, http.StatusOK, map[string]any{"hash": hash, "namespace": ns, "restoreEligible": true})
			return
		}
	}
	s.writeError(w, http.StatusNotFound, "no eligible checkpoint")
}

// A source namespace can disappear or be recreated under another tenant.
// Only the destination's live identity and the recorded source are relevant.
func (s *Server) lookupDestination(ctx context.Context, name string) (checkpointstore.FilesystemScope, error) {
	var empty checkpointstore.FilesystemScope
	if s.kubeClient == nil {
		return empty, errors.New("no namespace reader")
	}
	current, err := s.kubeClient.CoreV1().Namespaces().Get(ctx, name, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return empty, nil
	}
	if err != nil {
		return empty, err
	}
	scope := checkpointstore.NewFilesystemScope(current, s.config.TenantLabel)
	if scope.Namespace != name {
		return empty, nil
	}
	return scope, nil
}

// lookupManifestSources keeps only the authorized source name per hash.
// A blank value means a manifest was found but it cannot be restored.
// Each page belongs to the same list snapshot.
func (s *Server) lookupManifestSources(ctx context.Context, scope checkpointstore.FilesystemScope) (map[string]string, error) {
	ns := cmp.Or(s.config.ManifestNamespace, captureManifestNamespace)
	opts := metav1.ListOptions{LabelSelector: checkpointstore.CMLabelKind + "=" + checkpointstore.CMLabelKindCapture, Limit: 100}
	sources := make(map[string]string)
	for {
		page, err := s.kubeClient.CoreV1().ConfigMaps(ns).List(ctx, opts)
		if err != nil {
			return nil, err
		}
		for i := range page.Items {
			cm := &page.Items[i]
			hash := cm.Annotations[checkpointstore.CMAnnotationHash]
			if hash != "" && cm.Name == checkpointstore.CMNameFor(hash) {
				sources[hash] = authorizedManifestSource(scope, cm, hash)
			}
		}
		if page.Continue == "" {
			return sources, nil
		}
		opts.Continue = page.Continue
	}
}

func (s *Server) lookupScopeMatches(ctx context.Context, scope checkpointstore.FilesystemScope, row *db.Checkpoint, sources map[string]string) (bool, error) {
	if row.Namespace == "" || (row.Namespace != scope.Namespace && scope.Tenant == "" && scope.Function == "") {
		return false, nil
	}
	if sources != nil {
		if source, found := sources[row.Hash]; found || row.Namespace != scope.Namespace {
			return source == row.Namespace, nil
		}
		// A missing label cannot authorize a legacy same-name restore.
		// Only an explicit NotFound below can establish absence.
	}
	ns := cmp.Or(s.config.ManifestNamespace, captureManifestNamespace)
	cm, err := s.kubeClient.CoreV1().ConfigMaps(ns).Get(ctx, checkpointstore.CMNameFor(row.Hash), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		// Legacy local CRIU registrations need no filesystem manifest.
		// They do not establish authority to restore into another namespace.
		return row.Namespace == scope.Namespace &&
			!strings.HasPrefix(row.Message, "rootfs-only capture") &&
			!strings.HasPrefix(row.Message, "Rootfs capture committed"), nil
	}
	if err != nil {
		return false, err
	}
	return authorizedManifestSource(scope, cm, row.Hash) == row.Namespace, nil
}

func authorizedManifestSource(scope checkpointstore.FilesystemScope, cm *corev1.ConfigMap, hash string) string {
	if cm.DeletionTimestamp != nil || cm.Annotations[checkpointstore.CMRetiring] != "" || cm.Annotations[checkpointstore.CMAnnotationHash] != hash {
		return ""
	}
	var m checkpointstore.Manifest
	if json.Unmarshal([]byte(cm.Data[checkpointstore.CMDataKey]), &m) != nil || m.Hash != hash {
		return ""
	}
	source := m.SourcePodMeta[checkpointstore.SourceNamespaceMetaKey]
	if source == "" || m.SourcePodMeta[checkpointstore.InstanceCaptureMetaKey] == "true" {
		return ""
	}
	if m.CaptureMethod == "criu" {
		recorded := m.SourcePodMeta[checkpointstore.CRIUScopeMetaKey]
		// Keep the function-version and namespace UID forms used by the
		// agent's criuGroupScopeFresh in sync.
		want := "namespace/" + scope.Namespace + "/" + scope.UID
		if scope.Function != "" {
			want = "function-version/" + scope.Function
		}
		tenant, stamped := m.SourcePodMeta[checkpointstore.SourceTenantMetaKey]
		if (source != scope.Namespace || stamped) && tenant != scope.Tenant {
			return ""
		}
		if recorded == want {
			return source
		}
	} else if (m.CaptureMethod == "rootfs" || m.CaptureMethod == "cachedir" || m.CaptureMethod == "") && scope.Allows(m.SourcePodMeta) {
		return source
	}
	return ""
}
