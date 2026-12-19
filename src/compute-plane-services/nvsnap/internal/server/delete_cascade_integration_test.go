/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Integration tests for the deleteCheckpoint hash-keyed cascade
// (nvsnap#137). This is the acceptance bar that should have caught
// yesterday's premature close of #137: assert that after a single
// DELETE call, EVERY related resource is gone — catalog rows
// sharing the hash, L2 PVCs, VolumeSnapshot, promote Lease,
// GPUCheckpoint CRDs.
//
// If a regression strips a cleanup step (refactor, accidental
// short-circuit, missed RBAC), one of these assertions fails
// before the change reaches main.

package server

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	coordv1 "k8s.io/api/coordination/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/dynamic/fake"
	kubefake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/db"
)

// newCascadeTestServer is a richer fixture than newTestServerWithCatalog:
// it pre-loads the fake K8s clients with PVCs / VolumeSnapshots /
// GPUCheckpoint CRDs / Leases so the cascade has something concrete
// to delete and the assertions can verify their absence afterwards.
func newCascadeTestServer(
	t *testing.T,
	hash string,
	namespace string,
	rowIDs []string,
) *Server {
	t.Helper()

	short := checkpointstore.ShortHash(hash) // canonical — never assume length

	// Pre-seed K8s with PVCs, snapshot, lease the cascade should kill.
	rox := boundClaim(hash, namespace, "rox-"+short, "", nil)
	rwx := boundClaim(hash, namespace, "rwx-"+short, "", nil)
	duration := int32(30)
	holder := "crashed"
	lease := &coordv1.Lease{
		ObjectMeta: metav1.ObjectMeta{Name: "nvsnap-promote-" + short, Namespace: namespace, UID: "lease", ResourceVersion: "1",
			Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap", "nvsnap.io/lease-kind": "pvc-promote"}},
		Spec: coordv1.LeaseSpec{HolderIdentity: &holder, RenewTime: &metav1.MicroTime{Time: time.Now().Add(-time.Hour)}, LeaseDurationSeconds: &duration},
	}
	// Capture manifest CM — ALWAYS in captureManifestNamespace (nvsnap-system),
	// NOT the source pod's namespace. This is the Reconciler's source of
	// truth; the cascade must delete it to stop row resurrection.
	captureCM := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{
			Name:        checkpointstore.CMNameFor(hash),
			Namespace:   captureManifestNamespace,
			Labels:      map[string]string{checkpointstore.CMLabelKind: checkpointstore.CMLabelKindCapture},
			Annotations: map[string]string{checkpointstore.CMAnnotationHash: hash},
		},
	}
	kubeClient := kubefake.NewSimpleClientset(rox, rwx, lease, captureCM)

	// Dynamic client carries the VolumeSnapshot + GPUCheckpoint CRDs.
	scheme := runtime.NewScheme()
	gvrToListKind := map[schema.GroupVersionResource]string{
		volumeSnapshotGVR: "VolumeSnapshotList",
		checkpointGVR:     "GPUCheckpointList",
	}
	snap := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "snapshot.storage.k8s.io/v1",
		"kind":       "VolumeSnapshot",
		"metadata": map[string]any{"name": "snap-" + short, "namespace": namespace, "uid": "snapshot", "resourceVersion": "2",
			"annotations": map[string]any{"nvsnap.io/capture-hash": hash},
			"labels":      map[string]any{"app.kubernetes.io/managed-by": "nvsnap", "nvsnap.io/per-capture": "true"}},
		"spec": map[string]any{"source": map[string]any{"persistentVolumeClaimName": "rwx-" + short}},
	}}
	objs := []runtime.Object{snap}
	for _, id := range rowIDs {
		crd := &unstructured.Unstructured{Object: map[string]any{
			"apiVersion": "nvsnap.io/v1alpha1",
			"kind":       "GPUCheckpoint",
			"metadata":   map[string]any{"name": id, "namespace": namespace},
		}}
		objs = append(objs, crd)
	}
	dynClient := fake.NewSimpleDynamicClientWithCustomListKinds(scheme, gvrToListKind, objs...)

	// Catalog with all rowIDs sharing the same hash + namespace.
	d, err := db.Open(":memory:")
	if err != nil {
		t.Fatalf("open in-mem catalog: %v", err)
	}
	t.Cleanup(func() { _ = d.Close() })
	for i, id := range rowIDs {
		if err := d.UpsertCheckpoint(&db.Checkpoint{
			ID:             id,
			CheckpointID:   id,
			Hash:           hash,
			Namespace:      namespace,
			PodName:        "test-pod",
			NodeName:       "node-1",
			Status:         "Completed",
			CheckpointPath: "/var/lib/nvsnap/checkpoints/" + short + "__capture-" + string(rune('a'+i)),
			CreatedAt:      time.Now().UTC().Add(-time.Duration(i) * time.Hour),
		}); err != nil {
			t.Fatalf("seed row %s: %v", id, err)
		}
	}

	s := newTestServer()
	s.kubeClient = kubeClient
	origin := httptest.NewServer(newFakeAgent(http.StatusNotFound).handler())
	t.Cleanup(origin.Close)
	host, port, _ := splitHostPort(origin.Listener.Addr().String())
	s.config.AgentPort = mustAtoi(port)
	if _, err := kubeClient.CoreV1().Nodes().Create(t.Context(), &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}, Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: host}}}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	s.dynClient = dynClient
	s.catalog = d
	s.setupRoutes()
	return s
}

// TestDeleteCascade_SingleRow — the acceptance test for #137, now
// under the #106 hash-uniqueness invariant: the catalog enforces ONE
// row per content hash, so the #137 sibling-survival bug is
// structurally prevented (no siblings can exist). A single DELETE
// must remove the one catalog row AND all the per-hash L2 + K8s
// artifacts.
func TestDeleteCascade_SingleRow(t *testing.T) {
	hash := "deadbeefcafe0123deadbeefcafe0123deadbeefcafe0123deadbeefcafe0123"
	ns := "nvcf-backend"

	s := newCascadeTestServer(t, hash, ns, []string{"row-a"})

	// Call deleteCheckpoint on the single converged row.
	res := s.cascadeDeleteCheckpoint(context.Background(), "row-a",
		short(hash)+"__capture-a",
		mustGetRow(t, s, "row-a"))

	if !res.AnySuccess {
		t.Fatalf("AnySuccess=false; result=%+v", res)
	}

	// Catalog: the single row must be gone. #106's hash uniqueness
	// means there can be no surviving sibling — the #137 regression
	// is structurally impossible now.
	if got, _ := s.catalog.GetCheckpoint("row-a"); got != nil {
		t.Errorf("row-a still present in catalog after delete")
	}
	if res.CatalogRows != 1 {
		t.Errorf("CatalogRows=%d, want 1 (single converged row deleted)", res.CatalogRows)
	}

	// L2 PVCs gone.
	for _, name := range []string{"rox-" + short(hash), "rwx-" + short(hash)} {
		_, err := s.kubeClient.CoreV1().PersistentVolumeClaims(ns).
			Get(context.Background(), name, metav1.GetOptions{})
		if !apierrors.IsNotFound(err) {
			t.Errorf("PVC %s/%s should be NotFound after cascade; got err=%v", ns, name, err)
		}
	}
	if res.L2PVCs != 2 {
		t.Errorf("L2PVCs=%d, want 2", res.L2PVCs)
	}

	// VolumeSnapshot gone.
	_, err := s.dynClient.Resource(volumeSnapshotGVR).Namespace(ns).
		Get(context.Background(), "snap-"+short(hash), metav1.GetOptions{})
	if !apierrors.IsNotFound(err) {
		t.Errorf("snap-%s should be NotFound; got err=%v", short(hash), err)
	}
	if res.L2Snapshots != 1 {
		t.Errorf("L2Snapshots=%d, want 1", res.L2Snapshots)
	}

	// Promote Lease gone.
	_, err = s.kubeClient.CoordinationV1().Leases(ns).
		Get(context.Background(), "nvsnap-promote-"+short(hash), metav1.GetOptions{})
	if !apierrors.IsNotFound(err) {
		t.Errorf("lease nvsnap-promote-%s should be NotFound; got err=%v", short(hash), err)
	}
	if res.L2Leases != 1 {
		t.Errorf("L2Leases=%d, want 1", res.L2Leases)
	}

	// GPUCheckpoint CRD (one per row) gone.
	_, gerr := s.dynClient.Resource(checkpointGVR).Namespace(ns).
		Get(context.Background(), "row-a", metav1.GetOptions{})
	if !apierrors.IsNotFound(gerr) {
		t.Errorf("GPUCheckpoint CRD %s/row-a should be NotFound; got err=%v", ns, gerr)
	}
	if res.CRDsDeleted != 1 {
		t.Errorf("CRDsDeleted=%d, want 1", res.CRDsDeleted)
	}

	// Capture manifest CM gone (in nvsnap-system, not ns) — without this
	// the Reconciler resurrects the deleted rows on its next tick.
	_, err = s.kubeClient.CoreV1().ConfigMaps(captureManifestNamespace).
		Get(context.Background(), checkpointstore.CMNameFor(hash), metav1.GetOptions{})
	if !apierrors.IsNotFound(err) {
		t.Errorf("capture manifest CM %s should be NotFound after cascade; got err=%v",
			checkpointstore.CMNameFor(hash), err)
	}
	if res.CaptureCMs != 1 {
		t.Errorf("CaptureCMs=%d, want 1", res.CaptureCMs)
	}

}

// TestDeleteCascade_ByHashEndpoint — the new /by-hash/{hash} DELETE
// alias does the same cascade without requiring a row id.
func TestDeleteCascade_ByHashEndpoint(t *testing.T) {
	hash := "feedfacecafe0123feedfacecafe0123feedfacecafe0123feedfacecafe0123"
	ns := "nvcf-backend"

	s := newCascadeTestServer(t, hash, ns, []string{"r1"})

	req := httptest.NewRequest("DELETE", "/api/v1/checkpoints/by-hash/"+hash, http.NoBody)
	rec := httptest.NewRecorder()
	s.router.ServeHTTP(rec, req)

	if rec.Code != 204 {
		t.Fatalf("status=%d, want 204; body=%s", rec.Code, rec.Body.String())
	}

	// The single converged row is gone (#106 hash uniqueness).
	if got, _ := s.catalog.GetCheckpoint("r1"); got != nil {
		t.Errorf("row r1 still in catalog after by-hash delete")
	}

}

// TestDeleteCascade_ByHashNotFound — 404 when no rows match.
func TestDeleteCascade_ByHashNotFound(t *testing.T) {
	s := newTestServerWithCatalog(t)
	req := httptest.NewRequest("DELETE", "/api/v1/checkpoints/by-hash/0000000000000000000000000000000000000000000000000000000000000000", http.NoBody)
	rec := httptest.NewRecorder()
	s.router.ServeHTTP(rec, req)
	if rec.Code != 404 {
		t.Errorf("status=%d, want 404 for unknown hash", rec.Code)
	}
}

// TestDeleteCascade_NotFoundTolerant — re-running cascade after
// resources are already gone should NOT generate errors (operator
// re-issues DELETE during cleanup; cascade must be idempotent).
func TestDeleteCascade_NotFoundTolerant(t *testing.T) {
	hash := "abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234"
	ns := "nvcf-backend"
	s := newCascadeTestServer(t, hash, ns, []string{"row-x"})

	// First call should succeed.
	row := mustGetRow(t, s, "row-x")
	res1 := s.cascadeDeleteCheckpoint(context.Background(), "row-x",
		short(hash)+"__capture-a", row)
	if len(res1.Errors) > 0 {
		t.Errorf("first cascade had errors: %v", res1.Errors)
	}

	// Second call: catalog already empty (DeleteByHash ran), PVCs
	// gone, snapshot gone, lease gone, CRD gone. All NotFound-tolerant
	// — must report no errors.
	res2 := s.cascadeDeleteCheckpoint(context.Background(), "row-x",
		short(hash)+"__capture-a", nil) // row is nil since catalog is empty now
	if len(res2.Errors) > 0 {
		t.Errorf("idempotent second cascade had errors: %v", res2.Errors)
	}
}

// short delegates to checkpointstore.ShortHash so test assertions
// stay in sync with the production naming scheme — never assume a
// fixed length here.
func short(hash string) string {
	return checkpointstore.ShortHash(hash)
}

// mustGetRow fetches a catalog row or fails the test.
func mustGetRow(t *testing.T, s *Server, id string) *db.Checkpoint {
	t.Helper()
	row, err := s.catalog.GetCheckpoint(id)
	if err != nil {
		t.Fatalf("GetCheckpoint(%s): %v", id, err)
	}
	if row == nil {
		t.Fatalf("row %s not in catalog", id)
	}
	return row
}

func TestRetireKeepsUnrelatedSnapshotsAndLeases(t *testing.T) {
	const ns, hash = "fn", "ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12"
	short := checkpointstore.ShortHash(hash)
	for _, mode := range []string{"foreign snapshot", "other hash", "other writer", "foreign lease", "live lease", "preconditions"} {
		t.Run(mode, func(t *testing.T) {
			s := newCascadeTestServer(t, hash, ns, []string{"row"})
			ctx := t.Context()
			leases := s.kubeClient.CoordinationV1().Leases(ns)
			snaps := s.dynClient.Resource(volumeSnapshotGVR).Namespace(ns)
			lease, err := leases.Get(ctx, "nvsnap-promote-"+short, metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			snap, err := snaps.Get(ctx, "snap-"+short, metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			switch mode {
			case "foreign snapshot":
				snap.SetLabels(nil)
			case "other hash":
				snap.SetAnnotations(map[string]string{"nvsnap.io/capture-hash": hash[:63] + "0"})
			case "other writer":
				if setErr := unstructured.SetNestedField(snap.Object, "unrelated", "spec", "source", "persistentVolumeClaimName"); setErr != nil {
					t.Fatal(setErr)
				}
			case "foreign lease":
				lease.Labels = nil
			case "live lease":
				lease.Spec.RenewTime = &metav1.MicroTime{Time: time.Now()}
			case "preconditions":
				verify := func(a k8stesting.Action) (bool, runtime.Object, error) {
					pre := a.(k8stesting.DeleteAction).GetDeleteOptions().Preconditions
					uid, rv := lease.UID, lease.ResourceVersion
					if a.GetResource().Resource == "volumesnapshots" {
						uid, rv = snap.GetUID(), snap.GetResourceVersion()
					}
					if pre == nil || pre.UID == nil || *pre.UID != uid || pre.ResourceVersion == nil || *pre.ResourceVersion != rv {
						t.Errorf("unfenced %s delete", a.GetResource().Resource)
					}
					return false, nil, nil
				}
				s.kubeClient.(*kubefake.Clientset).PrependReactor("delete", "leases", verify)
				s.dynClient.(*fake.FakeDynamicClient).PrependReactor("delete", "volumesnapshots", verify)
			}
			if _, err = leases.Update(ctx, lease, metav1.UpdateOptions{}); err != nil {
				t.Fatal(err)
			}
			if _, err = snaps.Update(ctx, snap, metav1.UpdateOptions{}); err != nil {
				t.Fatal(err)
			}
			var res cascadeDeleteResult
			s.deleteL2Artifacts(ctx, ns, hash, &res)
			switch mode {
			case "preconditions":
				if len(res.Errors) > 0 || res.L2Leases != 1 || res.L2Snapshots != 1 {
					t.Fatalf("valid cleanup %+v", res)
				}
			case "foreign lease", "live lease":
				if _, err = leases.Get(ctx, lease.Name, metav1.GetOptions{}); err != nil {
					t.Errorf("lease removed: %v", err)
				}
			default:
				if _, err = snaps.Get(ctx, snap.GetName(), metav1.GetOptions{}); err != nil {
					t.Errorf("snapshot removed: %v", err)
				}
			}
		})
	}
}

func TestRetirementRequiresConfirmedNodeRemoval(t *testing.T) {
	s := newTestServerWithCatalog(t)
	k := s.kubeClient.(*kubefake.Clientset)
	ctx := t.Context()
	check := func(want bool) {
		t.Helper()
		if ok := s.deleteOnAgentNode(ctx, http.DefaultClient, "old", "checkpoint"); ok != want {
			t.Fatalf("retired = %t, want %t", ok, want)
		}
	}
	check(true)
	// A replacement or temporarily unavailable node has no agent route yet.
	if _, err := k.CoreV1().Nodes().Create(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "old", UID: "new"}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	check(false)
	s.config.AgentNamespace = "agents"
	check(false) // The DaemonSet is absent, but the Node is still present.
	k.PrependReactor("get", "nodes", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewServiceUnavailable("retry")
	})
	check(false)
}

func TestRetireLeaseInBackendNamespace(t *testing.T) {
	const hash = "deadbeefcafe0123deadbeefcafe0123deadbeefcafe0123deadbeefcafe0123"
	ctx := t.Context()
	s := newCascadeTestServer(t, hash, "workload", []string{"row"})
	s.config.L2Namespace = "backend"
	leases := s.kubeClient.CoordinationV1()
	lease, err := leases.Leases("workload").Get(ctx, "nvsnap-promote-"+short(hash), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	lease.Namespace, lease.UID = "backend", "backend-uid"
	if _, err = leases.Leases("backend").Create(ctx, lease, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	var res cascadeDeleteResult
	s.deleteL2Artifacts(ctx, "workload", hash, &res)
	if res.L2Leases != 2 || len(res.Errors) != 0 {
		t.Fatalf("cleanup %+v", res)
	}
	if _, err := leases.Leases("backend").Get(ctx, lease.Name, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Fatalf("backend lease: %v", err)
	}
}
