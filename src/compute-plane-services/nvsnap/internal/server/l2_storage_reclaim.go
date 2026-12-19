// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package server

import (
	"context"
	"fmt"
	"strings"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
)

// Keep the objects verified on the first read. Neither a missing claim
// nor one later created under the same name can authorize a delete.
type l2Claim struct {
	claim  *corev1.PersistentVolumeClaim
	volume *corev1.PersistentVolume
}

func (s *Server) l2ClaimRecord(ctx context.Context, ns, hash string) (*corev1.ConfigMap, error) {
	recordNS := s.config.L2Namespace
	if recordNS == "" {
		recordNS = captureManifestNamespace
	}
	return checkpointstore.CaptureClaimRecord(ctx, s.kubeClient, recordNS, hash, ns)
}

// A replacement can carry the same labels and point at a new volume.
// Once we have recorded a name, never retire a different UID for it.
func replacedClaim(cm *corev1.ConfigMap, c *corev1.PersistentVolumeClaim) bool {
	name := c.Namespace + "/" + c.Name
	if cm == nil || cm.Data["uid-"+string(c.UID)] == name {
		return false
	}
	for key, value := range cm.Data {
		if value == name && strings.HasPrefix(key, "uid-") {
			return true
		}
	}
	return false
}

func (s *Server) l2CaptureClaim(ctx context.Context, ns, name, hash string) (l2Claim, error) {
	c, err := s.kubeClient.CoreV1().PersistentVolumeClaims(ns).Get(ctx, name, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return l2Claim{}, nil
	}
	if err != nil {
		return l2Claim{}, fmt.Errorf("claim %s/%s: %w", ns, name, err)
	}
	if !checkpointstore.IsCaptureClaim(c, hash) {
		return l2Claim{}, fmt.Errorf("claim %s/%s does not identify this capture", ns, name)
	}
	record, err := s.l2ClaimRecord(ctx, ns, hash)
	if err != nil {
		return l2Claim{}, err
	}
	if replacedClaim(record, c) {
		return l2Claim{}, fmt.Errorf("claim %s/%s was replaced", ns, name)
	}
	pv, err := s.boundL2Volume(ctx, c)
	return l2Claim{claim: c, volume: pv}, err
}

// Use the exact claim just validated. Re-fetching by name might select a
// replacement's volume after the ownership check.
func (s *Server) boundL2Volume(ctx context.Context, c *corev1.PersistentVolumeClaim) (*corev1.PersistentVolume, error) {
	if c.Spec.VolumeName == "" {
		return nil, nil // not bound: no volume to hand back
	}
	pv, err := s.kubeClient.CoreV1().PersistentVolumes().Get(ctx, c.Spec.VolumeName, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("volume %s of claim %s/%s: %w", c.Spec.VolumeName, c.Namespace, c.Name, err)
	}
	if isNvsnapView(pv) {
		return nil, nil
	}
	if err := provisionedFor(c, pv); err != nil {
		return nil, err
	}
	return pv, nil
}

// annProvisionedBy is set by the external provisioner on every PV it
// creates for a claim.
const annProvisionedBy = "pv.kubernetes.io/provisioned-by"

// provisionedFor reports why pv is not the volume a provisioner created
// for nvsnap's claim c, or nil when it is: c is nvsnap's, pv was
// dynamically provisioned, its storage class is c's, and it is bound to c
// (claimRef namespace, name and UID). A claim can name in spec.volumeName
// a PV it does not hold (a Pending claim naming another service's
// volume); handing that PV back would destroy the other claim's storage.
func provisionedFor(c *corev1.PersistentVolumeClaim, pv *corev1.PersistentVolume) error {
	where := fmt.Sprintf("PV %s named by claim %s/%s", pv.Name, c.Namespace, c.Name)
	if c.Labels["app.kubernetes.io/managed-by"] != "nvsnap" {
		return fmt.Errorf("%s: claim is not nvsnap's; volume kept", where)
	}
	ref := pv.Spec.ClaimRef
	if ref == nil || ref.Namespace != c.Namespace || ref.Name != c.Name || ref.UID == "" || ref.UID != c.UID {
		return fmt.Errorf("%s: PV is not bound to that claim; volume kept", where)
	}
	if pv.Annotations[annProvisionedBy] == "" {
		return fmt.Errorf("%s: PV was not dynamically provisioned; volume kept", where)
	}
	if c.Spec.StorageClassName != nil && pv.Spec.StorageClassName != *c.Spec.StorageClassName {
		return fmt.Errorf("%s: PV storage class %q is not the claim's %q; volume kept", where, pv.Spec.StorageClassName, *c.Spec.StorageClassName)
	}
	return nil
}

// reclaimL2Clones reclaims the capture namespace's per-pod RWO clones,
// plus reader clones in other namespaces only if there is one unambiguous
// promote. A static view is not a clone and holds no storage of its own.
func (s *Server) reclaimL2Clones(ctx context.Context, ns, hash string, includeElsewhere bool) error {
	short := checkpointstore.ShortHash(hash)
	roxName := "rox-" + short
	sel := "nvsnap.io/hash-short=" + short + ",nvsnap.io/namespace"
	pvcs, err := s.kubeClient.CoreV1().PersistentVolumeClaims("").List(ctx, metav1.ListOptions{LabelSelector: sel})
	if err != nil {
		return fmt.Errorf("list rox claims: %w", err)
	}
	record, err := s.l2ClaimRecord(ctx, ns, hash)
	if err != nil {
		return err
	}
	for i := range pvcs.Items {
		c := &pvcs.Items[i]
		here := c.Namespace == ns && checkpointstore.IsPerPodClone(c, hash)
		remote := includeElsewhere && c.Namespace != ns && c.Name == roxName && c.Labels["nvsnap.io/namespace"] == c.Namespace
		if !here && !remote {
			continue
		}
		if replacedClaim(record, c) || (remote && !checkpointstore.IsCaptureClaim(c, hash)) {
			return fmt.Errorf("reader claim %s/%s does not identify this capture", c.Namespace, c.Name)
		}
		pv, err := s.boundL2Volume(ctx, c)
		if err != nil {
			return err
		}
		if c.Spec.VolumeName != "" && pv == nil {
			gone, err := s.claimVolumeGone(ctx, c)
			if err != nil {
				return err
			}
			if !gone {
				continue // bound to a static view: not a clone's own volume
			}
			// Its PV is gone, so it holds no storage; left, it would stay
			// Pending or Lost after the record is removed. Removed only
			// as read (UID, resourceVersion), so a claim re-created or
			// re-bound since is kept.
			uid, rv := c.UID, c.ResourceVersion
			err = s.kubeClient.CoreV1().PersistentVolumeClaims(c.Namespace).Delete(ctx, c.Name,
				metav1.DeleteOptions{Preconditions: &metav1.Preconditions{UID: &uid, ResourceVersion: &rv}})
			if err != nil && !apierrors.IsNotFound(err) {
				return fmt.Errorf("delete clone claim %s/%s of a gone PV: %w", c.Namespace, c.Name, err)
			}
			continue
		}
		if pv != nil {
			if err := checkpointstore.ReclaimObservedVolume(ctx, s.kubeClient, pv, types.NamespacedName{Namespace: c.Namespace, Name: c.Name}, short, s.log); err != nil {
				return fmt.Errorf("PV %s of claim %s/%s reclaim: %w", pv.Name, c.Namespace, c.Name, err)
			}
		}
		// The claim goes only after its volume was handed back, and only
		// here: the shared-volume delete never removes a clone, so one
		// cloned after this list keeps its claim (and its volume a
		// pointer) instead of being removed with its storage Retain.
		pre := metav1.Preconditions{UID: &c.UID, ResourceVersion: &c.ResourceVersion}
		if err := s.kubeClient.CoreV1().PersistentVolumeClaims(c.Namespace).Delete(ctx, c.Name, metav1.DeleteOptions{Preconditions: &pre}); err != nil && !apierrors.IsNotFound(err) {
			return fmt.Errorf("delete clone claim %s/%s: %w", c.Namespace, c.Name, err)
		}
	}
	return nil
}

// claimVolumeGone reports whether the PV c names no longer exists.
func (s *Server) claimVolumeGone(ctx context.Context, c *corev1.PersistentVolumeClaim) (bool, error) {
	_, err := s.kubeClient.CoreV1().PersistentVolumes().Get(ctx, c.Spec.VolumeName, metav1.GetOptions{})
	switch {
	case apierrors.IsNotFound(err):
		return true, nil
	case err != nil:
		return false, fmt.Errorf("volume %s of claim %s/%s: %w", c.Spec.VolumeName, c.Namespace, c.Name, err)
	}
	return false, nil
}

// Once a claim disappears, only its recorded UID or a previously
// verified reclaim attempt can authorize a handoff. A matching name
// alone keeps the catalog row for investigation and a later retry.
func (s *Server) reclaimReleasedL2Volumes(ctx context.Context, ns, hash string, claims ...string) error {
	short := checkpointstore.ShortHash(hash)
	cm, err := s.l2ClaimRecord(ctx, ns, hash)
	if err != nil {
		return fmt.Errorf("read capture claim record: %w", err)
	}
	pvs, err := s.kubeClient.CoreV1().PersistentVolumes().List(ctx, metav1.ListOptions{})
	if err != nil {
		return err
	}
	want := map[string]bool{}
	for _, c := range claims {
		want[c] = true
	}
	var errs []string
	for i := range pvs.Items {
		pv := &pvs.Items[i]
		ref := pv.Spec.ClaimRef
		if ref == nil ||
			pv.Spec.PersistentVolumeReclaimPolicy != corev1.PersistentVolumeReclaimRetain || isNvsnapView(pv) ||
			pv.Annotations[annProvisionedBy] == "" {
			continue
		}
		// A namespaced or per-pod clone is ours only with an exact receipt.
		recorded := cm != nil && ref.UID != "" && cm.Data["uid-"+string(ref.UID)] == ref.Namespace+"/"+ref.Name
		if !recorded && (ref.Namespace != ns || !want[ref.Name]) {
			continue
		}
		if pv.Status.Phase != corev1.VolumeReleased {
			errs = append(errs, fmt.Sprintf("PV %s has not been released", pv.Name))
			continue
		}
		if !recorded && pv.Labels["nvsnap.io/reclaim-pending"] != short {
			errs = append(errs, fmt.Sprintf("PV %s kept: cannot verify deleted claim %s/%s (UID %s)", pv.Name, ns, ref.Name, ref.UID))
			continue
		}
		if err := checkpointstore.ReclaimObservedVolume(ctx, s.kubeClient, pv, types.NamespacedName{Namespace: ref.Namespace, Name: ref.Name}, short, s.log); err != nil {
			errs = append(errs, fmt.Sprintf("%s: %v", pv.Name, err))
		}
	}
	if len(errs) > 0 {
		return fmt.Errorf("%s", strings.Join(errs, "; "))
	}
	if cm != nil {
		if cm.UID == "" || cm.ResourceVersion == "" {
			return fmt.Errorf("capture claim record %s lacks deletion preconditions", cm.Name)
		}
		pre := metav1.Preconditions{UID: &cm.UID, ResourceVersion: &cm.ResourceVersion}
		if err := s.kubeClient.CoreV1().ConfigMaps(cm.Namespace).Delete(ctx, cm.Name, metav1.DeleteOptions{Preconditions: &pre}); err != nil && !apierrors.IsNotFound(err) {
			return fmt.Errorf("delete capture claim record: %w", err)
		}
	}
	return nil
}

// isNvsnapView reports whether pv is a static view nvsnap minted over
// another PV's volume (checkpointstore.SharedVolumePromoter).
func isNvsnapView(pv *corev1.PersistentVolume) bool {
	return pv.Labels["app.kubernetes.io/managed-by"] == "nvsnap" && strings.HasSuffix(pv.Labels["nvsnap.io/role"], "-shared")
}
