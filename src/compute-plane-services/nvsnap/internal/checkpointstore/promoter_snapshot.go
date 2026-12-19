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

// SnapshotClonePromoter — the CSI VolumeSnapshot + clone L2 strategy
// (nvsnap#171). This is the original Hyperdisk-ML behavior, extracted
// verbatim from PerCapturePVCBackend so other strategies (shared-volume,
// per-pod) can slot in beside it.
//
// Promote: take a VolumeSnapshot of the populated writer PVC, wait for
// readyToUse, clone a rox-<hash> PVC from the snapshot, delete the
// writer PVC. The snapshot is the rox's lifelong dataSource (never
// deleted until the rox is GC'd). When the SC supports ReadOnlyMany
// (Hyperdisk-ML) the rox is a single shared ROX claim N pods mount; when
// it does not (EBS), each restore pod gets its own RWO clone in
// MountSpec (PerPod) — see ReadOnlyMany below.

package checkpointstore

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/dynamic"
	"k8s.io/client-go/kubernetes"
)

// volumeSnapshotGVR is the snapshot.storage.k8s.io GVR — a CRD, accessed
// via dynamic.Interface (not in client-go core).
var volumeSnapshotGVR = schema.GroupVersionResource{
	Group:    "snapshot.storage.k8s.io",
	Version:  "v1",
	Resource: "volumesnapshots",
}

// volumeSnapshotContentGVR is the cluster-scoped half of a snapshot. A
// namespace-local snapshot is pre-provisioned from the promote's content
// handle so a clone can be made in a namespace other than the capture's.
var volumeSnapshotContentGVR = schema.GroupVersionResource{
	Group:    "snapshot.storage.k8s.io",
	Version:  "v1",
	Resource: "volumesnapshotcontents",
}

// SnapshotClonePromoter implements Promoter via CSI VolumeSnapshot+clone.
type SnapshotClonePromoter struct {
	// RecordNamespace retains claim UIDs outside the workload namespaces.
	RecordNamespace string
	KubeClient      kubernetes.Interface
	DynClient       dynamic.Interface

	// StorageClass is the L2 SC the rox clone is provisioned on (same SC
	// the writer PVC used).
	StorageClass string
	// SnapshotClass is the VolumeSnapshotClass for the rwx→rox snapshot.
	SnapshotClass string

	// ReadOnlyMany reflects whether StorageClass can bind a single volume
	// ReadOnlyMany across nodes. True (Hyperdisk-ML) ⇒ one shared rox
	// claim. False (EBS) ⇒ per-pod RWO clone in MountSpec. Set from the
	// resolved StorageProfile.
	ReadOnlyMany bool

	// SnapshotTimeout caps the wait for VolumeSnapshot.ReadyToUse.
	SnapshotTimeout time.Duration

	Log logrus.FieldLogger
}

var _ Promoter = (*SnapshotClonePromoter)(nil)

func (p *SnapshotClonePromoter) applyDefaults() {
	if p.SnapshotTimeout == 0 {
		p.SnapshotTimeout = 5 * time.Minute
	}
	if p.Log == nil {
		p.Log = logrus.NewEntry(logrus.New()).WithField("subsys", "checkpointstore.snapshot_promoter")
	}
}

// Caps reports snapshot-clone capabilities (snapshots + ReadOnlyMany per
// the resolved profile).
func (p *SnapshotClonePromoter) Caps() StorageCaps {
	return StorageCaps{
		Snapshots:    true,
		ReadOnlyMany: p.ReadOnlyMany,
		SharedVolume: false,
		Strategy:     "snapshot-clone",
	}
}

// Promote snapshots the writer PVC and clones a rox-<hash> PVC from the
// snapshot, then deletes the writer PVC (best-effort). For ROX-capable
// SCs the rox is the single shared claim (SharedClaimName); for RWO-only
// SCs the rox clone is deferred per-pod and Promote only ensures the
// snapshot exists (PerPod).
func (p *SnapshotClonePromoter) Promote(ctx context.Context, in PromoteInput) (PromoteResult, error) {
	p.applyDefaults()
	ns := in.Namespace
	rwxName := in.WriterPVCName
	roxName := "rox-" + ShortHash(in.Hash)
	log := p.Log.WithFields(logrus.Fields{"hash": ShortHash(in.Hash), "namespace": ns})

	if err := p.snapshotReady(ctx, ns, in.Hash, rwxName); err != nil {
		return PromoteResult{}, err
	}

	// RWO-only storage can't bind a shared ROX claim; defer to per-pod
	// clones created in MountSpec. The snapshot (the per-pod dataSource)
	// is ready; the writer PVC can be reclaimed.
	if !p.ReadOnlyMany {
		if err := p.deletePVC(ctx, ns, rwxName); err != nil {
			log.WithError(err).Warn("writer PVC delete failed; orphan-gc will reclaim")
		}
		log.Info("L2 promote complete (per-pod clone; snapshot is the dataSource)")
		return PromoteResult{PerPod: true}, nil
	}

	if err := p.cloneROX(ctx, ns, in.Hash, rwxName, roxName); err != nil {
		return PromoteResult{}, err
	}

	// Writer PVC is disposable now: the rox clones from the SNAPSHOT, not
	// the writer. The snapshot must NOT be deleted here — under
	// WaitForFirstConsumer the rox doesn't actually clone from it until a
	// restore pod first mounts it; it is the rox's lifelong dataSource
	// (deleted only when the rox is GC'd, in Delete()).
	if err := p.deletePVC(ctx, ns, rwxName); err != nil {
		log.WithError(err).Warn("writer PVC delete failed; orphan-gc will reclaim")
	}
	log.WithField("rox", roxName).Info("L2 promote complete (shared ROX clone)")
	return PromoteResult{SharedClaimName: roxName}, nil
}

// snapshotReady creates the VolumeSnapshot of rwxName and blocks until
// readyToUse. Idempotent (AlreadyExists tolerated).
func (p *SnapshotClonePromoter) snapshotReady(ctx context.Context, ns, hash, rwxName string) error {
	snapName := "snap-" + ShortHash(hash)
	snap := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "snapshot.storage.k8s.io/v1",
		"kind":       "VolumeSnapshot",
		"metadata": map[string]any{
			"name":        snapName,
			"namespace":   ns,
			"annotations": map[string]any{captureHashAnnotation: hash},
			"labels": map[string]any{
				"app.kubernetes.io/managed-by": "nvsnap",
				"nvsnap.io/per-capture":        "true",
			},
		},
		"spec": map[string]any{
			"volumeSnapshotClassName": p.SnapshotClass,
			"source": map[string]any{
				"persistentVolumeClaimName": rwxName,
			},
		},
	}}
	if _, err := p.DynClient.Resource(volumeSnapshotGVR).Namespace(ns).Create(ctx, snap, metav1.CreateOptions{}); err != nil {
		if !apierrors.IsAlreadyExists(err) {
			return fmt.Errorf("create VolumeSnapshot: %w", err)
		}
	}
	if err := wait.PollUntilContextTimeout(ctx, 2*time.Second, p.SnapshotTimeout, true, func(ctx context.Context) (bool, error) {
		got, err := p.DynClient.Resource(volumeSnapshotGVR).Namespace(ns).Get(ctx, snapName, metav1.GetOptions{})
		if err != nil {
			return false, err
		}
		if !managedSnapshot(got, hash, "persistentVolumeClaimName", rwxName) {
			return false, fmt.Errorf("unexpected source of snapshot %s", snapName)
		}
		ready, _, _ := unstructured.NestedBool(got.Object, "status", "readyToUse")
		return ready, nil
	}); err != nil {
		return fmt.Errorf("snapshot %s not ready: %w", snapName, err)
	}
	return nil
}

// cloneROX creates the shared rox-<hash> ReadOnlyMany PVC from the
// snapshot. Sized at max(writer request, writer PV capacity,
// snapshot.restoreSize) so the clone is never smaller than its
// dataSource (PD-CSI rejects that — GCP-H100-a 2026-06-15).
func (p *SnapshotClonePromoter) cloneROX(ctx context.Context, ns, hash, rwxName, roxName string) error {
	snapName := "snap-" + ShortHash(hash)
	sizeQty, err := p.cloneSize(ctx, ns, rwxName, snapName)
	if err != nil {
		return err
	}
	return p.createROXFromSnapshot(ctx, ns, hash, roxName, snapName, sizeQty, ns)
}

// IsCaptureSnapshot identifies the original snapshot of a capture
// writer. Pre-provisioned snapshots in other namespaces have a separate
// lifecycle and never own the writer's snapshot.
func IsCaptureSnapshot(snap *unstructured.Unstructured, hash string) bool {
	return snap.GetName() == "snap-"+ShortHash(hash) && managedSnapshot(snap, hash, "persistentVolumeClaimName", "rwx-"+ShortHash(hash))
}

func managedSnapshot(snap *unstructured.Unstructured, hash, source, value string) bool {
	v, _, _ := unstructured.NestedString(snap.Object, "spec", "source", source)
	return snap.GetDeletionTimestamp() == nil && snap.GetAnnotations()[captureHashAnnotation] == hash &&
		snap.GetLabels()["app.kubernetes.io/managed-by"] == "nvsnap" && snap.GetLabels()["nvsnap.io/per-capture"] == "true" && v == value
}

// cloneSize returns the rox PVC size: max(writer request, writer PV
// capacity, snapshot.restoreSize).
func (p *SnapshotClonePromoter) cloneSize(ctx context.Context, ns, rwxName, snapName string) (resource.Quantity, error) {
	rwx, err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Get(ctx, rwxName, metav1.GetOptions{})
	if err != nil {
		return resource.Quantity{}, fmt.Errorf("get rwx PVC %s: %w", rwxName, err)
	}
	sizeQty := rwx.Spec.Resources.Requests[corev1.ResourceStorage]
	if capQty, ok := rwx.Status.Capacity[corev1.ResourceStorage]; ok && capQty.Cmp(sizeQty) > 0 {
		sizeQty = capQty
	}
	if snapGot, gerr := p.DynClient.Resource(volumeSnapshotGVR).Namespace(ns).Get(ctx, snapName, metav1.GetOptions{}); gerr == nil {
		if rs, found, _ := unstructured.NestedString(snapGot.Object, "status", "restoreSize"); found && rs != "" {
			if rsq, perr := resource.ParseQuantity(rs); perr == nil && rsq.Cmp(sizeQty) > 0 {
				sizeQty = rsq
			}
		}
	}
	return sizeQty, nil
}

// MountSpec returns the pod-spec fragment to read the promoted artifact.
// Shared-ROX: the one rox-<hash> claim. Per-pod (RWO-only): a fresh
// rox-<hash>-<podUID> RWO clone from the snapshot, created on demand.
func (p *SnapshotClonePromoter) MountSpec(ctx context.Context, hash string, vol VolumeMeta) (PodMount, error) {
	p.applyDefaults()
	ns := vol.Namespace
	claimName := "rox-" + ShortHash(hash)

	if !p.ReadOnlyMany {
		// Per-pod RWO clone. PodUID keys the per-pod claim so each
		// restore replica gets its own copy from the shared snapshot.
		var err error
		claimName, err = p.ensurePerPodClone(ctx, ns, hash, vol)
		if err != nil {
			return PodMount{}, err
		}
	} else {
		// Shared ROX: the claim must already exist (Promote created it).
		c, err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Get(ctx, claimName, metav1.GetOptions{})
		if err != nil {
			if apierrors.IsNotFound(err) {
				return PodMount{}, ErrNotFound
			}
			return PodMount{}, err
		}
		if err := validateReader(c, hash, p.StorageClass, p.Caps()); err != nil {
			return PodMount{}, err
		}
	}

	volName := "nvsnap-checkpoint"
	if vol.Name != "" {
		volName = vol.Name
	}
	return PodMount{
		Volume: corev1.Volume{
			Name: volName,
			VolumeSource: corev1.VolumeSource{
				PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{
					ClaimName: claimName,
					ReadOnly:  true,
				},
			},
		},
		VolumeMount: corev1.VolumeMount{
			Name:      volName,
			MountPath: vol.MountPath,
			ReadOnly:  true,
		},
	}, nil
}

// IsPerPodClone identifies only clones made for this complete capture.
// A short-hash label alone is insufficient to authorize reclamation.
func IsPerPodClone(c *corev1.PersistentVolumeClaim, hash string) bool {
	suffix, ok := strings.CutPrefix(c.Name, sharedROXName(hash)+"-")
	if !ok || len(suffix) != 24 {
		return false
	}
	_, err := hex.DecodeString(suffix)
	return err == nil && c.Labels[labelNamespace] == c.Namespace &&
		readerIdentity(c, hash, "reader-perpod", corev1.ReadWriteOnce) && snapshotSource(c, hash)
}

// ensurePerPodClone uses the admission identity, independent of the volume
// name, so retries share a claim but two nodes never contend for one RWO disk.
func (p *SnapshotClonePromoter) ensurePerPodClone(ctx context.Context, ns, hash string, vol VolumeMeta) (string, error) {
	if vol.CloneID == "" {
		return "", fmt.Errorf("per-pod clone requires a pod identity")
	}
	id := sha256.Sum256([]byte(vol.CloneID))
	claimName := fmt.Sprintf("%s-%x", sharedROXName(hash), id[:12])
	snapName := "snap-" + ShortHash(hash)
	claims := p.KubeClient.CoreV1().PersistentVolumeClaims(ns)
	check := func(c *corev1.PersistentVolumeClaim, err error) (string, error) {
		if err != nil {
			return "", err
		}
		if !IsPerPodClone(c, hash) || *c.Spec.StorageClassName != p.StorageClass || c.DeletionTimestamp != nil || c.Status.Phase == corev1.ClaimLost {
			return "", fmt.Errorf("PVC %s/%s is not this capture's pod clone", ns, claimName)
		}
		return claimName, nil
	}
	if c, err := claims.Get(ctx, claimName, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		return check(c, err)
	}
	snap, err := p.DynClient.Resource(volumeSnapshotGVR).Namespace(ns).Get(ctx, snapName, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return "", ErrNotFound
	}
	if err != nil {
		return "", err
	}
	ready, _, _ := unstructured.NestedBool(snap.Object, "status", "readyToUse")
	if !ready || !managedSnapshot(snap, hash, "persistentVolumeClaimName", "rwx-"+ShortHash(hash)) {
		return "", fmt.Errorf("snapshot %s/%s is not a ready capture", ns, snapName)
	}
	rs, _, _ := unstructured.NestedString(snap.Object, "status", "restoreSize")
	sizeQty, err := resource.ParseQuantity(rs)
	if err != nil || sizeQty.Sign() <= 0 {
		return "", fmt.Errorf("snapshot %s/%s has no usable restore size", ns, snapName)
	}
	apiGroup := "snapshot.storage.k8s.io"
	pvc := &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:        claimName,
			Annotations: map[string]string{captureHashAnnotation: hash},
			Namespace:   ns,
			Labels: map[string]string{
				"app.kubernetes.io/managed-by": "nvsnap",
				"nvsnap.io/per-capture":        "true",
				"nvsnap.io/role":               "reader-perpod",
				labelNamespace:                 ns,
				"nvsnap.io/hash-short":         ShortHash(hash),
			},
		},
		Spec: corev1.PersistentVolumeClaimSpec{
			AccessModes:      []corev1.PersistentVolumeAccessMode{corev1.ReadWriteOnce},
			StorageClassName: &p.StorageClass,
			Resources:        corev1.VolumeResourceRequirements{Requests: corev1.ResourceList{corev1.ResourceStorage: sizeQty}},
			DataSource: &corev1.TypedLocalObjectReference{
				APIGroup: &apiGroup,
				Kind:     "VolumeSnapshot",
				Name:     snapName,
			},
		},
	}
	c, err := claims.Create(ctx, pvc, metav1.CreateOptions{})
	if apierrors.IsAlreadyExists(err) {
		return check(claims.Get(ctx, claimName, metav1.GetOptions{}))
	}
	name, err := check(c, err)
	if err == nil && p.RecordNamespace != "" {
		err = recordCreatedClaim(ctx, p.KubeClient, p.RecordNamespace, hash, ns, c)
	}
	return name, err
}

// Delete removes the rox PVC + the snapshot (its dataSource) + any
// leftover writer PVC for hash. Idempotent.
func (p *SnapshotClonePromoter) Delete(ctx context.Context, hash, ns string) error {
	roxName := "rox-" + ShortHash(hash)
	rwxName := "rwx-" + ShortHash(hash)
	snapName := "snap-" + ShortHash(hash)
	var errs []string
	if err := p.deletePVC(ctx, ns, roxName); err != nil {
		errs = append(errs, fmt.Sprintf("rox %s: %v", roxName, err))
	}
	if err := p.deletePVC(ctx, ns, rwxName); err != nil {
		errs = append(errs, fmt.Sprintf("rwx %s: %v", rwxName, err))
	}
	if err := p.deleteSnapshot(ctx, ns, snapName); err != nil {
		errs = append(errs, fmt.Sprintf("snap %s: %v", snapName, err))
	}
	errs = append(errs, p.deleteNamespacedClaims(ctx, hash, ns)...)
	if len(errs) > 0 {
		return fmt.Errorf("snapshot-clone delete: %s", strings.Join(errs, "; "))
	}
	return nil
}

func (p *SnapshotClonePromoter) deletePVC(ctx context.Context, ns, name string) error {
	err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Delete(ctx, name, metav1.DeleteOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	return nil
}

func (p *SnapshotClonePromoter) deleteSnapshot(ctx context.Context, ns, name string) error {
	err := p.DynClient.Resource(volumeSnapshotGVR).Namespace(ns).Delete(ctx, name, metav1.DeleteOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	return nil
}

// EnsureClaim mints rox-<hash> in ns as a clone of the promoted snapshot.
// VolumeSnapshots are namespaced and a clone must name a snapshot in its
// own namespace, so the promote's snapshot handle is re-exposed there
// through a pre-provisioned VolumeSnapshotContent + VolumeSnapshot pair
// (both Retain: the CSI snapshot stays owned by the capture namespace).
// Only the ReadOnlyMany strategy has a shared claim to reproduce.
func (p *SnapshotClonePromoter) EnsureClaim(ctx context.Context, hash, ns string) error {
	p.applyDefaults()
	if !p.ReadOnlyMany {
		return ErrUnsupported
	}
	roxName := "rox-" + ShortHash(hash)
	if c, err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Get(ctx, roxName, metav1.GetOptions{}); err == nil {
		return validateReader(c, hash, p.StorageClass, p.Caps())
	} else if !apierrors.IsNotFound(err) {
		return fmt.Errorf("get rox PVC %s/%s: %w", ns, roxName, err)
	}
	snapName := "snap-" + ShortHash(hash)
	src, err := p.findPromotedSnapshot(ctx, hash)
	if err != nil {
		return err
	}
	srcNS := src.GetNamespace()
	if srcNS == ns {
		return ErrNotFound // promote not finished in the capture namespace
	}
	contentName, _, _ := unstructured.NestedString(src.Object, "status", "boundVolumeSnapshotContentName")
	if contentName == "" {
		return ErrNotFound
	}
	content, err := p.DynClient.Resource(volumeSnapshotContentGVR).Get(ctx, contentName, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("get VolumeSnapshotContent %s: %w", contentName, err)
	}
	handle, _, _ := unstructured.NestedString(content.Object, "status", "snapshotHandle")
	driver, _, _ := unstructured.NestedString(content.Object, "spec", "driver")
	if handle == "" || driver == "" {
		return fmt.Errorf("VolumeSnapshotContent %s has no snapshotHandle/driver yet", contentName)
	}
	restoreSize, _, _ := unstructured.NestedString(src.Object, "status", "restoreSize")

	nsContent := contentName + "-" + nsSuffix(ns)
	pre := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "snapshot.storage.k8s.io/v1",
		"kind":       "VolumeSnapshotContent",
		"metadata": map[string]any{
			"name": nsContent,
			"labels": map[string]any{
				"app.kubernetes.io/managed-by": "nvsnap",
				"nvsnap.io/per-capture":        "true",
				labelHashShort:                 ShortHash(hash),
				labelNamespace:                 ns,
			},
		},
		"spec": map[string]any{
			"deletionPolicy":          "Retain",
			"driver":                  driver,
			"volumeSnapshotClassName": p.SnapshotClass,
			"source":                  map[string]any{"snapshotHandle": handle},
			"volumeSnapshotRef":       map[string]any{"name": snapName, "namespace": ns},
		},
	}}
	if _, err := p.DynClient.Resource(volumeSnapshotContentGVR).Create(ctx, pre, metav1.CreateOptions{}); err != nil && !apierrors.IsAlreadyExists(err) {
		return fmt.Errorf("create pre-provisioned VolumeSnapshotContent %s: %w", nsContent, err)
	}
	snap := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "snapshot.storage.k8s.io/v1",
		"kind":       "VolumeSnapshot",
		"metadata": map[string]any{
			"name":        snapName,
			"namespace":   ns,
			"annotations": map[string]any{captureHashAnnotation: hash},
			"labels": map[string]any{
				"app.kubernetes.io/managed-by": "nvsnap",
				"nvsnap.io/per-capture":        "true",
				labelHashShort:                 ShortHash(hash),
				labelNamespace:                 ns,
			},
		},
		"spec": map[string]any{
			"source": map[string]any{"volumeSnapshotContentName": nsContent},
		},
	}}
	if _, err := p.DynClient.Resource(volumeSnapshotGVR).Namespace(ns).Create(ctx, snap, metav1.CreateOptions{}); err != nil && !apierrors.IsAlreadyExists(err) {
		return fmt.Errorf("create namespaced VolumeSnapshot %s/%s: %w", ns, snapName, err)
	}
	if err := wait.PollUntilContextTimeout(ctx, 2*time.Second, p.SnapshotTimeout, true, func(ctx context.Context) (bool, error) {
		got, err := p.DynClient.Resource(volumeSnapshotGVR).Namespace(ns).Get(ctx, snapName, metav1.GetOptions{})
		if err != nil {
			return false, err
		}
		if !managedSnapshot(got, hash, "volumeSnapshotContentName", nsContent) {
			return false, fmt.Errorf("unexpected source of namespace snapshot %s", snapName)
		}
		ready, _, _ := unstructured.NestedBool(got.Object, "status", "readyToUse")
		return ready, nil
	}); err != nil {
		return fmt.Errorf("namespaced snapshot %s/%s not ready: %w", ns, snapName, err)
	}
	sizeQty := resource.MustParse("1Gi")
	if restoreSize != "" {
		if q, perr := resource.ParseQuantity(restoreSize); perr == nil {
			sizeQty = q
		}
	}
	return p.createROXFromSnapshot(ctx, ns, hash, roxName, snapName, sizeQty, srcNS)
}

// findPromotedSnapshot locates snap-<hash> in whichever namespace the
// capture ran in.
func (p *SnapshotClonePromoter) findPromotedSnapshot(ctx context.Context, hash string) (*unstructured.Unstructured, error) {
	list, err := p.DynClient.Resource(volumeSnapshotGVR).Namespace("").List(ctx, metav1.ListOptions{LabelSelector: "nvsnap.io/per-capture=true"})
	if err != nil {
		return nil, fmt.Errorf("list VolumeSnapshots: %w", err)
	}
	for i := range list.Items {
		it := &list.Items[i]
		if it.GetName() != "snap-"+ShortHash(hash) || !managedSnapshot(it, hash, "persistentVolumeClaimName", "rwx-"+ShortHash(hash)) {
			continue
		}
		if _, isNS := it.GetLabels()[labelNamespace]; isNS {
			continue // a namespaced copy, not the promote's own
		}
		return it, nil
	}
	return nil, ErrNotFound
}

// createROXFromSnapshot is cloneROX with an explicit size, for namespaces
// that have no writer PVC to size from.
func (p *SnapshotClonePromoter) createROXFromSnapshot(ctx context.Context, ns, hash, roxName, snapName string, sizeQty resource.Quantity, sourceNS string) error {
	apiGroup := "snapshot.storage.k8s.io"
	roxPVC := &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:        roxName,
			Annotations: map[string]string{captureHashAnnotation: hash},
			Namespace:   ns,
			Labels: map[string]string{
				"app.kubernetes.io/managed-by": "nvsnap",
				"nvsnap.io/per-capture":        "true",
				"nvsnap.io/role":               "reader",
				labelHashShort:                 ShortHash(hash),
			},
		},
		Spec: corev1.PersistentVolumeClaimSpec{
			AccessModes:      []corev1.PersistentVolumeAccessMode{corev1.ReadOnlyMany},
			StorageClassName: &p.StorageClass,
			Resources:        corev1.VolumeResourceRequirements{Requests: corev1.ResourceList{corev1.ResourceStorage: sizeQty}},
			DataSource:       &corev1.TypedLocalObjectReference{APIGroup: &apiGroup, Kind: "VolumeSnapshot", Name: snapName},
		},
	}
	if sourceNS != ns {
		roxPVC.Labels[labelNamespace] = ns
	}
	claims := p.KubeClient.CoreV1().PersistentVolumeClaims(ns)
	c, err := claims.Create(ctx, roxPVC, metav1.CreateOptions{})
	created := err == nil
	if apierrors.IsAlreadyExists(err) {
		c, err = claims.Get(ctx, roxName, metav1.GetOptions{})
	}
	if err != nil {
		return fmt.Errorf("create reader PVC %s/%s: %w", ns, roxName, err)
	}
	if err := validateReader(c, hash, p.StorageClass, p.Caps()); err != nil {
		return err
	}
	if created && p.RecordNamespace != "" {
		return recordCreatedClaim(ctx, p.KubeClient, p.RecordNamespace, hash, sourceNS, c)
	}
	return nil
}

// deleteNamespacedClaims removes the claims, snapshots and contents that
// EnsureClaim minted for hash in other namespaces.
func (p *SnapshotClonePromoter) deleteNamespacedClaims(ctx context.Context, hash, ns string) []string {
	var errs []string
	sel := labelHashShort + "=" + ShortHash(hash) + "," + labelNamespace
	if pvcs, err := p.KubeClient.CoreV1().PersistentVolumeClaims("").List(ctx, metav1.ListOptions{LabelSelector: sel}); err == nil {
		for i := range pvcs.Items {
			c := &pvcs.Items[i]
			if c.Name != sharedROXName(hash) && (c.Namespace != ns || !IsPerPodClone(c, hash)) {
				continue
			}
			if h := c.Annotations[captureHashAnnotation]; h != "" && h != hash {
				continue
			}
			pre := metav1.Preconditions{UID: &c.UID, ResourceVersion: &c.ResourceVersion}
			if derr := p.KubeClient.CoreV1().PersistentVolumeClaims(c.Namespace).Delete(ctx, c.Name, metav1.DeleteOptions{Preconditions: &pre}); derr != nil && !apierrors.IsNotFound(derr) {
				errs = append(errs, fmt.Sprintf("rox %s/%s: %v", c.Namespace, c.Name, derr))
			}
		}
	} else {
		errs = append(errs, fmt.Sprintf("list rox claims: %v", err))
	}
	if snaps, err := p.DynClient.Resource(volumeSnapshotGVR).Namespace("").List(ctx, metav1.ListOptions{LabelSelector: sel}); err == nil {
		for i := range snaps.Items {
			it := &snaps.Items[i]
			if derr := p.DynClient.Resource(volumeSnapshotGVR).Namespace(it.GetNamespace()).Delete(ctx, it.GetName(), metav1.DeleteOptions{}); derr != nil && !apierrors.IsNotFound(derr) {
				errs = append(errs, fmt.Sprintf("snapshot %s/%s: %v", it.GetNamespace(), it.GetName(), derr))
			}
		}
	} else {
		errs = append(errs, fmt.Sprintf("list namespaced snapshots: %v", err))
	}
	if contents, err := p.DynClient.Resource(volumeSnapshotContentGVR).List(ctx, metav1.ListOptions{LabelSelector: sel}); err == nil {
		for i := range contents.Items {
			if derr := p.DynClient.Resource(volumeSnapshotContentGVR).Delete(ctx, contents.Items[i].GetName(), metav1.DeleteOptions{}); derr != nil && !apierrors.IsNotFound(derr) {
				errs = append(errs, fmt.Sprintf("content %s: %v", contents.Items[i].GetName(), derr))
			}
		}
	} else {
		errs = append(errs, fmt.Sprintf("list namespaced contents: %v", err))
	}
	return errs
}
