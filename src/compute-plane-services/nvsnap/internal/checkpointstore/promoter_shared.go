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

// SharedVolumePromoter — the zero-copy L2 strategy (nvsnap#171). For
// storage where the same backing volume can be ReadOnlyMany-attached to
// many pods (NVMesh, EFS, Filestore), there is no snapshot and no copy:
// the populated writer volume is retained and re-referenced read-only.
//
// Mirrors NVCA's model-cache NVMesh path (pkg/storage/modelcache.go,
// doModelCacheNVMesh):
//
//   Promote:
//     1. resolve the writer PVC's bound (primary) PV
//     2. set the primary PV's reclaim policy to Retain so deleting the
//        writer PVC never destroys the data
//     3. create a secondary PV = DeepCopy(primary) with AccessModes=ROX,
//        ClaimRef pre-bound to ro-<hash>, and CSI.VolumeHandle rewritten
//        by the configured VolumeHandleTransform (a shared RO attach of
//        the SAME underlying volume)
//     4. create the shared ro-<hash> ROX PVC (binds statically to the
//        secondary PV via the pre-set claimRef)
//     5. delete the writer PVC (primary PV → Released, data retained)
//
//   MountSpec: return the shared ro-<hash> ROX claim (N pods mount it).
//
// Net: one backing volume, RO-attached to N pods, zero bytes copied.

package checkpointstore

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
)

// VolumeHandleTransform rewrites a primary PV's CSI volumeHandle into the
// handle a secondary (read-only) PV should use to attach the SAME backing
// volume for the given consumer namespace. Returns the input verbatim for
// shared filesystems (EFS/Filestore) that need no per-attach change.
type VolumeHandleTransform func(handle, namespace string) (string, error)

// volumeHandleTransforms maps a profile's volumeHandleTransform name to
// its implementation. New shared-volume backends register here.
var volumeHandleTransforms = map[string]VolumeHandleTransform{
	// none: reuse the handle verbatim — shared filesystems (EFS,
	// Filestore) RO-mount the same handle from many pods directly.
	"none": func(h, _ string) (string, error) { return h, nil },
	// nvmesh: NVMesh volume handles are colon-delimited with the
	// consumer namespace as the last segment; a read-only secondary
	// attach of the same volume rewrites that last segment. Ported from
	// NVCA updateSecondaryPVVolumeHandle (pkg/storage/modelcache.go).
	"nvmesh": func(h, ns string) (string, error) {
		i := strings.LastIndex(h, ":")
		if i == -1 {
			return "", fmt.Errorf("nvmesh volume handle %q has no colon segment", h)
		}
		return h[:i+1] + ns, nil
	},
}

// LookupVolumeHandleTransform returns the named transform, or an error if
// unknown. Empty name defaults to "none".
func LookupVolumeHandleTransform(name string) (VolumeHandleTransform, error) {
	if name == "" {
		name = "none"
	}
	t, ok := volumeHandleTransforms[name]
	if !ok {
		return nil, fmt.Errorf("unknown volumeHandleTransform %q", name)
	}
	return t, nil
}

// viewCapacity is the capacity a view of primary declares: the byte count
// recorded on the primary at completion, rounded up to whole GiB, when
// present.
func viewCapacity(primary *corev1.PersistentVolume) (resource.Quantity, bool) {
	n, err := strconv.ParseInt(primary.Annotations["nvsnap.io/volume-bytes"], 10, 64)
	if err != nil || n <= 0 {
		return resource.Quantity{}, false
	}
	const gib = int64(1) << 30
	gibs := (n + gib - 1) / gib
	if gibs < 1 {
		gibs = 1
	}
	return *resource.NewQuantity(gibs*gib, resource.BinarySI), true
}

// viewRequest is the claim request matching viewCapacity, else the
// primary's own capacity.
func viewRequest(primary *corev1.PersistentVolume) resource.Quantity {
	if q, ok := viewCapacity(primary); ok {
		return q
	}
	return primary.Spec.Capacity[corev1.ResourceStorage]
}

// SharedVolumePromoter implements Promoter via static RO PVs over a
// retained primary volume (zero copy).
type SharedVolumePromoter struct {
	KubeClient kubernetes.Interface

	// StorageClass is the L2 SC (used to match the static ro PVC bind).
	StorageClass string
	// Transform rewrites the secondary PV's volumeHandle. nil ⇒ "none".
	Transform VolumeHandleTransform
	// TransformName is Transform's name in volumeHandleTransforms. When
	// set, every view records it (annVolumeHandleTransform) so a delete
	// or EnsureClaim judges the view by the transform that minted it,
	// whatever profile (built-in or overlay) the reader was given.
	TransformName string
	// MountOptions, if set, replace the minted RO PV's mount options.
	// NVMesh (xfs) needs "ro,norecovery,nouuid" so N pods can mount the
	// same backing filesystem read-only. Empty ⇒ inherit primary's.
	MountOptions []string

	Log logrus.FieldLogger

	// txDefaulted records that Transform was not configured: the delete
	// then judges a view's handle by its driver's built-in transform.
	txDefaulted bool
}

var _ Promoter = (*SharedVolumePromoter)(nil)

func (p *SharedVolumePromoter) applyDefaults() {
	if p.Transform == nil {
		p.Transform = volumeHandleTransforms["none"]
		p.TransformName = "none"
		p.txDefaulted = true
	}
	if p.Log == nil {
		p.Log = logrus.NewEntry(logrus.New()).WithField("subsys", "checkpointstore.shared_promoter")
	}
}

// Caps reports shared-volume capabilities (zero-copy ReadOnlyMany via a
// shared backing volume; no snapshots).
func (p *SharedVolumePromoter) Caps() StorageCaps {
	return StorageCaps{
		Snapshots:    false,
		ReadOnlyMany: true,
		SharedVolume: true,
		Strategy:     "shared-volume",
	}
}

func secondaryPVName(hash string) string { return "nvsnap-ro-pv-" + ShortHash(hash) }
func sharedROXName(hash string) string   { return "rox-" + ShortHash(hash) }

// Promote retains the writer's backing volume and exposes it as a shared
// ROX claim via a static secondary PV — no snapshot, no copy.
func (p *SharedVolumePromoter) Promote(ctx context.Context, in PromoteInput) (PromoteResult, error) {
	p.applyDefaults()
	ns := in.Namespace
	log := p.Log.WithFields(logrus.Fields{"hash": ShortHash(in.Hash), "namespace": ns})

	// 1. Resolve the writer PVC's bound primary PV.
	writer, err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Get(ctx, in.WriterPVCName, metav1.GetOptions{})
	if err != nil {
		return PromoteResult{}, fmt.Errorf("get writer PVC %s: %w", in.WriterPVCName, err)
	}
	pvName := writer.Spec.VolumeName
	if pvName == "" {
		return PromoteResult{}, fmt.Errorf("writer PVC %s has no bound PV", in.WriterPVCName)
	}
	primary, err := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, pvName, metav1.GetOptions{})
	if err != nil {
		return PromoteResult{}, fmt.Errorf("get primary PV %s: %w", pvName, err)
	}
	if primary.Spec.CSI == nil || primary.Spec.CSI.VolumeHandle == "" {
		return PromoteResult{}, fmt.Errorf("primary PV %s has no CSI volumeHandle (shared-volume needs a CSI volume)", pvName)
	}
	// A checkpoint delete is handing this volume back (ReclaimVolume marks
	// it first): no view is minted over it, and its reclaim policy is not
	// set back to Retain.
	if v := primary.Labels[labelReclaimPending]; v != "" {
		return PromoteResult{}, fmt.Errorf("primary PV %s is being reclaimed (checkpoint %s deleted): %w", pvName, v, ErrNotFound)
	}

	// 2. Retain the primary PV so deleting the writer PVC keeps the data.
	if primary.Spec.PersistentVolumeReclaimPolicy != corev1.PersistentVolumeReclaimRetain {
		primary.Spec.PersistentVolumeReclaimPolicy = corev1.PersistentVolumeReclaimRetain
		if _, err := p.KubeClient.CoreV1().PersistentVolumes().Update(ctx, primary, metav1.UpdateOptions{}); err != nil {
			return PromoteResult{}, fmt.Errorf("set primary PV %s reclaim=Retain: %w", pvName, err)
		}
	}

	// 3. Create the secondary RO PV (DeepCopy of primary, ROX, claimRef
	//    pre-bound to the shared ro PVC, transformed volumeHandle).
	roxName := sharedROXName(in.Hash)
	secName := secondaryPVName(in.Hash)
	if err := p.ensureSecondaryPV(ctx, primary, secName, roxName, ns, viewIdentity(in.Hash, primary)); err != nil {
		return PromoteResult{}, err
	}

	// 4. Create the shared ro-<hash> ROX PVC (binds statically to the
	//    secondary PV via the pre-set claimRef + explicit volumeName).
	if err := p.ensureSharedROXPVC(ctx, ns, in.Hash, roxName, secName, primary); err != nil {
		return PromoteResult{}, err
	}
	// A delete that marked the primary after the check above may have
	// listed the volume's users before this view existed: read it again,
	// and remove the view and claim if a reclaim has started (as
	// EnsureClaim does). The writer claim is kept then.
	if err := p.recheckNotReclaiming(ctx, pvName, ns, roxName, secName); err != nil {
		return PromoteResult{}, err
	}

	// 5. Delete the writer PVC — the primary PV is Retain, so its backing
	//    volume (and the data) survive; the secondary PV references the
	//    same volume independently.
	if err := p.deletePVC(ctx, ns, in.WriterPVCName); err != nil {
		log.WithError(err).Warn("writer PVC delete failed; orphan-gc will reclaim")
	}

	log.WithField("rox", roxName).Info("L2 promote complete (shared-volume, zero copy)")
	return PromoteResult{SharedClaimName: roxName, ReusedWriterVolume: true}, nil
}

func (p *SharedVolumePromoter) ensureSecondaryPV(ctx context.Context, primary *corev1.PersistentVolume, secName, roxName, ns string, extraLabels ...map[string]string) error {
	return p.ensureViewPV(ctx, primary, secName, roxName, ns, true, extraLabels...)
}

// ensureViewPV creates the static PV that exposes primary in ns: read-only
// (ReadOnlyMany, csi.readOnly, the read-only mount options) for readers,
// or read-write (ReadWriteMany, the primary's own mount options) for a
// download Job on a filesystem that is shared while written.
func (p *SharedVolumePromoter) ensureViewPV(ctx context.Context, primary *corev1.PersistentVolume, secName, roxName, ns string, readOnly bool, extraLabels ...map[string]string) error {
	if existing, err := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, secName, metav1.GetOptions{}); err == nil {
		return p.releaseStaleBinding(ctx, existing, roxName, ns)
	} else if !apierrors.IsNotFound(err) {
		return fmt.Errorf("get secondary PV %s: %w", secName, err)
	}
	newHandle, err := p.Transform(primary.Spec.CSI.VolumeHandle, ns)
	if err != nil {
		return fmt.Errorf("transform volumeHandle: %w", err)
	}
	sec := primary.DeepCopy()
	role, access := "reader-shared", corev1.ReadOnlyMany
	if !readOnly {
		role, access = "writer-shared", corev1.ReadWriteMany
	}
	sec.ObjectMeta = metav1.ObjectMeta{
		Name: secName,
		Labels: map[string]string{
			"app.kubernetes.io/managed-by": "nvsnap",
			"nvsnap.io/per-capture":        "true",
			"nvsnap.io/role":               role,
		},
	}
	if p.TransformName != "" {
		sec.Annotations = map[string]string{annVolumeHandleTransform: p.TransformName}
	}
	for _, extra := range extraLabels {
		for k, v := range extra {
			sec.Labels[k] = v
		}
	}
	sec.Spec.AccessModes = []corev1.PersistentVolumeAccessMode{access}
	sec.Spec.PersistentVolumeReclaimPolicy = corev1.PersistentVolumeReclaimRetain
	// A primary on a shared filesystem carries a nominal capacity; the
	// bytes recorded at completion (modelvolume.BytesAnnotation) are what
	// the view should declare, so quotas and operators see the real size.
	if q, ok := viewCapacity(primary); ok {
		sec.Spec.Capacity = corev1.ResourceList{corev1.ResourceStorage: q}
	}
	sec.Spec.CSI = primary.Spec.CSI.DeepCopy()
	sec.Spec.CSI.VolumeHandle = newHandle
	sec.Spec.CSI.ReadOnly = readOnly
	// Read-only mount options for the shared fan-out. NVMesh xfs needs
	// "ro,norecovery,nouuid" — without nouuid the 2nd pod mounting the
	// same filesystem UUID fails ("Filesystem has duplicate UUID"). A
	// read-write view keeps the primary's own options.
	if readOnly && len(p.MountOptions) > 0 {
		sec.Spec.MountOptions = append([]string(nil), p.MountOptions...)
	}
	// Pre-bind to the shared ro PVC so it binds statically (no dynamic
	// provisioning) once that PVC is created.
	sec.Spec.ClaimRef = &corev1.ObjectReference{
		APIVersion: "v1",
		Kind:       "PersistentVolumeClaim",
		Name:       roxName,
		Namespace:  ns,
	}
	sec.Status = corev1.PersistentVolumeStatus{}
	if _, err := p.KubeClient.CoreV1().PersistentVolumes().Create(ctx, sec, metav1.CreateOptions{}); err != nil && !apierrors.IsAlreadyExists(err) {
		return fmt.Errorf("create secondary PV %s: %w", secName, err)
	}
	return nil
}

// releaseStaleBinding returns an already-existing per-capture PV to Available
// when its previous claim is gone.
//
// We pre-bind the PV with a claimRef carrying only name + namespace, which is
// what lets a statically provisioned volume wait for a specific PVC. On
// binding, Kubernetes stamps that claimRef with the PVC's UID. The reclaim
// policy is Retain, so deleting the PVC leaves the PV in Released with the
// dead UID still pinned -- and a freshly created PVC of the same name gets a
// new UID, which no longer matches, so the binder refuses it. The claim stays
// Pending forever and the restore pod never schedules:
//
//	0/6 nodes are available: pod has unbound immediate PersistentVolumeClaims
//
// Without this, any capture whose PVC is deleted once becomes permanently
// unrestorable even though its data is intact.
//
// Clearing the binding fields is the documented manual recovery for a
// Released volume. Doing it automatically is safe here only because these PVs
// are per-capture, content-addressed and read-only, and pre-bound to a
// deterministic claim name: we touch the PV solely when its claimRef still
// names the rox claim we are about to (re)create, so we can never steal a
// volume from an unrelated claim. Released is set by Kubernetes only after
// the claim is actually gone, so there is no live claim to disturb.
func (p *SharedVolumePromoter) releaseStaleBinding(ctx context.Context, pv *corev1.PersistentVolume, roxName, ns string) error {
	if pv.Status.Phase != corev1.VolumeReleased {
		return nil // Available or Bound: nothing to reconcile
	}
	// Not ours to reclaim: surface it rather than silently proceeding, since
	// the PVC will otherwise stay Pending with no stated reason.
	cr := pv.Spec.ClaimRef
	if cr == nil {
		return fmt.Errorf("per-capture PV %s is Released with no claimRef; refusing to rebind it to %s/%s",
			pv.Name, ns, roxName)
	}
	if cr.Name != roxName || cr.Namespace != ns {
		return fmt.Errorf("per-capture PV %s is Released but reserved for %s/%s, not %s/%s; refusing to rebind",
			pv.Name, cr.Namespace, cr.Name, ns, roxName)
	}
	patched := pv.DeepCopy()
	// Drop only the identity of the dead claim; keep the reservation so the
	// PV cannot be grabbed by some other pending claim in the meantime.
	patched.Spec.ClaimRef = &corev1.ObjectReference{
		APIVersion: "v1",
		Kind:       "PersistentVolumeClaim",
		Name:       roxName,
		Namespace:  ns,
	}
	if _, err := p.KubeClient.CoreV1().PersistentVolumes().Update(ctx, patched, metav1.UpdateOptions{}); err != nil {
		return fmt.Errorf("clear stale claimRef on released PV %s: %w", pv.Name, err)
	}
	return nil
}

func (p *SharedVolumePromoter) ensureSharedROXPVC(ctx context.Context, ns, hash, roxName, secName string, primary *corev1.PersistentVolume) error {
	validate := func(c *corev1.PersistentVolumeClaim) error {
		if c.Spec.VolumeName != secName {
			return fmt.Errorf("PVC %s/%s does not name expected view %s", ns, roxName, secName)
		}
		return validateReader(c, hash, p.StorageClass, p.Caps())
	}
	claims := p.KubeClient.CoreV1().PersistentVolumeClaims(ns)
	if c, err := claims.Get(ctx, roxName, metav1.GetOptions{}); err == nil {
		return validate(c)
	} else if !apierrors.IsNotFound(err) {
		return fmt.Errorf("get rox PVC %s: %w", roxName, err)
	}
	sizeQty := primary.Spec.Capacity[corev1.ResourceStorage]
	scName := p.StorageClass
	pvc := &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:        roxName,
			Annotations: map[string]string{captureHashAnnotation: hash},
			Namespace:   ns,
			Labels: map[string]string{
				"app.kubernetes.io/managed-by": "nvsnap",
				"nvsnap.io/per-capture":        "true",
				"nvsnap.io/role":               "reader",
				"nvsnap.io/hash-short":         ShortHash(hash),
			},
		},
		Spec: corev1.PersistentVolumeClaimSpec{
			AccessModes: []corev1.PersistentVolumeAccessMode{corev1.ReadOnlyMany},
			// Static bind to the pre-claimed secondary PV. volumeName +
			// the PV's claimRef are bidirectional; storageClassName matches
			// the PV so the binder doesn't dynamically provision.
			VolumeName:       secName,
			StorageClassName: &scName,
			Resources:        corev1.VolumeResourceRequirements{Requests: corev1.ResourceList{corev1.ResourceStorage: sizeQty}},
		},
	}
	c, err := claims.Create(ctx, pvc, metav1.CreateOptions{})
	if apierrors.IsAlreadyExists(err) {
		c, err = claims.Get(ctx, roxName, metav1.GetOptions{})
	}
	if err != nil {
		return fmt.Errorf("create shared rox PVC %s: %w", roxName, err)
	}
	return validate(c)
}

// MountSpec returns the shared ro-<hash> ROX claim. N restore pods mount
// it read-only; no per-pod artifact.
func (p *SharedVolumePromoter) MountSpec(ctx context.Context, hash string, vol VolumeMeta) (PodMount, error) {
	p.applyDefaults()
	ns := vol.Namespace
	roxName := sharedROXName(hash)
	c, err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Get(ctx, roxName, metav1.GetOptions{})
	if err != nil {
		if apierrors.IsNotFound(err) {
			return PodMount{}, ErrNotFound
		}
		return PodMount{}, err
	}
	if err := validateReader(c, hash, p.StorageClass, p.Caps()); err != nil {
		return PodMount{}, err
	}
	if err := p.claimServesLivePrimary(ctx, c); err != nil {
		return PodMount{}, err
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
					ClaimName: roxName,
					ReadOnly:  true,
				},
			},
		},
		VolumeMount: corev1.VolumeMount{Name: volName, MountPath: vol.MountPath, ReadOnly: true},
	}, nil
}

// ErrSharedVolumeInUse reports a shared-volume delete that removed what it
// could but kept the primary PV (reclaim Retain) because a view or rox
// claim of the hash is still there, typically one whose deletion waits for
// a pod that mounts it. Calling Delete again once they are gone hands the
// primary back.
var ErrSharedVolumeInUse = errors.New("shared volume still in use")

const (
	// labelSourcePV on a read-only view names the primary it was minted
	// from (modelvolume.SourcePVLabel), so liveness and retirement work
	// per generation and a checkpoint delete hands back exactly that
	// primary.
	labelSourcePV = "nvsnap.io/source-pv"
	// labelReclaimPending on a primary PV is the short hash of a delete
	// that found it through a view and is waiting for the views to go: a
	// later Delete finds the primary through it when no view is left.
	labelReclaimPending = "nvsnap.io/reclaim-pending"
	// annVolumeHandleTransform on a view names the volumeHandleTransforms
	// entry that minted its handle from the primary's.
	annVolumeHandleTransform = "nvsnap.io/volume-handle-transform"
)

// viewIdentity is the labels a checkpoint's view PV carries: the hash it
// serves and the primary it attaches, which Delete reads to hand back
// exactly that primary.
func viewIdentity(hash string, primary *corev1.PersistentVolume) map[string]string {
	return map[string]string{labelHashShort: ShortHash(hash), labelSourcePV: primary.Name}
}

// isSharedView reports whether pv is a static view minted over another
// PV's volume (role reader-shared or writer-shared).
func isSharedView(pv *corev1.PersistentVolume) bool {
	return strings.HasSuffix(pv.Labels["nvsnap.io/role"], "-shared")
}

// Delete removes the record's rox claims and view PVs (see deleteScope:
// another namespace's own promote of the hash, and what is minted over
// it, is left), and hands the record's retained primary PV (the backing
// volume, provisioned for a claim in ns) back to its provisioner by
// setting its reclaim policy to Delete.
//
// The primary is the PV a view names in nvsnap.io/source-pv, checked
// against the view's CSI driver and handle; a view minted before that
// label is matched by its exact handle under the driver's transform. A
// primary that is not determined exactly is left Retain: leaking a volume
// is recoverable, deleting another checkpoint's is not.
//
// Kubernetes does not know the views share the primary's volume, so the
// primary is handed back only when the cleanup reported no error and no
// view or rox claim of the record is left in any namespace; otherwise the
// error (ErrSharedVolumeInUse when something is still there) makes the
// caller keep its record and call Delete again. The primary is labelled
// nvsnap.io/reclaim-pending before any view goes, so that later call
// finds it when no view is left to name it.
//
// Called by the agent's checkpoint reaper and by nvsnap-server's
// checkpoint delete.
func (p *SharedVolumePromoter) Delete(ctx context.Context, hash, ns string) error {
	c, err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Get(ctx, sharedROXName(hash), metav1.GetOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	if err == nil {
		if !IsCaptureClaim(c, hash) {
			return fmt.Errorf("refuse unverified reader %s/%s", ns, c.Name)
		}
		if deleteErr := deleteObservedClaim(ctx, p.KubeClient, c); deleteErr != nil {
			return deleteErr
		}
	}
	return p.DeleteAfterReader(ctx, hash, ns)
}

// DeleteAfterReader removes shared views after the caller has already
// retired the source claim. A second delete by name could remove a new
// claim created while the old volume was being reclaimed.
func (p *SharedVolumePromoter) DeleteAfterReader(ctx context.Context, hash, ns string) error {
	p.applyDefaults()
	short := ShortHash(hash)
	log := p.Log.WithFields(logrus.Fields{"hash": short, "namespace": ns})

	sc, err := p.scopeOf(ctx, hash, ns)
	if err != nil {
		return fmt.Errorf("shared-volume delete: %w", err)
	}
	if len(sc.foreign) > 0 {
		log.WithField("promoted_in", strings.Join(sc.foreign, ",")).Info("hash also promoted in other namespaces; leaving their claims, views and volumes")
	}

	// The primaries before any view goes: the views name them.
	observed, err := p.primariesOf(ctx, hash, ns, sc, log)
	if err != nil {
		return fmt.Errorf("shared-volume delete: %w", err)
	}
	primaries := make([]string, 0, len(observed))
	for _, pv := range observed {
		if markErr := markObservedVolume(ctx, p.KubeClient, pv, short); markErr != nil {
			return fmt.Errorf("shared-volume delete: mark primary PV %s: %w", pv.Name, markErr)
		}
		primaries = append(primaries, pv.Name)
	}
	errs := p.deleteScoped(ctx, hash, sc)
	if len(errs) > 0 {
		// A view or claim it could not reach may still mount the primary.
		return fmt.Errorf("shared-volume delete (primary kept): %s", strings.Join(errs, "; "))
	}
	if len(primaries) == 0 {
		// No primary determined, but a view still there (its deletion
		// waits for a pod) may mount one this delete could not name:
		// report it in use so the caller keeps the writer's volume, and
		// the record, until a retry finds none.
		after, scopeErr := p.scopeOf(ctx, hash, ns)
		if scopeErr != nil {
			return fmt.Errorf("shared-volume delete (primary kept): %w", scopeErr)
		}
		if len(after.views) > 0 {
			return fmt.Errorf("%w: view PV %s of an undetermined primary kept until it is gone", ErrSharedVolumeInUse, after.views[0].Name)
		}
		if len(after.unresolved) > 0 {
			return fmt.Errorf("%w: legacy view PV %s may mount this record's volume", ErrSharedVolumeInUse, after.unresolved[0])
		}
		return nil
	}

	left, err := p.remnantsOf(ctx, hash, ns, primaries)
	if err != nil {
		return fmt.Errorf("shared-volume delete (primary kept): %w", err)
	}
	for _, v := range sc.unresolved {
		left = append(left, "legacy view PV "+v+" (primary not determined)")
	}
	if len(left) > 0 {
		return fmt.Errorf("%w: primary PV %s kept until %s are gone", ErrSharedVolumeInUse,
			strings.Join(primaries, ","), strings.Join(left, ", "))
	}
	// Retain kept the volume past its claim; deleting a Retain PV object
	// would leave the volume on the storage for good. The provisioner
	// deletes both once the PV is released. ReclaimVolume hands a primary
	// back only when a cluster-wide read proves nothing but the writer
	// claim uses its volume: the checks above follow this record's own
	// views, and miss a view they cannot attribute (minted by an older
	// release, under another profile's transform).
	owner := types.NamespacedName{Namespace: ns, Name: "rwx-" + short}
	var reclaimErrs []error
	for _, pv := range observed {
		if err := ReclaimObservedVolume(ctx, p.KubeClient, pv, owner, short, log); err != nil {
			reclaimErrs = append(reclaimErrs, fmt.Errorf("primary PV %s: %w", pv.Name, err))
		}
	}
	if len(reclaimErrs) > 0 {
		return fmt.Errorf("shared-volume delete: %w", errors.Join(reclaimErrs...))
	}
	log.WithField("primary", strings.Join(primaries, ",")).Info("L2 shared volume handed back to its provisioner")
	return nil
}

// deleteScope is what a delete of (hash, ns) may remove. The catalog
// keeps one record per hash, but another namespace can hold its own
// promote of the same hash (a capture of the same content there): its
// rox claim, the promote's view when that namespace made it, the reader
// views and claims minted over its primary, and the primary itself are
// that promote's, never this record's.
type deleteScope struct {
	// views are the hash's view PVs this record owns: the promote's own
	// when its claim is in ns, and minted views not over another
	// namespace's primary.
	views []corev1.PersistentVolume
	// claims are rox claims in other namespaces minted over those views.
	claims []*corev1.PersistentVolumeClaim
	// clones are rox claims SnapshotClonePromoter.EnsureClaim cloned in
	// other namespaces. Each holds its own provisioned volume, so this
	// delete never removes one: nvsnap-server hands the volume back and
	// then deletes the claim, and only when no other namespace promoted
	// the hash (a clone does not record which promote it came from).
	clones []types.NamespacedName
	// foreign lists the other namespaces holding their own promote.
	foreign []string
	// unresolved lists legacy reader views (no labelSourcePV) whose
	// primary is not determined but may be this record's: they are left,
	// and keep the record's primary Retain.
	unresolved []string
}

// legacyCandidates returns the PVs a view minted before labelSourcePV
// may attach, by exact driver and handle (see legacyMatches). all caches
// the PV list.
func (p *SharedVolumePromoter) legacyCandidates(ctx context.Context, view *corev1.PersistentVolume, all *[]corev1.PersistentVolume) ([]*corev1.PersistentVolume, error) {
	if view.Spec.CSI == nil || view.Spec.CSI.VolumeHandle == "" {
		return nil, nil
	}
	if *all == nil {
		pvs, err := p.KubeClient.CoreV1().PersistentVolumes().List(ctx, metav1.ListOptions{})
		if err != nil {
			return nil, fmt.Errorf("list PVs: %w", err)
		}
		*all = append([]corev1.PersistentVolume{}, pvs.Items...)
	}
	return p.legacyMatches(view, *all), nil
}

// annProvisionedBy is set by the external provisioner on every PV it
// creates for a claim.
const annProvisionedBy = "pv.kubernetes.io/provisioned-by"

// notWriterVolume reports why pv is not the volume provisioned for the
// hash's writer claim (ns/rwx-<hash>), or "" when it is. Only that volume
// is ever handed back: another claim's PV that a view or label happens to
// name is left Retain.
func notWriterVolume(pv *corev1.PersistentVolume, hash, ns string) string {
	ref := pv.Spec.ClaimRef
	switch {
	case ref == nil:
		return "primary has no claimRef"
	case ref.Namespace != ns || ref.Name != "rwx-"+ShortHash(hash):
		return fmt.Sprintf("primary was provisioned for %s/%s, not this record's writer claim", ref.Namespace, ref.Name)
	case pv.Annotations[annProvisionedBy] == "":
		return "primary was not dynamically provisioned"
	}
	return ""
}

// pvClaimNS is the namespace of the claim pv is (or was) bound to.
func pvClaimNS(pv *corev1.PersistentVolume) string {
	if pv.Spec.ClaimRef == nil {
		return ""
	}
	return pv.Spec.ClaimRef.Namespace
}

// scopeOf sorts the hash's views and rox claims into those of the record
// in ns and those of another namespace's own promote.
func (p *SharedVolumePromoter) scopeOf(ctx context.Context, hash, ns string) (deleteScope, error) {
	var sc deleteScope
	secName := secondaryPVName(hash)
	foreign := map[string]bool{}
	all, err := p.viewsOf(ctx, hash)
	if err != nil {
		return sc, err
	}
	own, exists := map[string]bool{}, map[string]bool{}
	var pvList []corev1.PersistentVolume // listed once, for legacy views
	for i := range all {
		v := &all[i]
		exists[v.Name] = true
		if v.Name == secName {
			if o := pvClaimNS(v); o != "" && o != ns {
				foreign[o] = true // that namespace's promote made it
				continue
			}
		} else {
			// A reader view: the record's only when minted over a primary
			// provisioned for ns. A view minted before labelSourcePV is
			// resolved by its exact handle; one whose primary is not
			// determined is left (it may be another namespace's reader).
			src := v.Labels[labelSourcePV]
			if src == "" {
				cands, lookupErr := p.legacyCandidates(ctx, v, &pvList)
				if lookupErr != nil {
					return sc, lookupErr
				}
				if len(cands) != 1 {
					// Not determined: left in place. When one candidate is
					// provisioned for ns it may mount this record's primary,
					// which is then kept (sc.unresolved).
					for _, c := range cands {
						if pvClaimNS(c) == ns {
							sc.unresolved = append(sc.unresolved, v.Name)
							break
						}
					}
					continue
				}
				src = cands[0].Name
			}
			pv, lookupErr := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, src, metav1.GetOptions{})
			switch {
			case lookupErr == nil:
				if o := pvClaimNS(pv); o != "" && o != ns {
					continue // minted over another namespace's primary
				}
			case !apierrors.IsNotFound(lookupErr):
				return sc, fmt.Errorf("get primary PV %s of view %s: %w", src, v.Name, lookupErr)
			}
		}
		own[v.Name] = true
		sc.views = append(sc.views, *v)
	}
	pvcs, err := p.KubeClient.CoreV1().PersistentVolumeClaims("").List(ctx, metav1.ListOptions{LabelSelector: labelHashShort + "=" + ShortHash(hash)})
	if err != nil {
		return sc, fmt.Errorf("list rox claims: %w", err)
	}
	for i := range pvcs.Items {
		c := &pvcs.Items[i]
		if c.Name != sharedROXName(hash) || c.Namespace == ns {
			continue
		}
		id := types.NamespacedName{Namespace: c.Namespace, Name: c.Name}
		switch {
		case own[c.Spec.VolumeName]:
			sc.claims = append(sc.claims, c)
		case c.Labels[labelNamespace] == c.Namespace:
			sc.clones = append(sc.clones, id)
		case strings.HasPrefix(c.Spec.VolumeName, secName+"-"):
			if !exists[c.Spec.VolumeName] {
				// its view is already gone: nothing but the claim is left
				sc.claims = append(sc.claims, c)
			}
			// else a reader view minted over another namespace's primary
		default:
			foreign[c.Namespace] = true // that namespace's own promote
		}
	}
	for n := range foreign {
		sc.foreign = append(sc.foreign, n)
	}
	sort.Strings(sc.foreign)
	return sc, nil
}

// PromotedElsewhere returns the namespaces other than ns that hold their
// own promote of hash. A delete of the record in ns leaves what they use;
// nvsnap-server consults it before handing back clone volumes.
func (p *SharedVolumePromoter) PromotedElsewhere(ctx context.Context, hash, ns string) ([]string, error) {
	p.applyDefaults()
	sc, err := p.scopeOf(ctx, hash, ns)
	return sc.foreign, err
}

func deleteObservedClaim(ctx context.Context, kube kubernetes.Interface, c *corev1.PersistentVolumeClaim) error {
	pre := metav1.Preconditions{UID: &c.UID, ResourceVersion: &c.ResourceVersion}
	err := kube.CoreV1().PersistentVolumeClaims(c.Namespace).Delete(ctx, c.Name, metav1.DeleteOptions{Preconditions: &pre})
	if apierrors.IsNotFound(err) {
		return nil
	}
	return err
}

// deleteScoped removes the scope's claims, then its views.
func (p *SharedVolumePromoter) deleteScoped(ctx context.Context, hash string, sc deleteScope) []string {
	var errs []string
	for _, c := range sc.claims {
		if !IsCaptureClaim(c, hash) {
			errs = append(errs, fmt.Sprintf("unverified reader %s/%s", c.Namespace, c.Name))
			continue
		}
		if err := deleteObservedClaim(ctx, p.KubeClient, c); err != nil {
			errs = append(errs, fmt.Sprintf("rox %s/%s: %v", c.Namespace, c.Name, err))
		}
	}
	if len(errs) > 0 {
		return errs
	}
	for i := range sc.views {
		pv := &sc.views[i]
		pre := metav1.Preconditions{UID: &pv.UID, ResourceVersion: &pv.ResourceVersion}
		if err := p.KubeClient.CoreV1().PersistentVolumes().Delete(ctx, pv.Name, metav1.DeleteOptions{Preconditions: &pre}); err != nil && !apierrors.IsNotFound(err) {
			errs = append(errs, fmt.Sprintf("view PV %s: %v", sc.views[i].Name, err))
		}
	}
	return errs
}

// The original promote predates the short-hash label. Require its
// exact name as well as the metadata of a static capture reader.
func ownedCaptureView(v *corev1.PersistentVolume, hash string) bool {
	if v.Labels["app.kubernetes.io/managed-by"] != "nvsnap" || v.Labels["nvsnap.io/role"] != "reader-shared" ||
		(v.Spec.ClaimRef != nil && v.Spec.ClaimRef.Name != sharedROXName(hash)) {
		return false
	}
	short := v.Labels[labelHashShort]
	name := secondaryPVName(hash)
	return (v.Name == name && (short == "" || short == ShortHash(hash))) ||
		(short == ShortHash(hash) && strings.HasPrefix(v.Name, name+"-"))
}

// viewsOf returns the hash's view PVs: the promote's own and every view
// labelled with the hash.
func (p *SharedVolumePromoter) viewsOf(ctx context.Context, hash string) ([]corev1.PersistentVolume, error) {
	var out []corev1.PersistentVolume
	seen := map[string]bool{}
	sec, err := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, secondaryPVName(hash), metav1.GetOptions{})
	switch {
	case err == nil:
		if !ownedCaptureView(sec, hash) {
			return nil, fmt.Errorf("unverified secondary PV %s", sec.Name)
		}
		out = append(out, *sec)
		seen[sec.Name] = true
	case !apierrors.IsNotFound(err):
		return nil, fmt.Errorf("get secondary PV %s: %w", secondaryPVName(hash), err)
	}
	pvs, err := p.KubeClient.CoreV1().PersistentVolumes().List(ctx, metav1.ListOptions{LabelSelector: labelHashShort + "=" + ShortHash(hash)})
	if err != nil {
		return nil, fmt.Errorf("list view PVs: %w", err)
	}
	for i := range pvs.Items {
		if v := pvs.Items[i]; isSharedView(&v) && !seen[v.Name] {
			if !ownedCaptureView(&v, hash) {
				return nil, fmt.Errorf("unverified view PV %s", v.Name)
			}
			out = append(out, v)
			seen[v.Name] = true
		}
	}
	return out, nil
}

// primariesOf returns the primary PVs of the record's views, plus any an
// earlier, unfinished delete of the hash labelled reclaim-pending. Only a
// primary provisioned for a claim in ns is the record's: another
// namespace's (or one whose claim is unknown) is left Retain.
func (p *SharedVolumePromoter) primariesOf(ctx context.Context, hash, ns string, sc deleteScope, log logrus.FieldLogger) ([]*corev1.PersistentVolume, error) {
	var out []*corev1.PersistentVolume
	seen := map[string]bool{}
	add := func(pv *corev1.PersistentVolume) {
		if pv == nil || seen[pv.Name] {
			return
		}
		seen[pv.Name] = true
		if why := notWriterVolume(pv, hash, ns); why != "" {
			log.WithField("primary", pv.Name).Warnf("%s; leaving it Retain", why)
			return
		}
		out = append(out, pv)
	}
	var all []corev1.PersistentVolume // listed once, for views without labelSourcePV
	for i := range sc.views {
		pv, err := p.primaryOfView(ctx, &sc.views[i], &all, log)
		if err != nil {
			return nil, err
		}
		add(pv)
	}
	pending, err := p.KubeClient.CoreV1().PersistentVolumes().List(ctx, metav1.ListOptions{LabelSelector: labelReclaimPending + "=" + ShortHash(hash)})
	if err != nil {
		return nil, fmt.Errorf("list reclaim-pending PVs: %w", err)
	}
	for i := range pending.Items {
		if !isSharedView(&pending.Items[i]) {
			add(&pending.Items[i])
		}
	}
	return out, nil
}

// primaryOfView returns the observed primary PV the view attaches, or nil
// when it is gone or not determined exactly (logged). all caches the PV
// list for views minted before labelSourcePV.
func (p *SharedVolumePromoter) primaryOfView(ctx context.Context, view *corev1.PersistentVolume, all *[]corev1.PersistentVolume, log logrus.FieldLogger) (*corev1.PersistentVolume, error) {
	if view.Spec.CSI == nil || view.Spec.CSI.VolumeHandle == "" {
		return nil, nil
	}
	vlog := log.WithField("view", view.Name)
	if src := view.Labels[labelSourcePV]; src != "" {
		pv, err := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, src, metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			return nil, nil
		}
		if err != nil {
			return nil, fmt.Errorf("get primary PV %s of view %s: %w", src, view.Name, err)
		}
		if !p.attaches(view, pv) {
			vlog.WithField("primary", src).Warn("view's recorded primary does not hold the volume the view attaches; leaving it Retain")
			return nil, nil
		}
		return pv, nil
	}
	if *all == nil {
		pvs, err := p.KubeClient.CoreV1().PersistentVolumes().List(ctx, metav1.ListOptions{})
		if err != nil {
			return nil, fmt.Errorf("list PVs: %w", err)
		}
		*all = append([]corev1.PersistentVolume{}, pvs.Items...)
	}
	match := p.legacyMatches(view, *all)
	if len(match) != 1 {
		if len(match) > 1 {
			vlog.WithField("candidates", len(match)).Warn("primary of view not determined exactly; leaving them Retain")
		}
		return nil, nil
	}
	return match[0], nil
}

// attaches reports whether view is a view of primary's volume: primary is
// not itself a view, both use the same CSI driver, and the view's handle
// is the primary's under the driver's transform for the view's namespace
// (equal for "none", the namespace segment rewritten for "nvmesh").
func (p *SharedVolumePromoter) attaches(view, primary *corev1.PersistentVolume) bool {
	tx := p.transformFor(view.Spec.CSI.Driver)
	if name := view.Annotations[annVolumeHandleTransform]; name != "" {
		// The view says which transform minted it: judge it by that one,
		// not by this promoter's profile. An unknown name is not trusted.
		var err error
		if tx, err = LookupVolumeHandleTransform(name); err != nil {
			return false
		}
	}
	return attachesWith(view, primary, tx)
}

// attachesWith is attaches under transform tx.
func attachesWith(view, primary *corev1.PersistentVolume, tx VolumeHandleTransform) bool {
	if primary.Name == view.Name || isSharedView(primary) || primary.Spec.CSI == nil || view.Spec.CSI == nil {
		return false
	}
	if primary.Spec.CSI.Driver != view.Spec.CSI.Driver || primary.Spec.CSI.VolumeHandle == "" {
		return false
	}
	ns := view.Labels[labelNamespace]
	if view.Spec.ClaimRef != nil && view.Spec.ClaimRef.Namespace != "" {
		ns = view.Spec.ClaimRef.Namespace
	}
	if ns == "" {
		return false
	}
	h, err := tx(primary.Spec.CSI.VolumeHandle, ns)
	return err == nil && h == view.Spec.CSI.VolumeHandle
}

// legacyMatches returns the PVs of all that view, minted before
// labelSourcePV, attaches. When none does under the transform it is judged
// by and the view records no transform, those it attaches under any
// registered transform: a view minted under a storage-profile overlay that
// this process (nvsnap-server deletes with no profile) was not given.
// Callers use the result only when it is exactly one PV.
func (p *SharedVolumePromoter) legacyMatches(view *corev1.PersistentVolume, all []corev1.PersistentVolume) []*corev1.PersistentVolume {
	var out []*corev1.PersistentVolume
	for i := range all {
		if pv := &all[i]; p.attaches(view, pv) {
			out = append(out, pv)
		}
	}
	if len(out) > 0 || view.Annotations[annVolumeHandleTransform] != "" {
		return out
	}
	for i := range all {
		pv := &all[i]
		for _, tx := range volumeHandleTransforms {
			if attachesWith(view, pv, tx) {
				out = append(out, pv)
				break
			}
		}
	}
	return out
}

// transformFor judges a view that does not record its transform (minted
// before annVolumeHandleTransform): the configured Transform, or, when
// none was configured (nvsnap-server deleting without a storage profile),
// the built-in profile's transform for driver.
func (p *SharedVolumePromoter) transformFor(driver string) VolumeHandleTransform {
	if p.txDefaulted {
		if prof, ok := builtinProfiles[driver]; ok {
			if tx, err := LookupVolumeHandleTransform(prof.VolumeHandleTransform); err == nil {
				return tx
			}
		}
	}
	return p.Transform
}

// remnantsOf lists what still shares the primaries' volume: the hash's
// rox claim in ns, the record's views and the claims minted over them,
// and any other view minted from one of the primaries. Objects whose
// deletion is pending count: a pod still mounts them.
func (p *SharedVolumePromoter) remnantsOf(ctx context.Context, hash, ns string, primaries []string) ([]string, error) {
	var left []string
	if _, err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Get(ctx, sharedROXName(hash), metav1.GetOptions{}); err == nil {
		left = append(left, "claim "+ns+"/"+sharedROXName(hash))
	} else if !apierrors.IsNotFound(err) {
		return nil, fmt.Errorf("get rox claim: %w", err)
	}
	sc, err := p.scopeOf(ctx, hash, ns)
	if err != nil {
		return nil, err
	}
	for _, c := range sc.claims {
		left = append(left, "claim "+c.Namespace+"/"+c.Name)
	}
	seen := map[string]bool{}
	for i := range sc.views {
		seen[sc.views[i].Name] = true
		left = append(left, "view PV "+sc.views[i].Name)
	}
	for _, primary := range primaries {
		pvs, err := p.KubeClient.CoreV1().PersistentVolumes().List(ctx, metav1.ListOptions{LabelSelector: labelSourcePV + "=" + primary})
		if err != nil {
			return nil, fmt.Errorf("list views of %s: %w", primary, err)
		}
		for i := range pvs.Items {
			if v := &pvs.Items[i]; isSharedView(v) && !seen[v.Name] {
				seen[v.Name] = true
				left = append(left, "view PV "+v.Name)
			}
		}
	}
	return left, nil
}

func (p *SharedVolumePromoter) deletePVC(ctx context.Context, ns, name string) error {
	err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Delete(ctx, name, metav1.DeleteOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	return nil
}

func (p *SharedVolumePromoter) deletePV(ctx context.Context, name string) error {
	err := p.KubeClient.CoreV1().PersistentVolumes().Delete(ctx, name, metav1.DeleteOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	return nil
}

// Namespace-local claims. The capture namespace gets nvsnap-ro-pv-<hash>
// bound to rox-<hash> at promote. Any other namespace gets its own
// secondary PV, nvsnap-ro-pv-<hash>-<ns8>, with the handle rewritten for
// that namespace and a rox-<hash> claim bound to it: the same static-PV
// pattern NVCA uses for one model volume across tenant namespaces. Both
// carry nvsnap.io/hash-short and nvsnap.io/namespace so Delete can find
// every one of them.

const (
	labelHashShort = "nvsnap.io/hash-short"
	labelNamespace = "nvsnap.io/namespace"
)

// nsSuffix is a short stable token for a namespace name, safe in an
// object name regardless of the namespace's length.
func nsSuffix(ns string) string {
	sum := sha256.Sum256([]byte(ns))
	return hex.EncodeToString(sum[:4])
}

func namespacedSecondaryPVName(hash, ns string) string {
	return secondaryPVName(hash) + "-" + nsSuffix(ns)
}

// EnsureClaim mints rox-<hash> in ns from the promoted secondary PV.
//
// A primary labelled reclaim-pending belongs to a checkpoint being
// deleted: no view is minted over it (ErrNotFound). Delete marks the
// primary before it removes any view and hands it back only when no view
// is left, so the label is checked again after the mint: a view minted
// after that check would outlive the volume, and is removed instead.
func (p *SharedVolumePromoter) EnsureClaim(ctx context.Context, hash, ns string) error {
	p.applyDefaults()
	roxName := sharedROXName(hash)
	if c, err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Get(ctx, roxName, metav1.GetOptions{}); err == nil {
		if readerErr := validateReader(c, hash, p.StorageClass, p.Caps()); readerErr != nil {
			return readerErr
		}
		return p.claimServesLivePrimary(ctx, c)
	} else if !apierrors.IsNotFound(err) {
		return fmt.Errorf("get rox PVC %s/%s: %w", ns, roxName, err)
	}
	// The promote's own secondary PV is the proof the artifact exists and
	// the source of the CSI handle to rewrite.
	promoted, err := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, secondaryPVName(hash), metav1.GetOptions{})
	if err != nil {
		if apierrors.IsNotFound(err) {
			return ErrNotFound
		}
		return fmt.Errorf("get promoted PV %s: %w", secondaryPVName(hash), err)
	}
	if promoted.Spec.CSI == nil || promoted.Spec.CSI.VolumeHandle == "" {
		return fmt.Errorf("promoted PV %s has no CSI volumeHandle", promoted.Name)
	}
	var all []corev1.PersistentVolume
	primary, err := p.primaryOfView(ctx, promoted, &all, p.Log.WithField("hash", ShortHash(hash)))
	if err != nil {
		return err
	}
	if primary == nil {
		return fmt.Errorf("no primary PV determined for promoted PV %s (handle %q)", promoted.Name, promoted.Spec.CSI.VolumeHandle)
	}
	primaryName := primary.Name
	if v := primary.Labels[labelReclaimPending]; v != "" {
		return fmt.Errorf("primary PV %s is being reclaimed (checkpoint %s deleted): %w", primaryName, v, ErrNotFound)
	}
	// Labels go on at create: N pods of one chart are admitted in the same
	// second and each runs this, so a create-then-update would race on the
	// PV's resourceVersion (seen on dev1: "the object has been modified").
	// Create is idempotent through AlreadyExists; nothing here updates.
	secName := namespacedSecondaryPVName(hash, ns)
	labels := viewIdentity(hash, primary)
	labels[labelNamespace] = ns
	if err := p.ensureSecondaryPV(ctx, primary, secName, roxName, ns, labels); err != nil {
		return err
	}
	if err := p.ensureSharedROXPVC(ctx, ns, hash, roxName, secName, primary); err != nil {
		return err
	}
	return p.recheckNotReclaiming(ctx, primaryName, ns, roxName, secName)
}

// recheckNotReclaiming reads primary again after EnsureClaim minted a view
// of it. A delete that started meanwhile (labelled it reclaim-pending, or
// already handed it back) may have passed its last check for views before
// this one was created, so the view and claim just minted are removed and
// ErrNotFound returned: no pod is given a view of a volume being freed.
// When the primary cannot be read the error is returned and the claim
// kept: that is no proof of a reclaim.
func (p *SharedVolumePromoter) recheckNotReclaiming(ctx context.Context, primaryName, ns, roxName, secName string) error {
	why, err := p.reclaimingReason(ctx, primaryName)
	if err != nil {
		// Not a confirmed reclaim: another admission may already hold the
		// claim, so it stays. A later EnsureClaim checks again before it
		// hands the claim out (claimServesLivePrimary).
		return err
	}
	if why == nil {
		return nil
	}
	return p.removeView(ctx, why, ns, roxName, secName)
}

// reclaimingReason reports, as an ErrNotFound-wrapping error, why primary
// is confirmed to be handed back (gone, labelled reclaim-pending, or no
// longer Retain), or nil when it is not. A failed read returns err.
func (p *SharedVolumePromoter) reclaimingReason(ctx context.Context, primaryName string) (why, err error) {
	pv, getErr := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, primaryName, metav1.GetOptions{})
	switch {
	case apierrors.IsNotFound(getErr):
		return fmt.Errorf("primary PV %s is gone: %w", primaryName, ErrNotFound), nil
	case getErr != nil:
		return nil, fmt.Errorf("re-read primary PV %s: %w", primaryName, getErr)
	case pv.Labels[labelReclaimPending] != "":
		return fmt.Errorf("primary PV %s is being reclaimed (checkpoint %s deleted): %w", primaryName, pv.Labels[labelReclaimPending], ErrNotFound), nil
	case pv.Spec.PersistentVolumeReclaimPolicy != corev1.PersistentVolumeReclaimRetain:
		return fmt.Errorf("primary PV %s is no longer Retain: %w", primaryName, ErrNotFound), nil
	}
	return nil, nil
}

// claimServesLivePrimary checks an existing rox claim before EnsureClaim
// hands it out: when it is bound to a view whose recorded primary is
// confirmed handed back, the view and claim are removed and ErrNotFound
// returned. A claim on a view without labelSourcePV, or not on a view, is
// returned as before.
func (p *SharedVolumePromoter) claimServesLivePrimary(ctx context.Context, claim *corev1.PersistentVolumeClaim) error {
	viewName := claim.Spec.VolumeName
	if viewName == "" {
		return nil
	}
	view, err := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, viewName, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("get view PV %s of claim %s/%s: %w", viewName, claim.Namespace, claim.Name, err)
	}
	src := view.Labels[labelSourcePV]
	if !isSharedView(view) || src == "" {
		return nil
	}
	why, err := p.reclaimingReason(ctx, src)
	if err != nil || why == nil {
		return err
	}
	return p.removeView(ctx, why, claim.Namespace, claim.Name, viewName)
}

// removeView deletes a claim and the view it is bound to over a primary
// confirmed handed back, and returns why (wrapping ErrNotFound).
func (p *SharedVolumePromoter) removeView(ctx context.Context, why error, ns, roxName, secName string) error {
	var undo []string
	if err := p.deletePVC(ctx, ns, roxName); err != nil {
		undo = append(undo, fmt.Sprintf("rox %s/%s: %v", ns, roxName, err))
	}
	if err := p.deletePV(ctx, secName); err != nil {
		undo = append(undo, fmt.Sprintf("view PV %s: %v", secName, err))
	}
	if len(undo) > 0 {
		return fmt.Errorf("%w; removing the view minted over it failed: %s", why, strings.Join(undo, "; "))
	}
	return why
}

// MintReadOnly exposes the write-once model volume (a writer claim that
// has finished downloading) as a read-only claim in ns, for
// docs/design/helm-shared-model-volume.md on block storage. Same
// mechanics as the promote: the primary PV is kept (Retain), a secondary
// static PV with the namespace-rewritten handle is pre-bound to roClaim
// in ns. Unlike the promote the writer claim is kept: the writer pod is
// still running on it and later writers of the same identity must find
// it complete. Idempotent.
func (p *SharedVolumePromoter) MintReadOnly(ctx context.Context, writerNS, writerClaim, roPVName, roClaim, ns, labelKey string) error {
	p.applyDefaults()
	writer, err := p.KubeClient.CoreV1().PersistentVolumeClaims(writerNS).Get(ctx, writerClaim, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("get writer claim %s/%s: %w", writerNS, writerClaim, err)
	}
	if writer.Spec.VolumeName == "" {
		return fmt.Errorf("writer claim %s/%s has no bound PV yet", writerNS, writerClaim)
	}
	return p.MintReadOnlyFromPV(ctx, writer.Spec.VolumeName, roPVName, roClaim, ns, labelKey)
}

// MintReadOnlyFromPV is MintReadOnly for a retained primary PV whose claim
// has already been released (the model volume after its download Job).
func (p *SharedVolumePromoter) MintReadOnlyFromPV(ctx context.Context, primaryPV, roPVName, roClaim, ns, labelKey string) error {
	extra := map[string]string{}
	if labelKey != "" {
		extra["nvsnap.io/model"] = labelKey
	}
	return p.MintReadOnlyFromPVLabels(ctx, primaryPV, roPVName, roClaim, ns, extra)
}

// MintReadOnlyFromPVLabels is MintReadOnlyFromPV with caller-chosen
// identity labels on the minted PV and claim (model or cache volumes).
func (p *SharedVolumePromoter) MintReadOnlyFromPVLabels(ctx context.Context, primaryPV, roPVName, roClaim, ns string, extra map[string]string) error {
	return p.MintViewFromPVLabels(ctx, primaryPV, roPVName, roClaim, ns, extra, true)
}

// MintViewFromPVLabels exposes primaryPV in ns as the claim named claim,
// bound to a static view PV named pvName. readOnly selects a reader's
// view (ReadOnlyMany, read-only mount) or a writer's view (ReadWriteMany,
// read-write), the latter for a download Job on storage that is shared
// while written. Idempotent.
func (p *SharedVolumePromoter) MintViewFromPVLabels(ctx context.Context, primaryPV, pvName, claim, ns string, extra map[string]string, readOnly bool) error {
	roPVName, roClaim := pvName, claim
	p.applyDefaults()
	primary, err := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, primaryPV, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("get primary PV %s: %w", primaryPV, err)
	}
	if primary.Spec.CSI == nil || primary.Spec.CSI.VolumeHandle == "" {
		return fmt.Errorf("primary PV %s has no CSI volumeHandle", primary.Name)
	}
	if primary.Spec.PersistentVolumeReclaimPolicy != corev1.PersistentVolumeReclaimRetain {
		primary.Spec.PersistentVolumeReclaimPolicy = corev1.PersistentVolumeReclaimRetain
		if _, err := p.KubeClient.CoreV1().PersistentVolumes().Update(ctx, primary, metav1.UpdateOptions{}); err != nil && !apierrors.IsConflict(err) {
			return fmt.Errorf("set primary PV %s reclaim=Retain: %w", primary.Name, err)
		}
	}
	// nvsnap.io/source-pv (modelvolume.SourcePVLabel) names the primary a
	// view was minted from, so the reaper judges generations of one set
	// apart.
	labels := map[string]string{labelNamespace: ns, labelSourcePV: primary.Name}
	for k, v := range extra {
		labels[k] = v
	}
	if err := p.ensureViewPV(ctx, primary, roPVName, roClaim, ns, readOnly, labels); err != nil {
		return err
	}
	if _, err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Get(ctx, roClaim, metav1.GetOptions{}); err == nil {
		return nil
	} else if !apierrors.IsNotFound(err) {
		return fmt.Errorf("get view claim %s/%s: %w", ns, roClaim, err)
	}
	sc := p.StorageClass
	claimRole, access := "reader", corev1.ReadOnlyMany
	if !readOnly {
		claimRole, access = "writer", corev1.ReadWriteMany
	}
	pvcLabels := map[string]string{"app.kubernetes.io/managed-by": "nvsnap", "nvsnap.io/role": claimRole, labelNamespace: ns, labelSourcePV: primary.Name}
	for k, v := range extra {
		pvcLabels[k] = v
	}
	pvc := &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name: roClaim, Namespace: ns,
			Labels: pvcLabels,
		},
		Spec: corev1.PersistentVolumeClaimSpec{
			AccessModes:      []corev1.PersistentVolumeAccessMode{access},
			VolumeName:       roPVName,
			StorageClassName: &sc,
			Resources:        corev1.VolumeResourceRequirements{Requests: corev1.ResourceList{corev1.ResourceStorage: viewRequest(primary)}},
		},
	}
	if _, err := p.KubeClient.CoreV1().PersistentVolumeClaims(ns).Create(ctx, pvc, metav1.CreateOptions{}); err != nil && !apierrors.IsAlreadyExists(err) {
		return fmt.Errorf("create view claim %s/%s: %w", ns, roClaim, err)
	}
	return nil
}
