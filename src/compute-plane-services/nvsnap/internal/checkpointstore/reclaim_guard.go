// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package checkpointstore

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
)

// ReclaimVolume is the only way nvsnap sets a PV's reclaim policy to
// Delete, which makes the provisioner destroy the backing storage once the
// PV is released. Kubernetes does not know that nvsnap's static views (and
// views minted by older releases, or under another profile's handle
// transform) attach the same storage, so the PV is handed back only after
// it is proven, from a fresh cluster-wide read, that nothing but owner
// uses it:
//
//   - the PV is not itself a view, is a CSI volume, and its claimRef is
//     empty or owner;
//   - no claim in any namespace other than owner names the PV;
//   - no claim in any namespace is bound to a PV that attaches the same
//     volume (same driver and the same handle, or the handle any
//     registered VolumeHandleTransform makes of it for some namespace, or
//     labelled nvsnap.io/source-pv with its name);
//   - no other PV attaches the same volume, bound or not (a view still
//     being deleted, or pre-bound to a claim not yet created).
//
// Before it judges, the PV is labelled nvsnap.io/reclaim-pending=mark
// (the short hash of the checkpoint being deleted; kept if already set), so
// a Promote or EnsureClaim that mints a view of it afterwards sees the
// label when it re-reads the PV and removes that view: either the view
// exists when the users are listed, or its creator backs out.
//
// When something else uses the volume its reclaim policy is left
// unchanged and the error wraps ErrSharedVolumeInUse; when the proof
// cannot be made (a read fails, the PV is not CSI, an EFS handle does not
// parse) the policy is left unchanged and the error says why. Either way
// the reason is logged and the caller keeps its record for a retry. A PV
// that is already gone is not an error.
func ReclaimVolume(ctx context.Context, kube kubernetes.Interface, name string, owner types.NamespacedName, mark string, log logrus.FieldLogger) error {
	pv, err := kube.CoreV1().PersistentVolumes().Get(ctx, name, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("PV %s kept: read: %w", name, err)
	}
	return ReclaimObservedVolume(ctx, kube, pv, owner, mark, log)
}

// ReclaimObservedVolume acts on the exact volume whose ownership was
// verified. Both patches carry Kubernetes preconditions, including the
// first patch, before the broader check for other users of its storage.
func ReclaimObservedVolume(ctx context.Context, kube kubernetes.Interface, pv *corev1.PersistentVolume, owner types.NamespacedName, mark string, log logrus.FieldLogger) error {
	name := pv.Name
	var err error
	if log == nil {
		log = logrus.StandardLogger()
	}
	plog := log.WithFields(logrus.Fields{"pv": name, "owner": owner.String()})
	if err = markObservedVolume(ctx, kube, pv, mark); err != nil {
		if apierrors.IsNotFound(err) {
			return nil
		}
		return err
	}
	claimants, err := volumeClaimants(ctx, kube, pv, owner)
	if err != nil {
		plog.WithError(err).Warn("cannot prove the volume unused; leaving its reclaim policy unchanged")
		return fmt.Errorf("PV %s kept: cannot prove it unused: %w", name, err)
	}
	if len(claimants) > 0 {
		plog.WithField("users", strings.Join(claimants, "; ")).Warn("volume still used by others; leaving its reclaim policy unchanged")
		return fmt.Errorf("%w: PV %s kept: %s", ErrSharedVolumeInUse, name, strings.Join(claimants, "; "))
	}
	// The resourceVersion makes the patch fail if the PV changed (was
	// bound to another claim) since it was judged.
	patch := []byte(fmt.Sprintf(`{"metadata":{"uid":%q,"resourceVersion":%q},"spec":{"persistentVolumeReclaimPolicy":"Delete"}}`, pv.UID, pv.ResourceVersion))
	if _, err := kube.CoreV1().PersistentVolumes().Patch(ctx, name, types.MergePatchType, patch, metav1.PatchOptions{}); err != nil && !apierrors.IsNotFound(err) {
		return fmt.Errorf("PV %s: set reclaim Delete: %w", name, err)
	}
	return nil
}

func markObservedVolume(ctx context.Context, kube kubernetes.Interface, pv *corev1.PersistentVolume, mark string) error {
	if mark == "" || pv.Labels[labelReclaimPending] == mark {
		return nil
	}
	if pv.Labels[labelReclaimPending] != "" {
		return fmt.Errorf("PV %s marked for another capture", pv.Name)
	}
	patch := []byte(fmt.Sprintf(`{"metadata":{"uid":%q,"resourceVersion":%q,"labels":{%q:%q}}}`, pv.UID, pv.ResourceVersion, labelReclaimPending, mark))
	updated, err := kube.CoreV1().PersistentVolumes().Patch(ctx, pv.Name, types.MergePatchType, patch, metav1.PatchOptions{})
	if err != nil {
		return fmt.Errorf("PV %s kept: mark reclaim-pending: %w", pv.Name, err)
	}
	*pv = *updated
	return nil
}

// volumeClaimants lists everything other than owner that uses pv's
// volume, or returns an error when that cannot be determined.
func volumeClaimants(ctx context.Context, kube kubernetes.Interface, pv *corev1.PersistentVolume, owner types.NamespacedName) ([]string, error) {
	if isSharedView(pv) {
		return nil, fmt.Errorf("PV is an nvsnap view of another volume (role %s)", pv.Labels["nvsnap.io/role"])
	}
	if pv.Spec.CSI == nil || pv.Spec.CSI.Driver == "" || pv.Spec.CSI.VolumeHandle == "" {
		return nil, fmt.Errorf("PV is not a CSI volume with a handle; its other attachments cannot be judged")
	}
	if pv.Spec.CSI.Driver == efsDriver {
		if _, _, ok := efsVolume(pv.Spec.CSI.VolumeHandle); !ok {
			return nil, fmt.Errorf("EFS handle %q does not parse; its other attachments cannot be judged", pv.Spec.CSI.VolumeHandle)
		}
	}
	var out []string
	if ref := pv.Spec.ClaimRef; ref != nil && (ref.Namespace != owner.Namespace || ref.Name != owner.Name) {
		out = append(out, fmt.Sprintf("claimRef %s/%s (phase %s)", ref.Namespace, ref.Name, pv.Status.Phase))
	}
	pvList, err := kube.CoreV1().PersistentVolumes().List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, fmt.Errorf("list PVs: %w", err)
	}
	pvcList, err := kube.CoreV1().PersistentVolumeClaims("").List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, fmt.Errorf("list claims: %w", err)
	}

	// Every namespace a transform may have been applied for: those of the
	// claims and PVs in the cluster (a view is always minted pre-bound to
	// a claim in its namespace). Only real namespace names are tried: a
	// transform applied for an arbitrary string can turn one volume's
	// handle into another's (on EFS, one access point into another on
	// the same filesystem).
	namespaces := map[string]bool{owner.Namespace: true}
	for i := range pvcList.Items {
		namespaces[pvcList.Items[i].Namespace] = true
	}
	byName := make(map[string]*corev1.PersistentVolume, len(pvList.Items))
	for i := range pvList.Items {
		x := &pvList.Items[i]
		byName[x.Name] = x
		for _, n := range pvNamespaces(x) {
			namespaces[n] = true
		}
	}
	shares := func(x *corev1.PersistentVolume) bool { return sharesVolume(pv, x, namespaces) }

	for i := range pvcList.Items {
		c := &pvcList.Items[i]
		vol := c.Spec.VolumeName
		if vol == "" {
			continue // names no volume; a PV pre-bound to it is found below
		}
		if c.Namespace == owner.Namespace && c.Name == owner.Name && vol == pv.Name {
			continue
		}
		if vol == pv.Name {
			out = append(out, fmt.Sprintf("claim %s/%s names it", c.Namespace, c.Name))
			continue
		}
		if x := byName[vol]; x != nil && shares(x) {
			out = append(out, fmt.Sprintf("claim %s/%s is bound to PV %s of the same volume", c.Namespace, c.Name, vol))
		}
	}
	for i := range pvList.Items {
		x := &pvList.Items[i]
		if x.Name == pv.Name || !shares(x) {
			continue
		}
		what := "PV " + x.Name + " attaches the same volume"
		if ref := x.Spec.ClaimRef; ref != nil {
			what += fmt.Sprintf(" (claimRef %s/%s)", ref.Namespace, ref.Name)
		}
		if x.DeletionTimestamp != nil {
			what += " (deletion pending)"
		}
		out = append(out, what)
	}
	sort.Strings(out)
	return out, nil
}

// sharesVolume reports whether x (another PV) attaches pv's volume: it
// records pv as its source, or it uses pv's CSI driver with pv's handle,
// or with the handle a registered transform makes of pv's for a
// namespace x names or one of namespaces.
func sharesVolume(pv, x *corev1.PersistentVolume, namespaces map[string]bool) bool {
	if x.Name == pv.Name {
		return false
	}
	if x.Labels[labelSourcePV] == pv.Name {
		return true
	}
	if x.Spec.CSI == nil || x.Spec.CSI.Driver != pv.Spec.CSI.Driver {
		return false
	}
	driver, h := pv.Spec.CSI.Driver, x.Spec.CSI.VolumeHandle
	if sameVolume(driver, pv.Spec.CSI.VolumeHandle, h) {
		return true
	}
	try := func(n string) bool {
		for _, tx := range volumeHandleTransforms {
			if got, err := tx(pv.Spec.CSI.VolumeHandle, n); err == nil && sameVolume(driver, got, h) {
				return true
			}
		}
		return false
	}
	for _, n := range pvNamespaces(x) {
		if try(n) {
			return true
		}
	}
	for n := range namespaces {
		if try(n) {
			return true
		}
	}
	return false
}

// pvNamespaces are the namespaces a PV names: its claimRef's and its
// nvsnap.io/namespace label.
func pvNamespaces(x *corev1.PersistentVolume) []string {
	var out []string
	if x.Spec.ClaimRef != nil && x.Spec.ClaimRef.Namespace != "" {
		out = append(out, x.Spec.ClaimRef.Namespace)
	}
	if n := x.Labels[labelNamespace]; n != "" {
		out = append(out, n)
	}
	return out
}

const efsDriver = "efs.csi.aws.com"

// sameVolume reports whether other, the handle of another PV of driver,
// names the backing volume of ours, a handle derived from the PV being
// reclaimed. Most drivers name a volume by its whole handle. An EFS handle
// is "fs-id[:subpath[:access-point]]", so two handles that differ in the
// subpath can name the same access point: EFS compares the file system and
// access point. Another PV's handle that does not parse is taken to share
// the volume; a derived one that does not parse (a transform that does not
// apply to EFS) names nothing.
func sameVolume(driver, ours, other string) bool {
	if ours == other {
		return true
	}
	if driver != efsDriver {
		return false
	}
	fa, apa, oka := efsVolume(ours)
	if !oka {
		return false
	}
	fb, apb, okb := efsVolume(other)
	if !okb {
		return true
	}
	// Without an access point, ours is the file system itself.
	return fa == fb && (apa == "" || apa == apb)
}

// efsVolume parses an EFS CSI handle into its file system and access point
// ("" when the handle names none).
func efsVolume(h string) (fs, ap string, ok bool) {
	parts := strings.SplitN(h, ":", 3)
	if !strings.HasPrefix(parts[0], "fs-") || len(parts[0]) <= 3 {
		return "", "", false
	}
	if len(parts) == 3 {
		ap = parts[2]
		if ap != "" && !strings.HasPrefix(ap, "fsap-") {
			return "", "", false
		}
	}
	return parts[0], ap, true
}
