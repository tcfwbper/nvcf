// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package checkpointstore

import (
	"context"
	"errors"
	"testing"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// SharedVolumePromoter.Delete hands a checkpoint's primary PV back to its
// provisioner (reclaim Delete), which deletes the backing volume. It must
// pick exactly that checkpoint's primary, and only once nothing else still
// mounts the volume: Kubernetes does not know the views share it.

const delHash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

// csiPV is a provisioned PV whose claim was the writer of delHash in
// fn-efs (the namespace the EFS tests delete in).
func csiPV(name, driver, handle string, labels map[string]string) *corev1.PersistentVolume {
	return &corev1.PersistentVolume{
		ObjectMeta: metav1.ObjectMeta{Name: name, Labels: labels, Annotations: map[string]string{annProvisionedBy: "efs.csi.aws.com"}},
		Spec: corev1.PersistentVolumeSpec{
			Capacity:                      corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("10Gi")},
			PersistentVolumeReclaimPolicy: corev1.PersistentVolumeReclaimRetain,
			PersistentVolumeSource: corev1.PersistentVolumeSource{
				CSI: &corev1.CSIPersistentVolumeSource{Driver: driver, VolumeHandle: handle},
			},
			ClaimRef: &corev1.ObjectReference{Kind: "PersistentVolumeClaim", Namespace: "fn-efs", Name: "rwx-" + ShortHash(delHash)},
		},
		Status: corev1.PersistentVolumeStatus{Phase: corev1.VolumeReleased},
	}
}

// legacyView is a capture-namespace view as promotes before the
// nvsnap.io/source-pv label minted it.
func legacyView(hash, ns, driver, handle string) *corev1.PersistentVolume {
	v := csiPV(secondaryPVName(hash), driver, handle, map[string]string{
		"app.kubernetes.io/managed-by": "nvsnap", "nvsnap.io/per-capture": "true", "nvsnap.io/role": "reader-shared",
	})
	v.Spec.ClaimRef = &corev1.ObjectReference{Kind: "PersistentVolumeClaim", Namespace: ns, Name: sharedROXName(hash)}
	v.Status.Phase = corev1.VolumeBound
	return v
}

func reclaimPolicy(t *testing.T, kc *fake.Clientset, name string) corev1.PersistentVolumeReclaimPolicy {
	t.Helper()
	pv, err := kc.CoreV1().PersistentVolumes().Get(context.Background(), name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("get PV %s: %v", name, err)
	}
	return pv.Spec.PersistentVolumeReclaimPolicy
}

func efsPromoter(kc *fake.Clientset) *SharedVolumePromoter {
	tx, _ := LookupVolumeHandleTransform("none")
	return &SharedVolumePromoter{KubeClient: kc, StorageClass: "efs-sc", Transform: tx, Log: logrus.New()}
}

// On EFS (transform none) every handle on a filesystem shares the prefix
// "fs-X::". The primary of a deleted checkpoint must be found by its exact
// handle; another checkpoint's (or a model volume's) primary on the same
// filesystem must never be handed back.
func TestSharedVolumeDelete_EFSNeverReclaimsAnotherVolumeOnTheFilesystem(t *testing.T) {
	const ns, driver = "fn-efs", "efs.csi.aws.com"
	kc := fake.NewSimpleClientset(
		legacyView(delHash, ns, driver, "fs-1::fsap-aaa"),
		csiPV("pv-own", driver, "fs-1::fsap-aaa", nil),
		csiPV("pv-other-checkpoint", driver, "fs-1::fsap-bbb", nil),
		csiPV("pv-model-volume", driver, "fs-1::fsap-ccc", map[string]string{"nvsnap.io/role": "writer"}),
	)
	if err := efsPromoter(kc).Delete(context.Background(), delHash, ns); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if got := reclaimPolicy(t, kc, "pv-own"); got != corev1.PersistentVolumeReclaimDelete {
		t.Errorf("own primary reclaim=%s, want Delete", got)
	}
	for _, other := range []string{"pv-other-checkpoint", "pv-model-volume"} {
		if got := reclaimPolicy(t, kc, other); got != corev1.PersistentVolumeReclaimRetain {
			t.Errorf("%s reclaim=%s: another volume on the same filesystem was handed back", other, got)
		}
	}
}

// The primary may already be gone (an earlier delete, an operator): a
// view's handle must then match nothing, not the first PV that shares its
// prefix.
func TestSharedVolumeDelete_EFSPrimaryGoneReclaimsNothing(t *testing.T) {
	const ns, driver = "fn-efs", "efs.csi.aws.com"
	kc := fake.NewSimpleClientset(
		legacyView(delHash, ns, driver, "fs-1::fsap-aaa"),
		csiPV("pv-other-checkpoint", driver, "fs-1::fsap-bbb", nil),
	)
	if err := efsPromoter(kc).Delete(context.Background(), delHash, ns); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if got := reclaimPolicy(t, kc, "pv-other-checkpoint"); got != corev1.PersistentVolumeReclaimRetain {
		t.Errorf("another checkpoint's primary reclaim=%s, want Retain", got)
	}
}

// Two PVs that both match a legacy view's handle exactly: the primary is
// not uniquely determined, so nothing is handed back (a leak is
// recoverable, a deleted volume is not).
func TestSharedVolumeDelete_AmbiguousLegacyPrimaryReclaimsNothing(t *testing.T) {
	const ns, driver = "fn-efs", "efs.csi.aws.com"
	kc := fake.NewSimpleClientset(
		legacyView(delHash, ns, driver, "fs-1::fsap-aaa"),
		csiPV("pv-a", driver, "fs-1::fsap-aaa", nil),
		csiPV("pv-b", driver, "fs-1::fsap-aaa", nil),
	)
	if err := efsPromoter(kc).Delete(context.Background(), delHash, ns); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	assertViewGone(t, kc, secondaryPVName(delHash))
	for _, n := range []string{"pv-a", "pv-b"} {
		if got := reclaimPolicy(t, kc, n); got != corev1.PersistentVolumeReclaimRetain {
			t.Errorf("%s reclaim=%s with an ambiguous primary, want Retain", n, got)
		}
	}
}

// Every view records the primary it was minted from, so Delete names the
// primary exactly instead of searching for it.
func TestSharedVolumeViewsRecordTheirPrimary(t *testing.T) {
	kc := sharedFixture(delHash, "capture-ns")
	p := sharedPromoter(kc)
	ctx := context.Background()
	if _, err := p.Promote(ctx, PromoteInput{Hash: delHash, Namespace: "capture-ns", WriterPVCName: "rwx-" + ShortHash(delHash)}); err != nil {
		t.Fatalf("Promote: %v", err)
	}
	if err := p.EnsureClaim(ctx, delHash, "fn-ns"); err != nil {
		t.Fatalf("EnsureClaim: %v", err)
	}
	for _, name := range []string{secondaryPVName(delHash), namespacedSecondaryPVName(delHash, "fn-ns")} {
		v, err := kc.CoreV1().PersistentVolumes().Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			t.Fatalf("view %s: %v", name, err)
		}
		if got := v.Labels[labelSourcePV]; got != "pv-primary" {
			t.Errorf("view %s %s=%q, want pv-primary", name, labelSourcePV, got)
		}
		if got := v.Labels[labelHashShort]; got != ShortHash(delHash) {
			t.Errorf("view %s %s=%q, want %s", name, labelHashShort, got, ShortHash(delHash))
		}
	}
}

// A view whose recorded primary does not hold the volume the view
// attaches (another driver, another handle) is not trusted: nothing is
// handed back.
func TestSharedVolumeDelete_InconsistentRecordedPrimaryReclaimsNothing(t *testing.T) {
	const ns, driver = "fn-efs", "efs.csi.aws.com"
	v := legacyView(delHash, ns, driver, "fs-1::fsap-aaa")
	v.Labels[labelSourcePV] = "pv-wrong"
	kc := fake.NewSimpleClientset(v, csiPV("pv-wrong", driver, "fs-1::fsap-zzz", nil))
	if err := efsPromoter(kc).Delete(context.Background(), delHash, ns); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	assertViewGone(t, kc, secondaryPVName(delHash))
	if got := reclaimPolicy(t, kc, "pv-wrong"); got != corev1.PersistentVolumeReclaimRetain {
		t.Errorf("recorded primary with another handle reclaim=%s, want Retain", got)
	}
}

// promotedWithReader promotes delHash in capture-ns and mints a reader
// claim in fn-ns, through the code under test.
func promotedWithReader(t *testing.T) (*fake.Clientset, *SharedVolumePromoter) {
	t.Helper()
	kc := sharedFixture(delHash, "capture-ns")
	p := sharedPromoter(kc)
	ctx := context.Background()
	if _, err := p.Promote(ctx, PromoteInput{Hash: delHash, Namespace: "capture-ns", WriterPVCName: "rwx-" + ShortHash(delHash)}); err != nil {
		t.Fatalf("Promote: %v", err)
	}
	if err := p.EnsureClaim(ctx, delHash, "fn-ns"); err != nil {
		t.Fatalf("EnsureClaim: %v", err)
	}
	return kc, p
}

// A view still in use (a pod mounts its claim, so the PV's protection
// finalizer holds its deletion) keeps the primary Retain: the primary is
// handed back only once every view and rox claim of the hash is gone, and
// a later Delete (retry, reaper sweep) does that.
func TestSharedVolumeDelete_WaitsForEveryViewBeforeReclaim(t *testing.T) {
	kc, p := promotedWithReader(t)
	ctx := context.Background()
	held := namespacedSecondaryPVName(delHash, "fn-ns")
	inUse := true
	kc.PrependReactor("delete", "persistentvolumes", func(a k8stesting.Action) (bool, runtime.Object, error) {
		// The fake client runs no finalizers: model the pending deletion
		// by keeping the object.
		return inUse && a.(k8stesting.DeleteAction).GetName() == held, nil, nil
	})

	err := p.Delete(ctx, delHash, "capture-ns")
	if err == nil {
		t.Error("Delete returned nil while a view still holds the volume; a retry would never be scheduled")
	}
	if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimRetain {
		t.Fatalf("primary reclaim=%s while view %s is still there, want Retain", got, held)
	}

	// The pod goes, the view's deletion completes; the retry finds the
	// primary although no view is left to point at it.
	inUse = false
	if err := kc.CoreV1().PersistentVolumes().Delete(ctx, held, metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := p.Delete(ctx, delHash, "capture-ns"); err != nil {
		t.Fatalf("retry Delete: %v", err)
	}
	if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimDelete {
		t.Errorf("primary reclaim=%s after the last view went, want Delete", got)
	}
}

// A rox claim still there in another namespace (deletion pending) also
// keeps the primary.
func TestSharedVolumeDelete_WaitsForEveryClaimBeforeReclaim(t *testing.T) {
	kc, p := promotedWithReader(t)
	kc.PrependReactor("delete", "persistentvolumeclaims", func(a k8stesting.Action) (bool, runtime.Object, error) {
		return a.GetNamespace() == "fn-ns", nil, nil
	})
	if err := p.Delete(context.Background(), delHash, "capture-ns"); err == nil {
		t.Error("Delete returned nil while a rox claim still exists")
	}
	if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimRetain {
		t.Errorf("primary reclaim=%s while a rox claim is still there, want Retain", got)
	}
}

// A failure to clean up the views and claims in other namespaces keeps the
// primary: the views it could not list may still mount it.
func TestSharedVolumeDelete_CleanupErrorKeepsThePrimary(t *testing.T) {
	kc, p := promotedWithReader(t)
	kc.PrependReactor("list", "persistentvolumeclaims", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, errors.New("apiserver unavailable")
	})
	if err := p.Delete(context.Background(), delHash, "capture-ns"); err == nil {
		t.Error("Delete returned nil although listing the rox claims failed")
	}
	if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimRetain {
		t.Errorf("primary reclaim=%s after a failed cleanup, want Retain", got)
	}
}

// The full path still frees the storage: every view and claim goes, then
// the primary is handed back.
func TestSharedVolumeDelete_ReclaimsAfterFullCleanup(t *testing.T) {
	kc, p := promotedWithReader(t)
	ctx := context.Background()
	if err := p.Delete(ctx, delHash, "capture-ns"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimDelete {
		t.Errorf("primary reclaim=%s, want Delete", got)
	}
}

// EnsureClaim finds the primary the same exact way: on EFS a prefix match
// would mint a reader claim over another checkpoint's volume.
func TestSharedVolumeEnsureClaim_EFSNeverMintsOverAnotherVolume(t *testing.T) {
	const ns, driver = "fn-efs", "efs.csi.aws.com"
	kc := fake.NewSimpleClientset(
		legacyView(delHash, ns, driver, "fs-1::fsap-aaa"),
		csiPV("pv-other-checkpoint", driver, "fs-1::fsap-bbb", nil),
	)
	if err := efsPromoter(kc).EnsureClaim(context.Background(), delHash, "fn-reader"); err == nil {
		t.Error("EnsureClaim succeeded with the promote's primary gone")
	}
	if _, err := kc.CoreV1().PersistentVolumes().Get(context.Background(), namespacedSecondaryPVName(delHash, "fn-reader"), metav1.GetOptions{}); err == nil {
		t.Error("a view was minted over another checkpoint's volume")
	}
}

func assertViewGone(t *testing.T, kc *fake.Clientset, name string) {
	t.Helper()
	if _, err := kc.CoreV1().PersistentVolumes().Get(context.Background(), name, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("view PV %s still there after Delete (err=%v): the cleanup did not run", name, err)
	}
}

// holdPV models a PV whose deletion waits for a pod (the fake client runs
// no finalizers): deleting it keeps the object.
func holdPV(kc *fake.Clientset, name string) {
	kc.PrependReactor("delete", "persistentvolumes", func(a k8stesting.Action) (bool, runtime.Object, error) {
		return a.(k8stesting.DeleteAction).GetName() == name, nil, nil
	})
}

// A view whose primary is not determined (two PVs match its handle) and
// whose deletion still waits for a pod may mount the writer's volume:
// Delete must report it in use, so nvsnap-server keeps the writer's
// volume and the record, instead of returning nil.
func TestSharedVolumeDelete_UndeterminedPrimaryWithAViewLeftIsInUse(t *testing.T) {
	const ns, driver = "fn-efs", "efs.csi.aws.com"
	kc := fake.NewSimpleClientset(
		legacyView(delHash, ns, driver, "fs-1::fsap-aaa"),
		csiPV("pv-a", driver, "fs-1::fsap-aaa", nil),
		csiPV("pv-b", driver, "fs-1::fsap-aaa", nil),
	)
	holdPV(kc, secondaryPVName(delHash))
	err := efsPromoter(kc).Delete(context.Background(), delHash, ns)
	if !errors.Is(err, ErrSharedVolumeInUse) {
		t.Fatalf("Delete err=%v, want ErrSharedVolumeInUse while a view of an undetermined primary is left", err)
	}
	for _, n := range []string{"pv-a", "pv-b"} {
		if got := reclaimPolicy(t, kc, n); got != corev1.PersistentVolumeReclaimRetain {
			t.Errorf("%s reclaim=%s, want Retain", n, got)
		}
	}
}

// Same for a view whose recorded primary is gone.
func TestSharedVolumeDelete_ViewOfAGonePrimaryLeftIsInUse(t *testing.T) {
	const ns, driver = "fn-efs", "efs.csi.aws.com"
	v := legacyView(delHash, ns, driver, "fs-1::fsap-aaa")
	v.Labels[labelSourcePV] = "pv-gone"
	kc := fake.NewSimpleClientset(v)
	holdPV(kc, v.Name)
	if err := efsPromoter(kc).Delete(context.Background(), delHash, ns); !errors.Is(err, ErrSharedVolumeInUse) {
		t.Fatalf("Delete err=%v, want ErrSharedVolumeInUse", err)
	}
}

// A checkpoint being deleted (primary labelled reclaim-pending) gets no
// new reader view.
func TestSharedVolumeEnsureClaim_RefusesAPrimaryBeingReclaimed(t *testing.T) {
	kc := sharedFixture(delHash, "capture-ns")
	p := sharedPromoter(kc)
	ctx := context.Background()
	if _, err := p.Promote(ctx, PromoteInput{Hash: delHash, Namespace: "capture-ns", WriterPVCName: "rwx-" + ShortHash(delHash)}); err != nil {
		t.Fatalf("Promote: %v", err)
	}
	seen, readErr := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, "pv-primary", metav1.GetOptions{})
	if readErr != nil {
		t.Fatal(readErr)
	}
	if err := markObservedVolume(ctx, p.KubeClient, seen, ShortHash(delHash)); err != nil {
		t.Fatal(err)
	}
	if err := p.EnsureClaim(ctx, delHash, "fn-ns"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("EnsureClaim err=%v, want ErrNotFound for a checkpoint being deleted", err)
	}
	if _, err := kc.CoreV1().PersistentVolumes().Get(ctx, namespacedSecondaryPVName(delHash, "fn-ns"), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("a view was minted over a primary being reclaimed (err=%v)", err)
	}
}

// A delete that passes its last check for views just before EnsureClaim
// mints one, and hands the primary back: the view and claim just minted
// must not survive, or a restore would mount a volume being freed.
func TestSharedVolumeEnsureClaim_UndoesAViewRacingAReclaim(t *testing.T) {
	kc := sharedFixture(delHash, "capture-ns")
	p := sharedPromoter(kc)
	ctx := context.Background()
	if _, err := p.Promote(ctx, PromoteInput{Hash: delHash, Namespace: "capture-ns", WriterPVCName: "rwx-" + ShortHash(delHash)}); err != nil {
		t.Fatalf("Promote: %v", err)
	}
	view := namespacedSecondaryPVName(delHash, "fn-ns")
	pvGVR := corev1.SchemeGroupVersion.WithResource("persistentvolumes")
	kc.PrependReactor("create", "persistentvolumes", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.(k8stesting.CreateAction).GetObject().(*corev1.PersistentVolume).Name != view {
			return false, nil, nil
		}
		// The delete runs to completion here: primary marked and handed
		// back. The tracker is written directly; the client lock is held.
		obj, err := kc.Tracker().Get(pvGVR, "", "pv-primary")
		if err != nil {
			return true, nil, err
		}
		pv := obj.(*corev1.PersistentVolume).DeepCopy()
		pv.Labels[labelReclaimPending] = ShortHash(delHash)
		pv.Spec.PersistentVolumeReclaimPolicy = corev1.PersistentVolumeReclaimDelete
		return false, nil, kc.Tracker().Update(pvGVR, pv, "")
	})
	if err := p.EnsureClaim(ctx, delHash, "fn-ns"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("EnsureClaim err=%v, want ErrNotFound", err)
	}
	if _, err := kc.CoreV1().PersistentVolumes().Get(ctx, view, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("view %s minted during the reclaim survived (err=%v)", view, err)
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(ctx, sharedROXName(delHash), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("rox claim minted during the reclaim survived (err=%v)", err)
	}
}

// nvmeshFixtureElsewhere is a writer in capture-ns whose NVMesh primary's
// handle ends in another namespace (the volume was provisioned there).
func nvmeshFixtureElsewhere(driver string) *fake.Clientset {
	kc := sharedFixture(delHash, "capture-ns")
	pv, _ := kc.CoreV1().PersistentVolumes().Get(context.Background(), "pv-primary", metav1.GetOptions{})
	pv.Spec.CSI.Driver = driver
	pv.Spec.CSI.VolumeHandle = "nvmesh-vol:proj:storage-ns"
	_, _ = kc.CoreV1().PersistentVolumes().Update(context.Background(), pv, metav1.UpdateOptions{})
	return kc
}

// A promoter given no transform mints views with the handle unchanged; the
// view records that, so EnsureClaim (and Delete) judge it by "none", not
// by the driver's built-in "nvmesh", and a reader view can still be made.
func TestSharedVolume_NoTransformPromoteStillMintsReaders(t *testing.T) {
	kc := nvmeshFixtureElsewhere("nvmesh-csi.excelero.com")
	p := &SharedVolumePromoter{KubeClient: kc, StorageClass: "nvmesh-sc", Log: logrus.New()}
	ctx := context.Background()
	if _, err := p.Promote(ctx, PromoteInput{Hash: delHash, Namespace: "capture-ns", WriterPVCName: "rwx-" + ShortHash(delHash)}); err != nil {
		t.Fatalf("Promote: %v", err)
	}
	if err := p.EnsureClaim(ctx, delHash, "fn-ns"); err != nil {
		t.Fatalf("EnsureClaim: %v", err)
	}
	if err := (&SharedVolumePromoter{KubeClient: kc}).Delete(ctx, delHash, "capture-ns"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimDelete {
		t.Errorf("primary reclaim=%s, want Delete", got)
	}
}

// A driver given the nvmesh transform by a storage-profile overlay (not a
// built-in profile): nvsnap-server deletes with no profile, and must still
// judge the views by the transform that minted them.
func TestSharedVolumeDelete_OverlayTransformReclaimsThePrimary(t *testing.T) {
	const driver = "block.csi.example.com"
	kc := nvmeshFixtureElsewhere(driver)
	p, err := NewPromoterFromProfile(StorageProfile{Strategy: StrategySharedVolume, VolumeHandleTransform: "nvmesh"}, "sc", kc, nil, logrus.New())
	if err != nil {
		t.Fatal(err)
	}
	sp := p.(*SharedVolumePromoter)
	ctx := context.Background()
	if _, err := sp.Promote(ctx, PromoteInput{Hash: delHash, Namespace: "capture-ns", WriterPVCName: "rwx-" + ShortHash(delHash)}); err != nil {
		t.Fatalf("Promote: %v", err)
	}
	if err := sp.EnsureClaim(ctx, delHash, "fn-ns"); err != nil {
		t.Fatalf("EnsureClaim: %v", err)
	}
	if err := (&SharedVolumePromoter{KubeClient: kc}).Delete(ctx, delHash, "capture-ns"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimDelete {
		t.Errorf("primary reclaim=%s, want Delete", got)
	}
}

// A view naming a transform nvsnap does not know is not trusted: its
// primary stays Retain.
func TestSharedVolumeDelete_UnknownRecordedTransformReclaimsNothing(t *testing.T) {
	const ns, driver = "fn-efs", "efs.csi.aws.com"
	v := legacyView(delHash, ns, driver, "fs-1::fsap-aaa")
	v.Labels[labelSourcePV] = "pv-own"
	v.Annotations = map[string]string{annVolumeHandleTransform: "bogus"}
	kc := fake.NewSimpleClientset(v, csiPV("pv-own", driver, "fs-1::fsap-aaa", nil))
	if err := efsPromoter(kc).Delete(context.Background(), delHash, ns); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if got := reclaimPolicy(t, kc, "pv-own"); got != corev1.PersistentVolumeReclaimRetain {
		t.Errorf("primary reclaim=%s for a view with an unknown transform, want Retain", got)
	}
}

// Another namespace promoted the same hash first, so the promote's view
// and the reader views minted from it are over that namespace's primary.
// Deleting the record here must leave all of it, and its primary Retain.
func TestSharedVolumeDelete_LeavesAnotherNamespacesSharedPromote(t *testing.T) {
	kc := sharedFixture(delHash, "other-ns")
	p := sharedPromoter(kc)
	ctx := context.Background()
	if _, err := p.Promote(ctx, PromoteInput{Hash: delHash, Namespace: "other-ns", WriterPVCName: "rwx-" + ShortHash(delHash)}); err != nil {
		t.Fatalf("Promote: %v", err)
	}
	if err := p.EnsureClaim(ctx, delHash, "fn-ns"); err != nil {
		t.Fatalf("EnsureClaim: %v", err)
	}
	if err := p.Delete(ctx, delHash, "capture-ns"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	for _, c := range []struct{ ns, name string }{{"other-ns", sharedROXName(delHash)}, {"fn-ns", sharedROXName(delHash)}} {
		if _, err := kc.CoreV1().PersistentVolumeClaims(c.ns).Get(ctx, c.name, metav1.GetOptions{}); err != nil {
			t.Errorf("claim %s/%s of the other namespace's promote deleted: %v", c.ns, c.name, err)
		}
	}
	for _, v := range []string{secondaryPVName(delHash), namespacedSecondaryPVName(delHash, "fn-ns")} {
		if _, err := kc.CoreV1().PersistentVolumes().Get(ctx, v, metav1.GetOptions{}); err != nil {
			t.Errorf("view %s of the other namespace's promote deleted: %v", v, err)
		}
	}
	pv, err := kc.CoreV1().PersistentVolumes().Get(ctx, "pv-primary", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if pv.Spec.PersistentVolumeReclaimPolicy != corev1.PersistentVolumeReclaimRetain || pv.Labels[labelReclaimPending] != "" {
		t.Errorf("other namespace's primary reclaim=%s pending=%q, want Retain and unmarked", pv.Spec.PersistentVolumeReclaimPolicy, pv.Labels[labelReclaimPending])
	}
}

// The record's own promote is still freed in full while another
// namespace holds its own promote of the hash: that one's claim stays.
func TestSharedVolumeDelete_FreesOwnPromoteBesideAnotherNamespaces(t *testing.T) {
	kc, p := promotedWithReader(t)
	ctx := context.Background()
	theirs := &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{Name: sharedROXName(delHash), Namespace: "other-ns", Labels: map[string]string{labelHashShort: ShortHash(delHash)}},
		Spec:       corev1.PersistentVolumeClaimSpec{VolumeName: "pvc-their-clone"},
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("other-ns").Create(ctx, theirs, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := p.Delete(ctx, delHash, "capture-ns"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimDelete {
		t.Errorf("own primary reclaim=%s, want Delete", got)
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(ctx, sharedROXName(delHash), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("own reader claim in fn-ns survived (err=%v)", err)
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("other-ns").Get(ctx, sharedROXName(delHash), metav1.GetOptions{}); err != nil {
		t.Errorf("other namespace's own claim deleted: %v", err)
	}
}

// A failed re-read of the primary is no proof of a reclaim: another
// admission may already hold the claim just minted, so it stays.
func TestSharedVolumeEnsureClaim_ReadErrorKeepsTheClaim(t *testing.T) {
	kc := sharedFixture(delHash, "capture-ns")
	p := sharedPromoter(kc)
	ctx := context.Background()
	if _, err := p.Promote(ctx, PromoteInput{Hash: delHash, Namespace: "capture-ns", WriterPVCName: "rwx-" + ShortHash(delHash)}); err != nil {
		t.Fatalf("Promote: %v", err)
	}
	minted := false
	kc.PrependReactor("create", "persistentvolumeclaims", func(a k8stesting.Action) (bool, runtime.Object, error) {
		minted = minted || a.GetNamespace() == "fn-ns" // a second admission can take it from here
		return false, nil, nil
	})
	kc.PrependReactor("get", "persistentvolumes", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if minted && a.(k8stesting.GetAction).GetName() == "pv-primary" {
			return true, nil, errors.New("apiserver unavailable")
		}
		return false, nil, nil
	})
	err := p.EnsureClaim(ctx, delHash, "fn-ns")
	if err == nil || errors.Is(err, ErrNotFound) {
		t.Fatalf("EnsureClaim err=%v, want the read error", err)
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(ctx, sharedROXName(delHash), metav1.GetOptions{}); err != nil {
		t.Errorf("claim another admission may hold was removed on a read error: %v", err)
	}
	if _, err := kc.CoreV1().PersistentVolumes().Get(ctx, namespacedSecondaryPVName(delHash, "fn-ns"), metav1.GetOptions{}); err != nil {
		t.Errorf("view removed on a read error: %v", err)
	}
}

// An existing claim is not handed out over a primary confirmed handed
// back (a view left by a read error, then the delete finished): the claim
// and view go and EnsureClaim reports ErrNotFound.
func TestSharedVolumeEnsureClaim_ExistingClaimOverAReclaimedPrimary(t *testing.T) {
	kc, p := promotedWithReader(t)
	ctx := context.Background()
	seen, readErr := p.KubeClient.CoreV1().PersistentVolumes().Get(ctx, "pv-primary", metav1.GetOptions{})
	if readErr != nil {
		t.Fatal(readErr)
	}
	if err := markObservedVolume(ctx, p.KubeClient, seen, ShortHash(delHash)); err != nil {
		t.Fatal(err)
	}
	if err := p.EnsureClaim(ctx, delHash, "fn-ns"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("EnsureClaim err=%v, want ErrNotFound", err)
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(ctx, sharedROXName(delHash), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("claim over a reclaimed primary survived (err=%v)", err)
	}
	if _, err := kc.CoreV1().PersistentVolumes().Get(ctx, namespacedSecondaryPVName(delHash, "fn-ns"), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("view over a reclaimed primary survived (err=%v)", err)
	}
}

// The same check on an existing claim, with the primary unreadable: the
// error is returned and the claim kept.
func TestSharedVolumeEnsureClaim_ExistingClaimReadErrorKeepsIt(t *testing.T) {
	kc, p := promotedWithReader(t)
	ctx := context.Background()
	kc.PrependReactor("get", "persistentvolumes", func(a k8stesting.Action) (bool, runtime.Object, error) {
		return a.(k8stesting.GetAction).GetName() == "pv-primary", nil, errors.New("apiserver unavailable")
	})
	if err := p.EnsureClaim(ctx, delHash, "fn-ns"); err == nil || errors.Is(err, ErrNotFound) {
		t.Fatalf("EnsureClaim err=%v, want the read error", err)
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(ctx, sharedROXName(delHash), metav1.GetOptions{}); err != nil {
		t.Errorf("claim removed on a read error: %v", err)
	}
}

// A snapshot clone holds its own provisioned volume; the shared-volume
// delete never removes one (nvsnap-server hands the volume back first).
func TestSharedVolumeDelete_NeverRemovesAClone(t *testing.T) {
	kc, p := promotedWithReader(t)
	ctx := context.Background()
	clone := &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{Name: sharedROXName(delHash), Namespace: "fn-clone",
			Labels: map[string]string{labelHashShort: ShortHash(delHash), labelNamespace: "fn-clone"}},
		Spec: corev1.PersistentVolumeClaimSpec{VolumeName: "pvc-clone"},
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("fn-clone").Create(ctx, clone, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := p.Delete(ctx, delHash, "capture-ns"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("fn-clone").Get(ctx, sharedROXName(delHash), metav1.GetOptions{}); err != nil {
		t.Errorf("clone claim removed by the shared-volume delete: %v", err)
	}
}

// dropSourcePV makes a view look minted before labelSourcePV.
func dropSourcePV(t *testing.T, kc *fake.Clientset, name string) {
	t.Helper()
	v, err := kc.CoreV1().PersistentVolumes().Get(context.Background(), name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	delete(v.Labels, labelSourcePV)
	if _, err := kc.CoreV1().PersistentVolumes().Update(context.Background(), v, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
}

// A legacy reader view (no labelSourcePV) over another namespace's
// primary is that promote's reader: it and its claim stay.
func TestSharedVolumeDelete_LeavesLegacyReadersOfAnotherNamespace(t *testing.T) {
	kc := sharedFixture(delHash, "other-ns")
	p := sharedPromoter(kc)
	ctx := context.Background()
	if _, err := p.Promote(ctx, PromoteInput{Hash: delHash, Namespace: "other-ns", WriterPVCName: "rwx-" + ShortHash(delHash)}); err != nil {
		t.Fatalf("Promote: %v", err)
	}
	if err := p.EnsureClaim(ctx, delHash, "fn-ns"); err != nil {
		t.Fatalf("EnsureClaim: %v", err)
	}
	reader := namespacedSecondaryPVName(delHash, "fn-ns")
	dropSourcePV(t, kc, reader)
	if err := p.Delete(ctx, delHash, "capture-ns"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if _, err := kc.CoreV1().PersistentVolumes().Get(ctx, reader, metav1.GetOptions{}); err != nil {
		t.Errorf("legacy reader view of another namespace's primary deleted: %v", err)
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(ctx, sharedROXName(delHash), metav1.GetOptions{}); err != nil {
		t.Errorf("legacy reader claim of another namespace's primary deleted: %v", err)
	}
}

// A legacy reader view whose primary is the record's own is still cleaned
// up, and the primary handed back.
func TestSharedVolumeDelete_CleansLegacyReadersOfItsOwnPrimary(t *testing.T) {
	kc, p := promotedWithReader(t)
	ctx := context.Background()
	reader := namespacedSecondaryPVName(delHash, "fn-ns")
	dropSourcePV(t, kc, reader)
	dropSourcePV(t, kc, secondaryPVName(delHash))
	if err := p.Delete(ctx, delHash, "capture-ns"); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	assertViewGone(t, kc, reader)
	if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimDelete {
		t.Errorf("primary reclaim=%s, want Delete", got)
	}
}

// A legacy reader view whose primary is not determined (two PVs match its
// handle, one of them this record's) is left in place, and the record's
// primary stays Retain: the view may still mount it.
func TestSharedVolumeDelete_UnresolvedLegacyReaderKeepsThePrimary(t *testing.T) {
	kc, p := promotedWithReader(t)
	ctx := context.Background()
	reader := namespacedSecondaryPVName(delHash, "fn-ns")
	dropSourcePV(t, kc, reader)
	twin, err := kc.CoreV1().PersistentVolumes().Get(ctx, "pv-primary", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	twin = twin.DeepCopy()
	twin.ObjectMeta = metav1.ObjectMeta{Name: "pv-twin"}
	twin.Spec.ClaimRef = &corev1.ObjectReference{Kind: "PersistentVolumeClaim", Namespace: "elsewhere", Name: "rwx-x"}
	if _, err := kc.CoreV1().PersistentVolumes().Create(ctx, twin, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := p.Delete(ctx, delHash, "capture-ns"); !errors.Is(err, ErrSharedVolumeInUse) {
		t.Fatalf("Delete err=%v, want ErrSharedVolumeInUse while an unresolved legacy reader is left", err)
	}
	if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimRetain {
		t.Errorf("primary reclaim=%s with a legacy reader that may mount it, want Retain", got)
	}
	if _, err := kc.CoreV1().PersistentVolumes().Get(ctx, reader, metav1.GetOptions{}); err != nil {
		t.Errorf("unresolved legacy reader view deleted: %v", err)
	}
}

// The same with no primary found by this delete (the writer claim still
// holds it): the delete reports it in use, so nvsnap-server keeps the
// writer's volume.
func TestSharedVolumeDelete_UnresolvedLegacyReaderWithoutPrimaryIsInUse(t *testing.T) {
	const ns, driver = "fn-efs", "efs.csi.aws.com"
	reader := legacyView(delHash, "fn-reader", driver, "fs-1::fsap-aaa")
	reader.Name = namespacedSecondaryPVName(delHash, "fn-reader")
	reader.Labels[labelHashShort] = ShortHash(delHash)
	kc := fake.NewSimpleClientset(reader,
		csiPV("pv-a", driver, "fs-1::fsap-aaa", nil),
		csiPV("pv-b", driver, "fs-1::fsap-aaa", nil))
	if err := efsPromoter(kc).Delete(context.Background(), delHash, ns); !errors.Is(err, ErrSharedVolumeInUse) {
		t.Fatalf("Delete err=%v, want ErrSharedVolumeInUse", err)
	}
}

// A view (or a reclaim-pending label) can name a PV that is not the
// record's writer volume: another claim's in the same namespace, or a
// statically created one. It is never handed back.
func TestSharedVolumeDelete_ReclaimsOnlyTheWriterVolume(t *testing.T) {
	cases := map[string]func(pv *corev1.PersistentVolume){
		"another claim":   func(pv *corev1.PersistentVolume) { pv.Spec.ClaimRef.Name = "data" },
		"not provisioned": func(pv *corev1.PersistentVolume) { pv.Annotations = nil },
		"no claimRef":     func(pv *corev1.PersistentVolume) { pv.Spec.ClaimRef = nil },
	}
	for name, spoil := range cases {
		t.Run(name, func(t *testing.T) {
			kc, p := promotedWithReader(t)
			ctx := context.Background()
			pv, err := kc.CoreV1().PersistentVolumes().Get(ctx, "pv-primary", metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			spoil(pv)
			pv.Labels[labelReclaimPending] = ShortHash(delHash)
			if _, err := kc.CoreV1().PersistentVolumes().Update(ctx, pv, metav1.UpdateOptions{}); err != nil {
				t.Fatal(err)
			}
			// The views and claims are the record's (they name pv-primary
			// as their source) and go; the volume they named is not its
			// writer's, so it is left Retain (a leak is recoverable) and
			// the delete completes.
			if err := p.Delete(ctx, delHash, "capture-ns"); err != nil {
				t.Fatalf("Delete: %v", err)
			}
			assertViewGone(t, kc, secondaryPVName(delHash))
			assertViewGone(t, kc, namespacedSecondaryPVName(delHash, "fn-ns"))
			if _, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(ctx, sharedROXName(delHash), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
				t.Errorf("reader claim left (err=%v)", err)
			}
			if got := reclaimPolicy(t, kc, "pv-primary"); got != corev1.PersistentVolumeReclaimRetain {
				t.Errorf("reclaim=%s, want Retain", got)
			}
		})
	}
}
