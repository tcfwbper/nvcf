// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package checkpointstore

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

const xnsHash = "abcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcd"

// promotedSharedFixture is the cluster after a shared-volume promote in
// "capture-ns": primary PV (Retain), secondary reader PV, rox claim.
func promotedSharedFixture() *fake.Clientset {
	sc := "nvmesh-sc"
	primary := &corev1.PersistentVolume{
		ObjectMeta: metav1.ObjectMeta{Name: "pv-primary", Labels: map[string]string{"nvsnap.io/role": "writer"},
			Annotations: map[string]string{annProvisionedBy: "nvmesh-csi.excelero.com"}},
		Spec: corev1.PersistentVolumeSpec{
			Capacity:                      corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("96Gi")},
			PersistentVolumeReclaimPolicy: corev1.PersistentVolumeReclaimRetain,
			PersistentVolumeSource:        corev1.PersistentVolumeSource{CSI: &corev1.CSIPersistentVolumeSource{Driver: "nvmesh-csi.excelero.com", VolumeHandle: "nvmesh-vol:proj:capture-ns"}},
			// provisioned for the capture's writer claim
			ClaimRef: &corev1.ObjectReference{Kind: "PersistentVolumeClaim", Namespace: "capture-ns", Name: "rwx-" + ShortHash(xnsHash)},
		},
	}
	sec := primary.DeepCopy()
	sec.ObjectMeta = metav1.ObjectMeta{Name: secondaryPVName(xnsHash), Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap", "nvsnap.io/role": "reader-shared"}}
	sec.Spec.ClaimRef = &corev1.ObjectReference{Kind: "PersistentVolumeClaim", Name: sharedROXName(xnsHash), Namespace: "capture-ns"}
	rox := snapshotReaderFixture(xnsHash, "capture-ns", sc, corev1.ClaimBound)
	rox.Spec.DataSource = nil
	rox.Spec.VolumeName = sec.Name
	owner := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: ownerRecordName(xnsHash), Namespace: "nvsnap-system"},
		Data:       map[string]string{"hash": xnsHash, "tenant": "tenant:nca-id=a", "namespace": "capture-ns"},
	}
	ns := func(name, id string) *corev1.Namespace {
		return &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: name, UID: types.UID(name + "-uid"), Labels: map[string]string{"nca-id": id}}}
	}
	src := ns("capture-ns", "a")
	NewFilesystemScope(src, "nca-id").Stamp(owner.Data)
	return fake.NewSimpleClientset(primary, sec, rox, owner, src, ns("fn-ns", "a"), ns("other-ns", "b"), ns("third-ns", "a"))
}

// sharedBackend is the backend over promotedSharedFixture's capture,
// with its tenants.
func sharedBackend(kc *fake.Clientset) *PerCapturePVCBackend {
	return &PerCapturePVCBackend{KubeClient: kc, Namespace: "nvsnap-system", StorageClass: "nvmesh-sc", Promoter: sharedPromoter(kc), Log: logrus.New(), TenantLabel: "nca-id"}
}

func sharedPromoter(kc *fake.Clientset) *SharedVolumePromoter {
	tx, _ := LookupVolumeHandleTransform("nvmesh")
	return &SharedVolumePromoter{KubeClient: kc, StorageClass: "nvmesh-sc", Transform: tx, MountOptions: []string{"ro", "norecovery", "nouuid"}, Log: logrus.New()}
}

func TestSharedVolume_EnsureClaimMintsNamespaceLocalClaim(t *testing.T) {
	kc := promotedSharedFixture()
	p := sharedPromoter(kc)
	ctx := context.Background()
	if err := p.EnsureClaim(ctx, xnsHash, "fn-ns"); err != nil {
		t.Fatal(err)
	}
	pvc, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(ctx, sharedROXName(xnsHash), metav1.GetOptions{})
	if err != nil {
		t.Fatalf("rox claim not minted in fn-ns: %v", err)
	}
	pvName := namespacedSecondaryPVName(xnsHash, "fn-ns")
	if pvc.Spec.VolumeName != pvName || pvc.Spec.AccessModes[0] != corev1.ReadOnlyMany {
		t.Errorf("claim must bind the per-namespace PV read-only: %+v", pvc.Spec)
	}
	pv, err := kc.CoreV1().PersistentVolumes().Get(ctx, pvName, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if pv.Spec.CSI.VolumeHandle != "nvmesh-vol:proj:fn-ns" {
		t.Errorf("handle must be rewritten for the consumer namespace, got %q", pv.Spec.CSI.VolumeHandle)
	}
	if pv.Spec.ClaimRef == nil || pv.Spec.ClaimRef.Namespace != "fn-ns" || !pv.Spec.CSI.ReadOnly || pv.Spec.PersistentVolumeReclaimPolicy != corev1.PersistentVolumeReclaimRetain {
		t.Errorf("per-namespace PV must be pre-bound to fn-ns, read-only, retained: %+v", pv.Spec)
	}
	if pv.Labels[labelHashShort] != ShortHash(xnsHash) || pv.Labels[labelNamespace] != "fn-ns" {
		t.Errorf("per-namespace PV must carry hash and namespace labels for Delete: %v", pv.Labels)
	}
	// Idempotent, and a second namespace gets its own PV.
	if err := p.EnsureClaim(ctx, xnsHash, "fn-ns"); err != nil {
		t.Errorf("second EnsureClaim must be a no-op, got %v", err)
	}
	if err := p.EnsureClaim(ctx, xnsHash, "other-ns"); err != nil {
		t.Fatal(err)
	}
	pvs, _ := kc.CoreV1().PersistentVolumes().List(ctx, metav1.ListOptions{LabelSelector: labelHashShort + "=" + ShortHash(xnsHash)})
	if len(pvs.Items) != 2 {
		t.Errorf("want one per-namespace PV per consumer namespace, got %d", len(pvs.Items))
	}
	// The capture namespace already has the promote's own claim: no-op.
	if err := p.EnsureClaim(ctx, xnsHash, "capture-ns"); err != nil {
		t.Errorf("capture namespace must be a no-op, got %v", err)
	}
}

// Concurrent admissions of one chart all run EnsureClaim; the fake
// rejects every PV update so the test fails if any step depends on one.
func TestSharedVolume_EnsureClaimNeedsNoPVUpdate(t *testing.T) {
	kc := promotedSharedFixture()
	kc.PrependReactor("update", "persistentvolumes", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewConflict(schema.GroupResource{Resource: "persistentvolumes"}, "pv", errors.New("the object has been modified"))
	})
	p := sharedPromoter(kc)
	ctx := context.Background()
	for range 3 {
		if err := p.EnsureClaim(ctx, xnsHash, "fn-ns"); err != nil {
			t.Fatalf("EnsureClaim must not depend on a PV update: %v", err)
		}
	}
	pv, err := kc.CoreV1().PersistentVolumes().Get(ctx, namespacedSecondaryPVName(xnsHash, "fn-ns"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if pv.Labels[labelHashShort] != ShortHash(xnsHash) || pv.Labels[labelNamespace] != "fn-ns" {
		t.Errorf("per-namespace PV must be created already labelled: %v", pv.Labels)
	}
}

func TestSharedVolume_EnsureClaimBeforePromoteIsNotFound(t *testing.T) {
	p := sharedPromoter(fake.NewSimpleClientset())
	if err := p.EnsureClaim(context.Background(), xnsHash, "fn-ns"); !errors.Is(err, ErrNotFound) {
		t.Errorf("nothing promoted: want ErrNotFound, got %v", err)
	}
}

func TestSharedVolume_DeleteReapsNamespacedClaims(t *testing.T) {
	kc := promotedSharedFixture()
	p := sharedPromoter(kc)
	ctx := context.Background()
	for _, ns := range []string{"fn-a", "fn-b"} {
		if err := p.EnsureClaim(ctx, xnsHash, ns); err != nil {
			t.Fatal(err)
		}
	}
	if err := p.Delete(ctx, xnsHash, "capture-ns"); err != nil {
		t.Fatal(err)
	}
	for _, ns := range []string{"capture-ns", "fn-a", "fn-b"} {
		if _, err := kc.CoreV1().PersistentVolumeClaims(ns).Get(ctx, sharedROXName(xnsHash), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
			t.Errorf("%s: rox claim must be gone, err=%v", ns, err)
		}
	}
	// The views go; the primary is handed back to its provisioner, which
	// deletes the volume with it: deleting a Retain PV object would leave
	// the volume on the storage.
	pvs, _ := kc.CoreV1().PersistentVolumes().List(ctx, metav1.ListOptions{})
	for _, pv := range pvs.Items {
		if pv.Name != "pv-primary" {
			t.Errorf("view %s must be gone after Delete", pv.Name)
			continue
		}
		if pv.Spec.PersistentVolumeReclaimPolicy != corev1.PersistentVolumeReclaimDelete {
			t.Errorf("primary reclaim policy = %q, want Delete", pv.Spec.PersistentVolumeReclaimPolicy)
		}
	}
}

// Mount in a namespace without a claim mints it from the promote, so a
// chart in its own namespace restores from a capture made elsewhere.
func TestPerCapturePVCBackend_MountMintsClaimInRestoreNamespace(t *testing.T) {
	kc := promotedSharedFixture()
	b := sharedBackend(kc)
	pm, err := b.Mount(context.Background(), xnsHash, VolumeMeta{Name: "nvsnap-cachedir", MountPath: "/opt/nvsnap", Namespace: "fn-ns"})
	if err != nil {
		t.Fatal(err)
	}
	if pm.Volume.PersistentVolumeClaim == nil || pm.Volume.PersistentVolumeClaim.ClaimName != sharedROXName(xnsHash) {
		t.Errorf("mount must name the namespace-local rox claim, got %+v", pm.Volume)
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(context.Background(), sharedROXName(xnsHash), metav1.GetOptions{}); err != nil {
		t.Errorf("claim must exist in fn-ns after Mount: %v", err)
	}
}

// snapshot-clone: a namespace-local clone needs a snapshot in that
// namespace, pre-provisioned from the promote's content handle.
func TestSnapshotClone_EnsureClaimPreProvisionsSnapshot(t *testing.T) {
	scheme := runtime.NewScheme()
	dyn := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(scheme, map[schema.GroupVersionResource]string{
		volumeSnapshotGVR: "VolumeSnapshotList", volumeSnapshotContentGVR: "VolumeSnapshotContentList",
	})
	ctx := context.Background()
	snapName := "snap-" + ShortHash(xnsHash)
	promoted := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "snapshot.storage.k8s.io/v1", "kind": "VolumeSnapshot",
		"metadata": map[string]any{"name": snapName, "namespace": "capture-ns", "labels": map[string]any{"nvsnap.io/per-capture": "true"}},
		"status":   map[string]any{"readyToUse": true, "boundVolumeSnapshotContentName": "snapcontent-1", "restoreSize": "20Gi"},
	}}
	content := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "snapshot.storage.k8s.io/v1", "kind": "VolumeSnapshotContent",
		"metadata": map[string]any{"name": "snapcontent-1"},
		"spec":     map[string]any{"driver": "pd.csi.storage.gke.io"},
		"status":   map[string]any{"snapshotHandle": "projects/p/global/snapshots/s1"},
	}}
	// The namespaced copy is pre-seeded ready, standing in for the
	// external snapshotter that would bind it in a real cluster.
	nsSnap := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "snapshot.storage.k8s.io/v1", "kind": "VolumeSnapshot",
		"metadata": map[string]any{"name": snapName, "namespace": "fn-ns", "labels": map[string]any{"nvsnap.io/per-capture": "true", labelHashShort: ShortHash(xnsHash), labelNamespace: "fn-ns"}},
		"status":   map[string]any{"readyToUse": true},
	}}
	for _, snap := range []*unstructured.Unstructured{promoted, nsSnap} {
		labels := snap.GetLabels()
		labels["app.kubernetes.io/managed-by"] = "nvsnap"
		snap.SetLabels(labels)
		snap.SetAnnotations(map[string]string{captureHashAnnotation: xnsHash})
	}
	promoted.Object["spec"] = map[string]any{"source": map[string]any{"persistentVolumeClaimName": "rwx-" + ShortHash(xnsHash)}}
	nsSnap.Object["spec"] = map[string]any{"source": map[string]any{"volumeSnapshotContentName": "snapcontent-1-" + nsSuffix("fn-ns")}}
	for _, o := range []*unstructured.Unstructured{promoted, content, nsSnap} {
		gvr := volumeSnapshotGVR
		if o.GetKind() == "VolumeSnapshotContent" {
			gvr = volumeSnapshotContentGVR
		}
		if _, err := dyn.Resource(gvr).Namespace(o.GetNamespace()).Create(ctx, o, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	kc := fake.NewSimpleClientset()
	assignCreatedClaimUIDs(kc)
	p := &SnapshotClonePromoter{RecordNamespace: "control", KubeClient: kc, DynClient: dyn, StorageClass: "hyperdisk-ml", SnapshotClass: "hdml", ReadOnlyMany: true, SnapshotTimeout: 5 * time.Second, Log: logrus.New()}
	if err := p.EnsureClaim(ctx, xnsHash, "fn-ns"); err != nil {
		t.Fatal(err)
	}
	perPod := &SnapshotClonePromoter{RecordNamespace: "control", KubeClient: kc, DynClient: dyn, StorageClass: "gp3", ReadOnlyMany: false}
	clone, err := perPod.ensurePerPodClone(ctx, "capture-ns", xnsHash, VolumeMeta{CloneID: "pod"})
	if err != nil {
		t.Fatal(err)
	}
	record, err := CaptureClaimRecord(ctx, kc, "control", xnsHash, "capture-ns")
	if err != nil || record == nil {
		t.Fatalf("missing claim record: %v", err)
	}
	for name, path := range map[string]string{sharedROXName(xnsHash): "fn-ns/", clone: "capture-ns/"} {
		if record.Data["uid-uid-"+name] != path+name {
			t.Errorf("unrecorded clone %s: %v", name, record.Data)
		}
	}
	pre, err := dyn.Resource(volumeSnapshotContentGVR).Get(ctx, "snapcontent-1-"+nsSuffix("fn-ns"), metav1.GetOptions{})
	if err != nil {
		t.Fatalf("pre-provisioned content missing: %v", err)
	}
	handle, _, _ := unstructured.NestedString(pre.Object, "spec", "source", "snapshotHandle")
	refNS, _, _ := unstructured.NestedString(pre.Object, "spec", "volumeSnapshotRef", "namespace")
	policy, _, _ := unstructured.NestedString(pre.Object, "spec", "deletionPolicy")
	if handle != "projects/p/global/snapshots/s1" || refNS != "fn-ns" || policy != "Retain" {
		t.Errorf("content must point at the promote's handle, bind into fn-ns and retain: handle=%q ref=%q policy=%q", handle, refNS, policy)
	}
	pvc, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(ctx, "rox-"+ShortHash(xnsHash), metav1.GetOptions{})
	if err != nil {
		t.Fatalf("rox clone missing in fn-ns: %v", err)
	}
	if pvc.Spec.DataSource == nil || pvc.Spec.DataSource.Name != snapName || pvc.Spec.Resources.Requests[corev1.ResourceStorage] != resource.MustParse("20Gi") {
		t.Errorf("clone must come from the namespaced snapshot at the promote's restore size: %+v", pvc.Spec)
	}
	// Per-pod-clone storage has no shared claim to reproduce.
	if err := perPod.EnsureClaim(ctx, xnsHash, "fn-ns"); !errors.Is(err, ErrUnsupported) {
		t.Errorf("per-pod clone: want ErrUnsupported, got %v", err)
	}
}

// stampedFollower is an election follower admitted in ns before the
// promote existed: it carries the hash label and names rox-<hash> in its
// own namespace.
func stampedFollower(ns string) *corev1.Pod {
	return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "follower", Namespace: ns, Labels: map[string]string{"nvsnap.io/hash": ShortHash(xnsHash)},
		Annotations: map[string]string{"nvsnap.io/hash": xnsHash, "nvsnap.io/role": "follower"}}}
}

func followerOf(p *corev1.Pod, hash string) bool {
	return p.Annotations["nvsnap.io/hash"] == hash && p.Annotations["nvsnap.io/role"] == "follower"
}

// A restore names a capture of another tenant (an explicit restore-from,
// or a hash that leaked): no claim is minted in its namespace, and Mount
// reports nothing to mount, so the pod starts cold. A capture with no owner
// record is refused the same way. Its own tenant's namespace still gets one.
func TestPerCapturePVCBackend_MountRefusesAnotherTenant(t *testing.T) {
	ctx := context.Background()
	kc := promotedSharedFixture()
	b := sharedBackend(kc)
	if _, err := b.Mount(ctx, xnsHash, VolumeMeta{Name: "c", MountPath: "/c", Namespace: "other-ns"}); !errors.Is(err, ErrNotFound) {
		t.Fatalf("another tenant's restore: err %v, want ErrNotFound", err)
	}
	if _, err := kc.CoreV1().PersistentVolumeClaims("other-ns").Get(ctx, sharedROXName(xnsHash), metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("a claim was minted in another tenant's namespace: %v", err)
	}
	if _, err := b.Mount(ctx, xnsHash, VolumeMeta{Name: "c", MountPath: "/c", Namespace: "fn-ns"}); err != nil {
		t.Errorf("the capture's own tenant: %v", err)
	}

	_ = kc.CoreV1().ConfigMaps("nvsnap-system").Delete(ctx, ownerRecordName(xnsHash), metav1.DeleteOptions{})
	if _, err := b.Mount(ctx, xnsHash, VolumeMeta{Name: "c", MountPath: "/c", Namespace: "third-ns"}); !errors.Is(err, ErrNotFound) {
		t.Errorf("a capture with no owner record: err %v, want ErrNotFound", err)
	}
}

// Claims for stamped pods go only to election followers of the capture in
// its tenant: a pod that sets the hash label itself, or a follower-looking
// pod of another tenant, gets none.
func TestPerCapturePVCBackend_StampedClaimsOnlyForTenantFollowers(t *testing.T) {
	ctx := context.Background()
	kc := promotedSharedFixture()
	labelOnly := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "squatter", Namespace: "third-ns", Labels: map[string]string{"nvsnap.io/hash": ShortHash(xnsHash)}}}
	for _, p := range []*corev1.Pod{stampedFollower("fn-ns"), stampedFollower("other-ns"), labelOnly} {
		if _, err := kc.CoreV1().Pods(p.Namespace).Create(ctx, p, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	b := sharedBackend(kc)
	b.IsFollower = followerOf
	if err := b.ensureClaimsForStampedPods(ctx, xnsHash, "capture-ns"); err != nil {
		t.Fatal(err)
	}
	for ns, want := range map[string]bool{"fn-ns": true, "other-ns": false, "third-ns": false} {
		_, err := kc.CoreV1().PersistentVolumeClaims(ns).Get(ctx, sharedROXName(xnsHash), metav1.GetOptions{})
		if (err == nil) != want {
			t.Errorf("%s: claim exists %v, want %v", ns, err == nil, want)
		}
	}
}

// A promote records its tenant once; a later promote of the same hash from
// another tenant's namespace does not take the record over.
func TestRecordOwnerKeepsTheFirst(t *testing.T) {
	ctx := context.Background()
	kc := promotedSharedFixture()
	b := sharedBackend(kc)
	if err := kc.CoreV1().ConfigMaps(b.Namespace).Delete(ctx, ownerRecordName(xnsHash), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	capture := func(ns string) Manifest {
		src, getErr := kc.CoreV1().Namespaces().Get(ctx, ns, metav1.GetOptions{})
		if getErr != nil {
			t.Fatal(getErr)
		}
		m := Manifest{CaptureMethod: "cachedir", SourcePodMeta: map[string]string{}}
		NewFilesystemScope(src, b.TenantLabel).Stamp(m.SourcePodMeta)
		return m
	}
	m := capture("capture-ns")
	if err := b.recordOwner(ctx, xnsHash, m, true); err == nil {
		t.Fatal("adopted an unverified existing artifact")
	}
	if err := b.recordOwner(ctx, xnsHash, m, false); err != nil {
		t.Fatal(err)
	}
	if err := b.recordOwner(ctx, xnsHash, m, true); err != nil {
		t.Fatalf("idempotent promotion: %v", err)
	}
	if err := b.recordOwner(ctx, xnsHash, capture("other-ns"), false); err == nil {
		t.Fatal("accepted foreign owner")
	}
	cm, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, ownerRecordName(xnsHash), metav1.GetOptions{})
	if err != nil || cm.Data["tenant"] != "tenant:nca-id=a" || cm.Data["namespace"] != "capture-ns" || cm.Data["hash"] != xnsHash {
		t.Fatalf("owner record %v, %v", cm, err)
	}
}

// A transient API error creating a follower namespace's claim must not
// leave that namespace without one: the server releases the follower on
// ready, and nothing would mint the claim afterwards.
func TestPerCapturePVCBackend_StampedClaimRetriesTransientErrors(t *testing.T) {
	restore := claimRetryBackoff
	claimRetryBackoff.Duration = time.Millisecond
	t.Cleanup(func() { claimRetryBackoff = restore })

	kc := promotedSharedFixture()
	if _, err := kc.CoreV1().Pods("fn-ns").Create(context.Background(), stampedFollower("fn-ns"), metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	failures := 1
	kc.PrependReactor("create", "persistentvolumeclaims", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetNamespace() == "fn-ns" && failures > 0 {
			failures--
			return true, nil, apierrors.NewTooManyRequests("throttled", 1)
		}
		return false, nil, nil
	})
	b := sharedBackend(kc)
	b.ensureClaimsForStampedPods(context.Background(), xnsHash, "capture-ns")
	if _, err := kc.CoreV1().PersistentVolumeClaims("fn-ns").Get(context.Background(), sharedROXName(xnsHash), metav1.GetOptions{}); err != nil {
		t.Fatalf("follower namespace must hold its claim after a transient create error: %v", err)
	}
}

// A claim that cannot be made even after retries is an error, so the
// promote publishes failed (followers re-elected) rather than ready
// (followers released into a pod that can never start).
func TestPerCapturePVCBackend_StampedClaimFailureIsReturned(t *testing.T) {
	restore := claimRetryBackoff
	claimRetryBackoff.Duration = time.Millisecond
	t.Cleanup(func() { claimRetryBackoff = restore })

	kc := promotedSharedFixture()
	if _, err := kc.CoreV1().Pods("fn-ns").Create(context.Background(), stampedFollower("fn-ns"), metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	kc.PrependReactor("create", "persistentvolumeclaims", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetNamespace() == "fn-ns" {
			return true, nil, apierrors.NewTooManyRequests("throttled", 1)
		}
		return false, nil, nil
	})
	b := sharedBackend(kc)
	if err := b.ensureClaimsForStampedPods(context.Background(), xnsHash, "capture-ns"); err == nil {
		t.Fatal("a claim that never got made must be reported, so ready is not published")
	}
}

func TestSnapshotDeleteScopesPodClones(t *testing.T) {
	b := newTestBackend(t)
	b.applyDefaults()
	p := b.Promoter.(*SnapshotClonePromoter)
	for _, ns := range []string{"capture", "independent"} {
		c := snapshotReaderFixture(xnsHash, ns, p.StorageClass, corev1.ClaimPending)
		c.Name += "-aaaaaaaaaaaaaaaaaaaaaaaa"
		c.Labels["nvsnap.io/role"] = "reader-perpod"
		c.Labels[labelNamespace] = ns
		c.Spec.AccessModes = []corev1.PersistentVolumeAccessMode{corev1.ReadWriteOnce}
		if _, err := b.KubeClient.CoreV1().PersistentVolumeClaims(ns).Create(t.Context(), c, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	if err := p.Delete(t.Context(), xnsHash, "capture"); err != nil {
		t.Fatal(err)
	}
	left, err := b.KubeClient.CoreV1().PersistentVolumeClaims("").List(t.Context(), metav1.ListOptions{})
	if err != nil || len(left.Items) != 1 || left.Items[0].Namespace != "independent" {
		t.Fatalf("wrong clone cleanup, %v claims remaining: %v", len(left.Items), err)
	}
}

// A claim may predate a namespace change. Its name does not authorize a
// mount, even if the current namespace still has the same tenant label.
func TestPerCapturePVCBackend_RecreatedNamespaceRefusesExistingClaim(t *testing.T) {
	kc := promotedSharedFixture()
	b := sharedBackend(kc)
	ctx := t.Context()
	vol := VolumeMeta{Name: "c", MountPath: "/c", Namespace: "capture-ns"}
	if _, err := b.Mount(ctx, xnsHash, vol); err != nil {
		t.Fatal(err)
	}
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "capture-ns", UID: "replacement", Labels: map[string]string{"nca-id": "a"}}}
	if _, err := kc.CoreV1().Namespaces().Update(ctx, ns, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, err := b.Mount(ctx, xnsHash, vol); !errors.Is(err, ErrNotFound) {
		t.Fatalf("recreated namespace could still mount old claim: %v", err)
	}
}

func TestPerCapturePVCBackend_RelabelBeforeFollowerClaim(t *testing.T) {
	kc := promotedSharedFixture()
	b := sharedBackend(kc)
	ctx := t.Context()
	if !b.mayClaim(ctx, xnsHash, "fn-ns") {
		t.Fatal("eligible follower refused")
	}
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "fn-ns", UID: "fn-ns-uid", Labels: map[string]string{"nca-id": "b"}}}
	if _, err := kc.CoreV1().Namespaces().Update(ctx, ns, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if b.mayClaim(ctx, xnsHash, "fn-ns") {
		t.Fatal("relabeled follower still receives old tenant's claim")
	}
}
