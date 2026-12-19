// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package checkpointstore

// Who a promoted capture belongs to. A claim to it is minted only in
// namespaces of the same tenant: an explicit restore-from, or a pod
// labelled with the capture's hash, names the capture but proves nothing. The record
// lives in the backend's own namespace, which tenants cannot write; a label
// on the tenant's claim could be forged. The tenant is the one the capture's
// namespace had at capture.

import (
	"context"
	"errors"
	"fmt"
	"io"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/util/retry"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// ErrScopeConflict means that an existing capture belongs to another namespace identity.
var ErrScopeConflict = errors.New("existing capture belongs to another namespace identity")

func ownerRecordName(hash string) string { return "nvsnap-owner-" + ShortHash(hash) }

// recordOwner binds a new reader to the identity on the capture. A retry
// against an existing claim cannot adopt an older artifact by naming it.
func (b *PerCapturePVCBackend) recordOwner(ctx context.Context, hash string, m Manifest, existing bool) error {
	if m.CaptureMethod != "cachedir" && m.CaptureMethod != "rootfs" {
		// CRIU restores through its own capture records.
		return nil
	}
	ns := m.SourcePodMeta[SourceNamespaceMetaKey]
	if ns == "" {
		return fmt.Errorf("filesystem capture has no source namespace")
	}
	src, err := b.KubeClient.CoreV1().Namespaces().Get(ctx, ns, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("read capture owner: %w", err)
	}
	scope := NewFilesystemScope(src, b.TenantLabel)
	if scope.Namespace != ns || !scope.Allows(m.SourcePodMeta) {
		return fmt.Errorf("filesystem capture no longer belongs to namespace %q", ns)
	}
	if !existing {
		cm := &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{
				Name:      ownerRecordName(hash),
				Namespace: b.Namespace,
				Labels:    map[string]string{"app.kubernetes.io/managed-by": "nvsnap", "nvsnap.io/kind": "owner"},
			},
			Data: map[string]string{"hash": hash, "tenant": scope.Tenant},
		}
		scope.Stamp(cm.Data)
		_, err = b.KubeClient.CoreV1().ConfigMaps(b.Namespace).Create(ctx, cm, metav1.CreateOptions{})
		if err == nil {
			return nil
		}
		if !apierrors.IsAlreadyExists(err) {
			return fmt.Errorf("record capture owner: %w", err)
		}
	}
	current, owner, err := filesystemOwner(ctx, b.KubeClient, b.Namespace, hash, ns, b.TenantLabel)
	if err != nil {
		return fmt.Errorf("read existing capture owner: %w", err)
	}
	if owner == nil || current != scope {
		return fmt.Errorf("cannot verify ownership of existing capture %s", ShortHash(hash))
	}
	if !current.Allows(owner) {
		return fmt.Errorf("capture %s: %w", ShortHash(hash), ErrScopeConflict)
	}
	return nil
}

// mayClaim checks existing claims as well as new ones.
func (b *PerCapturePVCBackend) mayClaim(ctx context.Context, hash, ns string) bool {
	ok, err := FilesystemOwnerAllows(ctx, b.KubeClient, b.Namespace, hash, ns, b.TenantLabel)
	if err != nil {
		b.log().WithError(err).WithField("hash", ShortHash(hash)).Warn("cannot verify filesystem capture owner")
	}
	return ok
}

// FilesystemOwnerAllows checks both the original owner of a promoted
// capture and the current namespace of its consumer. A follower may have
// been admitted before the manifest existed. Its gate must stay closed
// if ownership cannot be verified, even for an existing claim.
func FilesystemOwnerAllows(ctx context.Context, kube kubernetes.Interface, systemNS, hash, destNS, tenantLabel string) (bool, error) {
	scope, owner, err := filesystemOwner(ctx, kube, systemNS, hash, destNS, tenantLabel)
	return scope.Allows(owner), err
}

// Only return owner metadata when both records have a verifiable identity.
// Missing or retiring records deny reads but do not establish a conflict.
func filesystemOwner(ctx context.Context, kube kubernetes.Interface, systemNS, hash, destNS, tenantLabel string) (FilesystemScope, map[string]string, error) {
	if kube == nil || systemNS == "" || hash == "" || destNS == "" {
		return FilesystemScope{}, nil, nil
	}
	owner, err := kube.CoreV1().ConfigMaps(systemNS).Get(ctx, ownerRecordName(hash), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return FilesystemScope{}, nil, nil
	}
	if err != nil {
		return FilesystemScope{}, nil, err
	}
	if owner.DeletionTimestamp != nil || owner.Data["hash"] != hash || owner.Data[SourceNamespaceMetaKey] == "" || owner.Data[SourceNamespaceUIDMetaKey] == "" {
		return FilesystemScope{}, nil, nil
	}
	dest, err := kube.CoreV1().Namespaces().Get(ctx, destNS, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return FilesystemScope{}, nil, nil
	}
	if err != nil {
		return FilesystemScope{}, nil, err
	}
	scope := NewFilesystemScope(dest, tenantLabel)
	if scope.Namespace != destNS {
		return FilesystemScope{}, nil, nil
	}
	return scope, owner.Data, nil
}

// A claim can be garbage-collected with its workload namespace while
// the provisioned volume remains Retain. Keep the claim UIDs outside
// that namespace. A later same-name claim is a different object.
func claimRecordName(hash, ns string) string {
	return "nvsnap-claims-" + ShortHash(hash) + "." + ns
}

// CaptureClaimRecord reads the UID history for one promote. Missing
// records on older captures grant no authority to reclaim a volume.
func CaptureClaimRecord(ctx context.Context, kube kubernetes.Interface, systemNS, hash, ns string) (*corev1.ConfigMap, error) {
	cm, err := kube.CoreV1().ConfigMaps(systemNS).Get(ctx, claimRecordName(hash, ns), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if cm.DeletionTimestamp != nil || cm.Labels["app.kubernetes.io/managed-by"] != "nvsnap" || cm.Labels["nvsnap.io/kind"] != "capture-claims" || cm.Data["hash"] != hash || cm.Data["namespace"] != ns {
		return nil, fmt.Errorf("invalid capture claim record %s/%s", systemNS, cm.Name)
	}
	return cm, nil
}

// Record only a successful CREATE response. An AlreadyExists collision
// in a workload namespace is not evidence that we created the claim.
// Recording does not depend on binding (WaitForFirstConsumer).
func recordCreatedClaim(ctx context.Context, kube kubernetes.Interface, systemNS, hash, sourceNS string, c *corev1.PersistentVolumeClaim) error {
	if systemNS == "" || sourceNS == "" || c.Namespace == "" || c.UID == "" || (!IsCaptureClaim(c, hash) && !IsPerPodClone(c, hash)) {
		return fmt.Errorf("cannot record capture claim %s/%s without its identity", c.Namespace, c.Name)
	}
	key := "uid-" + string(c.UID)
	name := c.Namespace + "/" + c.Name
	cms := kube.CoreV1().ConfigMaps(systemNS)
	write := func(ctx context.Context) error {
		cm, err := CaptureClaimRecord(ctx, kube, systemNS, hash, sourceNS)
		if err != nil {
			return err
		}
		if cm == nil {
			_, err = cms.Create(ctx, &corev1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{Name: claimRecordName(hash, sourceNS), Namespace: systemNS, Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap", "nvsnap.io/kind": "capture-claims"}},
				Data:       map[string]string{"hash": hash, "namespace": sourceNS, key: name},
			}, metav1.CreateOptions{})
			return err
		}
		if prior, ok := cm.Data[key]; ok {
			if prior != name {
				return fmt.Errorf("claim UID %s already recorded for another claim", c.UID)
			}
			return nil // The previous write committed but its reply was lost.
		}
		cm.Data[key] = name
		_, err = cms.Update(ctx, cm, metav1.UpdateOptions{})
		return err
	}

	// The PVC survives cancellation and may already be in use. Finish its
	// receipt with the original CREATE UID, then honor caller cancellation.
	deadline := time.Now().Add(30 * time.Second)
	receiptCtx, cancel := context.WithDeadline(context.WithoutCancel(ctx), deadline)
	defer cancel()
	conflicts, transient := retry.DefaultRetry, claimRetryBackoff
	transient.Cap = 4 * time.Second
	for retried := false; ; retried = true {
		if err := receiptCtx.Err(); err != nil {
			return err
		}
		// One stalled call must leave time to read back an ambiguous write.
		attempt, stop := context.WithTimeout(receiptCtx, 10*time.Second)
		err := write(attempt)
		stop()
		var delay time.Duration
		switch {
		case err == nil:
			if !retried || ctx.Err() != nil {
				return ctx.Err()
			}
			// The receipt covers the original UID. The caller will use the
			// claim by name, which may now identify a different volume.
			checkCtx, done := context.WithDeadline(ctx, deadline)
			live, getErr := kube.CoreV1().PersistentVolumeClaims(c.Namespace).Get(checkCtx, c.Name, metav1.GetOptions{})
			done()
			if getErr != nil {
				return fmt.Errorf("recheck claim %s after receipt retry: %w", name, getErr)
			}
			if live.UID != c.UID || live.DeletionTimestamp != nil {
				return fmt.Errorf("claim %s changed while recording its UID", name)
			}
			return ctx.Err()
		case apierrors.IsConflict(err), apierrors.IsAlreadyExists(err):
			if conflicts.Steps <= 1 {
				return err
			}
			delay = conflicts.Step()
		case nscapture.TransientAPIError(err), errors.Is(err, io.EOF), errors.Is(err, context.DeadlineExceeded):
			delay = transient.Step()
		default:
			return err
		}
		if seconds, ok := apierrors.SuggestsClientDelay(err); ok {
			delay = max(delay, time.Duration(seconds)*time.Second)
		}
		select {
		case <-receiptCtx.Done():
			return receiptCtx.Err()
		case <-time.After(delay):
		}
	}
}
