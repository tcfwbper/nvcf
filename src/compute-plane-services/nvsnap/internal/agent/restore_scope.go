// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

// filesystemScope reads both sharing labels and the namespace lifetime in
// one live read. Neither a cached name nor a hash establishes ownership.
func (a *Agent) filesystemScope(ctx context.Context, ns string) (checkpointstore.FilesystemScope, error) {
	var scope checkpointstore.FilesystemScope
	if a.kubeClient == nil || ns == "" {
		return scope, errors.New("no namespace identity available")
	}
	n, err := a.kubeClient.CoreV1().Namespaces().Get(ctx, ns, metav1.GetOptions{})
	if err != nil {
		return scope, err
	}
	scope = checkpointstore.NewFilesystemScope(n, a.config.TenantLabel)
	if scope.Namespace != ns {
		return checkpointstore.FilesystemScope{}, errors.New("no active namespace identity")
	}
	return scope, nil
}

// A queued pod may have disappeared before its namespace was read.
// Verify it still belongs to the lifetime recorded on the capture.
func (a *Agent) captureSourceScope(ctx context.Context, req rootfsonly.CaptureRequest) (checkpointstore.FilesystemScope, error) {
	scope, _, err := a.captureSourcePod(ctx, req.Namespace, req.Name, req.PodUID)
	return scope, err
}

// Read the namespace first. A matching pod UID then proves membership in
// that lifetime. Derive capture metadata from this same pod snapshot.
func (a *Agent) captureSourcePod(ctx context.Context, namespace, name, uid string) (checkpointstore.FilesystemScope, *corev1.Pod, error) {
	scope, err := a.filesystemScope(ctx, namespace)
	if err != nil {
		return scope, nil, err
	}
	p, err := a.kubeClient.CoreV1().Pods(namespace).Get(ctx, name, metav1.GetOptions{})
	if err != nil {
		return checkpointstore.FilesystemScope{}, nil, err
	}
	if uid == "" || string(p.UID) != uid || p.DeletionTimestamp != nil {
		return checkpointstore.FilesystemScope{}, nil, errors.New("the capture pod was replaced or is terminating")
	}
	return scope, p, nil
}

// overlayScopeMismatch returns why an overlay of capture hash may not be
// prepared for the pod keyed podKey, or "". The overlay API takes both
// from its caller, and the overlay it prepares is what that pod's
// restore mounts, so the capture must belong to the pod's tenant, as at
// admission. podKey is a pod UID, or "<namespace>_<name>" for a pod
// admitted before it had one (the webhook's overlayKeyFor).
func (a *Agent) overlayScopeMismatch(ctx context.Context, podKey, hash string) string {
	podNS, err := a.overlayPodNamespace(ctx, podKey)
	if err != nil {
		return err.Error()
	}
	if a.captureBackend == nil {
		return "no capture store to read the capture's namespace from"
	}
	man, err := a.captureBackend.Stat(ctx, hash)
	if err != nil {
		return fmt.Sprintf("capture %s: %v", checkpointstore.ShortHash(hash), err)
	}
	scope, err := a.filesystemScope(ctx, podNS)
	if err != nil {
		return fmt.Sprintf("cannot read the destination namespace identity: %v", err)
	}
	if !scope.Allows(man.SourcePodMeta) {
		return "the capture is not authorized for this namespace"
	}
	return ""
}

// overlayPodNamespace is the namespace of the pod keyed podKey: the
// prefix of a "<namespace>_<name>" key (a namespace has no "_"), else the
// namespace of the pod on this node with that UID.
func (a *Agent) overlayPodNamespace(ctx context.Context, podKey string) (string, error) {
	if ns, _, ok := strings.Cut(podKey, "_"); ok && ns != "" {
		return ns, nil
	}
	if a.kubeClient == nil {
		return "", errors.New("no Kubernetes client to find the pod")
	}
	pods, err := a.kubeClient.CoreV1().Pods("").List(ctx, metav1.ListOptions{
		FieldSelector: fields.OneTermEqualSelector("spec.nodeName", a.config.NodeName).String(),
	})
	if err != nil {
		return "", fmt.Errorf("list pods on this node: %w", err)
	}
	for i := range pods.Items {
		if string(pods.Items[i].UID) == podKey {
			return pods.Items[i].Namespace, nil
		}
	}
	return "", fmt.Errorf("no pod with UID %s on this node", podKey)
}
