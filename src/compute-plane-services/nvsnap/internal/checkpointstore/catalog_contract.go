// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package checkpointstore

import (
	"cmp"

	corev1 "k8s.io/api/core/v1"
)

// The catalog contract shared by the agent and the server.
const (
	// CatalogCheckpointIDHeader carries the id the catalog holds a
	// registered checkpoint under: another id when a row of the same
	// content hash existed.
	CatalogCheckpointIDHeader = "X-Nvsnap-Checkpoint-Id"
	// InstanceCaptureWorkloadType marks the catalog rows of a workload
	// instance's capture, one per rank. Such a rank restores only with its
	// instance, through the agent's group record, never from a lookup.
	InstanceCaptureWorkloadType = "criu-instance"
	// InstanceCaptureMetaKey marks such a rank's capture manifest
	// (SourcePodMeta), so a catalog row rebuilt from it is marked too.
	InstanceCaptureMetaKey = "instance_capture"
	// CRIUScopeMetaKey records the tenant scope of the namespace a CRIU
	// capture was taken in (SourcePodMeta). A CRIU checkpoint holds the
	// process's memory, so it is restored only into a pod of the same
	// scope.
	CRIUScopeMetaKey = "criu_scope"
	// SourceNamespaceMetaKey records the namespace a capture was taken in
	// (SourcePodMeta). A restore admits a capture only into a pod of that
	// namespace or of the same tenant.
	SourceNamespaceMetaKey = "namespace"
)

// A filesystem manifest records the namespace lifetime and sharing
// labels observed at capture. Its old namespace name can be reused.
const (
	SourceNamespaceUIDMetaKey = "namespace_uid"
	SourceTenantMetaKey       = "source_tenant"
	SourceFunctionMetaKey     = "source_function"
)

// FilesystemScope identifies a namespace for rootfs and cachedir captures.
type FilesystemScope struct {
	Namespace string
	UID       string
	Tenant    string
	Function  string
}

// NewFilesystemScope reads identity and sharing labels from a single
// active namespace. An empty scope cannot authorize a restore.
func NewFilesystemScope(ns *corev1.Namespace, tenantLabel string) FilesystemScope {
	if ns == nil || ns.Name == "" || ns.UID == "" || ns.DeletionTimestamp != nil {
		return FilesystemScope{}
	}
	scope := FilesystemScope{
		Namespace: ns.Name,
		UID:       string(ns.UID),
		Function:  cmp.Or(ns.Labels["function-version-id"], ns.Labels["FUNCTION_VERSION_ID"]),
	}
	if label := ns.Labels[tenantLabel]; tenantLabel != "" && label != "" {
		scope.Tenant = "tenant:" + tenantLabel + "=" + label
	}
	return scope
}

// Stamp records the original namespace identity on a new capture.
func (s FilesystemScope) Stamp(meta map[string]string) {
	meta[SourceNamespaceMetaKey] = s.Namespace
	meta[SourceNamespaceUIDMetaKey] = s.UID
	meta[SourceTenantMetaKey] = s.Tenant
	meta[SourceFunctionMetaKey] = s.Function
}

// Allows reports whether the current namespace can read this capture.
// Namespace recreation and relabelling break same-name access. Sharing
// across deployments requires the original tenant, or the same function
// version when neither namespace has a configured tenant label.
func (s FilesystemScope) Allows(meta map[string]string) bool {
	name, uid := meta[SourceNamespaceMetaKey], meta[SourceNamespaceUIDMetaKey]
	if name == "" || uid == "" || s.Namespace == "" || s.UID == "" {
		return false
	}
	tenant, fn := meta[SourceTenantMetaKey], meta[SourceFunctionMetaKey]
	if s.Namespace == name {
		return s.UID == uid && s.Tenant == tenant && s.Function == fn
	}
	if s.Tenant != "" || tenant != "" {
		return s.Tenant == tenant
	}
	return s.Function != "" && s.Function == fn
}
