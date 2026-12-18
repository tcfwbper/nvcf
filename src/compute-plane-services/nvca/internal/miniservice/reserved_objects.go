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
package mscontroller

import (
	"context"
	"fmt"

	rbacv1 "k8s.io/api/rbac/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/internal/transporttls"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/miniservice"
	nvcatypes "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/types"
)

// reservedObjectNames returns the names, by group and kind, of objects NVCA creates in an
// instance namespace that workload objects may not use.
func (r *Reconciler) reservedObjectNames() map[schema.GroupKind]sets.Set[string] {
	instanceRBACNames := sets.New(serviceAccountName, miniservice.HelmChartInstanceServiceAccountName)
	configMaps := sets.New(nvcatypes.MiniserviceMetadataConfigMapName)
	if r.cfg.Workload.TransportTLS != nil {
		// NVCA manages the trust bundle ConfigMap only in bundle trust mode.
		cfg := transporttls.NormalizeConfig(*r.cfg.Workload.TransportTLS)
		if cfg.TrustMode == transporttls.TrustModeBundle && cfg.TrustBundleConfigMapName != "" {
			configMaps.Insert(cfg.TrustBundleConfigMapName)
		}
	}
	return map[schema.GroupKind]sets.Set[string]{
		{Kind: "ConfigMap"}:                            configMaps,
		{Kind: "ServiceAccount"}:                       instanceRBACNames,
		{Group: rbacv1.GroupName, Kind: "Role"}:        instanceRBACNames,
		{Group: rbacv1.GroupName, Kind: "RoleBinding"}: instanceRBACNames,
	}
}

// checkWorkloadObjectsNotReserved returns a terminal error if a workload object uses the
// name of an object NVCA manages in the instance namespace.
func (r *Reconciler) checkWorkloadObjectsNotReserved(ctx context.Context, objs ...client.Object) error {
	reserved := r.reservedObjectNames()
	for _, obj := range objs {
		gvk, err := r.getObjectGVK(ctx, obj)
		if err != nil {
			return reconcile.TerminalError(err)
		}
		if reserved[gvk.GroupKind()].Has(obj.GetName()) {
			return reconcile.TerminalError(fmt.Errorf(
				"workload %s %q uses a name reserved for an NVCA-managed object", gvk.Kind, obj.GetName()))
		}
	}
	return nil
}
