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
	"testing"

	nvcaconfig "github.com/dsx-ai-factory/nvcf/src/libraries/go/lib/pkg/types/nvca/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	rbacv1 "k8s.io/api/rbac/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/internal/transporttls"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/apis/nvca/v1alpha1"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/miniservice"
	nvcatypes "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/types"
)

func TestCheckWorkloadObjectsNotReserved(t *testing.T) {
	c, _ := newFakeClient(mgrScheme)
	r := newUpdateTestReconciler(t, c, mgrScheme)
	r.cfg.Workload.TransportTLS = &nvcaconfig.TransportTLSConfig{
		TrustMode:                transporttls.TrustModeBundle,
		TrustBundleConfigMapName: "test-trust-bundle",
	}

	meta := func(name string) metav1.ObjectMeta { return metav1.ObjectMeta{Name: name} }
	reserved := []client.Object{
		&corev1.ConfigMap{ObjectMeta: meta(nvcatypes.MiniserviceMetadataConfigMapName)},
		&corev1.ConfigMap{ObjectMeta: meta("test-trust-bundle")},
		&corev1.ServiceAccount{ObjectMeta: meta(miniservice.InstanceServiceAccountName)},
		&corev1.ServiceAccount{ObjectMeta: meta(miniservice.HelmChartInstanceServiceAccountName)},
		&rbacv1.Role{ObjectMeta: meta(miniservice.InstanceServiceAccountName)},
		&rbacv1.RoleBinding{ObjectMeta: meta(miniservice.InstanceServiceAccountName)},
	}
	for _, obj := range reserved {
		err := r.checkWorkloadObjectsNotReserved(newTestContext(), obj)
		require.Error(t, err, "%T %s", obj, obj.GetName())
		assert.ErrorIs(t, err, reconcile.TerminalError(nil))
	}

	allowed := []client.Object{
		&corev1.ConfigMap{ObjectMeta: meta("chart-config")},
		&corev1.Secret{ObjectMeta: meta(nvcatypes.MiniserviceMetadataConfigMapName)},
		&corev1.ServiceAccount{ObjectMeta: meta("chart-sa")},
		&rbacv1.Role{ObjectMeta: meta("chart-role")},
	}
	assert.NoError(t, r.checkWorkloadObjectsNotReserved(newTestContext(), allowed...))

	// In system trust mode NVCA does not create the trust bundle ConfigMap, so its name is free.
	r.cfg.Workload.TransportTLS = &nvcaconfig.TransportTLSConfig{
		TrustMode:                transporttls.TrustModeSystem,
		TrustBundleConfigMapName: "test-trust-bundle",
	}
	assert.NoError(t, r.checkWorkloadObjectsNotReserved(newTestContext(),
		&corev1.ConfigMap{ObjectMeta: meta("test-trust-bundle")}))
}

func TestDoUpdateWorkload_RejectsReservedConfigMap(t *testing.T) {
	ctx := newTestContext()
	original := map[string]string{"meta": "platform"}
	ms := newUpdateMiniService(`{"key":"value-v2"}`)
	c, _ := newFakeClient(mgrScheme,
		ms,
		newUpdateICMSRequest(true),
		newReadyUtilsPod(),
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: updateTestNamespace}},
		&corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: nvcatypes.MiniserviceMetadataConfigMapName, Namespace: updateTestNamespace},
			Data:       original,
		},
	)
	r := newUpdateTestReconciler(t, c, mgrScheme)
	stored := &v1alpha1.MiniService{}
	require.NoError(t, r.Client.Get(ctx, client.ObjectKey{Name: updateMSName}, stored))
	require.NoError(t, r.saveRenderedData(ctx, stored,
		newUpdateRenderedData(t, nvcatypes.MiniserviceMetadataConfigMapName, "replaced")))
	require.NoError(t, r.Client.Status().Update(ctx, stored))

	_, err := r.doUpdateWorkload(ctx, stored, newUpdateICMSRequest(true))
	require.Error(t, err)
	assert.ErrorContains(t, err, "reserved")

	cm := &corev1.ConfigMap{}
	require.NoError(t, r.Client.Get(ctx,
		client.ObjectKey{Namespace: updateTestNamespace, Name: nvcatypes.MiniserviceMetadataConfigMapName}, cm))
	assert.Equal(t, original, cm.Data, "the platform ConfigMap must not change")
}
