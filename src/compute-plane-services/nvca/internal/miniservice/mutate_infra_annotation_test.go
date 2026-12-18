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
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/libraries/go/lib/pkg/icms-translate/translate/common"
	"github.com/dsx-ai-factory/nvcf/src/libraries/go/lib/pkg/icms-translate/translate/function"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/apis/nvca/v1alpha1"
	nvcav2beta1 "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/apis/nvca/v2beta1"
	featureflagmock "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/featureflag/mock"
	nvcatypes "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/types"
)

func infraAnnotationTestRequest() (*v1alpha1.MiniService, *nvcav2beta1.ICMSRequest) {
	ms := &v1alpha1.MiniService{ObjectMeta: metav1.ObjectMeta{Name: "inst-abc"}}
	icmsReq := &nvcav2beta1.ICMSRequest{
		Spec: nvcav2beta1.ICMSRequestSpec{
			FunctionDetails: function.Details{FunctionID: "fn-001", FunctionVersionID: "ver-002"},
			Action:          common.FunctionCreationAction,
			NCAId:           "nca-x",
			RequestID:       "req-004",
			CreationMsgInfo: nvcav2beta1.ICMSCreationMessageInfo{
				FunctionLaunchSpecification: &function.LaunchSpecification{},
			},
		},
	}
	return ms, icmsReq
}

func chartAnnotations(withInfra bool) map[string]string {
	annos := map[string]string{"chart": "kept"}
	if withInfra {
		annos[nvcatypes.InfraObjectAnnotationKey] = "true"
	}
	return annos
}

func podTemplate(withInfra bool) corev1.PodTemplateSpec {
	return corev1.PodTemplateSpec{ObjectMeta: metav1.ObjectMeta{Annotations: chartAnnotations(withInfra)}}
}

type annotatedObject struct {
	gvk  schema.GroupVersionKind
	obj  client.Object
	maps func(client.Object) []map[string]string
}

// annotatedObjects returns objects whose own and template annotations include the
// infra-object annotation when withInfra is true.
func annotatedObjects(withInfra bool) map[string]annotatedObject {
	meta := func(name string) metav1.ObjectMeta {
		return metav1.ObjectMeta{Name: name, Annotations: chartAnnotations(withInfra)}
	}
	own := func(o client.Object) []map[string]string { return []map[string]string{o.GetAnnotations()} }
	return map[string]annotatedObject{
		"Pod": {podGVK, &corev1.Pod{ObjectMeta: meta("p")}, own},
		"Deployment": {deploymentGVK,
			&appsv1.Deployment{ObjectMeta: meta("d"), Spec: appsv1.DeploymentSpec{Template: podTemplate(withInfra)}},
			func(o client.Object) []map[string]string {
				return []map[string]string{o.GetAnnotations(), o.(*appsv1.Deployment).Spec.Template.Annotations}
			}},
		"ReplicaSet": {replicaSetGVK,
			&appsv1.ReplicaSet{ObjectMeta: meta("r"), Spec: appsv1.ReplicaSetSpec{Template: podTemplate(withInfra)}},
			func(o client.Object) []map[string]string {
				return []map[string]string{o.GetAnnotations(), o.(*appsv1.ReplicaSet).Spec.Template.Annotations}
			}},
		"StatefulSet": {statefulSetGVK,
			&appsv1.StatefulSet{ObjectMeta: meta("s"), Spec: appsv1.StatefulSetSpec{
				Template:             podTemplate(withInfra),
				VolumeClaimTemplates: []corev1.PersistentVolumeClaim{{ObjectMeta: meta("v")}},
			}},
			func(o client.Object) []map[string]string {
				st := o.(*appsv1.StatefulSet)
				return []map[string]string{o.GetAnnotations(), st.Spec.Template.Annotations, st.Spec.VolumeClaimTemplates[0].Annotations}
			}},
		"Job": {jobGVK,
			&batchv1.Job{ObjectMeta: meta("j"), Spec: batchv1.JobSpec{Template: podTemplate(withInfra)}},
			func(o client.Object) []map[string]string {
				return []map[string]string{o.GetAnnotations(), o.(*batchv1.Job).Spec.Template.Annotations}
			}},
		"CronJob": {cronJobGVK,
			&batchv1.CronJob{ObjectMeta: meta("c"), Spec: batchv1.CronJobSpec{JobTemplate: batchv1.JobTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Annotations: chartAnnotations(withInfra)},
				Spec:       batchv1.JobSpec{Template: podTemplate(withInfra)},
			}}},
			func(o client.Object) []map[string]string {
				c := o.(*batchv1.CronJob)
				return []map[string]string{o.GetAnnotations(), c.Spec.JobTemplate.Annotations, c.Spec.JobTemplate.Spec.Template.Annotations}
			}},
	}
}

func TestGenericMutator_WorkloadObjectsLoseInfraAnnotation(t *testing.T) {
	ms, icmsReq := infraAnnotationTestRequest()
	m := newGenericMutator(&featureflagmock.Fetcher{}, ms, icmsReq, "us-east", "cluster-1", "fn", "", false)
	objs := annotatedObjects(true)
	objs["DaemonSet"] = annotatedObject{
		obj: &appsv1.DaemonSet{ObjectMeta: metav1.ObjectMeta{Name: "ds", Annotations: chartAnnotations(true)},
			Spec: appsv1.DaemonSetSpec{Template: podTemplate(true)}},
		maps: func(o client.Object) []map[string]string {
			return []map[string]string{o.GetAnnotations(), o.(*appsv1.DaemonSet).Spec.Template.Annotations}
		},
	}
	rcTemplate := podTemplate(true)
	objs["ReplicationController"] = annotatedObject{
		obj: &corev1.ReplicationController{ObjectMeta: metav1.ObjectMeta{Name: "rc", Annotations: chartAnnotations(true)},
			Spec: corev1.ReplicationControllerSpec{Template: &rcTemplate}},
		maps: func(o client.Object) []map[string]string {
			return []map[string]string{o.GetAnnotations(), o.(*corev1.ReplicationController).Spec.Template.Annotations}
		},
	}
	objs["PodTemplate"] = annotatedObject{
		obj: &corev1.PodTemplate{ObjectMeta: metav1.ObjectMeta{Name: "pt", Annotations: chartAnnotations(true)},
			Template: podTemplate(true)},
		maps: func(o client.Object) []map[string]string {
			return []map[string]string{o.GetAnnotations(), o.(*corev1.PodTemplate).Template.Annotations}
		},
	}
	for name, tc := range objs {
		t.Run(name, func(t *testing.T) {
			require.NoError(t, m.mutate(context.Background(), tc.obj))
			for i, annos := range tc.maps(tc.obj) {
				assert.NotContains(t, annos, nvcatypes.InfraObjectAnnotationKey, "map %d", i)
				assert.Equal(t, "kept", annos["chart"], "map %d keeps other annotations", i)
			}
		})
	}
}

func TestGenericMutator_UnstructuredNestedTemplatesLoseInfraAnnotation(t *testing.T) {
	ms, icmsReq := infraAnnotationTestRequest()
	m := newGenericMutator(&featureflagmock.Fetcher{}, ms, icmsReq, "us-east", "cluster-1", "fn", "", false)
	infraAnnos := func() map[string]any {
		return map[string]any{nvcatypes.InfraObjectAnnotationKey: "true", "chart": "kept"}
	}
	obj := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "example.com/v1",
		"kind":       "Group",
		"metadata":   map[string]any{"name": "g", "annotations": infraAnnos()},
		"spec": map[string]any{
			"leaderTemplate": map[string]any{"metadata": map[string]any{"annotations": infraAnnos()}},
			"replicas": []any{
				map[string]any{"template": map[string]any{"metadata": map[string]any{"annotations": infraAnnos()}}},
			},
		},
	}}
	require.NoError(t, m.mutate(context.Background(), obj))
	for _, path := range [][]string{
		{"metadata", "annotations"},
		{"spec", "leaderTemplate", "metadata", "annotations"},
	} {
		annos, found, err := unstructured.NestedStringMap(obj.Object, path...)
		require.NoError(t, err)
		require.True(t, found, path)
		assert.NotContains(t, annos, nvcatypes.InfraObjectAnnotationKey, path)
		assert.Equal(t, "kept", annos["chart"], path)
	}
	replicas, _, _ := unstructured.NestedSlice(obj.Object, "spec", "replicas")
	annos, _, _ := unstructured.NestedStringMap(replicas[0].(map[string]any), "template", "metadata", "annotations")
	assert.NotContains(t, annos, nvcatypes.InfraObjectAnnotationKey)
}

func TestGenericMutator_InfraObjectsGetInfraAnnotation(t *testing.T) {
	ms, icmsReq := infraAnnotationTestRequest()
	m := newGenericMutator(&featureflagmock.Fetcher{}, ms, icmsReq, "us-east", "cluster-1", "fn", "", true)
	for name, tc := range annotatedObjects(false) {
		t.Run(name, func(t *testing.T) {
			require.NoError(t, m.mutate(context.Background(), tc.obj))
			assert.Equal(t, "true", tc.obj.GetAnnotations()[nvcatypes.InfraObjectAnnotationKey])
		})
	}
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "nil-annotations"}}
	require.NoError(t, m.mutate(context.Background(), pod))
	assert.Equal(t, "true", pod.Annotations[nvcatypes.InfraObjectAnnotationKey])
}

func TestGeneralObjectMetadataMutators_InfraAnnotation(t *testing.T) {
	ms, icmsReq := infraAnnotationTestRequest()
	for _, isInfra := range []bool{false, true} {
		oms := newEmptyObjectMutators()
		oms.setGeneralObjectMetadataMutators(&featureflagmock.Fetcher{}, ms, icmsReq, "us-east", "cluster-1", "fn", "", isInfra)
		// Workload objects start with the annotation everywhere; infra objects start without it.
		for name, tc := range annotatedObjects(!isInfra) {
			t.Run(name, func(t *testing.T) {
				for _, m := range oms[tc.gvk] {
					require.NoError(t, m.mutate(context.Background(), tc.obj))
				}
				for i, annos := range tc.maps(tc.obj) {
					_, has := annos[nvcatypes.InfraObjectAnnotationKey]
					assert.Equal(t, isInfra, has, "isInfra=%v map %d", isInfra, i)
					assert.Equal(t, "kept", annos["chart"], "map %d keeps other annotations", i)
				}
			})
		}
	}
}

func TestRemoveInfraAnnotationFromTemplates_OtherTypedKinds(t *testing.T) {
	// A ReplicationController with no template is left alone.
	rc := &corev1.ReplicationController{ObjectMeta: metav1.ObjectMeta{Name: "rc"}}
	removeInfraAnnotationFromTemplates(rc)
	assert.Nil(t, rc.Spec.Template)

	// A typed kind with no embedded templates is not rewritten.
	svc := &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: "svc", Annotations: map[string]string{"chart": "kept"}},
		Spec:       corev1.ServiceSpec{Ports: []corev1.ServicePort{{Port: 80}}},
	}
	want := svc.DeepCopy()
	removeInfraAnnotationFromTemplates(svc)
	assert.Equal(t, want, svc)
}
