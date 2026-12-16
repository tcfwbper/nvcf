// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"testing"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	discoveryfake "k8s.io/client-go/discovery/fake"
	dynfake "k8s.io/client-go/dynamic/fake"
	k8stesting "k8s.io/client-go/testing"
)

func TestDynamicScale(t *testing.T) {
	dyn := dynfake.NewSimpleDynamicClient(runtime.NewScheme())
	var asked []string
	dyn.PrependReactor("get", "*", func(a k8stesting.Action) (bool, runtime.Object, error) {
		g := a.(k8stesting.GetAction)
		asked = append(asked, g.GetResource().Group+"/"+g.GetResource().Resource+"/"+g.GetSubresource()+"/"+g.GetName())
		if g.GetName() == "missing" {
			return true, nil, apierrors.NewNotFound(schema.GroupResource{Resource: g.GetResource().Resource}, "missing")
		}
		return true, &unstructured.Unstructured{Object: map[string]any{"apiVersion": "autoscaling/v1", "kind": "Scale",
			"spec": map[string]any{"replicas": int64(4)}}}, nil
	})
	s := DynamicScale{Client: dyn}
	n, err := s.Replicas(context.Background(), "ns", "grove.io/v1alpha1", "podcliques", "dsv-0-decode")
	if err != nil || n != 4 {
		t.Fatalf("%d %v", n, err)
	}
	if asked[0] != "grove.io/podcliques/scale/dsv-0-decode" {
		t.Fatalf("asked %v", asked)
	}
	if _, err := s.Replicas(context.Background(), "ns", "apps/v1", "statefulsets", "missing"); !apierrors.IsNotFound(err) {
		t.Fatalf("missing controller: %v", err)
	}
}

// Controllers lists a kind's objects at its group's served version, each
// with its /scale, and none for a group the server does not serve.
func TestDynamicScaleControllers(t *testing.T) {
	sts := &unstructured.Unstructured{Object: map[string]any{"apiVersion": "apps/v1", "kind": "StatefulSet",
		"metadata": map[string]any{"name": "prefill", "namespace": "ns", "uid": "u1"}}}
	dyn := dynfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(),
		map[schema.GroupVersionResource]string{{Group: "apps", Version: "v1", Resource: "statefulsets"}: "StatefulSetList"}, sts)
	dyn.PrependReactor("get", "statefulsets", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.GetSubresource() != "scale" {
			return false, nil, nil
		}
		return true, &unstructured.Unstructured{Object: map[string]any{"apiVersion": "autoscaling/v1", "kind": "Scale",
			"spec": map[string]any{"replicas": int64(2)}}}, nil
	})
	disc := &discoveryfake.FakeDiscovery{Fake: &k8stesting.Fake{}}
	disc.Resources = []*metav1.APIResourceList{{GroupVersion: "apps/v1"}}
	s := DynamicScale{Client: dyn, Discovery: disc}
	cs, err := s.Controllers(context.Background(), "ns", "apps/StatefulSet", "statefulsets")
	if err != nil || len(cs) != 1 || cs[0].Name != "prefill" || cs[0].Kind != "StatefulSet" || cs[0].Replicas != 2 || cs[0].UID != "u1" || cs[0].APIVersion != "apps/v1" {
		t.Fatalf("%+v %v", cs, err)
	}
	if cs, err := s.Controllers(context.Background(), "ns", "grove.io/PodClique", "podcliques"); err != nil || len(cs) != 0 {
		t.Fatalf("unserved group: %+v %v", cs, err)
	}
	if _, err := (DynamicScale{Client: dyn}).Controllers(context.Background(), "ns", "apps/StatefulSet", "statefulsets"); err == nil {
		t.Fatal("no discovery client must be an error, not an empty list")
	}
}
