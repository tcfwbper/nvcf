// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"testing"

	corev1 "k8s.io/api/core/v1"
)

// The source's observed identity is reused for a target only when their
// specs are equal: a container's privilege and the pod's
// supplementalGroupsPolicy are part of the spec, so a source that ran
// privileged, or with implicit image groups merged in, lends neither to
// a target that does not.
func TestNSColdTargetIdentityNeedsTheSamePrivilegeAndGroupsPolicy(t *testing.T) {
	const image = "nvcr.io/x/engine@sha256:0123"
	pod := func(privileged *bool, policy *corev1.SupplementalGroupsPolicy) *corev1.Pod {
		return &corev1.Pod{Spec: corev1.PodSpec{
			SecurityContext: &corev1.PodSecurityContext{SupplementalGroupsPolicy: policy},
			Containers: []corev1.Container{{Name: "main", Image: image, SecurityContext: &corev1.SecurityContext{
				Privileged: privileged, Capabilities: &corev1.Capabilities{Drop: []corev1.Capability{"ALL"}}}}},
		}}
	}
	yes, no := true, false
	merge, strict := corev1.SupplementalGroupsPolicyMerge, corev1.SupplementalGroupsPolicyStrict
	for _, tc := range []struct {
		name     string
		src, tgt *corev1.Pod
		reuse    bool
	}{
		{"same spec", pod(&yes, &merge), pod(&yes, &merge), true},
		{"privileged source, unprivileged target", pod(&yes, nil), pod(&no, nil), false},
		{"privileged source, privilege unset", pod(&yes, nil), pod(nil, nil), false},
		{"Merge source, Strict target", pod(nil, &merge), pod(nil, &strict), false},
		{"policy unknown at the source", pod(nil, nil), pod(nil, &strict), false},
	} {
		src := NSColdSource{Spec: NSColdSpecOf(tc.src, 0), Engine: NSColdEngine{UID: 0, GID: 0, Groups: []int{50000}, Privileged: true}}
		_, _, ok := nscoldTarget(src, NSColdSpecOf(tc.tgt, 0))
		if ok != tc.reuse {
			t.Errorf("%s: reused the source's identity %v, want %v", tc.name, ok, tc.reuse)
		}
	}
}
