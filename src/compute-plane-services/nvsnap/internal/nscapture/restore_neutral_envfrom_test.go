// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"testing"

	corev1 "k8s.io/api/core/v1"
)

// A scaling-group size that envFrom may set, with no literal entry, is
// not known: GROVE_HEADLESS_SERVICE then counts. A literal entry wins
// over envFrom, as in Kubernetes.
func TestRestoreNeutralTreatsAnEnvFromSizeAsUnknown(t *testing.T) {
	envFrom := []corev1.EnvFromSource{{ConfigMapRef: &corev1.ConfigMapEnvSource{LocalObjectReference: corev1.LocalObjectReference{Name: "grove"}}}}
	for _, tc := range []struct {
		name    string
		c       corev1.Container
		neutral bool
	}{
		{"no size, no envFrom", corev1.Container{}, true},
		{"no size, envFrom", corev1.Container{EnvFrom: envFrom}, false},
		{"literal 1 over envFrom", corev1.Container{EnvFrom: envFrom, Env: []corev1.EnvVar{{Name: GroveScalingGroupSizeEnv, Value: "1"}}}, true},
		{"literal 4", corev1.Container{Env: []corev1.EnvVar{{Name: GroveScalingGroupSizeEnv, Value: "4"}}}, true},
		{"valueFrom", corev1.Container{Env: []corev1.EnvVar{{Name: GroveScalingGroupSizeEnv, ValueFrom: &corev1.EnvVarSource{}}}}, false},
	} {
		if got := RestoreNeutral(&tc.c, "GROVE_HEADLESS_SERVICE"); got != tc.neutral {
			t.Errorf("%s: RestoreNeutral = %v, want %v", tc.name, got, tc.neutral)
		}
	}
}
