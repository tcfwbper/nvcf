// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	corev1 "k8s.io/api/core/v1"
)

// RecreatingOwners are the controller kinds known to replace a pod of
// theirs that is deleted.
var RecreatingOwners = map[string]bool{
	"ReplicaSet":            true,
	"ReplicationController": true,
	"StatefulSet":           true,
	"DaemonSet":             true,
	"Job":                   true,
	"PodClique":             true, // grove.io: Dynamo multi-node graphs
}

// PodRecreatedOnDelete reports whether a controller replaces pod when it is
// deleted.
func PodRecreatedOnDelete(pod *corev1.Pod) bool {
	return controllerKind(pod) != ""
}

// controllerKind is the kind of pod's recreating controller, "" for none.
func controllerKind(pod *corev1.Pod) string {
	for _, o := range pod.OwnerReferences {
		if o.Controller != nil && *o.Controller && RecreatingOwners[o.Kind] {
			return o.Kind
		}
	}
	return ""
}
