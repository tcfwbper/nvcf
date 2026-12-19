// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"errors"
	"fmt"

	corev1 "k8s.io/api/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
)

// ErrRestoreScope signals a refused overlay. A read-only fallback would
// disclose the same files.
var ErrRestoreScope = errors.New("restore scope refused")

// A rootfs or cachedir capture holds the files its workload wrote: model
// weights, caches and user data. The restore-from annotation names a capture
// but does not show that the pod may use it, so the capture must have been
// taken in the pod's namespace, or in a namespace of the same tenant.

// restoreScopeMismatch returns why pod may not restore from the capture
// man, or "" when it may. A capture that does not record the namespace it
// was taken in is refused: what is not known to be shared is not shared.
func (m *Mutator) restoreScopeMismatch(ctx context.Context, pod *corev1.Pod, man checkpointstore.Manifest) string {
	if m.RestoreScope == nil || pod.Namespace == "" {
		return "cannot verify the destination namespace identity"
	}
	scope, err := m.RestoreScope(ctx, pod.Namespace)
	if err != nil {
		return fmt.Sprintf("cannot read the destination namespace identity: %v", err)
	}
	if scope.Namespace != pod.Namespace || !scope.Allows(man.SourcePodMeta) {
		return "the capture is not authorized for this namespace"
	}
	return ""
}
