package webhook

import (
	"context"

	corev1 "k8s.io/api/core/v1"
)

// captureDecoration is the capture admission of a labelled cachedir pod.
func captureDecoration(m *Mutator, pod *corev1.Pod) []PatchOp {
	return m.cacheDirCapturePatches(context.Background(), pod)
}
