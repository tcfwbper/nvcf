// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A restore placeholder's readiness waits on webhook.CRIURestoredCondition,
// which only the agent sets: the pod's own readiness probe can pass while
// the restore still runs (a process of the restored tree without GPUs
// answers it while the GPU processes load their memory). The agent sets the
// condition when its restore is done (markRestored), and again for a
// restored pod whose condition it finds missing (the patch failed, or an
// agent from before the condition restored it), from its own restore
// records, never from the pod's annotations. A failed restore deletes the
// pod, so none waits on the condition forever.

import (
	"context"
	"encoding/json"
	"errors"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// restoredConditionReason is the reason of the condition of a pod the
// agent restored into; a pod started cold in place after a failed restore
// has "ColdStarted".
const restoredConditionReason = "Restored"

// setRestoredCondition sets pod's webhook.CRIURestoredCondition True, on
// the pod of UID uid only.
func (a *Agent) setRestoredCondition(ctx context.Context, ns, pod string, uid types.UID) error {
	return a.setRestoredConditionReason(ctx, ns, pod, uid, restoredConditionReason, "the agent restored the checkpoint into the pod")
}

// setRestoredConditionReason sets pod's webhook.CRIURestoredCondition True
// with reason and message, on the pod of UID uid only (patchPodUID). A pod
// gone or replaced is no error: nothing is set.
func (a *Agent) setRestoredConditionReason(ctx context.Context, ns, pod string, uid types.UID, reason, message string) error {
	patch := map[string]any{"status": map[string]any{"conditions": []corev1.PodCondition{{
		Type:               webhook.CRIURestoredCondition,
		Status:             corev1.ConditionTrue,
		Reason:             reason,
		Message:            message,
		LastTransitionTime: metav1.NewTime(time.Now()),
	}}}}
	err := a.patchPodUID(ctx, ns, pod, uid, types.StrategicMergePatchType, patch, "status")
	if errors.Is(err, errPlaceholderReplaced) {
		return nil
	}
	return err
}

// patchPodUID patches pod ns/name (subresource, "" for none) only while it
// is the pod of UID uid: it is read first, and the patch carries uid,
// which the API server holds immutable, so a pod replaced between the
// read and the write is refused too. A pod of another UID is
// errPlaceholderReplaced; one gone is no error. An empty uid patches by
// name alone.
func (a *Agent) patchPodUID(ctx context.Context, ns, name string, uid types.UID, pt types.PatchType, patch map[string]any, subresource string) error {
	_, _, err := a.patchPodUIDFound(ctx, ns, name, uid, pt, patch, subresource)
	return err
}

// patchPodUIDFound is patchPodUID that also reports whether the pod was
// there to patch: false, with no error, when it is gone or being deleted
// (a pod being deleted is never marked restored: markRestoredConfirmed).
// sent reports whether the client attempted the PATCH. An error at
// that point can hide a successful write, even on a terminal reply
// after a retry inside client-go.
func (a *Agent) patchPodUIDFound(ctx context.Context, ns, name string, uid types.UID, pt types.PatchType, patch map[string]any, subresource string) (found, sent bool, err error) {
	pods := a.kubeClient.CoreV1().Pods(ns)
	if uid != "" {
		cur, err := pods.Get(ctx, name, metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			return false, false, nil
		}
		if err != nil {
			return false, false, err
		}
		if cur.UID != uid {
			return false, false, errPlaceholderReplaced
		}
		if cur.DeletionTimestamp != nil {
			// Being deleted: as good as gone, never marked or published.
			return false, false, nil
		}
		md, _ := patch["metadata"].(map[string]any)
		if md == nil {
			md = map[string]any{}
			patch["metadata"] = md
		}
		md["uid"] = string(uid)
	}
	b, err := json.Marshal(patch)
	if err != nil {
		return false, false, err
	}
	var subs []string
	if subresource != "" {
		subs = []string{subresource}
	}
	np, err := pods.Patch(ctx, name, pt, b, metav1.PatchOptions{}, subs...)
	if apierrors.IsNotFound(err) {
		return false, true, nil
	}
	if err == nil && uid != "" && np != nil && np.DeletionTimestamp != nil {
		return false, true, nil // deleted between the read and the write
	}
	return err == nil, true, err
}

// restoredByCondition reports whether pod's webhook.CRIURestoredCondition
// says the agent restored into it.
func restoredByCondition(pod *corev1.Pod) bool {
	for i := range pod.Status.Conditions {
		if c := &pod.Status.Conditions[i]; c.Type == webhook.CRIURestoredCondition {
			return c.Status == corev1.ConditionTrue && c.Reason == restoredConditionReason
		}
	}
	return false
}

// restoredConditionTrue reports whether pod's webhook.CRIURestoredCondition
// is True.
func restoredConditionTrue(pod *corev1.Pod) bool {
	for i := range pod.Status.Conditions {
		if c := &pod.Status.Conditions[i]; c.Type == webhook.CRIURestoredCondition {
			return c.Status == corev1.ConditionTrue
		}
	}
	return false
}

// considerRestoredCondition sets the condition of a restored pod that
// waits on it without it. The pod's next event, or the informer's resync,
// tries again after a failure.
func (c *criuAutoRestorer) considerRestoredCondition(ctx context.Context, pod *corev1.Pod) {
	if !webhook.HasRestoredGate(pod) || restoredConditionTrue(pod) || pod.DeletionTimestamp != nil ||
		(pod.Annotations[webhook.CRIURestoredAnnotation] == "" && !coldStarted(pod)) {
		return
	}
	if _, busy := c.attempted.LoadOrStore("condition/"+string(pod.UID), struct{}{}); busy {
		return
	}
	go func() {
		defer c.attempted.Delete("condition/" + string(pod.UID))
		log := c.a.log.WithField("pod", pod.Namespace+"/"+pod.Name)
		if coldStarted(pod) {
			// Started cold in place after a failed restore: the workload's
			// own readiness probe decides.
			if err := c.a.setRestoredConditionReason(ctx, pod.Namespace, pod.Name, pod.UID, "ColdStarted",
				"the restore failed; the workload started cold in place and its own readiness probe decides"); err != nil {
				log.WithError(err).Warn("cold start: cannot set the pod's restored condition; its readiness waits for its next event")
			}
			return
		}
		_, ok, err := c.restoredBy(ctx, pod)
		if err != nil {
			log.WithError(err).Warn("CRIU restore: cannot read the restore record; the pod's readiness waits for its next event")
			return
		}
		if !ok {
			return // marked restored, but not by a restore of this agent's records
		}
		if err := c.a.setRestoredCondition(ctx, pod.Namespace, pod.Name, pod.UID); err != nil {
			log.WithError(err).Warn("CRIU restore: cannot set the pod's restored condition; its readiness waits for its next event")
			return
		}
		log.Info("CRIU restore: set the restored condition the pod's readiness waits on")
	}()
}
