// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A restored pod's container keeps the placeholder's shell as its pid 1,
// and the webhook removed its liveness probe, so the kubelet would not
// notice the restored engine dying: the pod would stay Running and never
// Ready. The agent watches its node's restored pods instead. When nothing
// but the placeholder's shell is left in the container, or the container
// restarted (the shell came back without the engine), the restore failed:
// its checkpoints are blocked and its pods deleted, so their replacements
// start fresh.

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// placeholderComms are the processes of an idle placeholder: nvsnap-idle
// and its children, or the shell loop of placeholders admitted before it.
var placeholderComms = map[string]bool{"nvsnap-idle": true, "sh": true, "sleep": true}

// restoredRef is what the agent restored into a pod, from its own records
// (restore_trust.go, restored_watch_entries.go), never from the pod's
// annotations: a lone restore's checkpoint, or a group restore's record key.
type restoredRef struct {
	container  string
	checkpoint string // a lone restore
	group      string // a rank of a group restore
	// instance: a rank's restore's pods, "UID/container" in slot order
	// (restoredWatch.instance).
	instance string
	// failed: a lone restore whose failure is recorded already, its
	// placeholder not yet disposed of (restoreRecord.Failed).
	failed bool
	// unmarked identifies a restart proven while the mark was pending.
	unmarked bool
}

// restoredBy returns what the agent restored into pod, or false when it
// restored nothing there, whatever the pod's annotations say.
func (c *criuAutoRestorer) restoredBy(ctx context.Context, pod *corev1.Pod) (restoredRef, bool, error) {
	if rec, ok := c.restoredRecordOf(pod.UID); ok {
		return restoredRef{container: rec.Container, checkpoint: rec.Checkpoint, failed: rec.Failed}, true, nil
	}
	// A rank of a group or namespace restore: its own watch entry
	// (restored_watch_entries.go), never the capture's record, which names
	// only the capture's last restore.
	w, ok, err := c.restoredWatchOf(ctx, pod.UID)
	if err != nil || !ok {
		return restoredRef{}, false, err
	}
	return restoredRef{container: w.container, group: w.record, instance: w.instance}, true, nil
}

// considerRestored checks a restored pod's engine.
func (c *criuAutoRestorer) considerRestored(ctx context.Context, pod *corev1.Pod) {
	if pod.Annotations[webhook.CRIURestoredAnnotation] == "" || coldStarted(pod) || pod.DeletionTimestamp != nil || pod.Status.Phase != corev1.PodRunning {
		return
	}
	if _, busy := c.attempted.LoadOrStore("watch/"+string(pod.UID), struct{}{}); busy {
		return
	}
	go func() {
		defer c.attempted.Delete("watch/" + string(pod.UID))
		ref, ok, err := c.restoredBy(ctx, pod)
		if err != nil {
			c.a.log.WithError(err).WithField("pod", pod.Namespace+"/"+pod.Name).Warn("CRIU restore: cannot read the restore record; the engine is checked again on the pod's next event")
			return
		}
		if !ok {
			return // not a restore of this agent's: nothing to watch
		}
		if ref.group == "" && ref.failed {
			// Its failure is recorded; only its disposal is left, whatever
			// the engine probe would say now.
			c.failRestored(ctx, pod, ref, errors.New("the restored engine died; disposing of its placeholder again"))
			return
		}
		reason, sure := c.restoredEngineGone(ctx, pod, ref.container)
		if reason == "" {
			c.goneSince.Delete(pod.UID)
			c.considerVerify(ctx, pod, ref)
			return
		}
		if !sure {
			// Seen once is not enough: act on it only when it holds a
			// while later.
			first, seen := c.goneSince.LoadOrStore(pod.UID, time.Now())
			if !seen || time.Since(first.(time.Time)) < restoredGoneConfirm {
				return
			}
		}
		c.goneSince.Delete(pod.UID)
		c.failRestored(ctx, pod, ref, fmt.Errorf("the restored engine is gone: %s", reason))
	}()
}

// restoredGoneConfirm is how long an engine must stay gone before its pod
// is ended.
const restoredGoneConfirm = time.Minute

func restartedAfter(pod *corev1.Pod, container string, at time.Time) bool {
	for i := range pod.Status.ContainerStatuses {
		cs := &pod.Status.ContainerStatuses[i]
		if cs.Name == container && cs.RestartCount > 0 && cs.LastTerminationState.Terminated != nil &&
			cs.LastTerminationState.Terminated.FinishedAt.After(at) {
			return true
		}
	}
	return false
}

// restoredEngineGone returns why the pod's restored engine is gone, or ""
// while it runs or when that cannot be told; sure when no second look is
// needed (the container restarted).
func (c *criuAutoRestorer) restoredEngineGone(ctx context.Context, pod *corev1.Pod, container string) (reason string, sure bool) {
	if restartedAfter(pod, container, restoredAt(pod).Time) {
		return fmt.Sprintf("container %s restarted after the restore", container), true
	}
	info, err := c.a.runtime.FindContainerByPod(ctx, pod.Namespace, pod.Name, container)
	if err != nil || info == nil || info.PID == 0 {
		return "", false
	}
	procBase := "/proc"
	if _, err := os.Stat("/host/proc"); err == nil {
		procBase = "/host/proc"
	}
	if root, ok := c.restoredRootOf(info.ID); ok {
		// The engine is the restored tree: its root ended, the engine is
		// gone, whatever else of the pod holds a GPU.
		if processEnded(procBase, root.PID, root.Start) {
			return fmt.Sprintf("the restored process tree's root (pid %d) has ended", root.PID), true
		}
		return "", false
	}
	if !onlyPlaceholderLeft(procBase, int(info.PID)) {
		return "", false
	}
	// No record of the restored root (a restore by an agent before this
	// one): a GPU process of the pod anywhere (the restored tree may hang
	// off another parent) means the engine runs.
	if gpuPID, err := c.a.gpuProcessInSamePidNS(ctx, procBase, int(info.PID)); err != nil || gpuPID != 0 {
		return "", false
	}
	return "only the placeholder's shell runs in container " + container + " and it has no GPU process", false
}

func restoredAt(pod *corev1.Pod) (t metav1.Time) {
	_ = t.UnmarshalQueryParameter(pod.Annotations[webhook.CRIURestoredAnnotation])
	return t
}

// onlyPlaceholderLeft reports whether the container whose pid 1 is hostPID
// runs nothing but the placeholder's shell and its sleeps.
func onlyPlaceholderLeft(procBase string, hostPID int) bool {
	tree := processTree(procBase, hostPID)
	if len(tree) == 0 {
		return false
	}
	for _, p := range tree {
		comm, err := os.ReadFile(filepath.Join(procBase, strconv.Itoa(p), "comm"))
		if err != nil {
			continue // exited meanwhile
		}
		if !placeholderComms[strings.TrimSpace(string(comm))] {
			return false
		}
	}
	return true
}

// failRestored ends a restored pod whose engine died: a lone pod, or every
// pod of its group. What it blocks comes from the agent's record of the
// restore (ref), not from the pod.
func (c *criuAutoRestorer) failRestored(ctx context.Context, pod *corev1.Pod, ref restoredRef, cause error) {
	ctx = context.WithoutCancel(ctx)
	// A container ready with no engine in it (no readiness probe, in
	// container discovery mode) is routed to while its registration
	// lasts: it is removed now, not when the pod is gone, ahead of the
	// GPU probe; the group's other ranks' follow, once each (endGroup).
	c.a.unregisterRestored(ctx, pod)
	if ref.group == "" && ref.failed {
		// Recorded already: only the disposal is left to do.
		c.disposeFailedRestored(ctx, pod, ref, c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "checkpoint": ref.checkpoint}))
		return
	}
	cause = c.a.onPodGPUFault(ctx, pod, probedContainer(pod), cause, logrus.NewEntry(c.a.log))
	if strings.HasPrefix(ref.group, nscapture.RecordKeyPrefix) {
		c.endNamespaceRestore(ctx, pod, ref.group, cause, c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "record": ref.group}))
		return
	}
	if ref.group != "" {
		// Only the pods of the restore that made this one, from its own
		// watch entry (ref.instance): never a pod a later restore of the
		// instance chose. An entry that names none (written before entries
		// named their instance) ends the instance as listed.
		var owned map[types.UID]bool
		if uids := restoredPodUIDs(ref.instance); len(uids) > 0 {
			owned = map[types.UID]bool{pod.UID: true}
			for _, u := range uids {
				owned[u] = true
			}
		}
		c.endGroup(ctx, pod, ref.group, true, true, owned, cause, c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "criuGroup": ref.group}))
		return
	}
	id := ref.checkpoint
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "checkpoint": id})
	// Only a record of this checkpoint is touched (recordFailure), with
	// the pod's evidence, which outlives it (gpushare_evidence.go).
	var evidence report.Safe
	if pod.Annotations[webhook.CRIUGroupAnnotation] != "" {
		evidence = c.a.podsFailureEvidence(ctx, []*corev1.Pod{pod}, log)
	}
	if fault := onFaultyGPU(cause); fault != nil {
		log.WithError(cause).Warn("CRIU restore failed after it ran, on a faulty GPU; it is not counted against the checkpoint, and the pod is deleted so its replacement restores again")
		if key := pod.Annotations[webhook.CRIUGroupAnnotation]; key != "" {
			if err := c.updateGroupRecord(ctx, key, withRestoreEvidence(evidence, func(d map[string]string) bool { return recordGPUFault(d, id, fault) })); err != nil && !apierrors.IsNotFound(err) {
				log.WithError(err).Warn("CRIU restore: cannot update the group record")
			}
		}
	} else if c.failedRestoreBlocks(ctx, pod.Annotations[webhook.CRIUGroupAnnotation], id, cause, evidence, log) {
		log.WithError(cause).Error("CRIU restore failed after it ran; blocking the checkpoint and deleting the pod so its replacement starts fresh")
		if err := c.markFailed(ctx, id, cause); err != nil {
			log.WithError(err).Error("CRIU restore: could not block the checkpoint")
		}
	} else {
		log.WithError(cause).Error("CRIU restore failed after it ran; its capture was verified, so it is kept and the replacement restores from it again")
	}
	c.disposeFailedRestored(ctx, pod, ref, log)
}

// disposeFailedRestored disposes of the placeholder of a lone restore
// whose engine died, its failure recorded, and then drops the restore's
// record. A placeholder not settled (it could not be read or deleted)
// keeps its record, marked failed, so a later event or the next agent
// retries the disposal without recording the failure again.
func (c *criuAutoRestorer) disposeFailedRestored(ctx context.Context, pod *corev1.Pod, ref restoredRef, log *logrus.Entry) {
	container := ref.container
	if container == "" {
		container = pod.Annotations[webhook.CRIURestoreContainerAnnotation]
	}
	if !c.a.disposeFailedPlaceholder(ctx, pod.Namespace, pod.Name, pod.UID, container, log) {
		if rec, ok := c.restoredRecordOf(pod.UID); ok && !rec.Failed {
			rec.Failed = true
			rec.UnmarkedFailure = ref.unmarked
			if err := c.recordRestore(pod.UID, rec); err != nil {
				log.WithError(err).Error("CRIU restore: cannot mark the restore record failed; the failure may be recorded again")
			}
		}
		log.Warn("CRIU restore: the failed placeholder is not disposed of yet; its record is kept, and the disposal is tried again on its next event")
		return
	}
	// Dropped after: an agent that stops before the pod is marked or gone
	// finds the record, and the dead engine, again.
	c.dropRestoreRecord(pod.UID)
}
