// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

// CRIU restore of a multi-pod instance (a Helm chart's StatefulSet or
// LeaderWorkerSet). The agent checkpoints a Ready instance as one group
// (internal/agent/criu_group.go) and records the checkpoints by the
// instance's configuration, one per rank. A later instance of the same
// configuration and size is admitted pod by pod: each becomes the restore
// placeholder for its rank's checkpoint, and the agent restores the group
// together once every placeholder runs.

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/election"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

const (
	// CRIUGroupAnnotation names the group record a placeholder restores
	// from; CRIUGroupOrdinalAnnotation and CRIUGroupSizeAnnotation place it
	// in the instance.
	CRIUGroupAnnotation        = "nvsnap.io/criu-group"
	CRIUGroupOrdinalAnnotation = "nvsnap.io/criu-group-ordinal"
	CRIUGroupSizeAnnotation    = "nvsnap.io/criu-group-size"
	// CRIURestoredAnnotation marks a placeholder the agent restored into, so
	// an agent that restarts does not restore into it again.
	CRIURestoredAnnotation = "nvsnap.io/criu-restored"
	// CRIUGroupCompanionAnnotation marks a placeholder that restores a
	// companion of the instance: a pod without GPUs that its GPU ranks
	// were connected to (an etcd, a NATS), captured and restored with them.
	CRIUGroupCompanionAnnotation = "nvsnap.io/criu-group-companion"
	// CRIUGroupLabel carries the group record key as a label too, so
	// nvsnap-server can watch a restore's pods by selector and keep its
	// history (docs/design/FUNCTION-CACHE-STATUS.md, History).
	CRIUGroupLabel = "nvsnap.io/criu-group"
)

// CRIUGroup is a complete group capture: the checkpoint of each rank, in
// rank order, and the node it was taken on.
type CRIUGroup struct {
	Key         string
	Checkpoints []string
	Nodes       []string
	GPUShare    bool
	// ColdUntil limits recovery of an orphaned rank to its own instance.
	ColdUntil map[string]time.Time
	// Companion marks the members without GPUs (by slot), captured with
	// the GPU ranks, which hold slots 0 to Ranks()-1.
	Companion []bool
	// Containers names the container each member's checkpoint was taken
	// from (by slot); empty in records from before it was recorded.
	Containers []string
	// Bundles names the node bundle version each member's pod mounted (by
	// slot); its placeholder mounts the same. Empty for none recorded.
	Bundles []string
	// ColdEntrypoints holds, by slot, what each GPU rank's runtime ran
	// ahead of its pod's args, as JSON (ColdEntrypointMeta). Empty for
	// none recorded.
	ColdEntrypoints []string
	// ProcessConfigs holds, by slot, each GPU rank's process
	// configuration as its pod was admitted (ProcessConfig). Empty for
	// none recorded: a capture from before it was.
	ProcessConfigs []string
	// VerifyNamespace, when set, is the only namespace that may restore
	// from the capture: the instance stopped for it, whose restore
	// verifies it. Empty once a restore has succeeded.
	VerifyNamespace string
	// IdentityNamespace is the namespace a capture holding an etcd
	// identity was taken in (the agent's identity restore, on: a record
	// with an identity is not looked up with it off). A placeholder that
	// names its own instance in its configuration may restore from it
	// only in that namespace.
	IdentityNamespace string
	// Slots are the members a companion's own configuration names, when
	// the record was found through a companion's alias: one, or several
	// for identical companions (replicas of one template), any of which a
	// pod of that configuration can restore. Empty otherwise.
	Slots []int
	// Leaving holds the UIDs of the captured pods the agent deletes so
	// their replacements restore from the capture, written to the record
	// at LeavingAt, before the first delete. A replacement may be admitted
	// before the API server has accepted a sibling's delete; such a
	// sibling is leaving, not running. Empty for none.
	Leaving   []string
	LeavingAt time.Time
}

// Ranks is the number of GPU ranks of the group.
func (g CRIUGroup) Ranks() int {
	n := 0
	for i := range g.Checkpoints {
		if i >= len(g.Companion) || !g.Companion[i] {
			n++
		}
	}
	return n
}

// CompanionSlots returns the companion slots the record names for the
// looked-up pod; none when it is no companion of the record.
func (g CRIUGroup) CompanionSlots() []int {
	if len(g.Slots) == 0 {
		return nil
	}
	out := make([]int, 0, len(g.Slots))
	for _, s := range g.Slots {
		if s < 0 || s >= len(g.Checkpoints) || s >= len(g.Companion) || !g.Companion[s] {
			return nil
		}
		out = append(out, s)
	}
	return out
}

// matchingSlots returns the slots whose recorded process configuration
// matches pc (a slot with none recorded matches), and, when none does,
// what differs from the first.
func matchingSlots(slots []int, recorded []string, pc string) (match []int, changed []string) {
	for _, s := range slots {
		var c []string
		if s < len(recorded) {
			c = ProcessConfigChanges(recorded[s], pc)
		}
		if len(c) == 0 {
			match = append(match, s)
		} else if changed == nil {
			changed = c
		}
	}
	return match, changed
}

// CRIURankMatches checks a multi-rank placeholder against the index
// its controller gave it, independently of its restore annotations.
func CRIURankMatches(pod *corev1.Pod, ordinal int) bool {
	// The webhook mounted the original checkpoint when it admitted
	// the rank. Unlike a controller's worker label, this volume cannot
	// be changed after admission.
	for i := range pod.Spec.Volumes {
		v := &pod.Spec.Volumes[i]
		if v.Name == criuCheckpointsVolume && (v.HostPath == nil || !strings.HasSuffix(v.HostPath.Path, "/"+pod.Annotations[CRIURestoreAnnotation])) {
			return false
		}
	}
	if _, ok := pod.Labels[GroveScalingGroupPodLabel]; ok {
		return pod.Labels[GroveScalingGroupPodLabel] == strconv.Itoa(ordinal)
	}
	if _, ok := pod.Labels[lwsWorkerIndexLabel]; ok {
		return pod.Labels[lwsWorkerIndexLabel] == strconv.Itoa(ordinal)
	}
	if ref := metav1.GetControllerOf(pod); ref != nil && ref.Kind == "StatefulSet" {
		return strings.HasSuffix(pod.Name, "-"+strconv.Itoa(ordinal))
	}
	return ordinal == 0
}

// criuGroupRestorePatches admits pod as its member's restore placeholder
// when a group capture of its configuration exists, else returns nil: a
// GPU rank by its ordinal in its instance, a companion by the slot its own
// configuration names.
func (m *Mutator) criuGroupRestorePatches(ctx context.Context, pod *corev1.Pod) []PatchOp {
	if m.CRIUGroups == nil || pod.Annotations[CRIUGroupAnnotation] != "" {
		return nil
	}
	uri, ok := m.cacheURI(pod)
	if !ok {
		return nil
	}
	g, ok := m.CRIUGroups(ctx, pod.Namespace, CRIUURI(uri, pod), ProcessConfig(pod))
	if !ok {
		return nil
	}
	key := g.Key
	log := m.logger().WithFields(logrus.Fields{"pod": election.PodIdentity(pod), "criuGroup": key})
	slots := g.CompanionSlots()
	companion := len(slots) > 0
	if gpuRequest(pod) == 0 && !companion {
		return nil
	}
	size := len(g.Checkpoints)
	// What became of a rank of a captured instance, for history; a
	// companion follows its ranks.
	admit := func(decision, reason string) {
		if !companion {
			metrics.CountAdmission(decision, reason)
		}
	}
	var ordinal int
	if companion {
		if m.CRIUCompanionAdmits != nil {
			if ok, why := m.CRIUCompanionAdmits(ctx, pod, g); !ok {
				log.WithField("reason", why).Info("CRIU group restore: the companion cannot restore with its instance; cold start")
				return nil
			}
		}
		// Before a slot is claimed, and only slots whose checkpoint has the
		// pod's configuration: companions that share a cache URI can
		// differ in fields it leaves out.
		var changed []string
		slots, changed = matchingSlots(slots, g.ProcessConfigs, ProcessConfig(pod))
		if len(slots) == 0 {
			log.WithField("changed", strings.Join(changed, ", ")).
				Info("CRIU group restore: the companion's process configuration differs from its checkpoint's, which the restored process would keep; cold start")
			return nil
		}
	} else {
		// A capture holding the worker's etcd identity, taken in this very
		// namespace, restores the worker as itself (the agent's identity
		// restore): the namespace in its configuration is its own. The
		// configuration hash leaves that wiring out and a tenant's
		// namespaces share captures, so any other namespace is refused.
		if name := NamesOwnInstance(m.asAdmitted(ctx, pod)); name != "" && !m.dynamoRestorable(pod) && g.IdentityNamespace != pod.Namespace {
			log.WithField("env", name).Info("CRIU group restore: the pod names its own instance in its configuration; it starts from the caches")
			admit(metrics.AdmitCold, "own-instance")
			return nil
		}
		ranks := m.groupSize(ctx, pod)
		ordinal = podOrdinal(pod)
		if ranks != g.Ranks() || ordinal < 0 || ordinal >= ranks {
			log.WithFields(logrus.Fields{"ordinal": ordinal, "size": ranks, "captured": g.Ranks()}).
				Info("CRIU group restore: the capture is of a different instance size; cold start")
			admit(metrics.AdmitCold, "size-mismatch")
			return nil
		}
		// The restored process keeps the configuration it was captured
		// with (process_config.go).
		if ordinal < len(g.ProcessConfigs) {
			if changed := ProcessConfigChanges(g.ProcessConfigs[ordinal], ProcessConfig(pod)); len(changed) > 0 {
				log.WithFields(logrus.Fields{"ordinal": ordinal, "changed": strings.Join(changed, ", ")}).
					Info("CRIU group restore: the pod's process configuration differs from its checkpoint's, which the restored process would keep; cold start")
				admit(metrics.AdmitCold, "config-changed")
				return nil
			}
		}
		// Only an instance of several ranks waits for all of them; one
		// pod restores alone whatever its controller, unless it restores
		// companions too, which the namespace's other workers may share.
		if (ranks > 1 || hasCompanion(g)) && m.CRIUGroupAdmits != nil {
			if ok, why := m.CRIUGroupAdmits(ctx, pod, g); !ok {
				log.WithField("reason", why).Info("CRIU group restore: the instance cannot restore as a group; cold start")
				admit(metrics.AdmitCold, "not-restorable-as-group")
				return nil
			}
		}
	}
	if m.CRIURestoreBlocked != nil {
		for _, id := range g.Checkpoints {
			if m.CRIURestoreBlocked(ctx, id) {
				log.WithField("checkpoint", id).Warn("CRIU group restore: a checkpoint of this group failed to restore before; cold start")
				admit(metrics.AdmitCold, "checkpoint-blocked")
				return nil
			}
		}
	}
	if companion {
		// Last, so a pod refused above holds no slot.
		var err error
		if ordinal, err = m.companionSlot(ctx, pod, g, slots); err != nil {
			log.WithError(err).Info("CRIU group restore: no slot of the capture for the companion; cold start")
			return nil
		}
	}
	man := checkpointstore.Manifest{SourcePodMeta: map[string]string{}}
	if g.GPUShare && !companion {
		man.SourcePodMeta["gpushare"] = "true"
	}
	if ordinal < len(g.Nodes) && g.Nodes[ordinal] != "" {
		man.CapturedOnNodes = []string{g.Nodes[ordinal]}
	}
	if ordinal < len(g.Containers) && g.Containers[ordinal] != "" {
		man.SourcePodMeta[restoreContainerMeta] = g.Containers[ordinal]
	}
	if ordinal < len(g.Bundles) && g.Bundles[ordinal] != "" {
		man.SourcePodMeta[BundleMeta] = g.Bundles[ordinal]
	}
	if ordinal < len(g.ColdEntrypoints) && g.ColdEntrypoints[ordinal] != "" {
		man.SourcePodMeta[ColdEntrypointMeta] = g.ColdEntrypoints[ordinal]
	}
	id := g.Checkpoints[ordinal]
	// A capture of one pod with no companions restores alone: nothing it
	// waits on is a placeholder, so it runs its init containers like a
	// lone placeholder.
	cp, err := m.criuPlaceholderPatches(pod, id, man, len(g.Checkpoints) > 1)
	if err != nil {
		log.WithError(err).Warn("CRIU group restore: cannot prepare the pod; cold start")
		admit(metrics.AdmitCold, "prepare-failed")
		return nil
	}
	cp = append(cp,
		PatchOp{Op: "add", Path: "/metadata/annotations/" + jsonPointerEscape(CRIUGroupAnnotation), Value: key},
		PatchOp{Op: "add", Path: "/metadata/annotations/" + jsonPointerEscape(CRIUGroupOrdinalAnnotation), Value: strconv.Itoa(ordinal)},
		PatchOp{Op: "add", Path: "/metadata/annotations/" + jsonPointerEscape(CRIUGroupSizeAnnotation), Value: strconv.Itoa(size)},
	)
	cp = append(cp, newMetaPatcher(pod).label(CRIUGroupLabel, key)...)
	if companion {
		cp = append(cp, PatchOp{Op: "add", Path: "/metadata/annotations/" + jsonPointerEscape(CRIUGroupCompanionAnnotation), Value: "true"})
		log.WithFields(logrus.Fields{"checkpoint": id, "slot": ordinal, "size": size}).Info("CRIU group restore: pod admitted as its instance's companion placeholder")
		// A companion's download (a frontend's model) seeds from the node's
		// copy as a rank's does.
		cp = append(cp, m.placeholderModelCachePatches(ctx, pod, cp)...)
		return mergePatchPlan(withPIDReserve(pod, cp))
	}
	// The restored processes keep the mounts they were dumped with, so the
	// placeholder gets the model landing the captured pod had; nothing a
	// fresh engine needs to start (it is not one). Its configuration is
	// stamped for the agent's trust check, which binds it to the record.
	vp, err := m.placeholderModelPatches(ctx, pod)
	if err != nil {
		log.WithError(err).Warn("CRIU group restore: the captured pod's model landing is not available; cold start")
		admit(metrics.AdmitCold, "model-unavailable")
		return nil
	}
	// Mutate puts the parts of the cold admission a placeholder keeps
	// ahead of these (admission_plan.go), its admission identity among them.
	cp = append(cp, m.placeholderModelCachePatches(ctx, pod, cp)...)
	log.WithFields(logrus.Fields{"checkpoint": id, "ordinal": ordinal, "size": size}).Info("CRIU group restore: pod admitted as its rank's restore placeholder")
	admit(metrics.AdmitRestore, "")
	return mergePatchPlan(withPIDReserve(pod, append(cp, vp...)))
}

// companionSlot picks the slot a companion placeholder restores: its
// configuration's only one, else one of the identical companions' slots
// that no other placeholder of the instance holds (CRIUCompanionSlot).
func (m *Mutator) companionSlot(ctx context.Context, pod *corev1.Pod, g CRIUGroup, slots []int) (int, error) {
	if len(slots) == 1 {
		return slots[0], nil
	}
	if m.CRIUCompanionSlot == nil {
		return 0, fmt.Errorf("%d identical companions and no slot claims", len(slots))
	}
	return m.CRIUCompanionSlot(ctx, pod, g, slots)
}

// CRIUURI is the configuration a pod's CRIU records are keyed by: its cache
// URI, and the role of a disaggregated worker (rootfsonly.PodRole). The
// cache URI leaves the role out so that prefill and decode share one model
// download, but a checkpoint is of a process: a decode worker restored from
// a prefill worker's would serve as prefill. Unchanged for a pod of no role.
func CRIUURI(uri string, pod *corev1.Pod) string {
	if r := rootfsonly.PodRole(pod); uri != "" && r != "" {
		return uri + "/role=" + r
	}
	return uri
}

// hasCompanion reports a group record that restores companions (members
// without GPUs) with its ranks.
func hasCompanion(g CRIUGroup) bool {
	for _, c := range g.Companion {
		if c {
			return true
		}
	}
	return false
}
