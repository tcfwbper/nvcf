// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

// Admission under namespace capture v2 (docs/design/NAMESPACE-CAPTURE-V2.md).
// Every member of a function namespace is stamped with the fingerprint of
// its spec as submitted. With a usable capture of the namespace's function
// version, the restore session (nscapture.Sessions.Admit) decides each
// member: the placeholder of a slot, or cold. Without one, only the edge
// pods are held out of service until the capture decides (every member
// when the edge is unknown). The same steps for every controller, engine
// and role.

import (
	"context"
	"fmt"
	"strconv"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/election"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// NamespaceCaptureAdmission is what admission needs for namespace capture.
type NamespaceCaptureAdmission struct {
	Config nscapture.Config
	// NamespaceLabels returns a namespace's labels.
	NamespaceLabels func(ctx context.Context, ns string) (map[string]string, error)
	// Record returns the v2 record of the namespace's function version
	// (nscapture.DecodeRecord); ok is false when there is none.
	Record func(ctx context.Context, ns string, nsLabels map[string]string) (rec nscapture.Record, ok bool, err error)
	// Sessions are the namespaces' restore sessions.
	Sessions *nscapture.Sessions
	// Pods and Services list a namespace's pods and Services.
	Pods     func(ctx context.Context, ns string) ([]corev1.Pod, error)
	Services func(ctx context.Context, ns string) ([]corev1.Service, error)
	// Now is the clock of the worker hold's deadline; nil is time.Now.
	Now func() time.Time
	// DriverGate is why the cluster's GPU drivers keep CRIU from serving,
	// "" when they do not (the agent's driverGate): no pod is held or
	// restored. nil never gates.
	DriverGate func(ctx context.Context) string
	// HoldGate is why no pod may be held for its capture though CRIU
	// serves, "" when one may: the drivers are not all known (the
	// agent's driverHoldable). Checked only after the restore decision.
	// A restore is checked on its own node. nil never gates.
	HoldGate func(ctx context.Context) string
}

// nsAdmission is namespace capture's decision for one pod.
type nsAdmission struct {
	// owned: the pod is namespace capture's; the v1 capture hold and
	// group restore do not act on it.
	owned bool
	// placeholder, when set, are the patches that admit the pod as its
	// slot's restore placeholder: the whole admission.
	placeholder []PatchOp
	// patches go with the pod's other admission patches when it is no
	// placeholder: the fingerprint stamp, and the readiness gate on an
	// edge pod.
	patches []PatchOp
	// cold selects the compile cache for a GPU pod starting cold
	// after a record lookup or an incomplete driver report.
	cold bool
	// driverFallback preserves a confirmed driver refusal even if
	// another admission refreshes the driver view during this one.
	driverFallback bool
}

// nsCaptureAdmission decides pod, as submitted, under namespace capture.
func (m *Mutator) nsCaptureAdmission(ctx context.Context, pod *corev1.Pod) nsAdmission {
	n := m.NamespaceCapture
	if n == nil || pod.Namespace == "" || n.NamespaceLabels == nil {
		return nsAdmission{}
	}
	log := m.logger().WithField("pod", election.PodIdentity(pod))
	labels, err := n.NamespaceLabels(ctx, pod.Namespace)
	if err != nil {
		// Nothing decided: not held (no agent would release it) and not
		// restored, by either version.
		log.WithError(err).Warn("namespace capture: cannot read the namespace's labels; the pod is admitted plainly")
		return nsAdmission{owned: true}
	}
	if _, ok := n.Config.Scope(labels); !ok {
		return nsAdmission{}
	}
	mp := newMetaPatcher(pod)
	if n.DriverGate != nil {
		if why := n.DriverGate(ctx); why != "" {
			// No capture runs and none restores under these drivers, so
			// nothing would ever decide a hold: no pod is held. A GPU pod
			// starts from the cachedir (FallbackDriver, criuFallback).
			log.WithField("driver", why).Debug("namespace capture: the cluster's drivers keep CRIU from serving; the pod is not held")
			if n.Config.Exclude.Excluded(pod) {
				return nsAdmission{owned: true}
			}
			return nsAdmission{owned: true, driverFallback: true, patches: mp.annotation(nscapture.FingerprintAnnotation, nscapture.Fingerprint(&pod.Spec, pod.Namespace))}
		}
	}
	if n.Config.Exclude.Excluded(pod) {
		// Not captured; but a platform worker pod (a Helm function's
		// utils) routes the namespace, and is held as any worker.
		if _, worker := n.Config.Exclude.WorkerContainer(pod); !worker {
			return nsAdmission{owned: true}
		}
		rec, found, err := m.nsRecord(ctx, pod, labels)
		if err != nil || found || n.holdGated(ctx, log) {
			return nsAdmission{owned: true}
		}
		return nsAdmission{owned: true, patches: nsHeldFor(mp, rec, m.nsWorkerHold(pod, mp))}
	}
	stamp := mp.annotation(nscapture.FingerprintAnnotation, nscapture.Fingerprint(&pod.Spec, pod.Namespace))
	rec, found, err := m.nsRecord(ctx, pod, labels)
	if err != nil {
		log.WithError(err).Warn("namespace capture: cannot read the namespace's capture; the pod starts cold")
		return nsAdmission{owned: true, patches: stamp}
	}
	if found {
		if ph := m.nsPlaceholder(ctx, pod, rec, log); ph != nil {
			return nsAdmission{owned: true, placeholder: append(ph, stamp...)}
		}
		// A capture exists: it is not captured again, so nothing is held.
		// The pod starts cold; a GPU pod gets the cachedir (criuFallback).
		return nsAdmission{owned: true, patches: stamp, cold: true}
	}
	if n.holdGated(ctx, log) {
		// An incomplete report alone cannot justify dropping gpushare
		// or moving an offline model into a new, empty cache.
		return nsAdmission{owned: true, patches: stamp, cold: true}
	}
	holds := append(m.nsEdgeGate(ctx, pod, log), m.nsWorkerHold(pod, mp)...)
	return nsAdmission{owned: true, patches: append(stamp, nsHeldFor(mp, rec, holds)...)}
}

// holdGated reports that HoldGate keeps a pod with no usable record from
// being held: a node the drivers' view misses may never capture it, and
// would hold it to the hold limit. It starts cold, unheld.
func (n *NamespaceCaptureAdmission) holdGated(ctx context.Context, log *logrus.Entry) bool {
	if n.HoldGate == nil {
		return false
	}
	why := n.HoldGate(ctx)
	if why != "" {
		log.WithField("driver", why).Debug("namespace capture: the drivers are not all known; the pod starts cold, unheld")
	}
	return why != ""
}

// nsHeldFor is holds, the patches that hold a pod admitted with no usable
// record rec, and, when they hold it because the record is due its rule
// recapture (rec.HeldForRule), the stamp that says so
// (nscapture.HeldForRuleAnnotation): only a refusal of a namespace stamped
// so counts toward spending that recapture. A pod not held is not
// stamped.
func nsHeldFor(mp *metaPatcher, rec nscapture.Record, holds []PatchOp) []PatchOp {
	if len(holds) == 0 || rec.HeldForRule == "" {
		return holds
	}
	return append(holds, mp.annotation(nscapture.HeldForRuleAnnotation, rec.HeldForRule)...)
}

// nsWorkerHold holds pod's NVCF worker container, if it has one, from
// admission until the namespace is decided (nscapture.HoldAnnotation): the
// deadline, admission plus HoldInitial, and as volumes mounted into the
// worker container only, without subPath so the kubelet updates them, the
// deadline file and a directory for the worker's state. Placeholders and
// pods of a namespace with a usable capture never get here.
func (m *Mutator) nsWorkerHold(pod *corev1.Pod, mp *metaPatcher) []PatchOp {
	n := m.NamespaceCapture
	name, ok := n.Config.Exclude.WorkerContainer(pod)
	if !ok {
		return nil
	}
	now := time.Now
	if n.Now != nil {
		now = n.Now
	}
	patches := mp.annotation(nscapture.HoldAnnotation, nscapture.FormatHold(now().Add(nscapture.HoldInitial)))
	patches = append(patches, addVolumes(pod, []corev1.Volume{
		{Name: nscapture.HoldVolume, VolumeSource: corev1.VolumeSource{DownwardAPI: &corev1.DownwardAPIVolumeSource{
			Items: []corev1.DownwardAPIVolumeFile{{Path: nscapture.HoldFile,
				FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.annotations['" + nscapture.HoldAnnotation + "']"}}}}}},
		{Name: nscapture.WorkerStateVolume, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}},
	})...)
	for i := range pod.Spec.Containers {
		if pod.Spec.Containers[i].Name == name {
			patches = append(patches, addContainerMounts(i, &pod.Spec.Containers[i], []corev1.VolumeMount{
				{Name: nscapture.HoldVolume, MountPath: nscapture.HoldDir, ReadOnly: true},
				{Name: nscapture.WorkerStateVolume, MountPath: nscapture.WorkerStateDir},
			})...)
		}
	}
	return patches
}

// nsRecord returns the capture of pod's function version, ok false when
// there is none in a usable state (a failed or running capture: the
// namespace may be captured again). A structural refusal that still holds
// (Record.Refused) is found: the namespace is not captured again.
func (m *Mutator) nsRecord(ctx context.Context, pod *corev1.Pod, labels map[string]string) (nscapture.Record, bool, error) {
	n := m.NamespaceCapture
	if n.Record == nil {
		return nscapture.Record{}, false, nil
	}
	rec, ok, err := n.Record(ctx, pod.Namespace, labels)
	if err != nil {
		return nscapture.Record{}, false, err
	}
	if !ok {
		// Why it is held, when for the record's rule recapture.
		return nscapture.Record{HeldForRule: rec.HeldForRule}, false, nil
	}
	switch {
	case rec.Refused != "":
		// A structural refusal that holds for the configuration: found,
		// so nothing is held for a capture that would be skipped, and its
		// pods start cold (nscapture.Record.Restorable).
		return rec, true, nil
	case rec.State == nscapture.StateComplete, rec.State == nscapture.StateVerifying:
		return rec, true, nil
	}
	return nscapture.Record{}, false, nil
}

// nsEdgeGate holds an edge pod out of service until the capture decides:
// a pod of the Service the NVCF worker health-checks, or the worker's own
// pod when it names none (nscapture.Config.IsEdge), or any member when
// the edge is not known yet.
func (m *Mutator) nsEdgeGate(ctx context.Context, pod *corev1.Pod, log *logrus.Entry) []PatchOp {
	n := m.NamespaceCapture
	if capturehold.HasGate(pod) {
		return nil
	}
	var svcs []corev1.Service
	if n.Services != nil {
		var err error
		if svcs, err = n.Services(ctx, pod.Namespace); err != nil {
			log.WithError(err).Warn("namespace capture: cannot list the namespace's Services; the pod is held as if at the edge")
		}
	}
	var pods []corev1.Pod
	if n.Pods != nil {
		var err error
		if pods, err = n.Pods(ctx, pod.Namespace); err != nil {
			log.WithError(err).Warn("namespace capture: cannot list the namespace's pods; the pod is held as if at the edge")
			pods = nil
		}
	}
	if edge, known := n.Config.IsEdge(pod, pods, svcs); known && !edge {
		return nil
	}
	gate := corev1.PodReadinessGate{ConditionType: capturehold.Condition}
	if len(pod.Spec.ReadinessGates) == 0 {
		return []PatchOp{{Op: "add", Path: "/spec/readinessGates", Value: []corev1.PodReadinessGate{gate}}}
	}
	return []PatchOp{{Op: "add", Path: "/spec/readinessGates/-", Value: gate}}
}

// nsPlaceholder admits pod as the placeholder of a slot of rec through
// its namespace's restore session, or returns nil for a cold start.
func (m *Mutator) nsPlaceholder(ctx context.Context, pod *corev1.Pod, rec nscapture.Record, log *logrus.Entry) []PatchOp {
	n := m.NamespaceCapture
	log = log.WithField("record", rec.Key)
	// As a restore into this namespace reads it: into another than the
	// captured one, the members that depend on theirs start cold
	// (nscapture.Record.For), as left-out members do.
	rec, ok, why := rec.For(pod.Namespace)
	if !ok {
		log.WithField("reason", why).Info("namespace capture: the capture does not restore here; cold start")
		return nil
	}
	if m.CRIURestoreBlocked != nil {
		for _, id := range rec.Checkpoints {
			if m.CRIURestoreBlocked(ctx, id) {
				log.WithField("checkpoint", id).Warn("namespace capture: a checkpoint of the capture failed to restore before; cold start")
				return nil
			}
		}
	}
	if n.Sessions == nil || n.Pods == nil {
		return nil
	}
	live, err := n.Pods(ctx, pod.Namespace)
	if err != nil {
		log.WithError(err).Warn("namespace capture: cannot list the namespace's pods; cold start")
		return nil
	}
	a, err := n.Sessions.Admit(ctx, pod, rec, live)
	if err != nil || !a.Restore {
		log.WithError(err).WithField("reason", a.Reason).Info("namespace capture: cold start")
		return nil
	}
	cp, err := m.nsPlaceholderPatches(ctx, pod, rec, a.Slot, a.Session)
	if err != nil {
		// The slot is claimed and will not be restored: the session ends
		// cold, once, rather than wait for it.
		why := fmt.Sprintf("pod %s: cannot prepare the placeholder of slot %d: %v", election.PodIdentity(pod), a.Slot, err)
		if _, ferr := n.Sessions.FlipColdIn(ctx, pod.Namespace, a.Session, why); ferr != nil {
			log.WithError(ferr).Warn("namespace capture: cannot mark the restore session cold")
		}
		log.WithError(err).Warn("namespace capture: cannot prepare the placeholder; cold start")
		return nil
	}
	log.WithFields(logrus.Fields{"slot": a.Slot, "checkpoint": rec.Checkpoints[a.Slot]}).Info("namespace capture: pod admitted as its slot's restore placeholder")
	return cp
}

// nsPlaceholderPatches are the patches of the placeholder of slot i,
// claimed in session (nscapture.SessionID): the v1 placeholder, annotated
// with its record, session and slot, skipping
// the setup that fills only the capture's unused volumes; a GPU member
// also gets the model landing and process configuration its captured pod
// had.
func (m *Mutator) nsPlaceholderPatches(ctx context.Context, pod *corev1.Pod, rec nscapture.Record, i int, session string) ([]PatchOp, error) {
	gpu := i < len(rec.GPU) && rec.GPU[i]
	man := checkpointstore.Manifest{SourcePodMeta: map[string]string{}}
	if rec.GPUShare && gpu {
		man.SourcePodMeta["gpushare"] = "true"
	}
	if i < len(rec.Nodes) && rec.Nodes[i] != "" {
		man.CapturedOnNodes = []string{rec.Nodes[i]}
	}
	if i < len(rec.Containers) && rec.Containers[i] != "" {
		man.SourcePodMeta[restoreContainerMeta] = rec.Containers[i]
	}
	if i < len(rec.Bundles) && rec.Bundles[i] != "" {
		man.SourcePodMeta[BundleMeta] = rec.Bundles[i]
	}
	// The placeholder runs every init that writes a volume a container
	// reads (placeholderInitPatches); no volume is taken for unused. A
	// dump shows only the files open at that instant; a worker that loaded
	// its model and closed the files reads the volume again later (a
	// lazily loaded adapter), and would find it empty.
	cp, err := m.criuPlaceholderPatches(pod, rec.Checkpoints[i], man, len(rec.Checkpoints) > 1)
	if err != nil {
		return nil, err
	}
	cp = append(cp,
		PatchOp{Op: "add", Path: "/metadata/annotations/" + jsonPointerEscape(CRIUGroupAnnotation), Value: rec.Key},
		PatchOp{Op: "add", Path: "/metadata/annotations/" + jsonPointerEscape(nscapture.SessionAnnotation), Value: rec.Key},
		PatchOp{Op: "add", Path: "/metadata/annotations/" + jsonPointerEscape(nscapture.SlotAnnotation), Value: strconv.Itoa(i)},
		PatchOp{Op: "add", Path: "/metadata/annotations/" + jsonPointerEscape(nscapture.SessionIDAnnotation), Value: session},
	)
	cp = append(cp, newMetaPatcher(pod).label(CRIUGroupLabel, rec.Key)...)
	if !gpu {
		// A member without GPUs (a frontend) that downloads the model
		// seeds it from the node's copy as a GPU member does.
		cp = append(cp, m.placeholderModelCachePatches(ctx, pod, cp)...)
		return mergePatchPlan(withPIDReserve(pod, cp)), nil
	}
	vp, err := m.placeholderModelPatches(ctx, pod)
	if err != nil {
		return nil, fmt.Errorf("the captured pod's model landing is not available: %w", err)
	}
	// Mutate puts the parts of the cold admission a placeholder keeps
	// ahead of these (admission_plan.go), its admission identity among them.
	cp = append(cp, m.placeholderModelCachePatches(ctx, pod, cp)...)
	return mergePatchPlan(withPIDReserve(pod, append(cp, vp...))), nil
}
