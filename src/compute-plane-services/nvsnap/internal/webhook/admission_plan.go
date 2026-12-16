// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

// Admission parity (docs/design/NAMESPACE-CAPTURE-V2.md, "Admission
// parity"). Mutate computes a pod's cold admission once, as the parts
// below, and every path that admits the pod builds on it: a cold path takes
// every part, a restore placeholder takes every part but the ones it
// replaces (placeholderReplaces), and adds its own patches after them. A
// part added to the plan reaches every path; leaving it out of a path
// takes an entry, with its reason, in the path's table.

// planPart is one part of a pod's cold admission.
type planPart int

const (
	// partIdentity: what the pod's containers read of their admission
	// (admissionIdentityPatches).
	partIdentity planPart = iota
	// partGPUShare: the gpushare library, the pod's own chunk store and
	// their env (gpusharePatches).
	partGPUShare
	// partCaptureHold: the v1 capture hold's readiness gate.
	partCaptureHold
	// partNamespace: namespace capture v2's fingerprint stamp, edge gate
	// and worker hold (nsAdmission.patches).
	partNamespace
	// partLivenessBudget: liveness probes widened to outlast a capture.
	partLivenessBudget
	// partCompanionTools: the node bundle in every container of a pod
	// without GPUs.
	partCompanionTools
	// partCRIUIdentity: the configuration, rank and group size a CRIU
	// capture keys on.
	partCRIUIdentity
	// partModelCache: the model download seeded from the node's copy.
	partModelCache
	// partCacheDir: the cachedir capture plumbing.
	partCacheDir
	numPlanParts
)

var planPartNames = [numPlanParts]string{"identity", "gpushare", "capture-hold", "namespace", "liveness-budget",
	"companion-tools", "criu-identity", "model-cache", "cachedir"}

func (p planPart) String() string { return planPartNames[p] }

// placeholderReplaces are the parts a restore placeholder (v1 single, v1
// group, namespace capture v2) does without, and why. It takes every other.
var placeholderReplaces = map[planPart]string{
	partGPUShare: "the placeholder mounts the checkpoint's chunk store, read-only, and the library version the checkpoint " +
		"recorded (criuPlaceholderPatches); the restored process keeps the gpushare env it was captured with, and one " +
		"started cold in place runs without the library rather than write into the checkpoint's store",
	partCaptureHold: "a placeholder is gated on its restore (nvsnap.io/restored); a restored member is not captured again",
	partNamespace:   "a v2 placeholder carries its own fingerprint stamp and restore gate (nsPlaceholder), and is not held",
	partCompanionTools: "the placeholder mounts the bundle version the checkpoint recorded under the same volume, into " +
		"the containers the cold admission mounts it into (criuPlaceholderPatches)",
	partModelCache: "the placeholder runs only the inits that fill a volume a container reads, its download seeded as " +
		"placeholderModelCachePatches decides",
	partCacheDir: "the cachedir capture plumbing is for a pod to be captured; a placeholder is restored",
	partCRIUIdentity: "the cache rank stamps (cache-ordinal, cache-group-size) describe a pod to be captured; a " +
		"placeholder carries its group's annotations instead, and the agent reads its ranks from the record " +
		"(a lone rank's size 1 would make it ignore a sibling instance's worker); it gets cache-uri, which the " +
		"restore's trust check reads, from its own patches",
}

// sourceReplaces are the parts a pod whose model comes from somewhere else
// than its own download does without: a model volume, an election, or a
// rootfs or cachedir restore.
var sourceReplaces = map[planPart]string{
	partModelCache: "the model comes from the model volume, the elected leader or the restored capture, not the download",
	partCacheDir:   "the cachedir capture plumbing is for a pod captured into the cachedir; this pod restores or shares one",
}

// coldStartReplaces are the parts a pod stamped with restore-from that
// starts cold does without.
var coldStartReplaces = map[planPart]string{
	partCacheDir: "the cachedir capture plumbing is for an unstamped pod; a stamped one restores from its stamp",
}

// admissionPlan is a pod's cold admission. Each part is built the first
// time a path asks for it, so a path that replaces a part does not run its
// lookups.
type admissionPlan struct {
	build [numPlanParts]func() []PatchOp
	done  [numPlanParts]bool
	ops   [numPlanParts][]PatchOp
}

func (p *admissionPlan) part(part planPart) []PatchOp {
	if !p.done[part] {
		p.done[part] = true
		if b := p.build[part]; b != nil {
			p.ops[part] = b()
		}
	}
	return p.ops[part]
}

// except returns the plan's patches in part order, without the parts in
// replaced.
func (p *admissionPlan) except(replaced map[planPart]string) []PatchOp {
	var out []PatchOp
	for part := planPart(0); part < numPlanParts; part++ {
		if _, ok := replaced[part]; !ok {
			out = append(out, p.part(part)...)
		}
	}
	return out
}

// cold returns every part.
func (p *admissionPlan) cold() []PatchOp { return p.except(nil) }

// placeholder returns the parts a restore placeholder takes, before its
// own patches (placeholderReplaces).
func (p *admissionPlan) placeholder() []PatchOp { return p.except(placeholderReplaces) }
