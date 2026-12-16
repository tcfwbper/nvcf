// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strings"
)

// Class says whether a refusal holds for the configuration or only for
// this pod set.
type Class string

const (
	// Transient: this pod set or moment; the next pod set retries.
	Transient Class = "transient"
	// Structural: the configuration (with this bundle and these shim
	// flags) cannot be captured; recorded, not retried until one of those
	// changes (StickyKey).
	Structural Class = "structural"
)

// Refusal reasons. Each is a reason a capture attempt does not start, or
// stops before the dump; the namespace serves cold either way.
const (
	ReasonNoController  = "no-controller"
	ReasonNoFingerprint = "no-fingerprint"
	ReasonNoScale       = "no-scale"
	ReasonMemberChanged = "member-changed"
	ReasonEdgeNotHeld   = "edge-not-held"
	ReasonEdgeDepends   = "edge-dependency"
	ReasonTransport     = "transport"
	ReasonPreflight     = "preflight"
	ReasonNotWarm       = "not-warm"
	ReasonCaptureFailed = "capture-failed"
	// ReasonAgentsUnsettled: the members' node agents are not settled (a
	// rollout in progress, one terminating, not Ready or missing).
	ReasonAgentsUnsettled = "agents-unsettled"
	// ReasonRecordBusy: another capture of the same function version is
	// writing the record.
	ReasonRecordBusy = "record-busy"
	// ReasonOrderedStart: a controller of the members creates a pod only
	// once another is Ready (StartsInOrder): a restore would wait for a
	// placeholder never created. Refused before anything stops.
	ReasonOrderedStart = "ordered-start"
	// ReasonMemberSettling: a member that restarted, can hold no GPU and
	// is not the edge may be crash-looping (read between two back-offs),
	// or whether a member reaches it could not be read: waited on
	// (Capturer, settling); past the bound, not-warm.
	ReasonMemberSettling = "member-settling"
	// ReasonNoRegistration: a GPU member registers through Kubernetes,
	// and its registration can never be kept for a restore to write
	// again (CaptureEngine.Registrations): any restore of it would be
	// unroutable.
	ReasonNoRegistration = "no-registration"
	// ReasonHoldExpired: a held namespace was never decided (its leader's
	// agent gone, a driver gate or a plan that keeps waiting) and its hold
	// expired. Not an attempt's: the agent releasing the hold counts it
	// toward a due rule recapture (SpendRuleRecapture).
	ReasonHoldExpired = "hold-expired"
	// ReasonQuiesceRefused: the shim refused a GPU member's quiesce by
	// name for what the workload's code holds (UCX used by a library it
	// cannot release, NCCL GIN, net-plugin RDMA, CUDA IPC of memory it did
	// not allocate): the same image and configuration refuse again on
	// every instance. Decided at the quiesce vote, every process resumed,
	// nothing frozen; the engine's Checkpoint returns it, and only for a
	// checkpoint that did not stop the members.
	ReasonQuiesceRefused = "quiesce-refused"
)

var reasonClass = map[string]Class{
	ReasonNoController:  Structural,
	ReasonNoScale:       Structural,
	ReasonTransport:     Structural,
	ReasonNoFingerprint: Transient,
	ReasonMemberChanged: Transient,
	ReasonEdgeNotHeld:   Transient,
	ReasonEdgeDepends:   Transient,
	ReasonPreflight:     Transient,
	ReasonNotWarm:       Transient,
	ReasonCaptureFailed: Transient,

	ReasonAgentsUnsettled: Transient,
	ReasonRecordBusy:      Transient,
	ReasonOrderedStart:    Structural,
	ReasonMemberSettling:  Transient,
	ReasonNoRegistration:  Structural,
	ReasonHoldExpired:     Transient,
	ReasonQuiesceRefused:  Structural,
}

// waits are the transient reasons that clear on their own while the
// namespace stays held: an agent rollout ends, a member still coming up
// starts, a controller reaches its replicas, another capture finishes
// writing the record. Refused for one of them, the namespace is not
// released: it stays held and is decided again, up to Config.TransientWait
// (Capturer.refuseOrWait). Every other refusal is final at once: the
// namespace is released and serves cold.
var waits = map[string]bool{
	ReasonAgentsUnsettled: true,
	ReasonMemberChanged:   true,
	ReasonEdgeDepends:     true,
	ReasonRecordBusy:      true,
	ReasonMemberSettling:  true,
}

// Waits reports whether a refusal for reason is waited out (waits).
func Waits(reason string) bool { return waits[reason] }

// ClassOf is the class of a reason; an unknown reason is transient (it
// does not shut the configuration out for good).
func ClassOf(reason string) Class {
	if c, ok := reasonClass[reason]; ok {
		return c
	}
	return Transient
}

// Refusal is why a namespace is not captured.
type Refusal struct {
	Reason string
	Detail string
}

// Class is the refusal's class.
func (r *Refusal) Class() Class { return ClassOf(r.Reason) }

func (r *Refusal) Error() string {
	if r.Detail == "" {
		return r.Reason
	}
	return r.Reason + ": " + r.Detail
}

func refuse(reason, format string, args ...any) *Refusal {
	return &Refusal{Reason: reason, Detail: fmt.Sprintf(format, args...)}
}

// StickyKey keys a structural refusal: the configuration (record key),
// the node bundle version, and the shim flags it was found under. A
// change of any of them retries (rev 9, R7-7).
func StickyKey(recordKey, bundle string, shimFlags map[string]string) string {
	flags := make([]string, 0, len(shimFlags))
	for k, v := range shimFlags {
		flags = append(flags, k+"="+v)
	}
	sort.Strings(flags)
	sum := sha256.Sum256([]byte(recordKey + "\x00" + bundle + "\x00" + strings.Join(flags, ",")))
	return hex.EncodeToString(sum[:8])
}
