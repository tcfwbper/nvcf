// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"encoding/json"
	"time"

	corev1 "k8s.io/api/core/v1"
)

// The worker hold (design rev 11 §2a). The NVCF worker pulls invocations
// for its instance only after its inference is ready; a worker that
// supports the hold also waits while the deadline in HoldAnnotation is in
// the future, reports NotReady meanwhile, and writes its state to
// WorkerStateDir/WorkerStateFile. nvsnap captures a namespace at first
// warm, so a held worker has never pulled: there is nothing to drain.
const (
	// HoldAnnotation is the hold deadline, RFC3339 UTC, on every pod with
	// a worker container of a namespace that may still be captured. A
	// missing, malformed or past deadline is no hold.
	HoldAnnotation = "nvsnap.io/hold-invocations"
	// HoldVolume, a downward API volume of HoldAnnotation, is mounted at
	// HoldDir (no subPath, so the kubelet updates the file) as HoldFile.
	HoldVolume = "nvsnap-hold"
	// HeldForRuleAnnotation is the RecordRule a pod was held for, set by
	// admission with the hold (the capture readiness gate, the worker
	// hold) when it holds the pod because its record is due its rule
	// recapture (Record.HeldForRule), and never otherwise: a refusal of
	// its namespace counts toward spending that recapture
	// (SpendRuleRecapture).
	HeldForRuleAnnotation = "nvsnap.io/held-for-rule"
	HoldDir               = "/var/run/nvsnap/hold"
	HoldFile              = "hold-invocations"
	// WorkerStateVolume, an emptyDir, is mounted at WorkerStateDir: the
	// worker writes WorkerStateFile there, the agent reads it.
	WorkerStateVolume = "nvsnap-worker"
	WorkerStateDir    = "/var/run/nvsnap/worker"
	WorkerStateFile   = "state"

	// HoldInitial is the deadline admission sets; the agent renews it to
	// HoldLease ahead every HoldRenewEvery while the namespace may still
	// be captured, so a dead agent's hold ends within HoldLease.
	HoldInitial    = 10 * time.Minute
	HoldLease      = 5 * time.Minute
	HoldRenewEvery = time.Minute
	// WorkerAckWait is how long after its inference is ready a worker
	// has to report itself held before the namespace falls back to the
	// edge hold.
	WorkerAckWait = 60 * time.Second
	// HoldLimit bounds how long after its first pod was created a
	// namespace is held while it comes up or is captured: a cold start
	// (model download and load, up to ~45 min observed) plus the 60 min
	// capture timeout, with a margin. Past it the hold is no longer
	// renewed, and a namespace still coming up is decided.
	HoldLimit = 2 * time.Hour
)

// HoldDeadline returns pod's hold deadline; ok is false when it has none
// or it does not parse.
func HoldDeadline(p *corev1.Pod) (time.Time, bool) {
	v, ok := p.Annotations[HoldAnnotation]
	if !ok {
		return time.Time{}, false
	}
	t, err := time.Parse(time.RFC3339, v)
	return t, err == nil
}

// FormatHold is a deadline as HoldAnnotation carries it.
func FormatHold(t time.Time) string { return t.UTC().Format(time.RFC3339) }

// WorkerState is what a worker writes to WorkerStateFile.
type WorkerState struct {
	Held  bool      `json:"held"`
	Since time.Time `json:"since"`
}

// ParseWorkerState reads a worker state file's content.
func ParseWorkerState(b []byte) (WorkerState, error) {
	var s WorkerState
	err := json.Unmarshal(b, &s)
	return s, err
}

// HoldModes: how an attempt kept traffic away from the namespace.
const (
	// HoldModeWorker: every worker reported itself held.
	HoldModeWorker = "worker"
	// HoldModeEdge: the fallback, the edge readiness hold plus the
	// edge-not-held check.
	HoldModeEdge = "edge"
)
