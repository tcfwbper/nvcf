// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package metrics

import (
	"strconv"
	"strings"
	"time"

	"github.com/prometheus/client_golang/prometheus"
)

// Lifecycle metrics: what captures, restores and admissions did and how
// long they took, kept by the cluster's Prometheus so the history outlives
// the agents. Every label takes a bounded set of values: no namespace, pod,
// function or checkpoint (those are in the summary log lines).

// Capture and restore methods.
const (
	MethodCRIU     = "criu"
	MethodCachedir = "cachedir"
	MethodCold     = "cold"
)

// Capture outcomes.
const (
	CaptureCaptured       = "captured"        // dumped; its restore verifies it
	CaptureVerified       = "verified"        // its restored pods served
	CaptureUnverified     = "unverified"      // its restored pods never served
	CaptureFailed         = "failed"          // the capture itself failed
	CaptureRefused        = "refused"         // the preflight refused the configuration
	CaptureGPUShareFailed = "gpushare-failed" // the pod never started under the library
	CaptureAbandoned      = "abandoned"       // its namespace went before a restore of it served
)

// Restore outcomes.
const (
	RestoreRestored = "restored"
	RestoreFailed   = "failed"  // ran and failed
	RestoreNotRun   = "not-run" // could not run (fetch, placeholders); tried again
	RestoreRefused  = "refused" // the pod may not restore what it names
	// RestoreGPUFault ran and failed on a GPU the probe found faulty: not
	// counted against the capture.
	RestoreGPUFault = "gpu-fault"
)

// Teardown outcomes.
const (
	TeardownReleased = "released" // every rank of the restore exited; the pod went
	TeardownDeadline = "deadline" // the grace period ran out first; the pod was killed
)

// GPU probe results: the probe of a GPU a failed pod was given.
const (
	ProbeHealthy = "healthy"
	ProbeFaulty  = "faulty"
	ProbeUnknown = "unknown" // the probe could not tell; the failure counts
)

// Admission decisions. AdmitMissed is counted by the agents, not the
// webhook: a pod of an instance that the webhook never mutated (it failed
// open, or the pod opts out).
const (
	AdmitRestore  = "restore"
	AdmitFallback = "fallback"
	AdmitCold     = "cold"
	AdmitMissed   = "missed"
)

// FallbackNSCold is the reason of a fallback admission (AdmitFallback) of
// a GPU pod that namespace capture admitted cold although its function
// version has a record: it gets the cachedir.
const FallbackNSCold = "ns-cold"

var (
	secondsBuckets = []float64{1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240, 300, 450, 600, 900, 1200, 1800, 2700, 3600}
	bytesBuckets   = []float64{1e6, 1e7, 1e8, 1e9, 5e9, 1e10, 2.5e10, 5e10, 1e11, 2.5e11, 5e11, 1e12, 2e12}

	// CaptureOutcomes counts captures by method and outcome; reason is the
	// class of a failure or refusal ("" otherwise).
	CaptureOutcomes = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "capture_outcomes_total",
		Help:      "Captures by method, outcome and failure reason, GPU product and instance size.",
	}, []string{"method", "outcome", "reason", "gpu", "ranks"})

	// CapturePhaseSeconds is the time a capture spent in a phase: per rank
	// "dump" (freeze, CRIU, GPU state, snapshot), "snapshot" (replay mounts
	// and rootfs diff, the tree stopped) and "rank" (all of it); per instance "group" (the driver's dump of every
	// member) and "verify" (capture start to its restored pods serving).
	CapturePhaseSeconds = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Namespace: namespace,
		Name:      "capture_phase_seconds",
		Help:      "Time a capture spent in each phase.",
		Buckets:   secondsBuckets,
	}, []string{"method", "phase", "gpu", "ranks"})

	// CaptureBytes is the size of a rank's capture by part: "gpu" (GPU
	// state), "memory" (process images), "rootfs" (rootfs diff), "cachedir".
	CaptureBytes = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Namespace: namespace,
		Name:      "capture_bytes",
		Help:      "Size of a rank's capture by part.",
		Buckets:   bytesBuckets,
	}, []string{"method", "part", "gpu"})

	// RestoreOutcomes counts restores by method and outcome.
	RestoreOutcomes = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "restore_outcomes_total",
		Help:      "Restores by method, outcome and failure reason, GPU product and instance size.",
	}, []string{"method", "outcome", "reason", "gpu", "ranks"})

	// RestorePhaseSeconds is the time a restore spent in a phase: per rank
	// "criu", "gpu" (GPU state reload and resume), "clock_wait" (the part of
	// "gpu" spent waiting for the restored clocks to reach the dump) and
	// "rank" (the node's whole restore); per instance
	// "group" (placeholders running to every rank restored) and "ready"
	// (restored to the pod Ready).
	RestorePhaseSeconds = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Namespace: namespace,
		Name:      "restore_phase_seconds",
		Help:      "Time a restore spent in each phase.",
		Buckets:   secondsBuckets,
	}, []string{"method", "phase", "gpu", "ranks"})

	// RestoreFetches counts checkpoint fetches to a node by where the bytes
	// came from ("rails", "peer", "fsstore", "volume"). A checkpoint already
	// on the node is no fetch.
	RestoreFetches = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "restore_fetches_total",
		Help:      "Checkpoint fetches to a node by source and result.",
	}, []string{"source", "result"})

	// RestoreFetchSeconds is the time a successful fetch took, by source.
	RestoreFetchSeconds = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Namespace: namespace,
		Name:      "restore_fetch_seconds",
		Help:      "Time a checkpoint fetch to a node took, by source.",
		Buckets:   secondsBuckets,
	}, []string{"source"})

	// PodReadySeconds is a GPU pod's time from creation to Ready, by how
	// it started: restored (criu), seeded from a cachedir capture
	// (cachedir), or cold. Cold pods are the baseline the others save on.
	PodReadySeconds = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Namespace: namespace,
		Name:      "pod_ready_seconds",
		Help:      "GPU pod time from creation to Ready, by how it started.",
		Buckets:   secondsBuckets,
	}, []string{"method", "gpu", "ranks"})

	// Admissions counts the webhook's decision for a GPU pod of a captured
	// configuration: restore, fall back to the cachedir, or start cold, and
	// why.
	Admissions = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "admissions_total",
		Help:      "Webhook decisions for GPU pods of captured configurations, and why.",
	}, []string{"decision", "reason"})

	// PatchesDropped counts the webhook patches its own check of the
	// patched pod refused (webhook.Mutate): the pod was admitted as it
	// came, without the restore or the cachedir decoration it would have
	// had. reason: "invalid-pod" (the patched pod breaks the API server's
	// volume and mount rules) or "unappliable" (the patch does not apply).
	PatchesDropped = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "webhook_patches_dropped_total",
		Help:      "Webhook patches dropped by the check of the patched pod; the pod was admitted unchanged.",
	}, []string{"reason"})

	// WebhookRequests counts the admission requests this agent's webhook
	// answered, by HTTP status, and WebhookSeconds their time. Against the
	// API server's own count of its calls, a gap is calls that never
	// reached an agent.
	WebhookRequests = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "webhook_requests_total",
		Help:      "Admission requests this agent's webhook answered, by HTTP status.",
	}, []string{"code"})

	// WebhookSeconds is the time this agent's webhook took to answer.
	WebhookSeconds = prometheus.NewHistogram(prometheus.HistogramOpts{
		Namespace: namespace,
		Name:      "webhook_request_seconds",
		Help:      "Time this agent's webhook took to answer an admission request.",
		Buckets:   []float64{0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10},
	})

	// GPUProbes counts the probes of the GPUs a failed pod was given, by
	// result and, for a faulty GPU, the driver's error (a fixed set of
	// names). A faulty GPU's failure is not counted against nvsnap.
	GPUProbes = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "gpu_probes_total",
		Help:      "Probes of the GPUs of a pod that failed, by GPU product, result and CUDA error.",
	}, []string{"gpu", "result", "error"})

	// PodStartSeconds is a GPU pod's time from being scheduled, its GPUs
	// given to it, to Ready, by how it started: the scale-up time. Unlike
	// PodReadySeconds it leaves out the time the pod waited for GPUs (a
	// restored instance's pods wait for the instance it replaces to go).
	PodStartSeconds = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Namespace: namespace,
		Name:      "pod_start_seconds",
		Help:      "GPU pod time from scheduled to Ready (scale-up), by how it started.",
		Buckets:   secondsBuckets,
	}, []string{"method", "gpu", "ranks"})

	// TeardownOutcomes counts how restored ranks' group teardowns ended:
	// released (every rank of the restore exited, then the pod went) or
	// deadline (the pod's grace period ran out first, so it was killed).
	TeardownOutcomes = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "teardown_outcomes_total",
		Help:      "Group teardowns of restored ranks by outcome: released, or deadline (killed at the end of the grace period).",
	}, []string{"outcome", "gpu", "ranks"})

	// TeardownSeconds is a released rank's time from its delete to every
	// rank of its restore having exited.
	TeardownSeconds = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Namespace: namespace,
		Name:      "teardown_seconds",
		Help:      "Time from a restored rank's delete to every rank of its restore having exited.",
		Buckets:   secondsBuckets,
	}, []string{"gpu", "ranks"})

	// CaptureRecords is the number of capture records (the cached
	// captures restores use) by state and the agent bundle that made them;
	// an alias of a record is state "alias". Exported by one agent of the
	// cluster (the inventory leader).
	CaptureRecords = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Namespace: namespace,
		Name:      "capture_records",
		Help:      "Capture records by state and the agent bundle that made them (inventory leader only).",
	}, []string{"state", "bundle"})

	// CaptureRecordOldestSeconds is the age of the oldest capture record
	// in each state: a record stuck verifying shows here.
	CaptureRecordOldestSeconds = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Namespace: namespace,
		Name:      "capture_record_oldest_seconds",
		Help:      "Age of the oldest capture record in each state (inventory leader only).",
	}, []string{"state"})

	// CaptureRecordsUnrestored is the number of complete (verified)
	// capture records no restore has used since their verifying restore.
	CaptureRecordsUnrestored = prometheus.NewGauge(prometheus.GaugeOpts{
		Namespace: namespace,
		Name:      "capture_records_unrestored",
		Help:      "Verified capture records not restored since they were verified (inventory leader only).",
	})

	// InventoryLeader is 1 on the agent that exports the capture-record
	// inventory, and InventoryScanTimestamp the time its last scan of the
	// records succeeded.
	InventoryLeader = prometheus.NewGauge(prometheus.GaugeOpts{
		Namespace: namespace,
		Name:      "inventory_leader",
		Help:      "1 on the agent that exports the capture-record inventory.",
	})
	InventoryScanTimestamp = prometheus.NewGauge(prometheus.GaugeOpts{
		Namespace: namespace,
		Name:      "inventory_scan_timestamp_seconds",
		Help:      "Unix time of the inventory leader's last successful scan of the capture records.",
	})

	// BuildInfo is 1 for the agent bundle this agent serves; join on it to
	// compare releases.
	BuildInfo = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Namespace: namespace,
		Name:      "build_info",
		Help:      "The agent bundle version this agent serves.",
	}, []string{"version"})
)

// lifecycleCollectors are registered with the agent's.
// Node-local model cache (docs/design/node-model-cache.md).
var (
	// ModelCacheInits counts wrapped download inits that finished, by
	// what filled the volume: seeded from the cache, downloaded, or the
	// download failed.
	ModelCacheInits = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "model_cache_inits_total",
		Help:      "Model download inits the node cache wraps, by how the volume was filled: seeded, downloaded, failed.",
	}, []string{"result"})

	// ModelCacheOps counts the agent's cache operations: harvest (keep a
	// finished download), fetch (copy a key from a peer), evict.
	ModelCacheOps = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "model_cache_operations_total",
		Help:      "Node model cache operations by kind (harvest, fetch, evict) and result (ok, error, skipped).",
	}, []string{"op", "result"})

	// RecordsRetired counts the group records the agents retired, by
	// reason: idle (unused a week) or disk (a node's checkpoint disk short).
	RecordsRetired = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "records_retired_total",
		Help:      "Group records retired, by reason (idle, disk); the reaper then reclaims their checkpoints.",
	}, []string{"reason"})

	// RestoredWatchWrites counts the restored-pod watch entries written, by
	// result (ok, failed): a failed write ends its restore unrouted.
	RestoredWatchWrites = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "restored_watch_writes_total",
		Help:      "Restored-pod watch entries written by restores, by result (ok, failed); a failed write ends its restore before its routes.",
	}, []string{"result"})

	// RestoredWatchRemovals counts the watch entries the sweeps removed,
	// by result (removed, failed).
	RestoredWatchRemovals = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "restored_watch_removals_total",
		Help:      "Restored-pod watch entries of pods proven gone that the node sweeps removed, by result (removed, failed).",
	}, []string{"result"})

	// RestoredWatchEntries is the number of watch entries of this agent's
	// node at its last sweep.
	RestoredWatchEntries = prometheus.NewGauge(prometheus.GaugeOpts{
		Namespace: namespace,
		Name:      "restored_watch_entries",
		Help:      "Restored-pod watch entries of this node's pods at the agent's last sweep.",
	})

	// ModelCacheBytes counts the bytes harvests and fetches wrote.
	ModelCacheBytes = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "model_cache_bytes_total",
		Help:      "Bytes the node model cache wrote, by operation (harvest, fetch).",
	}, []string{"op"})

	// ModelCacheSourceInits counts wrapped model download inits by model
	// (its ShareKey) and where the bytes of its volume came from: ngc (the
	// init's own download from the registry), peer (another node's copy,
	// streamed in) or node (this node's cache). A model downloaded by more
	// than one init (source="ngc") is a duplicate download. Labels are
	// bounded by the models the cluster runs: no pod or node names.
	ModelCacheSourceInits = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "model_cache_source_inits_total",
		Help:      "Model download inits the node cache wraps, by model (ShareKey) and source of the volume's bytes: ngc, peer, node.",
	}, []string{"model", "source"})
	// ModelCacheSourceBytes is ModelCacheSourceInits in bytes, with the
	// bytes the agent fetched from peers into its cache (source="peer").
	ModelCacheSourceBytes = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "model_cache_source_bytes_total",
		Help:      "Model bytes by model (ShareKey) and source: ngc (an init's own download), peer (from another node), node (seeded from this node's cache).",
	}, []string{"model", "source"})

	// NamespaceCaptureHoldModes counts decided namespace capture attempts
	// by how they kept invocations away: "worker" (every NVCF worker held)
	// or "edge" (the edge hold fallback), and by outcome. Both labels are
	// bounded enums.
	NamespaceCaptureHoldModes = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "namespace_capture_hold_mode_total",
		Help:      "Decided namespace capture attempts by hold mode (worker, edge) and outcome.",
	}, []string{"mode", "outcome"})

	// NamespaceCaptureRuleRecaptureSpent counts the rule recaptures of
	// older-rule namespace records spent by refusals of the namespaces
	// admission held for them, by the refusal's class (structural,
	// transient): each leaves its configuration cold until its record is
	// retired.
	NamespaceCaptureRuleRecaptureSpent = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "namespace_capture_rule_recapture_spent_total",
		Help:      "Rule recaptures of older-rule namespace records spent by refusals, by class (structural, transient); the configuration is cold until its record is retired.",
	}, []string{"class"})
)

// Cold namespace cachedir (docs/ARCHITECTURE.md): what was left cold, and
// why. Every label is a bounded enum.
var (
	// NSColdCaptureSkips counts cold namespace captures that published
	// nothing: engine-unknown (its identity could not be read),
	// still-changing (never quiet), source-changed (changed while copied),
	// oversize, empty (no compile cache yet).
	NSColdCaptureSkips = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "nscold_capture_skips_total",
		Help:      "Cold namespace captures that published nothing, by reason (engine-unknown, still-changing, source-changed, oversize, empty).",
	}, []string{"reason"})
	// NSColdSeedSkips counts cold namespace pods admitted without a seed
	// although their rank has a capture: target-unknown (the identity the
	// pod runs as cannot be known from its spec).
	NSColdSeedSkips = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "nscold_seed_skips_total",
		Help:      "Cold namespace pods given no seed although their rank has a capture, by reason (target-unknown).",
	}, []string{"reason"})
	// NSColdRankReleases counts complete ranks released so the next pod
	// captures them again: files-lost, node-gone, disk.
	NSColdRankReleases = prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "nscold_rank_releases_total",
		Help:      "Complete cold namespace ranks released for a new capture, by reason (files-lost, node-gone, disk).",
	}, []string{"reason"})
)

var lifecycleCollectors = []prometheus.Collector{
	CaptureOutcomes, CapturePhaseSeconds, CaptureBytes,
	RestoreOutcomes, RestorePhaseSeconds, RestoreFetches, RestoreFetchSeconds,
	PodReadySeconds, PodStartSeconds, TeardownOutcomes, TeardownSeconds,
	CaptureRecords, CaptureRecordOldestSeconds, CaptureRecordsUnrestored, InventoryLeader, InventoryScanTimestamp,
	Admissions, PatchesDropped, WebhookRequests, WebhookSeconds, GPUProbes, BuildInfo,
	ModelCacheInits, ModelCacheOps, ModelCacheBytes, ModelCacheSourceInits, ModelCacheSourceBytes,
	RecordsRetired, NamespaceCaptureHoldModes,
	RestoredWatchWrites, RestoredWatchRemovals, RestoredWatchEntries,
	NamespaceCaptureRuleRecaptureSpent,
	NSColdCaptureSkips, NSColdSeedSkips, NSColdRankReleases,
}

// Ranks buckets an instance size: the label stays bounded for instances of
// tens of ranks.
func Ranks(n int) string {
	switch {
	case n <= 0:
		return "unknown"
	case n == 1:
		return "1"
	case n <= 4:
		return "2-4"
	case n <= 8:
		return "5-8"
	case n <= 16:
		return "9-16"
	default:
		return "17+"
	}
}

// labelMax bounds a free-form label value (a GPU product name).
const labelMax = 64

// GPU is the label value of a GPU product name.
func GPU(product string) string {
	product = strings.TrimSpace(product)
	if product == "" {
		return "unknown"
	}
	if len(product) > labelMax {
		product = product[:labelMax]
	}
	return product
}

// The texts Reason classes as the workload's own doing, as the agent
// writes them into a capture's error (lower case: Reason matches them in
// the lowered text).
const (
	// WorkloadExitedText: the container's process was gone when its dump
	// failed.
	WorkloadExitedText = "the workload exited during the capture"
	// NoGPUProcessText: a multi-node instance's pod had no process on the
	// GPU under the gpushare library to capture.
	NoGPUProcessText = "no process of this pod runs on the gpu"
	// ModelExpressVersionText: the workload loads its weights through a
	// ModelExpress older than 0.7, which cannot release its state for a
	// capture (the GPU tool's mx-pause refuses it). Not captured until
	// the workload updates ModelExpress.
	ModelExpressVersionText = "needs modelexpress >= 0.7"
	// HostMemoryText: the GPU tool refused the suspend before the driver
	// checkpoint, because the checkpoint would copy more GPU memory into
	// host memory than the container's memory limit leaves room for (it
	// would be OOM-killed). The tool rolled back: the workload runs as
	// before, uncaptured.
	HostMemoryText = "refused: the checkpoint would copy"
)

// The texts Reason classes as a capture that broke the workload it left
// running: nvsnap's doing, which the capture alert counts.
const (
	// GPUFaultText: the node's kernel reported a GPU fault (an NVLink
	// Xid) on the workload's GPUs between the start of a leave-running
	// capture and its resume (internal/agent/kmsg.go).
	GPUFaultText = "the kernel reported a gpu fault during the capture"
	// ResumeStalledText: a leave-running capture resumed the workload, but
	// it stopped serving after (internal/agent/resume_guard.go).
	ResumeStalledText = "the workload stopped making progress after resume"
)

// FDIdentityText is in the GPU tool's refusal when the workload's process
// may not call kcmp (a seccomp profile denies it), so gpushare cannot tell
// NCCL's RDMA files or its exported memory fds from other files at the same
// numbers (docker/agent/gpushare/gpushare.c, FD_IDENTITY_TEXT). The capture
// is refused before anything is released; the workload runs on uncaptured.
const FDIdentityText = "fd-identity-unavailable"

// BundleUnavailableText starts the error of a restore that cannot run
// because no node has the bundle version its checkpoint recorded (lower
// case, as Reason matches it).
const BundleUnavailableText = "bundle version unavailable"

// Reason classes a failure's text into a bounded label value.
func Reason(text string) string {
	t := strings.ToLower(text)
	switch {
	case t == "":
		return ""
	// An outcome the agent names itself, ahead of any text it carries
	// (a peer's name may hold "mptcp" or "gpushare").
	case strings.HasPrefix(t, BundleUnavailableText):
		return "bundle_unavailable"
	// A GPU fault the capture raised, next: a workload that exited, or
	// stopped, after one did so because of it.
	case strings.Contains(t, GPUFaultText):
		return "gpu_xid"
	// The workload's own doing, checked next: the rest of the text is
	// what the capture ran into because of it.
	case strings.Contains(t, WorkloadExitedText):
		return "workload_exited"
	case strings.Contains(t, NoGPUProcessText):
		return "no_gpu_process"
	case strings.Contains(t, ModelExpressVersionText):
		return "modelexpress_version"
	case strings.Contains(t, HostMemoryText):
		return "host_memory"
	case strings.Contains(t, ResumeStalledText):
		return "resume_stalled"
	case strings.Contains(t, FDIdentityText), strings.Contains(t, "gpushare_fd_identity"):
		return "fd_identity"
	case strings.Contains(t, "mptcp"):
		return "mptcp"
	case strings.Contains(t, "no nvsnap agent"):
		return "no_agent"
	case strings.Contains(t, "rdma") || strings.Contains(t, "infiniband"):
		return "rdma"
	case strings.Contains(t, "gpushare"):
		return "gpushare"
	case strings.Contains(t, "ensure-local") || strings.Contains(t, "could not be brought"):
		return "fetch"
	case strings.Contains(t, "deadline exceeded") || strings.Contains(t, "timed out") || strings.Contains(t, "timeout"):
		return "timeout"
	case strings.Contains(t, "criu"):
		return "criu"
	default:
		return "other"
	}
}

// count adds one to v's series of labels, held on its first sight
// (first_sight.go).
func count(name string, v *prometheus.CounterVec, labels ...string) {
	sight.observe(name, labels, func() { v.WithLabelValues(labels...) }, func() { v.WithLabelValues(labels...).Inc() })
}

// observe records x in h's series of labels, held on its first sight.
func observe(name string, h *prometheus.HistogramVec, x float64, labels ...string) {
	sight.observe(name, labels, func() { h.WithLabelValues(labels...) }, func() { h.WithLabelValues(labels...).Observe(x) })
}

// ObserveCapture counts a capture's outcome.
func ObserveCapture(method, outcome, reason, gpu string, ranks int) {
	count("capture_outcomes", CaptureOutcomes, method, outcome, reason, GPU(gpu), Ranks(ranks))
}

// ObserveCapturePhase records the time a capture spent in phase.
func ObserveCapturePhase(method, phase, gpu string, ranks int, d time.Duration) {
	if d < 0 {
		return
	}
	observe("capture_phase", CapturePhaseSeconds, d.Seconds(), method, phase, GPU(gpu), Ranks(ranks))
}

// ObserveCaptureBytes records the size of a part of a rank's capture; an
// empty part is not recorded.
func ObserveCaptureBytes(method, part, gpu string, n int64) {
	if n <= 0 {
		return
	}
	observe("capture_bytes", CaptureBytes, float64(n), method, part, GPU(gpu))
}

// ObserveRestore counts a restore's outcome.
func ObserveRestore(method, outcome, reason, gpu string, ranks int) {
	count("restore_outcomes", RestoreOutcomes, method, outcome, reason, GPU(gpu), Ranks(ranks))
}

// ObserveRestorePhase records the time a restore spent in phase.
func ObserveRestorePhase(method, phase, gpu string, ranks int, d time.Duration) {
	if d < 0 {
		return
	}
	observe("restore_phase", RestorePhaseSeconds, d.Seconds(), method, phase, GPU(gpu), Ranks(ranks))
}

// ObserveFetch records a checkpoint fetch from source that took d.
func ObserveFetch(source string, ok bool, d time.Duration) {
	if source == "" {
		source = "unknown"
	}
	result := "ok"
	if !ok {
		result = "failed"
	}
	count("restore_fetches", RestoreFetches, source, result)
	if ok {
		observe("restore_fetch", RestoreFetchSeconds, d.Seconds(), source)
	}
}

// ObservePodReady records a GPU pod's time from creation to Ready.
func ObservePodReady(method, gpu string, ranks int, d time.Duration) {
	if d < 0 {
		return
	}
	observe("pod_ready", PodReadySeconds, d.Seconds(), method, GPU(gpu), Ranks(ranks))
}

// ObservePodStart records a GPU pod's time from being scheduled (its GPUs
// given to it) to Ready.
func ObservePodStart(method, gpu string, ranks int, d time.Duration) {
	if d < 0 {
		return
	}
	observe("pod_start", PodStartSeconds, d.Seconds(), method, GPU(gpu), Ranks(ranks))
}

// ObserveTeardown records how a restored rank's group teardown ended
// (TeardownReleased or TeardownDeadline) and, released, how long from
// its delete it took.
func ObserveTeardown(outcome, gpu string, ranks int, d time.Duration) {
	count("teardown_outcomes", TeardownOutcomes, outcome, GPU(gpu), Ranks(ranks))
	if outcome == TeardownReleased && d >= 0 {
		observe("teardown", TeardownSeconds, d.Seconds(), GPU(gpu), Ranks(ranks))
	}
}

// CountAdmission counts a webhook decision.
func CountAdmission(decision, reason string) {
	count("admissions", Admissions, decision, reason)
}

// Reasons a webhook patch is dropped (PatchesDropped).
const (
	PatchDroppedInvalidPod  = "invalid-pod"
	PatchDroppedUnappliable = "unappliable"
)

// CountDroppedPatch counts a webhook patch dropped for reason.
func CountDroppedPatch(reason string) {
	count("webhook_patches_dropped", PatchesDropped, reason)
}

// ObserveGPUProbe counts the probe of one GPU.
func ObserveGPUProbe(gpu, result, cudaError string) {
	count("gpu_probes", GPUProbes, GPU(gpu), result, cudaError)
}

// ObserveWebhook records an admission request answered with code in d.
func ObserveWebhook(code int, d time.Duration) {
	count("webhook_requests", WebhookRequests, strconv.Itoa(code))
	WebhookSeconds.Observe(d.Seconds())
}

// SetBuildInfo marks version as the bundle this agent serves.
func SetBuildInfo(version string) {
	if version == "" {
		version = "unknown"
	}
	BuildInfo.Reset()
	BuildInfo.WithLabelValues(version).Set(1)
}

// CountModelCacheInit counts how a wrapped download init filled its
// volume (seeded, downloaded, failed), held on first sight.
func CountModelCacheInit(result string) {
	count("model_cache_inits", ModelCacheInits, result)
}

// CountModelCacheOp counts a node model cache operation (harvest, fetch,
// evict) by result, held on first sight.
func CountModelCacheOp(op, result string) {
	count("model_cache_operations", ModelCacheOps, op, result)
}

// CountRecordRetired counts a group record retired for reason, held on
// first sight.
func CountRecordRetired(reason string) {
	count("records_retired", RecordsRetired, reason)
}

// CountRestoredWatchWrite counts a restored-pod watch entry write, held
// on first sight.
func CountRestoredWatchWrite(ok bool) {
	count("restored_watch_writes", RestoredWatchWrites, map[bool]string{true: "ok", false: "failed"}[ok])
}

// CountRestoredWatchRemoval counts a sweep's removal of a watch entry,
// held on first sight.
func CountRestoredWatchRemoval(ok bool) {
	count("restored_watch_removals", RestoredWatchRemovals, map[bool]string{true: "removed", false: "failed"}[ok])
}

// CountNSColdCaptureSkip counts a cold namespace capture that published
// nothing, held on first sight.
func CountNSColdCaptureSkip(reason string) {
	count("nscold_capture_skips", NSColdCaptureSkips, reason)
}

// CountNSColdSeedSkip counts a cold namespace pod given no seed, held on
// first sight.
func CountNSColdSeedSkip(reason string) {
	count("nscold_seed_skips", NSColdSeedSkips, reason)
}

// CountNSColdRankRelease counts a released cold namespace rank, held on
// first sight.
func CountNSColdRankRelease(reason string) {
	count("nscold_rank_releases", NSColdRankReleases, reason)
}

// CountRuleRecaptureSpent counts a rule recapture spent by a refusal of
// class, held on first sight.
func CountRuleRecaptureSpent(class string) {
	count("namespace_capture_rule_recapture_spent", NamespaceCaptureRuleRecaptureSpent, class)
}

// Sources of a model's bytes (ModelCacheSourceInits).
const (
	ModelSourceNGC  = "ngc"
	ModelSourcePeer = "peer"
	ModelSourceNode = "node"
)

// CountModelCacheSourceInit counts an init whose volume's n bytes of model
// came from source, held on first sight.
func CountModelCacheSourceInit(model, source string, n int64) {
	count("model_cache_source_inits", ModelCacheSourceInits, model, source)
	AddModelCacheSourceBytes(model, source, n)
}

// AddModelCacheSourceBytes adds n bytes of model from source, held on
// first sight.
func AddModelCacheSourceBytes(model, source string, n int64) {
	if n <= 0 {
		return
	}
	sight.observe("model_cache_source_bytes", []string{model, source}, func() { ModelCacheSourceBytes.WithLabelValues(model, source) },
		func() { ModelCacheSourceBytes.WithLabelValues(model, source).Add(float64(n)) })
}

// AddModelCacheBytes adds the n bytes op wrote, held on first sight.
func AddModelCacheBytes(op string, n int64) {
	if n <= 0 {
		return
	}
	sight.observe("model_cache_bytes", []string{op}, func() { ModelCacheBytes.WithLabelValues(op) },
		func() { ModelCacheBytes.WithLabelValues(op).Add(float64(n)) })
}
