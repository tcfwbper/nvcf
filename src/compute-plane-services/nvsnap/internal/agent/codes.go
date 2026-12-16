// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The agent's report Codes (internal/report): every failure it names off
// the node. docs/design/FAILURE-VISIBILITY.md lists them for operators.

import "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"

// A tool's run, when no line of its output is in the catalogue.
var (
	codeToolExit          = report.NewCode("TOOL_EXIT_NONZERO")
	codeToolNotStarted    = report.NewCode("TOOL_NOT_STARTED")
	codeToolResultUnknown = report.NewCode("TOOL_RESULT_UNKNOWN")
	codeToolKilled        = report.NewCode("TOOL_KILLED")
	codeToolTimeout       = report.NewCode("TOOL_TIMEOUT")
	codeToolStalled       = report.NewCode("TOOL_STALLED")
	codeToolStdoutCut     = report.NewCode("TOOL_STDOUT_CUT")
	// codeCRIUError is a CRIU error line the catalogue has no row for.
	codeCRIUError = report.NewCode("CRIU_ERROR")
)

// What a failure left its source: the decisions a capture's driver makes
// on another node's reply.
var (
	codeSourceLeftSuspended = report.NewCode("SOURCE_LEFT_SUSPENDED")
	codeSourceLeftLocked    = report.NewCode("SOURCE_LEFT_LOCKED")
	codeWorkloadExited      = report.NewCode("WORKLOAD_EXITED")
	// codeWorkloadExitedReplaced: the workload exited while its capture
	// had it suspended; its pods are replaced.
	codeWorkloadExitedReplaced = report.NewCode("WORKLOAD_EXITED_REPLACED")
	codeNoGPUProcess           = report.NewCode("NO_GPU_PROCESS")
	codeBundleUnavailable      = report.NewCode("BUNDLE_UNAVAILABLE")
	codeBundleUndecided        = report.NewCode("BUNDLE_UNDECIDED")
	codeNeverServed            = report.NewCode("RESTORE_NEVER_SERVED")
	codeResumeStalled          = report.NewCode("RESUME_STALLED")
	codeNIXLNotOK              = report.NewCode("NIXL_RESUME_NOT_OK")
	codeCompanionNotRestore    = report.NewCode("COMPANION_NOT_RESTORED")
	codeGroupAborted           = report.NewCode("GROUP_RESTORE_ABORTED")
	codeExitDuringHold         = report.NewCode("RESTORE_EXIT_DURING_HOLD")
	codeGPUFault               = report.NewCode("GPU_FAULT")
)

// What failed, when the error names no code of its own (the fallback of
// report.SafeOf at each sink).
var (
	codeCaptureFailed    = report.NewCode("CAPTURE_FAILED")
	codeRestoreFailed    = report.NewCode("RESTORE_FAILED")
	codeRestoreNotRun    = report.NewCode("RESTORE_NOT_RUN")
	codeRestoreStall     = report.NewCode("RESTORE_STALL")
	codeNodeRefused      = report.NewCode("NODE_REFUSED")
	codeGroupMembers     = report.NewCode("GROUP_MEMBERS_FAILED")
	codeGPUShareFailed   = report.NewCode("GPUSHARE_START_FAILED")
	codeGPUShareCleared  = report.NewCode("GPUSHARE_FAILED_WITHOUT_LIBRARY")
	codeRecordAbandoned  = report.NewCode("RECORD_ABANDONED")
	codeCaptureAbandoned = report.NewCode("CAPTURE_INTERRUPTED")
	codeEventsUnread     = report.NewCode("EVENTS_UNREAD")
	codeDataFSBlocked    = report.NewCode("DATA_FS_BLOCKED")
	codeRequestInvalid   = report.NewCode("REQUEST_INVALID")
	codeNotFound         = report.NewCode("NOT_FOUND")
	codeConflict         = report.NewCode("CONFLICT")
	codeForbidden        = report.NewCode("FORBIDDEN")
	codeUnauthorized     = report.NewCode("UNAUTHORIZED")
	codeUnavailable      = report.NewCode("UNAVAILABLE")
	codeInternal         = report.NewCode("INTERNAL")
	codePeerFailed       = report.NewCode("PEER_FAILED")
	codeMethodNotAllowed = report.NewCode("METHOD_NOT_ALLOWED")
	codeBadGateway       = report.NewCode("BAD_GATEWAY")
	codeCheckpointFailed = report.NewCode("CHECKPOINT_FAILED")
	codeIPTablesNoRule   = report.NewCode("IPTABLES_NO_RULE")
	codeCaptureNoAgent   = report.NewCode("CAPTURE_REFUSED_NO_AGENT")
	codeCaptureCompanion = report.NewCode("CAPTURE_REFUSED_COMPANION")
	codeCapturePreflight = report.NewCode("CAPTURE_REFUSED_PREFLIGHT")
)

// A model or cache volume's failure record (the nvsnap.io/model-failed
// annotation and the failure marker on the volume): the code and the
// tool log's ref, never the download's own words.
var (
	codeModelDownloadFailed = report.NewCode("MODEL_DOWNLOAD_FAILED")
	codeModelStagingFailed  = report.NewCode("MODEL_STAGING_FAILED")
	codeModelCaptureFailed  = report.NewCode("MODEL_CAPTURE_FAILED")
	codeCacheCollectFailed  = report.NewCode("CACHE_COLLECT_FAILED")
)

// Event reasons: Kubernetes reasons, each a Code.
var (
	eventGPUFault           = report.NewCode("NvsnapGPUFault")
	eventRuleRecaptureSpent = report.NewCode("NvsnapRuleRecaptureSpent")
	eventCaptured           = report.NewCode("NvsnapCaptured")
	eventCaptureFailed      = report.NewCode("NvsnapCaptureFailed")
	eventCaptureRefused     = report.NewCode("NvsnapCaptureRefused")
	eventRestored           = report.NewCode("NvsnapRestored")
	eventRestoreFailed      = report.NewCode("NvsnapRestoreFailed")
	eventStarted            = report.NewCode("NvsnapStarted")
	eventTeardownDeadline   = report.NewCode("NvsnapTeardownDeadline")
	eventNotAdmitted        = report.NewCode("NvsnapNotAdmitted")
	eventDataFSBlocked      = report.NewCode("NvsnapDataOnImageFS")
	// eventPrivateDirUnsafe: blocked because a private directory (the
	// tool log, the rails jobs dir) could not be made private and writable.
	eventPrivateDirUnsafe = report.NewCode("NvsnapPrivateDirUnsafe")
)

// The rails tier's tool (nvstor-peer).
var (
	codeRailsFetchFailed = report.NewCode("RAILS_FETCH_FAILED")
	codeRailsServeExited = report.NewCode("RAILS_SERVE_EXITED")
)
