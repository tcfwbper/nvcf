// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package nscapture is namespace capture v2: the pods of a function
// namespace are captured and restored as one unit
// (docs/design/NAMESPACE-CAPTURE-V2.md).
//
// Everything here decides from Kubernetes objects alone, the same way for
// every workload: which pods are members, whether they are warm, what slot
// each restores into, whether a restore may be offered, and how a restore
// session in a new namespace is admitted. Nothing branches on a controller
// type, an inference engine, a role or a KV transport. Controller-specific
// facts enter only as configuration (Config): the label keys that carry a
// pod's index, the exclude rules, the selector of the edge Services, and
// the resource name of each controller kind's /scale subresource.
//
// The package does no I/O of its own beyond the Kubernetes clients it is
// handed (the restore session), so every decision is unit-tested against
// fixtures of every controller shape.
package nscapture
