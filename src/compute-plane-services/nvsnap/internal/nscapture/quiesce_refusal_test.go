// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"testing"
)

// observedUCX is the refusal seen on a TRT-LLM disaggregated workload
// whose Open MPI (HPC-X) loads UCX: a property of the image, the same on
// every instance.
const observedUCX = "UCX cannot be released: /opt/hpcx/ompi/lib/./libopen-pal.so.80 calls ucp_worker_flush_nb, which this library does not handle (pod sr-a/worker-0)"

// A GPU member's quiesce refused by name for what the workload's code
// holds (the engine says so with a structural refusal) froze nothing: it
// is a refusal for the configuration, not a failed capture. The record is
// committed with the refusal (the agent marks it sticky and gives the
// attempt back), the edge is released, and nothing is deleted.
func TestCaptureStructuralQuiesceRefusalIsARefusal(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.ckErr = &Refusal{Reason: "quiesce-refused", Detail: observedUCX}
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal == nil || res.Refusal.Reason != "quiesce-refused" || res.Refusal.Class() != Structural {
		t.Fatalf("want refused (quiesce-refused, structural), got %+v", res)
	}
	if len(b.eng.failures) != 1 || b.eng.failures[0].Reason != "quiesce-refused" || b.eng.failures[0].Detail != observedUCX {
		t.Fatalf("the record was not committed with the refusal naming the holder: %v", b.eng.failures)
	}
	if rec := b.eng.records[res.Key]; rec.State != StateFailed {
		t.Fatalf("record %+v: want it ended (failed, with the refusal)", rec)
	}
	if len(b.eng.deleted) != 0 || len(b.eng.released) != 1 || len(b.eng.resets) != 0 || b.eng.unmarks == 0 {
		t.Fatalf("deleted %v released %v resets %v unmarks %d", b.eng.deleted, b.eng.released, b.eng.resets, b.eng.unmarks)
	}
}

// The same refusal from a checkpoint that got as far as stopping the
// members is a failed capture, as before: the members are replaced cold.
func TestCaptureStructuralQuiesceRefusalAfterTheStopIsAFailure(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.ckErr, b.eng.ckStopped = &Refusal{Reason: "quiesce-refused", Detail: observedUCX}, true
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureFailed || res.Refusal.Reason != ReasonCaptureFailed || len(b.eng.deleted) != 3 || len(b.eng.released) != 0 {
		t.Fatalf("%+v deleted %v released %v", res, b.eng.deleted, b.eng.released)
	}
}

// A transient quiesce error (GPU work did not drain) stays a failed
// capture: counted against the configuration's attempts, captured again
// within them.
func TestCaptureTransientQuiesceErrorStaysAFailure(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.ckErr = errors.New("group checkpoint s1: 1 of 3 members failed: sr-a/worker-0: gpushare suspend: nvsnap-gpu-suspend suspend: exit status 1: pid=1 quiesce: err busy (GPU work did not drain)")
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureFailed || res.Refusal.Reason != ReasonCaptureFailed || res.Refusal.Class() != Transient {
		t.Fatalf("%+v", res)
	}
	if len(b.eng.failures) != 1 || b.eng.failures[0].Reason != ReasonCaptureFailed || len(b.eng.deleted) != 0 || len(b.eng.released) != 1 {
		t.Fatalf("failures %v deleted %v released %v", b.eng.failures, b.eng.deleted, b.eng.released)
	}
}
