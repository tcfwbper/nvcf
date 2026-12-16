// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"

	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// writeFullStat writes a /proc/<pid>/stat under procBase with all 52
// fields: state, threads, start time and the wait status (field 52).
func writeFullStat(t *testing.T, procBase string, pid int, state string, threads int, start, exitCode uint64) {
	t.Helper()
	f := make([]string, 52-2)
	for i := range f {
		f[i] = "0"
	}
	f[0], f[20-3], f[22-3], f[52-3] = state, strconv.Itoa(threads), strconv.FormatUint(start, 10), strconv.FormatUint(exitCode, 10)
	dir := filepath.Join(procBase, strconv.Itoa(pid))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	stat := strconv.Itoa(pid) + " (sglang::sched) " + strings.Join(f, " ") + "\n"
	if err := os.WriteFile(filepath.Join(dir, "stat"), []byte(stat), 0o644); err != nil {
		t.Fatal(err)
	}
}

// ct4: a restored tree resumed (its restore span written), then died
// before the GPU launches were opened; the open failed as a bare
// "open /host/proc/<pid>: no such file". The open now says the tree
// exited after resume, with how when its stat still shows it.
func TestRestoredTreeExited(t *testing.T) {
	proc := t.TempDir()
	const start = 4242
	writeFullStat(t, proc, 10, "S", 12, start, 0)
	writeFullStat(t, proc, 11, "Z", 1, start, 9)       // SIGKILL
	writeFullStat(t, proc, 12, "Z", 1, start, 3<<8)    // exit(3)
	writeFullStat(t, proc, 13, "S", 1, start+1, 0)     // the pid reused
	writeFullStat(t, proc, 14, "Z", 5, start, 9)       // a zombie leader whose threads run
	writeFullStat(t, proc, 15, "Z", 1, start, 11|0x80) // SIGSEGV, core dumped
	writeFullStat(t, proc, 16, "Z", 1, start, 0)       // status 0, or not readable
	for pid, want := range map[int]string{
		99: "is gone (no " + proc + "/99)",
		11: "was killed by signal 9 (killed)",
		12: "exited with status 3",
		13: "the pid now belongs to a later process",
		15: "was killed by signal 11 (segmentation fault), core dumped",
		16: "a clean exit or a status this agent may not read",
	} {
		err := restoredTreeExited(proc, pid, start)
		if err == nil || !strings.Contains(err.Error(), "restored tree exited after resume") || !strings.Contains(err.Error(), want) {
			t.Errorf("pid %d: %v, want %q", pid, err, want)
		}
	}
	// Negative: a root that runs, or a zombie leader whose threads still
	// run, has not exited; nor is a start not read held against a pid.
	for _, pid := range []int{10, 14} {
		if err := restoredTreeExited(proc, pid, start); err != nil {
			t.Errorf("pid %d runs: %v", pid, err)
		}
	}
	if err := restoredTreeExited(proc, 13, 0); err != nil {
		t.Errorf("start not read: %v", err)
	}
}

// The check runs once the wait for the verdict ends, before the open: a
// tree that exited is never opened. On an abort the abort's text stays
// first, so a tree that died because a peer failed is still read as
// aborted by a peer (abortedByAPeer), with the exit after it.
func TestOpenRestoredOnUnlock(t *testing.T) {
	gone := errors.New("criu-v2: the restored tree exited after resume: its root, host pid 7, is gone")
	opened := 0
	open := func() error { opened++; return nil }
	err := openRestoredOnUnlock("s1", fabricVerdictUnlock, nil, func() error { return gone }, open)
	if !errors.Is(err, gone) || opened != 0 {
		t.Fatalf("unlock, exited: %v opened %d", err, opened)
	}
	err = openRestoredOnUnlock("s1", "abort", nil, func() error { return gone }, open)
	if err == nil || !abortedByAPeer(report.FailureOf(err, codeRestoreFailed)) || !strings.Contains(err.Error(), "restored tree exited after resume") || opened != 0 {
		t.Fatalf("abort, exited: %v opened %d", err, opened)
	}
	err = openRestoredOnUnlock("s1", "abort", nil, func() error { return nil }, open)
	if err == nil || !abortedByAPeer(report.FailureOf(err, codeRestoreFailed)) || strings.Contains(err.Error(), "exited") {
		t.Fatalf("abort, alive: %v", err)
	}
	if err := openRestoredOnUnlock("s1", fabricVerdictUnlock, nil, func() error { return nil }, open); err != nil || opened != 1 {
		t.Fatalf("alive: %v opened %d", err, opened)
	}
	// A failed wait is reported as it was; the tree is not checked.
	waitErr := errors.New("fabric session lost")
	checked := false
	if err := openRestoredOnUnlock("s1", "", waitErr, func() error { checked = true; return gone }, open); !errors.Is(err, waitErr) || checked {
		t.Fatalf("wait failed: %v checked %v", err, checked)
	}
}
