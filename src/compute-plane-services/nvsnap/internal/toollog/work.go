// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package toollog

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"syscall"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

// WorkDir holds the work directories of tools that write their own files
// (NewWork), under the tool log directory: never in a directory the node
// serves or copies off.
const WorkDir = ".work"

// Work is a private directory (0700) in the tool log for one run of a
// tool that writes files of its own there: CRIU's work directory (-W),
// where it writes its log (-o), its stats and its lists. Every log or
// work directory the agent names to a tool comes from here.
//
// The budgets are split. While its run is live (NewWork until Remove, in
// this process) a work directory is outside the kept logs' caps
// (MaxTotalBytes, MaxFiles): it is neither counted nor pruned, so a
// verbose run never prunes a log a reason already named. Live work is
// bounded by its runs instead: one per restore or net-unlock in flight,
// each holding what its tool wrote (CRIU's -v4 log: not capped here, its
// size for production workloads unmeasured), all of it given back by
// Remove when the run ends. A work directory no live run of this process
// owns (an earlier agent process opened it: a crash, or a restore that
// outlived a rollout) is in a budget of its own, with the kept logs' caps
// applied to it apart: pruned oldest first within it, never by removing a
// kept log, and Sweep removes it by age.
type Work struct{ dir string }

// CodeUnwritable: the tool log could not take a work directory (not
// configured, read-only, full). A restore or net-unlock that needs one
// fails with it.
var CodeUnwritable = report.NewCode("TOOL_LOG_UNWRITABLE")

// liveWork are the work directories of live runs (under capMu).
var liveWork = map[string]bool{}

// NewWork makes the work directory of step (a tool's verb) of ctx's
// record. Its error has CodeUnwritable (errors.Is ErrNotConfigured when
// no tool log is configured); its text names no path.
func NewWork(ctx context.Context, step string) (*Work, error) {
	cfg := cur.Load()
	if cfg == nil {
		return nil, report.New(CodeUnwritable, report.Msg("no tool log")).Wrap(ErrNotConfigured)
	}
	name := RecordOf(ctx) + "." + step + "." + strconv.FormatInt(time.Now().UnixNano(), 36) + "." + strconv.FormatUint(seq.Add(1), 36)
	if _, ok := report.NewLogRef("n", name, "s"); !ok {
		name = "tool." + strconv.FormatInt(time.Now().UnixNano(), 36) + "." + strconv.FormatUint(seq.Add(1), 36)
	}
	capMu.Lock()
	defer capMu.Unlock()
	dir, err := privateDir(cfg.dir, WorkDir, name)
	if err != nil {
		return nil, report.New(CodeUnwritable, report.Msg("work directory")).Wrap(err)
	}
	liveWork[dir] = true
	return &Work{dir: dir}, nil
}

// Dir is the work directory's path.
func (w *Work) Dir() string { return w.dir }

// File is the path of name in the work directory: a log the caller names
// to the tool by its full path.
func (w *Work) File(name string) string { return filepath.Join(w.dir, name) }

// Remove removes the work directory and what the tool left there, and
// ends its run. Nil-safe.
func (w *Work) Remove() {
	if w == nil {
		return
	}
	capMu.Lock()
	defer capMu.Unlock()
	delete(liveWork, w.dir)
	_ = os.RemoveAll(w.dir)
}

// Probe proves dir takes what the tool log writes: a private directory
// and a file in it, made and removed. A read-only mount whose mode is
// already 0700 passes SecureDir and fails here.
func Probe(dir string) error {
	name := filepath.Join(dir, ".probe."+strconv.FormatInt(time.Now().UnixNano(), 36)+"."+strconv.FormatUint(seq.Add(1), 36))
	if err := os.Mkdir(name, 0o700); err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(name) }()
	f, err := os.OpenFile(filepath.Join(name, "f"), os.O_WRONLY|os.O_CREATE|os.O_EXCL|syscall.O_NOFOLLOW, 0o600)
	if err != nil {
		return err
	}
	_, werr := f.Write([]byte("x"))
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		return werr
	}
	return os.RemoveAll(name)
}
