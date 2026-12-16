// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Restored clocks through a GPU reload (docs/design/RESTORE-CLOCK-GPU-RELOAD.md).
//
// restore_clock.go keeps CRIU's restore out of the restored clocks. With
// gpushare the restore goes on after CRIU: the GPU processes stay held
// while their memory is loaded, the fabric remapped and their GPUs resumed,
// and their clocks ran all that time. A 2-node Kimi-K3 restore resumed its
// processes 97 s after CRIU finished; every one of them saw that time pass
// at once, and NCCL's RAS thread declared its peers dead.
//
// So with a GPU reload the budget covers the whole restore up to the GPU
// resume, and nothing runs before the clocks reach the dumped values:
//   - CRIU starts the clocks the budget behind and leaves every task
//     stopped (--leave-stopped --timens-no-wait), writing the tasks that ran
//     at the dump to timens-resume-pids;
//   - nvsnap-gpu-suspend resume --clock-at waits for the clocks before it
//     thaws the GPU processes;
//   - the agent then resumes the other tasks of that list.
// The budget is this checkpoint's last whole restore on the node, with a
// margin; before its first, an estimate from its CRIU images and its GPU
// memory. Too large a budget delays the resume; too small a one leaves the
// overrun counted.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"
)

const (
	// restoreSpanFile, in a checkpoint's directory, holds what its last
	// restore with a GPU reload took on this node, from CRIU's start to the
	// GPU resume, in milliseconds. It is the node's own: a peer fetching
	// the checkpoint does not copy it (nodeLocalCheckpointFile).
	restoreSpanFile = "restore-span-ms"
	// timensResumePIDsFile is CRIU's list, in its work directory, of the
	// tasks that ran at the dump, which the agent resumes
	// (--timens-no-wait).
	timensResumePIDsFile = "timens-resume-pids"
	// restoreGPULoadRate is a conservative rate for a node's GPU memory
	// reload: a Kimi-K3 rank's node loaded 4 x 200 GiB in 36 s, 22 GiB/s.
	restoreGPULoadRate = 16 << 30
	// restoreGPUSlack covers what a GPU resume does besides the load: the
	// driver restore, the fabric remap (45-60 s for 2,152 handles across 2
	// nodes) and the resume.
	restoreGPUSlack = 60 * time.Second
)

// restoreSpanBudget is the --timens-budget for a restore of the checkpoint
// in dir that reloads GPU memory: its last whole restore's work (without
// its wait for the clocks) with a tenth more, else an estimate. Restores of
// a checkpoint take about the same time (97-98 s for a 2-node Kimi-K3
// rank); a budget too large is waited out at every resume, a restore
// slower than its budget sees only its overrun.
func restoreSpanBudget(dir string) time.Duration {
	return restoreClockInputOf(dir).budget(0)
}

// spanBudget is the budget for a restore whose last one took ms.
func spanBudget(ms int64) time.Duration {
	return min(clampMS(ms)*11/10+restoreClockSlack, restoreClockMax)
}

// clampMS is ms as a duration, within [0, restoreClockMax]: a value read
// from a file or another node can be anything, and a larger one would wrap
// the budget's arithmetic.
func clampMS(ms int64) time.Duration {
	return time.Duration(min(max(ms, 0), restoreClockMax.Milliseconds())) * time.Millisecond
}

// restoreSpanEstimate is the budget of a checkpoint not restored yet: from
// its CRIU images and its GPU memory.
func restoreSpanEstimate(dir string) time.Duration {
	gpu := time.Duration(float64(gpuStoreBytes(dir)) / restoreGPULoadRate * float64(time.Second))
	return min(restoreClockBudget(dir)+gpu+restoreGPUSlack, restoreClockMax)
}

// noLearnedSpan is a learned span that is not there: the cluster has no
// restore of the shape, or it could not be read.
const noLearnedSpan int64 = -1

// rankClockInput is what a node knows of the clock budget of a restore of
// a checkpoint through a GPU reload: its last restore of the checkpoint
// (SpanMS, when SpanKnown) and the checkpoint's estimate. A group
// restore's driver reads it from every GPU rank's node
// (restoreClockInputHandler) and works out the group's one budget
// (groupClockBudget).
type rankClockInput struct {
	SpanMS     int64 `json:"spanMs"`
	SpanKnown  bool  `json:"spanKnown"`
	EstimateMS int64 `json:"estimateMs"`
}

// restoreClockInputOf is this node's rankClockInput for the checkpoint in
// dir.
func restoreClockInputOf(dir string) rankClockInput {
	in := rankClockInput{EstimateMS: restoreSpanEstimate(dir).Milliseconds()}
	if b, err := os.ReadFile(filepath.Join(dir, restoreSpanFile)); err == nil { //nolint:gosec // dir is the agent's own checkpoint directory
		if ms, err := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64); err == nil && ms >= 0 {
			in.SpanMS, in.SpanKnown = ms, true
		}
	}
	return in
}

// valid is whether in, read from another node, can be budgeted with.
func (in rankClockInput) valid() bool {
	return in.EstimateMS > 0 && (!in.SpanKnown || in.SpanMS >= 0)
}

// budget is the budget of one rank on its own: its node's last restore of
// its checkpoint; else the cluster's learned span (learnedMS, another
// checkpoint's), which only shortens the wait, so never past the
// estimate; else the estimate.
func (in rankClockInput) budget(learnedMS int64) time.Duration {
	est := clampMS(in.EstimateMS)
	switch {
	case in.SpanKnown:
		return spanBudget(in.SpanMS)
	case learnedMS > 0:
		return min(spanBudget(learnedMS), est)
	default:
		return est
	}
}

// groupClockBudget is the one budget every GPU rank of a group restore
// takes: the largest of the ranks' own budgets (rankClockInput.budget),
// never past restoreClockMax. An input that is not valid (no estimate, a
// negative span) fails it: left out, the budget could be too short for
// that rank.
//
// The ranks resume when their clocks reach the dump, a budget after CRIU
// started, and they start together; with budgets of their own they would
// resume apart, and the first would run, network locked, until the last
// had restored (the unlock comes once every pod has). A rank placed on a
// node without a restore of its checkpoint took the estimate, 1m52s, while
// the others took their last 41 s span: they waited 61 s, and the leader's
// workload exited before the unlock. A learned span bounded by each
// rank's own estimate split the ranks again: an SGLang disaggregated
// instance's decodes (estimate 115 s) resumed a minute before its prefill
// (learned 175 s), past the 60 s lease of the engines' etcd, and exited.
// So the driver works the budget out once, from every rank's input, and
// the ranks take it as given.
func groupClockBudget(ranks []rankClockInput, learnedMS int64) (time.Duration, error) {
	var b time.Duration
	for k, in := range ranks {
		if !in.valid() {
			return 0, fmt.Errorf("GPU rank %d has an invalid clock input %+v", k, in)
		}
		b = max(b, in.budget(learnedMS))
	}
	return min(b, restoreClockMax), nil
}

// restoreClockArgs is what CRIU is told about the restored clocks, and
// the budget: nothing without --timens-budget; CRIU's own restore as the
// budget, which CRIU waits out; or, through a GPU reload, gpuBudget, the
// whole restore, with every task left stopped for the GPU resume
// (rankClockBudget).
func restoreClockArgs(dir string, budgetSupported, throughGPU bool, gpuBudget time.Duration) ([]string, time.Duration) {
	switch {
	case !budgetSupported:
		return nil, 0
	case throughGPU:
		b := min(gpuBudget, restoreClockMax)
		return []string{"--timens-budget", strconv.FormatInt(b.Milliseconds(), 10), "--leave-stopped", "--timens-no-wait"}, b
	default:
		b := restoreClockBudget(dir)
		return []string{"--timens-budget", strconv.FormatInt(b.Milliseconds(), 10)}, b
	}
}

// gpuStoreBytes is the size of the GPU memory a restore of the checkpoint
// in dir loads: its gpushare chunk store.
func gpuStoreBytes(dir string) int64 {
	var n int64
	_ = filepath.WalkDir(filepath.Join(dir, "gpushare"), func(_ string, d fs.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			if fi, err := d.Info(); err == nil {
				n += fi.Size()
			}
		}
		return nil
	})
	return n
}

// recordRestoreSpan keeps what this restore of the checkpoint in dir took
// up to its GPU resume, without its wait for the clocks, for the budget of
// its next one: with the wait, each budget would grow from the last.
func recordRestoreSpan(dir string, d time.Duration) error {
	return os.WriteFile(filepath.Join(dir, restoreSpanFile), []byte(strconv.FormatInt(d.Milliseconds(), 10)+"\n"), 0o644) //nolint:gosec // dir is the agent's own checkpoint directory
}

// dumpedMonotonic reads, from the timens image of the checkpoint in dir,
// the CLOCK_MONOTONIC its tasks read when they were dumped, in nanoseconds.
func dumpedMonotonic(ctx context.Context, dir string) (int64, error) {
	imgs, err := filepath.Glob(filepath.Join(dir, "timens-*.img"))
	if err != nil || len(imgs) == 0 {
		return 0, fmt.Errorf("no timens image in %s", dir)
	}
	cctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	out, err := exec.CommandContext(cctx, "crit", "decode", "-i", imgs[0]).Output() //nolint:gosec // the image path is the agent's own
	if err != nil {
		return 0, fmt.Errorf("crit decode %s: %w", imgs[0], err)
	}
	return parseTimensMonotonic(out)
}

// parseTimensMonotonic reads the monotonic clock out of crit's JSON of a
// timens image.
func parseTimensMonotonic(b []byte) (int64, error) {
	var doc struct {
		Entries []struct {
			Monotonic *struct {
				Sec  int64 `json:"tv_sec"`
				Nsec int64 `json:"tv_nsec"`
			} `json:"monotonic"`
		} `json:"entries"`
	}
	if err := json.Unmarshal(b, &doc); err != nil {
		return 0, fmt.Errorf("parse timens: %w", err)
	}
	if len(doc.Entries) == 0 || doc.Entries[0].Monotonic == nil {
		return 0, fmt.Errorf("timens image has no monotonic clock")
	}
	m := doc.Entries[0].Monotonic
	if m.Sec < 0 || m.Nsec < 0 || m.Nsec >= int64(time.Second) {
		return 0, fmt.Errorf("timens image has an invalid monotonic clock %d.%09d", m.Sec, m.Nsec)
	}
	return m.Sec*int64(time.Second) + m.Nsec, nil
}

// parseTimensResumePIDs reads CRIU's list of the tasks to resume (the
// work directory's timensResumePIDsFile), pids in the pid namespace CRIU
// restored them in.
func parseTimensResumePIDs(b []byte) ([]int, error) {
	var pids []int
	for _, f := range strings.Fields(string(b)) {
		n, err := strconv.Atoi(f)
		if err != nil || n <= 0 {
			return nil, fmt.Errorf("%s: bad pid %q", timensResumePIDsFile, f)
		}
		pids = append(pids, n)
	}
	return pids, nil
}

// continueRestoredTasks resumes the tasks pids name, leaving out skip (the
// GPU processes, which their resume thawed). It returns how many it
// resumed, and fails when a task of the list is not there
// (restoredTasksToResume).
func continueRestoredTasks(procBase string, nsRef, criuNSRef int, pids, skip []int) (int, error) {
	tasks, err := restoredTasksToResume(procBase, nsRef, criuNSRef, pids, skip)
	if err != nil {
		return 0, err
	}
	n := 0
	for host, criuPID := range tasks {
		if kerr := syscall.Kill(host, syscall.SIGCONT); kerr != nil && kerr != syscall.ESRCH {
			return n, fmt.Errorf("resume task %d (pid %d where CRIU ran): %w", host, criuPID, kerr)
		}
		n++
	}
	return n, nil
}

// restoredTasksToResume returns the host pids of the tasks to resume, each
// with its pid in pids. The restored tasks live in the pid namespace of
// nsRef (the restored tree's); CRIU wrote their pids as it saw them, in the
// pid namespace it ran in, that of criuNSRef (the placeholder's): the same
// one for a tree restored in the placeholder's namespace, its parent for a
// tree restored in a nested one. skip names tasks by their pid in their
// own namespace (the GPU processes' saved pids). It fails when a task of
// pids is not there.
func restoredTasksToResume(procBase string, nsRef, criuNSRef int, pids, skip []int) (map[int]int, error) {
	ns, err := os.Readlink(filepath.Join(procBase, strconv.Itoa(nsRef), "ns", "pid"))
	if err != nil {
		return nil, fmt.Errorf("pid namespace of %d: %w", nsRef, err)
	}
	criuIDs, err := nsPIDs(procBase, criuNSRef)
	if err != nil {
		return nil, fmt.Errorf("pid namespace CRIU ran in (of %d): %w", criuNSRef, err)
	}
	level := len(criuIDs) - 1 // index in NSpid of a pid where CRIU ran
	want := map[int]bool{}
	for _, p := range pids {
		want[p] = true
	}
	skipped := map[int]bool{}
	for _, p := range skip {
		skipped[p] = true
	}
	ents, err := os.ReadDir(procBase)
	if err != nil {
		return nil, err
	}
	out := map[int]int{}
	for _, e := range ents {
		host, aerr := strconv.Atoi(e.Name())
		if aerr != nil || len(want) == 0 {
			continue
		}
		if l, lerr := os.Readlink(filepath.Join(procBase, e.Name(), "ns", "pid")); lerr != nil || l != ns {
			continue
		}
		ids, nerr := nsPIDs(procBase, host)
		if nerr != nil || len(ids) <= level || !want[ids[level]] {
			continue
		}
		delete(want, ids[level])
		if !skipped[ids[len(ids)-1]] {
			out[host] = ids[level]
		}
	}
	if len(want) > 0 {
		missing := make([]string, 0, len(want))
		for p := range want {
			missing = append(missing, strconv.Itoa(p))
		}
		sort.Strings(missing)
		return out, fmt.Errorf("restored tasks %s not found to resume", strings.Join(missing, ","))
	}
	return out, nil
}

func clockThroughGPUSupported(criuHelp, toolUsage string) bool {
	return criuSupportsTimensBudget(criuHelp) && strings.Contains(criuHelp, "--timens-no-wait") &&
		strings.Contains(toolUsage, "--clock-at")
}

// nodeLocalCheckpointFile is whether rel, a path in a checkpoint's
// directory, is this node's own record rather than part of the checkpoint:
// the checkpoint manifest leaves it out, a fetch from a peer skips it, and
// a done fetch over any tier drops it (endLocalFetch).
// A copy of another node's restoreSpanFile would make a node new to the
// checkpoint look restored: it would budget with the other node's span and
// record no sample of its own.
func nodeLocalCheckpointFile(rel string) bool {
	return filepath.ToSlash(filepath.Clean(rel)) == restoreSpanFile
}

// hasRestoreSpan is whether this node has a restore of the checkpoint in
// dir on record (restoreSpanFile) that restoreSpanBudget can use.
func hasRestoreSpan(dir string) bool {
	b, err := os.ReadFile(filepath.Join(dir, restoreSpanFile)) //nolint:gosec // dir is the agent's own checkpoint directory
	if err != nil {
		return false
	}
	ms, err := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
	return err == nil && ms >= 0
}

// errNoGroupClockBudget refuses a GPU rank of a group restore whose
// request carries no clock budget (a driver from before
// groupRestoreClockBudgetMs): a budget of its own could resume it apart
// from the other ranks (groupClockBudget).
var errNoGroupClockBudget = errors.New("criu-v2: a GPU rank of a group restore needs the group's clock budget from its driver (groupRestoreClockBudgetMs); refusing the restore rather than resume it on a budget of its own")

// rankClockBudget is the clock budget of a restore through a GPU reload of
// the checkpoint in dir. A GPU rank of a group restore takes the driver's
// one budget as given (groupClockBudget). A restore on its own takes this
// node's (rankClockInput.budget), with the cluster's learned span when it
// is the first of the checkpoint on this node.
func (a *Agent) rankClockBudget(ctx context.Context, dir string, md *CheckpointMetadata, group restoreV2Group, firstOnNode bool, log *logrus.Entry) (time.Duration, error) {
	if group.Session != "" {
		if group.ClockBudget <= 0 {
			return 0, errNoGroupClockBudget
		}
		log.WithField("groupBudget", group.ClockBudget.Round(time.Second).String()).
			Info("criu-v2: budgeting the clocks with the group's one budget, as every GPU rank of the instance does")
		return min(group.ClockBudget, restoreClockMax), nil
	}
	learned := noLearnedSpan
	if firstOnNode {
		if gpu, members, size := checkpointShape(md); gpu != "" {
			if ms, ok := a.learnedRestoreSpan(ctx, gpu, members, size); ok {
				learned = ms
				log.WithField("learnedSpanMs", ms).Info("criu-v2: no restore of this checkpoint on this node yet; budgeting the clocks with the cluster's learned span")
			}
		}
	}
	return restoreClockInputOf(dir).budget(learned), nil
}

// restoreClockInputHandler answers a group restore's driver with this
// node's rankClockInput for a checkpoint: its last restore here and its
// estimate, which only this node can work out (the CRIU images and GPU
// memory it holds).
func (a *Agent) restoreClockInputHandler(w http.ResponseWriter, r *http.Request) {
	id := mux.Vars(r)["id"]
	if err := validPathSegment("checkpointId", id); err != nil {
		failErr(w, http.StatusBadRequest, err, codeRequestInvalid)
		return
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	if fi, err := os.Stat(dir); err != nil || !fi.IsDir() {
		fail(w, http.StatusNotFound, codeNotFound)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(restoreClockInputOf(dir))
}
