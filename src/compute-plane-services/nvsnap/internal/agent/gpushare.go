/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package agent

// gpushare: checkpoint/restore of workloads whose processes share GPU
// memory (NCCL P2P and NVLS, CUDA IPC, page-locked host memory). The workload
// runs with libnvsnap_gpushare.so preloaded (the webhook places it, see
// internal/webhook/gpushare.go). Around the criu-v2 dump, nvsnap-gpu-suspend
// releases the shared memory to chunk files and checkpoints the driver state
// of every process; CRIU then dumps the CPU side only, without the CUDA
// plugin. Restore runs CRIU, then nvsnap-gpu-suspend resume. See
// docs/design/GPUSHARE.md.

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	// gpushareLibName is the preload library a workload runs under.
	gpushareLibName = "libnvsnap_gpushare.so"
	// gpushareToolName drives it; staged into the container with criu.
	gpushareToolName = "nvsnap-gpu-suspend"
	// GPUShareStoreInContainer is where the workload sees its chunk store.
	// The webhook mounts a per-pod node-local directory here; a restore
	// placeholder mounts the checkpoint's copy at the same path, because
	// the restored processes keep the path they saved to.
	GPUShareStoreInContainer = webhook.GPUShareStorePath
	// gpushareGPUMapFile, in the store root, lists the capture's GPU UUIDs.
	gpushareGPUMapFile = "gpus"
	// GPUShareCheckpointSubdir is where a checkpoint keeps its store copy,
	// relative to the checkpoint directory.
	GPUShareCheckpointSubdir = "gpushare"
	// GPUSharePodStoresSubdir holds the per-pod stores under the node-local
	// checkpoint root (the webhook mounts <root>/<this>/<pod-uid>).
	GPUSharePodStoresSubdir = "gpushare-pods"
)

// ErrCaptureInProgress is returned when a checkpoint of the same container
// is already running.
var ErrCaptureInProgress = errors.New("a checkpoint of this workload is already in progress")

// GPUShareInfo records how a gpushare checkpoint was taken; restore needs it.
type GPUShareInfo struct {
	// PIDs are the namespace pids nvsnap-gpu-suspend suspended, leader
	// first. CRIU restores the same pids, so resume addresses the same set.
	PIDs []int `json:"pids"`
	// StorePath is the chunk store path inside the workload's mount
	// namespace (GPUShareStoreInContainer at capture time).
	StorePath string `json:"storePath"`
	// LibPath is where the processes mapped the shim from; a placeholder
	// must provide the same file at the same path.
	LibPath string `json:"libPath"`
	// ModelExpress: the capture paused ModelExpress in PIDs (mx-pause); a
	// restore resumes it once their GPU launches run (gpushare_mx.go).
	ModelExpress bool `json:"modelExpress,omitempty"`
	// NIXL: the capture paused the NIXL KV connector in PIDs (nixl-pause);
	// a restore resumes it, and fails if it cannot (gpushare_nixl.go).
	NIXL bool `json:"nixl,omitempty"`
	// NIXLPIDs are the pids among PIDs whose connector the pause released
	// (every pid but those that answered "ok no ..."). A resume addresses
	// each of them, with or without a control socket then, and fails
	// unless each answers ok. Empty in a checkpoint from before it was
	// recorded: the resume then addresses the pids with a socket.
	NIXLPIDs []int `json:"nixlPIDs,omitempty"`
}

// gpushareProc is what the dump needs to know about one process.
type gpushareProc struct {
	hostPID, nsPID int
	shim           bool   // maps libnvsnap_gpushare.so
	gpu            bool   // maps or holds a /dev/nvidia* device
	libPath        string // path the shim is mapped from
}

// gpushareTargets inspects every process of the session that will be dumped
// (session leader sessionHostPID, host pid numbering under procBase). It
// returns the namespace pids to suspend (those that load the shim and use
// the GPU, leader first) and the shim path, with ok=false when there are
// none (a plain criu-v2 capture).
// A process that uses the GPU without the shim cannot be checkpointed this
// way, since the driver state it holds would reach CRIU unsuspended; that is
// an error, not a fallback.
func gpushareTargets(procBase string, sessionHostPID int) (nsPIDs []int, libPath string, ok bool, err error) {
	entries, err := os.ReadDir(procBase)
	if err != nil {
		return nil, "", false, err
	}
	procs := make([]gpushareProc, 0, 8)
	for _, e := range entries {
		pid, perr := strconv.Atoi(e.Name())
		if perr != nil {
			continue
		}
		sid, serr := sessionID(procBase, pid)
		if serr != nil || sid != sessionHostPID {
			continue
		}
		p := gpushareProc{hostPID: pid}
		p.shim, p.gpu, p.libPath = scanMaps(filepath.Join(procBase, e.Name(), "maps"))
		if !p.gpu {
			p.gpu = holdsNvidiaFD(filepath.Join(procBase, e.Name(), "fd"))
		}
		if !p.shim && !p.gpu {
			continue
		}
		if p.nsPID, err = nsPidOf(procBase, pid); err != nil {
			return nil, "", false, fmt.Errorf("namespace pid of %d: %w", pid, err)
		}
		procs = append(procs, p)
	}
	var bare []string
	for _, p := range procs {
		if p.shim {
			ok = true
			if libPath == "" {
				libPath = p.libPath
			}
		} else if p.gpu {
			bare = append(bare, strconv.Itoa(p.hostPID))
		}
	}
	if !ok {
		return nil, "", false, nil
	}
	if len(bare) > 0 {
		return nil, "", false, fmt.Errorf("gpushare: process(es) %s use the GPU without %s; "+
			"every GPU process of the workload must run under it (LD_PRELOAD)", strings.Join(bare, ","), gpushareLibName)
	}
	sort.Slice(procs, func(i, j int) bool {
		if (procs[i].hostPID == sessionHostPID) != (procs[j].hostPID == sessionHostPID) {
			return procs[i].hostPID == sessionHostPID
		}
		return procs[i].nsPID < procs[j].nsPID
	})
	// Only processes with GPU state are suspended. Others that inherited the
	// preload (the API server, multiprocessing helpers) hold no CUDA context;
	// the driver checkpoint API refuses them, and plain CRIU dumps them as is.
	for _, p := range procs {
		if p.shim && p.gpu {
			nsPIDs = append(nsPIDs, p.nsPID)
		}
	}
	if len(nsPIDs) == 0 {
		return nil, "", false, nil
	}
	return nsPIDs, libPath, true, nil
}

// scanMaps reports whether a process maps the shim (and from where) and
// whether it maps an NVIDIA device.
func scanMaps(path string) (shim, gpu bool, libPath string) {
	f, err := os.Open(path)
	if err != nil {
		return false, false, ""
	}
	defer func() { _ = f.Close() }()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := sc.Text()
		i := strings.Index(line, "/")
		if i < 0 {
			continue
		}
		p := strings.TrimSuffix(line[i:], " (deleted)")
		switch {
		case filepath.Base(p) == gpushareLibName:
			shim = true
			libPath = p
		case strings.HasPrefix(p, "/dev/nvidia"):
			gpu = true
		}
	}
	return shim, gpu, libPath
}

// holdsNvidiaFD reports whether a process has an NVIDIA device open.
func holdsNvidiaFD(fdDir string) bool {
	fds, err := os.ReadDir(fdDir)
	if err != nil {
		return false
	}
	for _, fd := range fds {
		if t, err := os.Readlink(filepath.Join(fdDir, fd.Name())); err == nil && strings.HasPrefix(t, "/dev/nvidia") {
			return true
		}
	}
	return false
}

// gpushareTool runs nvsnap-gpu-suspend inside the namespaces of the
// container whose init is hostPID. The tool talks to each process's control
// socket and checks that the peer is the process itself, so it must run in
// the workload's pid namespace (-p) as well as its network namespace (-n,
// abstract unix sockets) and mount namespace (-m, the store path).
func gpushareTool(ctx context.Context, hostPID int, timeout time.Duration, args ...string) (string, error) {
	return gpushareToolEnv(ctx, hostPID, nil, timeout, args...)
}

// gpushareToolEnv is gpushareTool with extra environment for the tool.
func gpushareToolEnv(ctx context.Context, hostPID int, env []string, timeout time.Duration, args ...string) (string, error) {
	nsArgs, files, err := nsenterByFD(hostProcBase(), hostPID, []string{"mnt", "pid", "net", "ipc", "uts"}, true, 3)
	if err != nil {
		return "", fmt.Errorf("%s: enter the workload's namespaces: %w", gpushareToolName, err)
	}
	defer closeFiles(files)
	nsArgs = append(append(nsArgs, "--", v2BinDirInContainer+"/"+gpushareToolName), args...)
	cctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(cctx, "nsenter", nsArgs...) //nolint:gosec // fixed binary; args are descriptors and tool verbs built here
	cmd.ExtraFiles = files
	cmd.Env = append([]string{"PATH=/usr/sbin:/usr/bin:/sbin:/bin", "HOME=/root"}, env...)
	return runTool(cmd, args)
}

// gpushareNoProgress is how long a run of nvsnap-gpu-suspend may print
// nothing before it is taken as stalled and stopped. The tool prints a line
// per pid as each step ends; the longest legitimate silence is one pid's
// release or load of its share of the store (seconds here, minutes for a
// large model from a cold store). A resume that waited on a process whose
// CUDA restore had been skipped printed nothing for 51 minutes, with the
// workload frozen, until the pod was deleted. A variable for tests.
var gpushareNoProgress = 10 * time.Minute

// runTool runs cmd, the tool with args (its context carries the run's
// deadline): a run that prints nothing on stdout or stderr for
// gpushareNoProgress is stopped as stalled, its whole process group killed,
// and fails with that cause.
func runTool(cmd *exec.Cmd, args []string) (string, error) {
	// nsenter -p forks the tool: a deadline or a cancel must stop the tool
	// itself, not leave it running unseen behind a killed nsenter.
	killGroupOnCancel(cmd)
	// Stdout only is returned (the GPU map is read from it); stderr joins
	// it in the error so a failure carries the tool's own explanation.
	var out, errOut bytes.Buffer
	p := &progress{last: time.Now()}
	cmd.Stdout, cmd.Stderr = &progressWriter{&out, p}, &progressWriter{&errOut, p}
	if err := cmd.Start(); err != nil {
		return "", &toolError{args: args, err: err}
	}
	stalled := make(chan struct{})
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	tick := time.NewTicker(min(gpushareNoProgress/10, 10*time.Second))
	defer tick.Stop()
	for {
		select {
		case err := <-done:
			// A run that exited on its own in the instant the limit fired
			// keeps its success; only a failure is the stall's.
			if err != nil {
				select {
				case <-stalled:
					err = fmt.Errorf("printed nothing for %s: stalled, stopped: %w", gpushareNoProgress, err)
				default:
				}
			}
			// The result line, when the tool prints one, decides the
			// outcome; without it (a tool that predates it) the exit
			// status and the text do, as before.
			res, st, why := checkToolResult(errOut.String(), err, args...)
			if err == nil && (st == resultMalformed || st == resultValid && res.Outcome != resultOK) {
				err = fmt.Errorf("%w: %s", errToolResult, cmp.Or(why, "outcome "+res.Outcome))
			}
			if err != nil {
				return out.String(), &toolError{args: args, err: err, out: boundOutput(out.String() + errOut.String()),
					result: res, resultState: st}
			}
			return out.String(), nil
		case <-tick.C:
			if p.since() >= gpushareNoProgress {
				select {
				case <-stalled:
				default:
					close(stalled)
					_ = cmd.Cancel()
				}
			}
		}
	}
}

// progress is when a tool run last printed.
type progress struct {
	mu   sync.Mutex
	last time.Time
}

func (p *progress) since() time.Duration {
	p.mu.Lock()
	defer p.mu.Unlock()
	return time.Since(p.last)
}

// progressWriter records a write to w as progress.
type progressWriter struct {
	w io.Writer
	p *progress
}

func (pw *progressWriter) Write(b []byte) (int, error) {
	pw.p.mu.Lock()
	pw.p.last = time.Now()
	n, err := pw.w.Write(b)
	pw.p.mu.Unlock()
	return n, err
}

// toolError is a failed run of nvsnap-gpu-suspend. Its message leads with
// what failed, every distinct failure line with how often it was printed,
// so the cause survives the cuts a group record makes (memberFailure keeps
// a member's first third and its end); then the command and the output's
// last lines. out, the whole output, is kept with a failed capture's logs
// (writeToolOutput).
type toolError struct {
	args []string
	err  error
	out  string
	// result is the tool's result line, as resultState says.
	result      toolResult
	resultState resultState
}

func (e *toolError) Error() string {
	head := gpushareToolName + " " + toolVerb(e.args) + ": " + e.err.Error()
	if f := toolFailures(e.out); f != "" {
		head += ": " + f
	}
	return fmt.Sprintf("%s (command: %s %s; output: %s)", head, gpushareToolName, strings.Join(e.args, " "), lastLines(e.out, 8))
}

func (e *toolError) Unwrap() error { return e.err }

// toolOutputMax bounds the output a toolError keeps.
const toolOutputMax = 4 << 20

// boundOutput keeps the end of s when it is longer than toolOutputMax.
func boundOutput(s string) string {
	if len(s) <= toolOutputMax {
		return s
	}
	return "… " + s[len(s)-toolOutputMax:]
}

// toolVerb is the tool's command among args: the first that is not a flag
// or a flag's value.
func toolVerb(args []string) string {
	for i := 0; i < len(args); i++ {
		a := args[i]
		if strings.HasPrefix(a, "--") {
			if !strings.Contains(a, "=") && !toolBoolFlags[a] {
				i++ // its value
			}
			continue
		}
		return a
	}
	return ""
}

// toolBoolFlags are the tool's flags that take no value.
var toolBoolFlags = map[string]bool{"--hold-gate": true}

// toolFailureLine is a line of the tool's output that reports a failure:
// a process's error reply ("pid=1152 quiesce: err busy (…)") or the tool's
// own account of one.
var toolFailureLine = regexp.MustCompile(`^pid=\d+ [^:]+: err |failed|cannot |rolling back`)

// toolFailureMax bounds the distinct failure lines toolFailures reports.
const toolFailureMax = 8

// toolFailures is every distinct failure line of out, in the order first
// printed, each with how many times it was (a quiesce retried every 250 ms
// prints the same busy reply hundreds of times); "" when there is none.
func toolFailures(out string) string {
	var order []string
	count := map[string]int{}
	for _, l := range strings.Split(out, "\n") {
		l = strings.TrimSpace(l)
		if l == "" || isToolResultLine(l) || !toolFailureLine.MatchString(l) {
			continue
		}
		if count[l] == 0 {
			order = append(order, l)
		}
		count[l]++
	}
	more := 0
	if len(order) > toolFailureMax {
		more = len(order) - toolFailureMax
		order = order[:toolFailureMax]
	}
	parts := make([]string, 0, len(order)+1)
	for _, l := range order {
		if n := count[l]; n > 1 {
			l += fmt.Sprintf(" (%d times)", n)
		}
		parts = append(parts, l)
	}
	if more > 0 {
		parts = append(parts, fmt.Sprintf("%d more", more))
	}
	return strings.Join(parts, " | ")
}

// killGroupOnCancel makes the cancel of cmd's context (a deadline, a
// caller gone) kill cmd's whole process group: what it forked too.
func killGroupOnCancel(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error { return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) }
	cmd.WaitDelay = 10 * time.Second
}

// gpushareResumeDeadline bounds a GPU resume: loading a large model's GPU
// memory back takes minutes.
const gpushareResumeDeadline = 60 * time.Minute

// gpushareToolRun runs the tool; tests replace it.
var gpushareToolRun = gpushareToolEnv

// gpushareSuspend saves the GPU memory of pids to the store and checkpoints
// their driver state, then hands them to CRIU stopped. It returns the GPU
// map (UUIDs of the GPUs the workload saw, in order) for the checkpoint:
// a restore onto other physical GPUs maps them with resume --gpu-map.
//
// suspended reports that the source is left suspended, whatever err says:
// once the suspend succeeded, a failure after it (the stop) still leaves
// the caller a source to resume. A suspend whose outcome is not known is
// reported as errSourceLeftSuspended, not as suspended: resuming a source
// in an unknown state could do more harm than replacing it.
//
// syncOpen, with fabricDir, is the --sync-open of the suspend's own
// rollback (syncOpenFor): rolled back after a release, the source holds
// its GPU launches until every node has resumed, as its in-place resume
// would.
func gpushareSuspend(ctx context.Context, hostPID int, pids []int, fabricDir string, syncOpen time.Duration, log *logrus.Entry) (gpus string, suspended bool, err error) {
	store := GPUShareStoreInContainer
	gpus, err = gpushareToolRun(ctx, hostPID, podGPUEnv(hostPID), time.Minute, "gpus")
	if err != nil {
		return "", false, err
	}
	// The per-pid chunk lists go in the store root: the mount guarantees it
	// exists, while a subdirectory would have to be created inside the
	// workload's mount namespace, which the agent cannot do through
	// /proc/<pid>/root (and the tool does not create --ckpt-dir).
	args := gpushareSuspendArgs(store, fabricDir, syncOpen, pids)
	t0 := time.Now()
	// The suspend runs to its end even when the capture is cancelled (its
	// client went away, the group's driver timed out): killed half-way, it
	// would leave the source in a state nothing records. nsenter forks the
	// tool, so a cancel would kill only nsenter and lose the tool's result.
	out, err := gpushareToolRun(context.WithoutCancel(ctx), hostPID, nil, 30*time.Minute, args...)
	if err != nil {
		return "", false, suspendFailure(err)
	}
	log.WithFields(logrus.Fields{"pids": pids, "duration": time.Since(t0).Round(time.Millisecond).String()}).
		Info("gpushare: suspended " + lastLines(out, 1))
	if _, err := gpushareToolRun(ctx, hostPID, nil, 2*time.Minute, append([]string{"stop"}, intsToStrings(pids)...)...); err != nil {
		return "", true, err
	}
	return gpus, true, nil
}

// suspendRollbackFailed is what the tool prints when a suspend failed and
// its rollback did too (nvsnap-gpu-suspend.c, undo).
const suspendRollbackFailed = "suspend failed and so did the rollback"

// suspendFailure is how a failed suspend left the source. A suspend that
// did not exit (it timed out and was killed) left it in a state nobody
// knows. One that exited says how it left the source in its result line:
// "resumed" (rolled back, or never touched) or another state, which the
// caller replaces; an unreadable line is an unknown state, replaced too.
// A tool without the line rolls back on any failure, so it left the
// workload as it was unless its text says its rollback failed. A tool
// that never started changed nothing.
func suspendFailure(err error) error {
	var ee *exec.ExitError
	hasExitErr := errors.As(err, &ee)
	if hasExitErr && !ee.Exited() {
		return fmt.Errorf("%w: the suspend did not finish: %w", errSourceLeftSuspended, err)
	}
	if res := sourceFromResult(err); res != nil {
		return res
	}
	if hasExitErr && strings.Contains(err.Error(), suspendRollbackFailed) {
		return fmt.Errorf("%w: the suspend's rollback failed: %w", errSourceLeftSuspended, err)
	}
	return err
}

// gpushareResume restores the driver state of pids, loads their saved GPU
// memory, re-creates the shared mappings and lets them run. gpuMap, when
// set, maps the capture's GPUs onto the ones visible here. syncOpen, with
// fabricDir, holds their GPU launches until every node of the instance has
// resumed, waiting at most syncOpen for the driver's verdict (--sync-open;
// fabricOpener). Zero: they go through at once, as before.
func gpushareResume(ctx context.Context, hostPID int, pids []int, gpuMap, fabricDir string, syncOpen time.Duration, log *logrus.Entry) error {
	_, err := gpushareResumeWithGPUsOf(ctx, hostPID, hostPID, pids, gpuMap, fabricDir, false, syncOpen, 0, log)
	return err
}

// gpushareResumeWithGPUsOf resumes pids, entered through hostPID, on the
// GPUs of gpusPID's pod. They differ for a tree restored into a nested pid
// namespace: its processes still carry the source pod's GPU environment.
// holdGate keeps their GPU launches waiting until gpushareOpen: the pods of
// a group open only once every one of them has resumed, so no node launches
// into memory another node is still rebinding (see gpushareOpen). clockAt,
// when set, is the CLOCK_MONOTONIC their dump recorded: the tool thaws them
// only once their clocks have reached it (restore_clock_gpu.go); it
// returns how long the tool waited for that.
func gpushareResumeWithGPUsOf(ctx context.Context, hostPID, gpusPID int, pids []int, gpuMap, fabricDir string, holdGate bool, syncOpen time.Duration, clockAt int64, log *logrus.Entry) (time.Duration, error) {
	env := podGPUEnv(gpusPID)
	if env == nil && gpusPID != hostPID {
		// No UUIDs in NVIDIA_VISIBLE_DEVICES (GPUs given as device nodes,
		// e.g. CDI): the pod's GPUs are the nodes in its own /dev. The
		// restored tree's /dev can also hold the node's other GPUs, which
		// the tool would map onto first and the pod may not open.
		gpus, err := gpushareTool(ctx, gpusPID, time.Minute, "gpus")
		if err != nil {
			return 0, err
		}
		env = cudaVisibleEnv(gpus)
	}
	env = append(env, resumeDiagEnv()...)
	args := gpushareResumeArgs(gpuMap, fabricDir, holdGate, syncOpen, clockAt, pids)
	t0 := time.Now()
	out, err := gpushareToolRun(ctx, hostPID, env, gpushareResumeDeadline, args...)
	if err != nil {
		return 0, err
	}
	log.WithFields(logrus.Fields{"pids": pids, "duration": time.Since(t0).Round(time.Millisecond).String()}).
		Info("gpushare: resumed " + lastLines(out, 1))
	if err := resumeOutputErr(out); err != nil {
		return 0, err
	}
	// Each pid's remap reply: what it remapped, and where the time went
	// (host register, imports, map, multicast).
	for _, l := range remapReplies(out) {
		log.Info("gpushare: " + l)
	}
	if clockAt <= 0 {
		return 0, nil
	}
	// Each pid's distance from the dumped clock when it was thawed:
	// "behind" means it waited for it, "past" that the restore overran its
	// clock budget (restore_clock_gpu.go).
	for _, l := range strings.Split(out, "\n") {
		if clockLine.MatchString(l) {
			log.Info("gpushare: " + strings.TrimSpace(l))
		}
	}
	return clockWaited(out), nil
}

// remapLine is the tool's report of one pid's reply to remap.
var remapLine = regexp.MustCompile(`^pid=\d+ remap `)

// remapReplies returns the remap reply lines of a resume's output, whole.
func remapReplies(out string) []string {
	var lines []string
	for _, l := range strings.Split(out, "\n") {
		if l = strings.TrimSpace(l); remapLine.MatchString(l) {
			lines = append(lines, l)
		}
	}
	return lines
}

// clockLine is the tool's report of a pid's clock at its thaw.
var clockLine = regexp.MustCompile(`pid=\d+ clock ([0-9.]+)s (behind|past) the dump`)

// clockWaited is how long a resume waited for the dumped clock: the
// largest "behind" of its pids (they wait one after another, so the first
// waits for all of them).
func clockWaited(out string) time.Duration {
	var w time.Duration
	for _, m := range clockLine.FindAllStringSubmatch(out, -1) {
		if m[2] != "behind" {
			continue
		}
		if s, err := strconv.ParseFloat(m[1], 64); err == nil && time.Duration(s*float64(time.Second)) > w {
			w = time.Duration(s * float64(time.Second))
		}
	}
	return w
}

// gpushareQuiesceTimeout is how long a suspend tries to quiesce the GPU
// work of every pid (and, in a group, of every node) before it gives up
// and rolls back. The tool measures it in wall-clock time; across nodes the
// vote driver ends the session at it (driveFabric VoteDeadline). An
// attempt that finds a pid busy takes about 2 to 4 s (the library waits
// 2 s for the work to drain, then the nodes vote), so this is 30 to 60
// attempts.
const gpushareQuiesceTimeout = 2 * time.Minute

// gpushareSuspendArgs builds the suspend command line. fabricDir, when set,
// joins a multi-node session (--fabric-map, see gpushare_fabric.go);
// syncOpen goes with it only (see gpushareSuspend).
func gpushareSuspendArgs(store, fabricDir string, syncOpen time.Duration, pids []int) []string {
	args := []string{"--timeout-ms", strconv.FormatInt(gpushareQuiesceTimeout.Milliseconds(), 10), "--store", store, "--ckpt-dir", store}
	if fabricDir != "" {
		args = append(args, "--fabric-map", fabricDir)
		if syncOpen > 0 {
			args = append(args, "--sync-open", strconv.FormatInt(syncOpen.Milliseconds(), 10))
		}
	}
	return append(append(args, "suspend"), intsToStrings(pids)...)
}

// gpushareSyncOpenWait is how long a node's tool waits, resumed in place
// with its GPU launches held, for the driver's open verdict: the driver's
// deadline (fabricOpenDeadline) and a minute, so that the driver, not the
// tool, ends the wait unless the driver is gone. Then it opens anyway.
const gpushareSyncOpenWait = fabricOpenDeadline + time.Minute

// gpushareSyncOpenSupported reports whether the GPU tool (its binary's
// text) has --sync-open; a tool from before it would take the option for
// its command. "" (the text could not be read) is false.
func gpushareSyncOpenSupported(toolText string) bool {
	return strings.Contains(toolText, "--sync-open")
}

// openUnsyncedText is what the tool prints when it let a node's GPU
// launches through before every node reported resumed: the driver answered
// "abort", or did not answer in time (nvsnap-gpu-suspend.c, open_synced).
const openUnsyncedText = "GPU launches let through before every node resumed"

// resumeOutputErr fails a resume whose tool let the GPU launches through
// before every node had resumed. The workload runs, its gates open: a
// stalled resume (it may hang on memory another node had not bound yet),
// not a source left suspended.
func resumeOutputErr(out string) error {
	for _, l := range strings.Split(out, "\n") {
		if l = strings.TrimSpace(l); strings.Contains(l, openUnsyncedText) {
			return fmt.Errorf("%w: %s", errResumeStalled, l)
		}
	}
	return nil
}

// gpushareResumeArgs builds the resume command line. syncOpen goes with
// fabricDir only (see gpushareResume).
func gpushareResumeArgs(gpuMap, fabricDir string, holdGate bool, syncOpen time.Duration, clockAt int64, pids []int) []string {
	var args []string
	if holdGate {
		args = append(args, "--hold-gate")
	}
	if clockAt > 0 {
		args = append(args, "--clock-at", strconv.FormatInt(clockAt, 10))
	}
	if gpuMap != "" {
		args = append(args, "--gpu-map", gpuMap)
	}
	if fabricDir != "" {
		args = append(args, "--fabric-map", fabricDir)
		if syncOpen > 0 {
			args = append(args, "--sync-open", strconv.FormatInt(syncOpen.Milliseconds(), 10))
		}
	}
	return append(append(args, "resume"), intsToStrings(pids)...)
}

// gpushareHoldGateSupported reports whether the GPU tool (its binary's
// text, gpuToolText) has resume --hold-gate and open; tools from before the
// gate reject the option. "" (the text could not be read) is false.
func gpushareHoldGateSupported(toolText string) bool {
	return strings.Contains(toolText, "--hold-gate") &&
		strings.Contains(toolText, "let the pids' GPU launches through")
}

// gpushareOpen lets the GPU launches of pids, resumed with holdGate,
// through. A group's pods resume on their own nodes, each rebinding its
// share of the memory multicast across nodes; one that launched first
// could write to a GPU not bound yet, and the kernel waiting on that write
// would spin for good (2026-10-23, TP=8 over 2 GB300 nodes). Processes of
// a capture made before the hold opened at resume, which open accepts.
func gpushareOpen(ctx context.Context, hostPID int, pids []int, log *logrus.Entry) error {
	t0 := time.Now()
	out, err := gpushareTool(ctx, hostPID, 2*time.Minute, append([]string{"open"}, intsToStrings(pids)...)...)
	if err != nil {
		return err
	}
	log.WithFields(logrus.Fields{"pids": pids, "duration": time.Since(t0).Round(time.Millisecond).String()}).
		Info("gpushare: opened " + lastLines(out, 1))
	return nil
}

// openHeldGPUOnUnlock ends a group rank's wait for the instance's verdict
// (verdict and err, from awaitUnlock): only "unlock" lets its held GPU
// launches through, by open. On an error or an abort they stay held: another
// rank may not have rebound its memory, so a launch could spin as
// gpushareOpen says, and the failed instance's pods are deleted (failGroup).
func openHeldGPUOnUnlock(session, verdict string, err error, open func() error) error {
	if err != nil {
		return err
	}
	if verdict != fabricVerdictUnlock {
		return fmt.Errorf("criu-v2: group restore %s aborted: another pod of the instance failed to restore; this pod stays locked, its GPU launches held, until it is deleted", session)
	}
	if err := open(); err != nil {
		return fmt.Errorf("gpushare open: %w", err)
	}
	return nil
}

func intsToStrings(v []int) []string {
	out := make([]string, len(v))
	for i, n := range v {
		out[i] = strconv.Itoa(n)
	}
	return out
}

func lastLines(s string, n int) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, " | ")
}

// gpushareRestoreMounts returns the extra volumeMounts and volumes (YAML,
// indented for the placeholder manifest) a gpushare checkpoint needs: the
// node bundle where the processes mapped the shim from, and the
// checkpoint's chunk store at the path they saved to.
func (a *Agent) gpushareRestoreMounts(m *CheckpointMetadata, checkpointID string) (mounts, volumes string) {
	gs := m.GPUShare
	if gs == nil {
		return "", ""
	}
	bundleRoot := a.config.Webhook.HostBundleRoot
	if bundleRoot == "" {
		bundleRoot = defaultHostBundleRoot
	}
	libDir := filepath.Dir(gs.LibPath)
	mounts = fmt.Sprintf(`
        - name: nvsnap-gpushare-lib
          mountPath: %s
          readOnly: true
        - name: nvsnap-gpushare-store
          mountPath: %s`, libDir, gs.StorePath)
	volumes = fmt.Sprintf(`
    - name: nvsnap-gpushare-lib
      hostPath:
        path: %s/nvsnap
        type: Directory
    - name: nvsnap-gpushare-store
      hostPath:
        path: %s
        type: Directory`, bundleRoot, filepath.Join(a.checkpointHostRoot(), checkpointID, GPUShareCheckpointSubdir))
	return mounts, volumes
}

// gpushareGPUCount is the number of GPUs the checkpoint was taken on (lines
// of its GPU map), at least 1.
func gpushareGPUCount(gpuMap string) int {
	b, err := os.ReadFile(gpuMap)
	if err != nil {
		return 1
	}
	n := 0
	for _, l := range strings.Split(string(b), "\n") {
		if strings.TrimSpace(l) != "" {
			n++
		}
	}
	if n == 0 {
		return 1
	}
	return n
}

// defaultHostBundleRoot matches the agent DaemonSet's nvsnap-bundle-stage
// destination.
const defaultHostBundleRoot = webhook.DefaultHostBundleRoot

// checkpointHostRoot is the node path behind the agent's checkpoint
// directory: what a pod's hostPath volume must name. The agent's own
// CheckpointDir is the in-container mount and does not exist on the node.
func (a *Agent) checkpointHostRoot() string {
	if a.config.CheckpointHostDir != "" {
		return a.config.CheckpointHostDir
	}
	return a.config.CheckpointDir
}

// podGPUEnv limits the tool to the GPUs Kubernetes allocated to the pod
// whose init is hostPID. A privileged container (every restore placeholder)
// sees all of the node's GPUs, and the tool maps a checkpoint onto the GPUs
// it sees, in order; without this it would pick the node's first GPUs
// rather than the pod's. The device plugin records the allocation as UUIDs
// in NVIDIA_VISIBLE_DEVICES on the pod's processes.
func podGPUEnv(hostPID int) []string {
	procBase := "/proc"
	if _, err := os.Stat("/host/proc"); err == nil {
		procBase = "/host/proc"
	}
	if v := visibleGPUUUIDs(filepath.Join(procBase, strconv.Itoa(hostPID), "environ")); v != "" {
		return []string{"CUDA_VISIBLE_DEVICES=" + v}
	}
	return nil
}

// gpushareResumeDiagVar selects a diagnostic the tool runs at resume
// (see docker/agent/gpushare). The tool runs with an empty environment, so
// the agent passes it on from its own, when it is set.
const gpushareResumeDiagVar = "NVSNAP_GPUSHARE_RESUME_DIAG"

// resumeDiagEnv returns the agent's gpushareResumeDiagVar for the tool, or
// nil when it is not set.
func resumeDiagEnv() []string {
	if v := os.Getenv(gpushareResumeDiagVar); v != "" {
		return []string{gpushareResumeDiagVar + "=" + v}
	}
	return nil
}

// cudaVisibleEnv limits the tool to the GPUs of `nvsnap-gpu-suspend gpus`
// output (one UUID per line), or is nil when it lists none.
func cudaVisibleEnv(gpus string) []string {
	if uuids := strings.Fields(gpus); len(uuids) > 0 {
		return []string{"CUDA_VISIBLE_DEVICES=" + strings.Join(uuids, ",")}
	}
	return nil
}

// visibleGPUUUIDs returns NVIDIA_VISIBLE_DEVICES from an environ file when
// it lists GPU UUIDs (not "all", "void" or indices).
func visibleGPUUUIDs(environ string) string {
	b, err := os.ReadFile(environ)
	if err != nil {
		return ""
	}
	for _, kv := range strings.Split(string(b), "\x00") {
		v, ok := strings.CutPrefix(kv, "NVIDIA_VISIBLE_DEVICES=")
		if !ok {
			continue
		}
		for _, u := range strings.Split(v, ",") {
			if !strings.HasPrefix(strings.TrimSpace(u), "GPU-") {
				return ""
			}
		}
		return v
	}
	return ""
}

// gpushareLoadedBy reports whether any of the host pids maps the shim.
func gpushareLoadedBy(hostPIDs []int) bool {
	procBase := "/proc"
	if _, err := os.Stat("/host/proc"); err == nil {
		procBase = "/host/proc"
	}
	for _, pid := range hostPIDs {
		if shim, _, _ := scanMaps(filepath.Join(procBase, strconv.Itoa(pid), "maps")); shim {
			return true
		}
	}
	return false
}
