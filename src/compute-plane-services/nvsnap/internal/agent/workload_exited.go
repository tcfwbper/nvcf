// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A capture can fail because the workload ended under it: the container's
// process exits between the agent finding it and CRIU seizing it, and CRIU
// reports a missing task ("The root task ... does not exist") or cgroup.
// That is the workload's doing, not a fault of nvsnap's: the dump's error
// says so (errWorkloadExited), which its outcome's reason
// (metrics.Reason: workload_exited) and the configuration's record carry.
// It is told from the process itself, never from CRIU's words: the
// container's process is gone, or another process took its pid. Only a
// dump that failed before CRIU dumped the container is checked (dumpV2):
// a dump that completed stopped the process itself, so a failure after it
// is not the workload's. A leave-running dump does not stop it: there, an
// end at any point is the workload's.
//
// The GPU tool runs in the workload's pid namespace (gpushare.go): when
// the workload's init exits, the kernel kills the tool with it, or the
// tool finds the workload's processes gone ("no reply") and exits a moment
// before the init has ended. The capture then says the workload exited,
// not that the tool failed or that the workload could not be resumed.

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"golang.org/x/sys/unix"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

// errWorkloadExited marks a dump that failed because the workload's
// process had ended.
var errWorkloadExited = report.Sentinel(codeWorkloadExited, report.Msg(metrics.WorkloadExitedText))

// errNoGPUProcess is the error of a multi-node instance's pod that has no
// process on the GPU under the gpushare library to capture.
func errNoGPUProcess(session string) error {
	return report.New(codeNoGPUProcess, report.Msg("gpushare: fabric session"), report.Name(session),
		report.Msg("but "+metrics.NoGPUProcessText+" under "+gpushareLibName))
}

// procStat is what the agent reads of a process's /proc/<pid>/stat.
type procStat struct {
	state   byte   // field 3: R, S, D, Z (zombie), X (dead), ...
	ppid    int    // field 4
	threads uint64 // field 20
	start   uint64 // field 22: clock ticks since boot
	// exitCode is field 52, a zombie's wait status (Linux 3.5+);
	// hasExit is false when the stat has no such field.
	exitCode uint64
	hasExit  bool
}

// readProcStat reads the stat of process pid under procBase.
func readProcStat(procBase string, pid int) (procStat, error) {
	b, err := os.ReadFile(filepath.Join(procBase, strconv.Itoa(pid), "stat"))
	if err != nil {
		return procStat{}, err
	}
	return parseProcStat(b, fmt.Sprintf("%s/%d/stat", procBase, pid))
}

// parseProcStat parses the content of a /proc/<pid>/stat read from where.
func parseProcStat(b []byte, where string) (procStat, error) {
	var err error
	// The command name, in parentheses, may hold spaces and parentheses:
	// the fields that follow start after its last ')'.
	s := string(b)
	i := strings.LastIndexByte(s, ')')
	if i < 0 {
		return procStat{}, fmt.Errorf("%s: no command name", where)
	}
	f := strings.Fields(s[i+1:])
	// Fields 1 and 2 are the pid and the name: field 3 is f[0].
	const stateField, threadsField, startTimeField = 0, 20 - 3, 22 - 3
	if len(f) <= startTimeField {
		return procStat{}, fmt.Errorf("%s: %d fields after the name", where, len(f))
	}
	var st procStat
	st.state = f[stateField][0]
	if st.ppid, err = strconv.Atoi(f[1]); err != nil {
		return procStat{}, err
	}
	if st.threads, err = strconv.ParseUint(f[threadsField], 10, 64); err != nil {
		return procStat{}, err
	}
	if st.start, err = strconv.ParseUint(f[startTimeField], 10, 64); err != nil {
		return procStat{}, err
	}
	const exitCodeField = 52 - 3
	if len(f) > exitCodeField {
		if c, perr := strconv.ParseUint(f[exitCodeField], 10, 64); perr == nil {
			st.exitCode, st.hasExit = c, true
		}
	}
	return st, nil
}

// restoredTreeExited reports a restored tree whose root, host pid pid
// (started at start; 0 when not read), has ended since its tasks resumed:
// its pid is free, held by a later process, or a zombie, whose exit
// status or signal it names. Otherwise, or when the stat cannot be read
// for another reason, nil. The tree is not the agent's child, so a root
// already reaped leaves no status to read.
func restoredTreeExited(procBase string, pid int, start uint64) error {
	const what = "criu-v2: the restored tree exited after resume"
	st, err := readProcStat(procBase, pid)
	switch {
	case errors.Is(err, os.ErrNotExist):
		return fmt.Errorf("%s: its root, host pid %d, is gone (no %s/%d); it was reaped, so its exit status is not known", what, pid, procBase, pid)
	case err != nil:
		return nil
	case start != 0 && st.start != start:
		return fmt.Errorf("%s: its root, host pid %d, is gone; the pid now belongs to a later process", what, pid)
	case (st.state == 'Z' || st.state == 'X') && st.threads <= 1:
		return fmt.Errorf("%s: its root, host pid %d, %s", what, pid, describeExit(st))
	}
	return nil
}

// describeExit says how a zombie ended, from its wait status.
func describeExit(st procStat) string {
	if !st.hasExit {
		return "ended (its exit status is not in its stat)"
	}
	if st.exitCode == 0 {
		// The kernel shows a zombie's status only to a reader allowed to
		// ptrace it, and 0 to any other: 0 is no evidence of a clean exit.
		return "ended; its stat shows wait status 0, a clean exit or a status this agent may not read"
	}
	ws := syscall.WaitStatus(st.exitCode)
	switch {
	case ws.Exited():
		return fmt.Sprintf("exited with status %d", ws.ExitStatus())
	case ws.Signaled() && ws.CoreDump():
		return fmt.Sprintf("was killed by signal %d (%s), core dumped", int(ws.Signal()), ws.Signal())
	case ws.Signaled():
		return fmt.Sprintf("was killed by signal %d (%s)", int(ws.Signal()), ws.Signal())
	}
	return fmt.Sprintf("ended with wait status %#x", st.exitCode)
}

// procStartTime returns the start time of process pid under procBase, in
// clock ticks since boot (field 22 of /proc/<pid>/stat), which tells the
// process from a later one given the same pid.
func procStartTime(procBase string, pid int) (uint64, error) {
	st, err := readProcStat(procBase, pid)
	return st.start, err
}

// processEnded reports whether process pid, which started at start, has
// ended: its pid is free, or held by a later process, or it is a zombie
// whose every thread has exited (a zombie leader of threads that still
// run is a process that runs). A start of 0 (not read) or a stat that
// cannot be read for another reason tells nothing.
func processEnded(procBase string, pid int, start uint64) bool {
	if start == 0 {
		return false
	}
	st, err := readProcStat(procBase, pid)
	if errors.Is(err, os.ErrNotExist) {
		return true
	}
	if err != nil {
		return false
	}
	return st.start != start || (st.state == 'Z' || st.state == 'X') && st.threads <= 1
}

// workloadExitedErr is err, marked errWorkloadExited when process pid
// (which started at start) ended by the time its dump failed.
func workloadExitedErr(err error, procBase string, pid int, start uint64) error {
	if err == nil || errors.Is(err, errWorkloadExited) || !processEnded(procBase, pid, start) {
		return err
	}
	return markWorkloadExited(err)
}

// workloadExitedReplaced is said of a workload that exited during a
// capture that had suspended it: the capture's driver replaces its pods
// as it does a source it could not resume (sourceMustBeReplaced).
const workloadExitedReplaced = "the instance is replaced"

// markWorkloadExited marks err as the workload's exit. An err that said
// the workload could not be resumed no longer says so: it exited. It
// still matches err (errors.Is), so that its pods are replaced as before.
func markWorkloadExited(err error) error {
	if !errors.Is(err, errSourceLeftSuspended) {
		return fmt.Errorf("%w: %w", errWorkloadExited, err)
	}
	return report.New(codeWorkloadExitedReplaced,
		report.Msg(metrics.WorkloadExitedText+" (its process ended; the GPU tool, in its pid namespace, ended with it); "+workloadExitedReplaced)).
		Wrap(errors.Join(errWorkloadExited, err))
}

// workloadExitGrace bounds the wait for the workload's process to end
// once the GPU tool lost it (toolLostWorkload).
var workloadExitGrace = 5 * time.Second

// toolLostWorkload reports whether err is the GPU tool's failure when the
// workload's processes went away under it: it was killed by a signal (the
// kernel kills a pid namespace's processes when its init exits), or a
// process stopped answering it.
func toolLostWorkload(err error) bool {
	var te *toolError
	if !errors.As(err, &te) {
		return false
	}
	var ee *exec.ExitError
	if errors.As(te.err, &ee) && !ee.Exited() {
		return true
	}
	return te.hasCode(codeNoReply) || te.hasCode(codeConnReset)
}

// awaitEnded waits up to grace for process pid (started at start) to end.
func awaitEnded(procBase string, pid int, start uint64, grace time.Duration) bool {
	deadline := time.Now().Add(grace)
	for {
		if processEnded(procBase, pid, start) {
			return true
		}
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(100 * time.Millisecond)
	}
}

// stoppedByDump reports whether the dump stopped the workload's process
// itself: a completed dump that does not leave it running.
func stoppedByDump(dumped, leaveRunning bool) bool { return dumped && !leaveRunning }

// initialStart reads process pid's start time when its dump begins. gone
// reports the process already ended (its stat does not exist); any other
// read error gives start 0 and gone false, which tells nothing.
func initialStart(procBase string, pid int) (start uint64, gone bool) {
	start, err := procStartTime(procBase, pid)
	if err != nil {
		return 0, errors.Is(err, os.ErrNotExist)
	}
	return start, false
}

// dumpFailure is the error of a dump that failed with err: marked
// errWorkloadExited when CRIU had not stopped the container (dumped false,
// stoppedByDump)
// and its process, pid (started at start), had ended, or was already gone
// when the dump began (gone).
//
// When the GPU tool lost the workload (toolLostWorkload), the process may
// still be on its way out: it is given workloadExitGrace to end.
func dumpFailure(err error, dumped bool, procBase string, pid int, start uint64, gone bool) error {
	if dumped || err == nil || errors.Is(err, errWorkloadExited) {
		return err
	}
	if gone {
		return markWorkloadExited(err)
	}
	if toolLostWorkload(err) && start != 0 {
		awaitEnded(procBase, pid, start, workloadExitGrace)
	}
	return workloadExitedErr(err, procBase, pid, start)
}

// restoredTreeWatch is a group rank's check, during its hold, that its
// restored tree is still there (restoredTreeExited): *pid and *start are
// the root's, once the GPU resume set them. Nil until then, and for a tree
// not under the gpushare library.
func restoredTreeWatch(procBase string, gpu bool, pid *int, start *uint64) func() error {
	return func() error {
		if !gpu || *pid == 0 {
			return nil
		}
		return restoredTreeExited(procBase, *pid, *start)
	}
}

// treeScanStat reads a process's stat during killRestoredTree's host
// scan; a test replaces it to change the host mid-scan.
var treeScanStat = readProcStat

// killRestoredTree SIGKILLs (signal) the restored tree whose root is host
// pid root, started at start: the root and every descendant, found by
// their parents, each with its own start time for signal to check. A root
// whose start time is not start (its pid now another process's) is not
// touched. It returns how many it killed.
//
// A pid is only a name: between the host scan's reads, a process of the
// tree can exit and its pid go to an unrelated process, whose child the
// scan then reads as the tree's. So no process is signalled on the scan's
// word alone: just before its kill, its whole line of parents up to the
// root is read again (verifyTreeAncestry), child first, each with the
// start time the scan recorded. A process whose line no longer reaches
// the root that way is left alone. The tree is killed leaves first, so a
// process's parents are still there to be checked when it is.
func killRestoredTree(procBase string, root int, start uint64, signal func(pid int, start uint64) error) (int, error) {
	if root <= 0 {
		return 0, errors.New("no restored root to kill")
	}
	st, err := readProcStat(procBase, root)
	if err != nil {
		return 0, fmt.Errorf("the restored root, host pid %d: %w", root, err)
	}
	if st.start != start {
		return 0, fmt.Errorf("host pid %d is no longer the restored root (started at %d, not %d); leaving it alone", root, st.start, start)
	}
	ents, err := os.ReadDir(procBase)
	if err != nil {
		return 0, err
	}
	children := map[int][]treeProc{}
	for _, e := range ents {
		pid, aerr := strconv.Atoi(e.Name())
		if aerr != nil {
			continue
		}
		if s, serr := treeScanStat(procBase, pid); serr == nil {
			children[s.ppid] = append(children[s.ppid], treeProc{pid: pid, start: s.start})
		}
	}
	tree, seen := []treeProc{{pid: root, start: start, parent: -1}}, map[int]bool{root: true}
	for i := 0; i < len(tree); i++ {
		for _, c := range children[tree[i].pid] {
			if !seen[c.pid] {
				seen[c.pid] = true
				c.parent = i
				tree = append(tree, c)
			}
		}
	}
	n := 0
	var errs []error
	for i := len(tree) - 1; i >= 0; i-- {
		p := tree[i]
		if verr := verifyTreeAncestry(procBase, tree, i); verr != nil {
			if !errors.Is(verr, os.ErrNotExist) {
				errs = append(errs, fmt.Errorf("leaving host pid %d alone: %w", p.pid, verr))
			}
			continue
		}
		if kerr := signal(p.pid, p.start); kerr != nil && !errors.Is(kerr, syscall.ESRCH) {
			errs = append(errs, fmt.Errorf("kill %d: %w", p.pid, kerr))
			continue
		}
		n++
	}
	return n, errors.Join(errs...)
}

// treeProc is a process of a restored tree as the host scan found it:
// parent is the index, in the scan's tree, of the parent it was found
// under (-1 for the root).
type treeProc struct {
	pid    int
	start  uint64
	parent int
}

// verifyTreeAncestry checks, now, that tree[i] is still a descendant of
// the tree's root: its stat and each parent's, read child first, show the
// start time the scan recorded and the parent the scan found it under. A
// pid's later holder, or a process whose parent's pid another process now
// holds, fails it.
//
// Child first is what makes the line hold at once: reading a parent after
// its child's stat named it, with the start time recorded, shows that
// process held the pid all along (a pid is not reused while its process
// lives), so it was the child's parent when the child's stat was read.
func verifyTreeAncestry(procBase string, tree []treeProc, i int) error {
	for steps := 0; i >= 0; steps++ {
		if steps > len(tree) {
			return errors.New("the tree's parents form a loop")
		}
		p := tree[i]
		st, err := readProcStat(procBase, p.pid)
		if err != nil {
			return err
		}
		if st.start != p.start {
			return fmt.Errorf("host pid %d started at %d, not %d: another process now holds it", p.pid, st.start, p.start)
		}
		if p.parent >= 0 && st.ppid != tree[p.parent].pid {
			return fmt.Errorf("host pid %d's parent is %d, not %d: it no longer descends from the restored root", p.pid, st.ppid, tree[p.parent].pid)
		}
		i = p.parent
	}
	return nil
}

// pidfdKill SIGKILLs host pid pid only while it is the process that
// started at start: it opens a pidfd for it, checks the start time, and
// signals through the pidfd, so a pid freed and taken by another process
// in between is not signalled. Without pidfds (ENOSYS) it checks the start
// time and signals the pid.
func pidfdKill(procBase string, pid int, start uint64) error {
	fd, err := unix.PidfdOpen(pid, 0)
	if err != nil && !errors.Is(err, unix.ENOSYS) {
		return err
	}
	if err == nil {
		defer func() { _ = unix.Close(fd) }()
	}
	st, serr := readProcStat(procBase, pid)
	if serr != nil {
		return serr
	}
	if st.start != start {
		return fmt.Errorf("host pid %d started at %d, not %d: another process; not signalled", pid, st.start, start)
	}
	if err != nil {
		return syscall.Kill(pid, syscall.SIGKILL)
	}
	return unix.PidfdSendSignal(fd, unix.SIGKILL, nil, 0)
}
