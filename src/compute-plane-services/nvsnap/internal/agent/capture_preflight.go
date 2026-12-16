// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Capture preflight. Before an instance capture is claimed, the agent
// checks every member pod for what would make the capture fail or the
// restore misbehave, and reports all of it at once: a workload shape the
// capture has not met before shows up as findings here, not as one failed
// capture after another (each of which stops the instance and uses one of
// its configuration's attempts).
//
// Spec checks read the pod (probes, sidecars, the pid namespace); host
// checks run on the member's node and read its container's processes
// (deleted files the dump must save, RDMA devices and MPTCP sockets it
// cannot, the memory it dumps, the node bundle its tools run from). A finding that
// blocks skips the capture before it is claimed; the others are logged.
// GET /v1/capture-preflight/{namespace}/{pod} reports on the instance whose
// rank 0 is pod, on demand.

import (
	"bufio"
	"context"
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"
	"golang.org/x/sys/unix"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// Preflight severities.
const (
	preflightBlock = "block" // the capture would fail or harm the instance
	preflightWarn  = "warn"  // the capture may fail, or costs more than usual
	preflightInfo  = "info"
)

// largeGhostBytes is the deleted-file size from which a finding says how
// much it adds to the dump.
const largeGhostBytes = 1 << 30

// PreflightFinding is one thing the preflight found about a member.
type PreflightFinding struct {
	Pod       string `json:"pod"`
	Container string `json:"container,omitempty"`
	Severity  string `json:"severity"`
	Check     string `json:"check"`
	Detail    string `json:"detail"`
	// PID is the process an RDMA or socket finding is about (host numbering).
	PID int `json:"pid,omitempty"`
	// Node, DiskBytes and DiskRoom are a disk finding's node, the bytes the
	// member's capture writes there and the room the node has
	// (capture_disk.go).
	Node      string `json:"node,omitempty"`
	DiskBytes int64  `json:"diskBytes,omitempty"`
	DiskRoom  int64  `json:"diskRoom,omitempty"`
	// agentUnreachable: the member's agent did not answer, so its host
	// checks did not run (agentUnreachable). Not sent.
	agentUnreachable bool
}

// PreflightReport is the preflight of one instance.
type PreflightReport struct {
	Namespace  string             `json:"namespace"`
	Ranks      []string           `json:"ranks"`
	Companions []string           `json:"companions"`
	Findings   []PreflightFinding `json:"findings"`
	Capturable bool               `json:"capturable"`
}

// blocking returns the findings that block the capture.
func blocking(fs []PreflightFinding) []PreflightFinding {
	var out []PreflightFinding
	for _, f := range fs {
		if f.Severity == preflightBlock {
			out = append(out, f)
		}
	}
	return out
}

// preflightRefusalPrefix starts the reason of every refusal
// configurationRefusal makes: how a record tells a refusal (nothing was
// frozen) from a capture that failed (isRefusal).
const preflightRefusalPrefix = preflightRefusalWord + " "

const preflightRefusalWord = "preflight:"

// configurationRefusal is why the blocking findings fs refuse every
// capture of the configuration, not only of this instance; "" when they
// may not. A socket a checkpoint cannot save (MPTCP) is opened by the
// program itself, so every pod of the configuration holds one. The other
// blocks can clear: a pod restarted after an agent upgrade (bundle, a
// read-only ghost file), RDMA devices released, an operator opting a
// companion in (liveness), a process seen while it exits
// (mainThreadExited: a sample of the process's state, never proof about
// the configuration).
func configurationRefusal(fs []PreflightFinding) report.Safe {
	var why []report.Safe
	for _, f := range fs {
		if f.Severity == preflightBlock && f.Check == "socket" {
			why = append(why, report.Join(report.Msg("process"), report.Int(f.PID), report.Msg("in"), report.Name(f.Pod), report.Msg(mptcpRefusal)))
		}
	}
	if len(why) == 0 {
		return report.Safe{}
	}
	return report.Join(report.Msg(preflightRefusalWord), report.List(why...))
}

// mptcpRefusal is what a refusal says of a process holding MPTCP sockets.
const mptcpRefusal = "holds MPTCP sockets: a checkpoint cannot save them; a Go program opens them by default since Go 1.24 (GODEBUG=multipathtcp=0 turns that off)"

// podPreflight is the spec checks of member pod, whose container is
// dumped; rank marks a GPU rank.
func (a *Agent) podPreflight(pod *corev1.Pod, container string, rank bool) []PreflightFinding {
	var fs []PreflightFinding
	add := func(c, sev, check, detail string) {
		fs = append(fs, PreflightFinding{Pod: pod.Name, Container: c, Severity: sev, Check: check, Detail: detail})
	}
	if err := freezeTolerated([]*corev1.Pod{pod}, a.config.Webhook.CaptureLivenessBudget); err != nil {
		detail := err.Error() + "; the kubelet would restart it during the capture"
		if !rank {
			// The webhook widens a companion's probes only when it or its
			// namespace is opted into capture.
			detail += " (opt the companion in: label its namespace " + criuCaptureAnnotation + "=true, or annotate the pod, and recreate it)"
		}
		add("", preflightBlock, "liveness", detail)
	}
	if rank && !a.gpushareEnabledFor(pod) {
		add(container, preflightBlock, "gpushare", "a GPU rank without the gpushare library: its GPU memory cannot be saved")
	}
	if store := gpushareStoreOutside(pod, a.checkpointHostRoot()); store != "" {
		add(container, preflightBlock, "gpushare-store", "the pod's gpushare store is at "+store+", outside the agent's checkpoint directory "+
			a.checkpointHostRoot()+": the pod was admitted before nvsnap's data moved (agent.dataRoot), and the agent saves stores and "+
			"opens fabric sessions where the pod does not see them; recreate the pod to capture it")
	}
	// An opted-in engine (nixlOptIn) that spans nodes is refused
	// nixl-pause by its spec too: its processes may not show it (a fabric
	// annotation "false", a renamed process).
	if opted, _ := nixlOptInFromPod(a.nixlPauseOn(), pod, container); rank && opted {
		if why := webhook.EngineSpansPods(pod); why != "" {
			add(container, preflightBlock, "nixl-pause", "the pod opted in to nixl-pause, but its engine spans nodes ("+why+"); nixl-pause is not supported for an engine that spans nodes yet")
		}
	}
	if pod.Spec.ShareProcessNamespace != nil && *pod.Spec.ShareProcessNamespace {
		add("", preflightInfo, "shared-pid-namespace", "the containers share one pid namespace: the restore recreates the dumped container's pids beside the sidecars' own")
	}
	for i := range pod.Spec.InitContainers {
		if c := &pod.Spec.InitContainers[i]; webhook.NativeSidecar(c) {
			add(c.Name, preflightInfo, "native-sidecar", "runs for the pod's life beside the main container; it keeps running in the restore placeholder")
		}
	}
	for i := range pod.Spec.Containers {
		c := &pod.Spec.Containers[i]
		for kind, p := range map[string]*corev1.Probe{"liveness": c.LivenessProbe, "readiness": c.ReadinessProbe, "startup": c.StartupProbe} {
			if p == nil || p.Exec == nil {
				continue
			}
			sev, why := preflightInfo, "runs a process in its container; it waits while the pod is held"
			if c.Name == container {
				sev, why = preflightWarn, "runs a process inside the dumped container; one started just before the freeze is in the dump's way"
			}
			add(c.Name, sev, "exec-probe", kind+" probe "+why)
		}
	}
	return fs
}

// hostPreflight is the host checks of the container of a pod on this
// node: the deleted files its processes hold (the dump saves their
// contents, up to the ghost limit) and the memory it dumps.
func (a *Agent) hostPreflight(ctx context.Context, ns, pod, container string) ([]PreflightFinding, error) {
	info, err := a.runtime.FindContainerByPod(ctx, ns, pod, container)
	if err != nil {
		return nil, fmt.Errorf("container %s of %s/%s: %w", container, ns, pod, err)
	}
	if info == nil || info.PID == 0 {
		return nil, fmt.Errorf("container %s of %s/%s not found", container, ns, pod)
	}
	procBase := hostProcBase()
	cg, err := containerCgroupOf(procBase, int(info.PID))
	if err != nil {
		return nil, err
	}
	pids, err := cgroupPIDs(filepath.Join(cgroupRoot(), cg))
	if err != nil {
		return nil, err
	}
	return a.containerFindings(ctx, procBase, int(info.PID), pids, ns, pod, container), nil
}

// containerFindings is the host checks of the container whose init is
// initPID and whose processes are pids: what its processes hold, its node
// bundle, and what the capture releases before its suspend
// (releaseFindings).
func (a *Agent) containerFindings(ctx context.Context, procBase string, initPID int, pids []int, ns, pod, container string) []PreflightFinding {
	// The other checks read the process's own /proc entries, which a
	// process whose main thread exited no longer has: they would report
	// what they could not read (no node bundle) instead of why.
	if pid := mainThreadExited(procBase, pids); pid != 0 {
		return []PreflightFinding{{Pod: pod, Container: container, Severity: preflightBlock, Check: mainThreadCheck, PID: pid,
			Detail: fmt.Sprintf("process %d: %s", pid, mainThreadExitedText)}}
	}
	fs := processFindings(procBase, pids, pod, container, a.ghostLimit())
	fs = append(fs, a.diskFindings(procBase, initPID, pids, pod, container)...)
	// The capture runs its tools from the node bundle mounted in the
	// container, and only there (bundle_tools.go). A companion that started
	// before its version was mounted here has it mounted into it, when the
	// version is staged on this node (companion_tools.go).
	if err := a.ensureCompanionToolsIn(procBase, initPID); err != nil {
		a.log.WithError(err).WithField("pod", ns+"/"+pod).Warn("node bundle: cannot mount the tools into a pod without GPUs yet; its capture waits for them")
	}
	tools, err := bundleToolsOf(procBase, initPID, a.bundleVersionsDir())
	if err != nil {
		return append(fs, PreflightFinding{Pod: pod, Container: container, Severity: preflightBlock, Check: "bundle", Detail: err.Error()})
	}
	return a.releaseFindings(ctx, fs, tools.gpuToolText(), procBase, initPID, ns, pod, container)
}

// releaseFindings applies to a container's findings fs what the capture
// releases before its suspend, with a GPU tool (its text, toolText) that
// can: ModelExpress's RDMA (mx-pause), UCX's that the shim itself releases
// at the quiesce (releasedByShimUCX), and, for a pod that opted in
// (nixlOptIn), the NIXL KV connector's (nixl-pause). sessionHostPID is the
// container's init. A pod that asked for nixl-pause but is not opted in
// gets a finding saying why, when RDMA blocks its capture.
func (a *Agent) releaseFindings(ctx context.Context, fs []PreflightFinding, toolText, procBase string, sessionHostPID int, ns, pod, container string) []PreflightFinding {
	if gpushareMXSupported(toolText) {
		fs = releasedByMXPause(fs, mxPausable(procBase, sessionHostPID))
	}
	if gpushareUCXSupported(toolText) {
		fs = releasedByShimUCX(fs, ucxReleasable(procBase, sessionHostPID))
	}
	if !gpushareNIXLSupported(toolText) {
		return fs
	}
	optedIn, why := a.nixlOptIn(ctx, ns, pod, container)
	if !optedIn {
		if why != "" && slices.ContainsFunc(fs, func(f PreflightFinding) bool { return f.Check == "rdma" && f.Severity == preflightBlock }) {
			fs = append(fs, PreflightFinding{Pod: pod, Container: container, Severity: preflightBlock, Check: "nixl-pause",
				Detail: "the pod's RDMA is not released for the capture: " + why})
		}
		return fs
	}
	return nixlPauseFindings(fs, nixlGPUProcesses(procBase, sessionHostPID),
		nixlPauseLimit(procBase, sessionPIDs(procBase, sessionHostPID), "", 1), pod, container)
}

// processFindings is the host checks of a container's processes pids.
func processFindings(procBase string, pids []int, pod, container string, ghostLimit int64) []PreflightFinding {
	ghosts, anon, rdma := map[string]ghostFile{}, int64(0), map[int][]string{}
	var sockets socketScan
	for _, pid := range pids {
		// The host check reports what it could see; the disk estimate
		// (capture_disk.go) fails on a file it could not size.
		_ = deletedFiles(procBase, pid, ghosts)
		anon += anonymousBytes(procBase, pid)
		if devs := rdmaDevices(procBase, pid); len(devs) > 0 {
			rdma[pid] = devs
		}
		sockets.scan(procBase, pid)
	}
	fs := append(rdmaFindings(procBase, pod, container, rdma), sockets.findings(procBase, pod, container)...)
	return append(fs, ghostFindings(pod, container, ghosts, anon, ghostLimit)...)
}

// ipprotoMPTCP is IPPROTO_MPTCP. CRIU cannot dump an MPTCP socket
// ("inet: Unsupported proto 262"), so a capture of a process that holds
// one fails in the dump, after the instance was frozen for it. Go 1.24
// and later open MPTCP listeners by default, so a recent Go service (a
// NATS server, seen 2026-10-26) holds them without asking for it.
const ipprotoMPTCP = 262

// socketProtocolOf returns the protocol (SO_PROTOCOL) of socket fd of
// process pid. A variable for tests.
var socketProtocolOf = pidfdSocketProtocol

// pidfdSocketProtocol reads the protocol of another process's socket
// through a duplicate of it (pidfd_getfd), which it closes; the process's
// own fd is not touched. pid is a pid of this process's pid namespace, as
// procBase's are (the agent runs with the host's).
func pidfdSocketProtocol(pid, fd int) (int, error) {
	pfd, err := unix.PidfdOpen(pid, 0)
	if err != nil {
		return 0, fmt.Errorf("pidfd_open %d: %w", pid, err)
	}
	defer func() { _ = unix.Close(pfd) }()
	dup, err := unix.PidfdGetfd(pfd, fd, 0)
	if err != nil {
		return 0, fmt.Errorf("pidfd_getfd %d/%d: %w", pid, fd, err)
	}
	defer func() { _ = unix.Close(dup) }()
	return unix.GetsockoptInt(dup, unix.SOL_SOCKET, unix.SO_PROTOCOL)
}

// socketScan collects, over a container's processes, the sockets a dump
// cannot save, and whether their protocols could be read at all.
type socketScan struct {
	mptcp   map[int][]string // pid -> "fd N"
	checked int
	err     error // the first failure to read a protocol
}

// scan reads the protocol of every socket process pid holds. A process
// gone by the time it is read holds nothing.
func (s *socketScan) scan(procBase string, pid int) {
	dir := filepath.Join(procBase, strconv.Itoa(pid), "fd")
	ents, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	for _, e := range ents {
		fd, err := strconv.Atoi(e.Name())
		if err != nil {
			continue
		}
		if t, lerr := os.Readlink(filepath.Join(dir, e.Name())); lerr != nil || !strings.HasPrefix(t, "socket:[") {
			continue
		}
		proto, err := socketProtocolOf(pid, fd)
		if err != nil {
			if s.err == nil {
				s.err = err
			}
			continue
		}
		s.checked++
		if proto == ipprotoMPTCP {
			if s.mptcp == nil {
				s.mptcp = map[int][]string{}
			}
			s.mptcp[pid] = append(s.mptcp[pid], "fd "+e.Name())
		}
	}
}

// findings blocks the capture of a container whose processes hold MPTCP
// sockets, one finding per process; when no socket's protocol could be
// read, it says the check did not run.
func (s *socketScan) findings(procBase, pod, container string) []PreflightFinding {
	pids := make([]int, 0, len(s.mptcp))
	for pid := range s.mptcp {
		pids = append(pids, pid)
	}
	sort.Ints(pids)
	var fs []PreflightFinding
	for _, pid := range pids {
		fs = append(fs, PreflightFinding{Pod: pod, Container: container, Severity: preflightBlock, Check: "socket", PID: pid,
			Detail: fmt.Sprintf("process %d %s (%s)", pid, mptcpRefusal, strings.Join(s.mptcp[pid], ", "))})
	}
	if s.checked == 0 && s.err != nil {
		fs = append(fs, PreflightFinding{Pod: pod, Container: container, Severity: preflightWarn, Check: "socket",
			Detail: "socket protocols could not be read, so sockets a checkpoint cannot save were not looked for: " + s.err.Error()})
	}
	return fs
}

// rdmaDevicePrefix is where the RDMA devices are: uverbsN (verbs: memory
// registrations, queue pairs, doorbell pages), rdma_cm, umadN.
const rdmaDevicePrefix = "/dev/infiniband/"

// rdmaDevices lists the RDMA device files process pid has open or mapped,
// sorted. CRIU cannot dump them (checkpoint-restore/criu#267), and their
// state could not be used after a restore anyway: the registrations belong
// to a NIC context that does not survive, and the queue pairs are connected
// to peers that keep this process's old keys. Only the process can release
// them; a capture of one that holds them would fail in the dump.
func rdmaDevices(procBase string, pid int) []string {
	base := filepath.Join(procBase, strconv.Itoa(pid))
	seen := map[string]bool{}
	if ents, err := os.ReadDir(filepath.Join(base, "fd")); err == nil {
		for _, e := range ents {
			if t, err := os.Readlink(filepath.Join(base, "fd", e.Name())); err == nil && strings.HasPrefix(t, rdmaDevicePrefix) {
				seen[t] = true
			}
		}
	}
	if b, err := os.ReadFile(filepath.Join(base, "maps")); err == nil {
		for _, line := range strings.Split(string(b), "\n") {
			// address perms offset dev inode path
			if f := strings.Fields(line); len(f) >= 6 && strings.HasPrefix(f[5], rdmaDevicePrefix) {
				seen[f[5]] = true
			}
		}
	}
	devs := make([]string, 0, len(seen))
	for d := range seen {
		devs = append(devs, d)
	}
	sort.Strings(devs)
	return devs
}

// ibvLibName is the verbs library the webhook gives NCCL in pods under the
// gpushare library (webhook GPUShareIBVLibPath).
const ibvLibName = "libnvsnap_ibv.so"

// mapsIBVLib reports whether process pid has libnvsnap_ibv.so loaded.
func mapsIBVLib(procBase string, pid int) bool {
	b, err := os.ReadFile(filepath.Join(procBase, strconv.Itoa(pid), "maps"))
	if err != nil {
		return false
	}
	for _, line := range strings.Split(string(b), "\n") {
		if f := strings.Fields(line); len(f) >= 6 && filepath.Base(f[5]) == ibvLibName {
			return true
		}
	}
	return false
}

// netPlugin is the NCCL net plugin process pid has loaded (libnccl-net*.so,
// the name NCCL looks for), by its file name, or "".
func netPlugin(procBase string, pid int) string {
	b, err := os.ReadFile(filepath.Join(procBase, strconv.Itoa(pid), "maps"))
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(b), "\n") {
		if f := strings.Fields(line); len(f) >= 6 && strings.HasPrefix(filepath.Base(f[5]), "libnccl-net") {
			return filepath.Base(f[5])
		}
	}
	return ""
}

// maxEnvironBytes bounds the read of a process's environment.
const maxEnvironBytes = 1 << 20

// ownIBVerbsLib returns the NCCL_IBVERBS_LIB process pid started with when
// it names a library other than libnvsnap_ibv.so: the workload's own (its
// image set it; the preloaded library never sets it, gpushare.c
// ibv_redirect). "" when it names none or the environment cannot be
// read. /proc/<pid>/environ is the environment the process was started
// with, as the image and the pod gave it.
func ownIBVerbsLib(procBase string, pid int) string {
	f, err := os.Open(filepath.Join(procBase, strconv.Itoa(pid), "environ"))
	if err != nil {
		return ""
	}
	defer func() { _ = f.Close() }()
	b, err := io.ReadAll(io.LimitReader(f, maxEnvironBytes))
	if err != nil {
		return ""
	}
	// A read that stopped at the limit may end inside an entry: only
	// NUL-terminated entries are whole (a cut value would name a library
	// that is not the one the process uses).
	if len(b) == maxEnvironBytes {
		if i := strings.LastIndexByte(string(b), 0); i >= 0 {
			b = b[:i+1]
		} else {
			b = nil
		}
	}
	const key = "NCCL_IBVERBS_LIB="
	for _, kv := range strings.Split(string(b), "\x00") {
		if v, ok := strings.CutPrefix(kv, key); ok {
			if filepath.Base(v) == ibvLibName {
				return ""
			}
			return v
		}
	}
	return ""
}

// maxDetailLibBytes bounds a library path quoted in a finding's detail:
// the host's response for a container is read with a limit, and an exec
// string may be 128 KiB.
const maxDetailLibBytes = 256

// detailLib is lib as a finding quotes it: whole up to maxDetailLibBytes,
// else its first bytes and how long it is.
func detailLib(lib string) string {
	if len(lib) <= maxDetailLibBytes {
		return lib
	}
	return fmt.Sprintf("%s... (%d bytes)", strings.ToValidUTF8(lib[:maxDetailLibBytes], ""), len(lib))
}

// rdmaFindings blocks the capture of a container whose processes hold
// RDMA devices, one finding per process, naming it and its devices. A
// process whose NCCL takes its verbs from libnvsnap_ibv.so only warns:
// the GPU suspend destroys NCCL's RDMA state and the restore creates it
// again. Which of its device files are NCCL's cannot be told from here;
// the process itself tells them apart (nvsnap_ibv_fds), and its "quiesce"
// refuses RDMA left outside NCCL's (UCX, NIXL), before anything stops, so
// the workload runs on (gpushare.c do_quiesce). The warning names the NCCL
// net plugin the process has loaded: if the plugin links libibverbs
// (DT_NEEDED) and holds the devices (or NCCL GIN is in use, which is not
// visible from here), "quiesce" refuses by name (nvsnap_rdma_users.c). DEVX channel files are not looked at:
// UCX's IB transport (NIXL) keeps one, and the nixl pause handles it.
func rdmaFindings(procBase, pod, container string, rdma map[int][]string) []PreflightFinding {
	pids := make([]int, 0, len(rdma))
	for pid := range rdma {
		pids = append(pids, pid)
	}
	sort.Ints(pids)
	fs := make([]PreflightFinding, 0, len(pids))
	for _, pid := range pids {
		comm, _ := os.ReadFile(filepath.Join(procBase, strconv.Itoa(pid), "comm"))
		if mapsIBVLib(procBase, pid) {
			plugin := ""
			if p := netPlugin(procBase, pid); p != "" {
				plugin = fmt.Sprintf("; NCCL net plugin %s is loaded: if it links libibverbs and holds them, or NCCL GIN is in use, the quiesce refuses by name", p)
			}
			fs = append(fs, PreflightFinding{Pod: pod, Container: container, Severity: preflightWarn, Check: "rdma", PID: pid,
				Detail: fmt.Sprintf("process %d (%s) holds RDMA devices %s through %s: NCCL's are released at the GPU suspend; RDMA anything else in it holds refuses the quiesce, and the workload runs on uncaptured%s",
					pid, strings.TrimSpace(string(comm)), strings.Join(rdma[pid], ", "), ibvLibName, plugin)})
			continue
		}
		detail := fmt.Sprintf("process %d (%s) holds RDMA devices %s: a checkpoint cannot save RDMA state (checkpoint-restore/criu#267); the workload has to release them before it is captured",
			pid, strings.TrimSpace(string(comm)), strings.Join(rdma[pid], ", "))
		if lib := ownIBVerbsLib(procBase, pid); lib != "" {
			detail += fmt.Sprintf("; its NCCL_IBVERBS_LIB names %s, the workload's own verbs library, which nvsnap does not replace with %s", detailLib(lib), ibvLibName)
		}
		fs = append(fs, PreflightFinding{Pod: pod, Container: container, Severity: preflightBlock, Check: "rdma", PID: pid,
			Detail: detail})
	}
	return fs
}

// gpushareUCXSupported reports whether the GPU tool (its text) exchanges
// UCX's rebuilt addresses at a restore (its "ucx" verb): a bundle whose
// shim releases UCX at the quiesce and makes it again at the load.
func gpushareUCXSupported(toolText string) bool {
	return strings.Contains(toolText, "ok ucx ")
}

// ucxLibPrefix starts the file name of UCX's protocol library (libucp.so.0,
// or a wheel's renamed copy, libucp-<hash>.so.0.0.0).
const ucxLibPrefix = "libucp"

// shimUCXCache holds, per shim file (device, inode, size, mtime), whether
// it releases UCX: a file's symbols do not change.
var shimUCXCache sync.Map

// shimReleasesUCX reports whether the open shim file f exports UCX's calls
// (ucp_init_version, ucp_worker_create): one that does stands between the
// app and its UCX, and its quiesce releases UCX's RDMA. The symbols are
// read from f itself, the file openMappedShim matched to the mapping. A
// variable for tests.
var shimReleasesUCX = func(f *os.File) bool {
	st, err := f.Stat()
	if err != nil {
		return false
	}
	key := ""
	if s, ok := st.Sys().(*syscall.Stat_t); ok {
		key = fmt.Sprintf("%d:%d:%d:%d", s.Dev, s.Ino, st.Size(), st.ModTime().UnixNano())
		if v, ok := shimUCXCache.Load(key); ok {
			return v.(bool)
		}
	}
	ok := readerExports(f, "ucp_init_version", "ucp_worker_create")
	if key != "" {
		shimUCXCache.Store(key, ok)
	}
	return ok
}

// elfExports reports whether the ELF file at path defines every one of
// syms in its dynamic symbol table.
func elfExports(path string, syms ...string) bool {
	f, err := os.Open(path) //nolint:gosec // a library the agent inspects, never runs
	if err != nil {
		return false
	}
	defer func() { _ = f.Close() }()
	return readerExports(f, syms...)
}

// readerExports is elfExports of an ELF file open as r.
func readerExports(r io.ReaderAt, syms ...string) bool {
	f, err := elf.NewFile(r)
	if err != nil {
		return false
	}
	dyn, err := f.DynamicSymbols()
	if err != nil {
		return false
	}
	want := map[string]bool{}
	for _, s := range syms {
		want[s] = true
	}
	for _, s := range dyn {
		if want[s.Name] && s.Section != elf.SHN_UNDEF && elf.ST_TYPE(s.Info) == elf.STT_FUNC {
			delete(want, s.Name)
		}
	}
	return len(want) == 0
}

// openMappedShim opens the file process pid has mapped as the shim: the
// mapping itself (map_files, the file the process loaded even when
// replaced since), else its path in the process's root. Either is used
// only when it is the mapped file, its device and inode those maps shows:
// a shim replaced at the path since the process loaded it is another
// file, whose exports say nothing of what the process runs. nil when the
// process does not map the shim, or no file can be told to be the one it
// maps.
func openMappedShim(procBase string, pid int) *os.File {
	b, err := os.ReadFile(filepath.Join(procBase, strconv.Itoa(pid), "maps"))
	if err != nil {
		return nil
	}
	for _, line := range strings.Split(string(b), "\n") {
		f := strings.Fields(line)
		if len(f) < 6 || filepath.Base(f[5]) != gpushareLibName {
			continue
		}
		for _, p := range []string{
			filepath.Join(procBase, strconv.Itoa(pid), "map_files", f[0]),
			filepath.Join(procBase, strconv.Itoa(pid), "root", strings.TrimPrefix(f[5], "/")),
		} {
			fh, err := os.Open(p) //nolint:gosec // the process's own mapping, read, never run
			if err != nil {
				continue
			}
			if isMappedFile(fh, f[3], f[4]) {
				return fh
			}
			_ = fh.Close()
		}
		return nil
	}
	return nil
}

// isMappedFile reports whether open file fh is the file a maps line names
// by device dev ("major:minor", hex) and inode ino.
func isMappedFile(fh *os.File, dev, ino string) bool {
	var st unix.Stat_t
	if err := unix.Fstat(int(fh.Fd()), &st); err != nil {
		return false
	}
	majS, minS, ok := strings.Cut(dev, ":")
	if !ok {
		return false
	}
	maj, err1 := strconv.ParseUint(majS, 16, 32)
	minor, err2 := strconv.ParseUint(minS, 16, 32)
	n, err3 := strconv.ParseUint(ino, 10, 64)
	if err1 != nil || err2 != nil || err3 != nil {
		return false
	}
	d := uint64(st.Dev) //nolint:unconvert // Dev's type differs by arch
	if uint64(unix.Major(d)) != maj || uint64(unix.Minor(d)) != minor {
		return false
	}
	return uint64(st.Ino) == n //nolint:unconvert // Ino's type differs by arch
}

// mapsUCX reports whether process pid has UCX's protocol library loaded.
func mapsUCX(procBase string, pid int) bool {
	b, err := os.ReadFile(filepath.Join(procBase, strconv.Itoa(pid), "maps"))
	if err != nil {
		return false
	}
	for _, line := range strings.Split(string(b), "\n") {
		if f := strings.Fields(line); len(f) >= 6 && strings.HasPrefix(filepath.Base(f[5]), ucxLibPrefix) {
			return true
		}
	}
	return false
}

// ucxReleasable lists the processes of the session whose leader is
// sessionHostPID (host numbering) whose RDMA the shim releases at the
// quiesce: those the capture suspends (the shim mapped and GPU state, as
// gpushareSession picks them) that have UCX loaded and run a shim that
// stands between them and UCX (shimReleasesUCX).
func ucxReleasable(procBase string, sessionHostPID int) map[int]bool {
	out := map[int]bool{}
	for _, pid := range sessionPIDs(procBase, sessionHostPID) {
		dir := filepath.Join(procBase, strconv.Itoa(pid))
		shim, gpu, _ := scanMaps(filepath.Join(dir, "maps"))
		if !gpu {
			gpu = holdsNvidiaFD(filepath.Join(dir, "fd"))
		}
		if !shim || !gpu || !mapsUCX(procBase, pid) {
			continue
		}
		if lib := openMappedShim(procBase, pid); lib != nil {
			if shimReleasesUCX(lib) {
				out[pid] = true
			}
			_ = lib.Close()
		}
	}
	return out
}

// releasedByShimUCX turns the RDMA findings of the processes in
// releasable (ucxReleasable) from blocking into information: the shim's
// quiesce, the capture's one quiesce boundary, releases UCX's RDMA (NIXL's
// KV transfers) for any engine, and refuses there, before anything is
// stopped or destroyed, RDMA it cannot release (any left outside UCX's and
// NCCL's), so the workload runs on. RDMA of any other process still
// blocks: nothing releases it, and the dump would fail on it.
func releasedByShimUCX(fs []PreflightFinding, releasable map[int]bool) []PreflightFinding {
	out := make([]PreflightFinding, len(fs))
	for i, f := range fs {
		if f.Check == "rdma" && f.Severity == preflightBlock && releasable[f.PID] {
			f.Severity = preflightInfo
			f.Detail += "; the process runs UCX under the gpushare library, which releases UCX's RDMA at the quiesce and makes it again " +
				"at the restore; the quiesce refuses, before the instance is stopped, any RDMA it cannot release"
		}
		out[i] = f
	}
	return out
}

// ghostFile is a deleted file a container's processes hold.
type ghostFile struct {
	path       string
	allocated  int64 // what criu --ghost-limit is compared with
	apparently int64
	// readOnly: the file's mount is read-only in the process's mount
	// namespace. A restore recreates a ghost file beside its path, which
	// it cannot there: the capture would never restore. A node bundle
	// replaced under a running pod (an agent upgrade) leaves such files.
	readOnly bool
}

// ghostFindings turns what the host checks saw into findings.
func ghostFindings(pod, container string, ghosts map[string]ghostFile, anon, limit int64) []PreflightFinding {
	var fs []PreflightFinding
	for _, g := range ghosts {
		switch {
		case g.readOnly:
			fs = append(fs, PreflightFinding{Pod: pod, Container: container, Severity: preflightBlock, Check: "ghost-file",
				Detail: fmt.Sprintf("deleted file %s is on a read-only mount: a restore cannot recreate it (a file replaced under the running pod; restarting the pod clears it)", g.path)})
		case g.allocated > limit:
			fs = append(fs, PreflightFinding{Pod: pod, Container: container, Severity: preflightBlock, Check: "ghost-file",
				Detail: fmt.Sprintf("deleted file %s holds %s, over the dump's ghost limit (%s; agent.criuGhostLimit)", g.path, gib(g.allocated), gib(limit))})
		case g.allocated >= largeGhostBytes:
			fs = append(fs, PreflightFinding{Pod: pod, Container: container, Severity: preflightWarn, Check: "ghost-file",
				Detail: fmt.Sprintf("deleted file %s holds %s; the dump saves it whole", g.path, gib(g.allocated))})
		}
	}
	fs = append(fs, PreflightFinding{Pod: pod, Container: container, Severity: preflightInfo, Check: "memory",
		Detail: fmt.Sprintf("anonymous memory to dump: %s", gib(anon))})
	return fs
}

func gib(n int64) string { return fmt.Sprintf("%.1f GiB", float64(n)/(1<<30)) }

// mainThreadCheck is the check of a process whose main thread exited
// while its other threads run.
const mainThreadCheck = "main-thread"

// mainThreadExitedText is why such a process is not captured. CRIU
// refuses it in its seize ("Zombies with threads are not supported"),
// after the capture has frozen the instance and dropped its external
// connections.
const mainThreadExitedText = "the process's main thread exited; CRIU cannot dump it"

// mainThreadExited returns the first of pids whose main thread exited
// while other threads of it run: Linux shows its thread-group leader a
// zombie (or dead) counting more than one thread, one of which is live
// and not exiting. 0 when there is none. A process in exit_group(2) shows
// the same leader until its last thread has torn it down, but every live
// thread of it is exiting: in exit (PF_EXITING), or with the SIGKILL
// exit_group sent it pending (seen 2026-12-12 on a Go process: threads
// running, SigPnd 0x100, before PF_EXITING). It is not counted. A process
// whose stat cannot be read is left to the other checks. The answer is a
// sample: it blocks this capture only (configurationRefusal).
func mainThreadExited(procBase string, pids []int) int {
	for _, pid := range pids {
		// Twice, mainThreadRecheck apart: a thread of an exiting process
		// is seen neither killed nor in exit for an instant (between
		// taking its SIGKILL and entering exit); a main thread that exited
		// while others serve stays so.
		if leaderExitedWithServingThread(procBase, pid) {
			time.Sleep(mainThreadRecheck)
			if leaderExitedWithServingThread(procBase, pid) {
				return pid
			}
		}
	}
	return 0
}

// mainThreadRecheck is how long mainThreadExited waits before it looks
// again at a process it found with its main thread exited.
const mainThreadRecheck = 50 * time.Millisecond

// leaderExitedWithServingThread is one look at process pid: its leader a
// zombie (or dead) counting more than one thread, one of them serving.
func leaderExitedWithServingThread(procBase string, pid int) bool {
	st, err := readProcStat(procBase, pid)
	return err == nil && (st.state == 'Z' || st.state == 'X') && st.threads > 1 && hasServingThread(procBase, pid)
}

// pfExiting is PF_EXITING, the flag (stat field 9) of a task in exit.
const pfExiting = 0x4

// sigkillBit is SIGKILL's bit in /proc/<pid>/task/<tid>/status's pending
// signal masks.
const sigkillBit = 1 << (9 - 1)

// hasServingThread reports whether a thread of process pid other than its
// leader is live and not exiting. A task list that cannot be read counts
// as one: the capture is not tried on a process it could not read.
func hasServingThread(procBase string, pid int) bool {
	dir := filepath.Join(procBase, strconv.Itoa(pid), "task")
	names, err := os.ReadDir(dir)
	if err != nil {
		return true
	}
	for _, n := range names {
		if n.Name() == strconv.Itoa(pid) {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, n.Name(), "stat"))
		if err != nil {
			continue // the thread has ended since the listing
		}
		state, flags, ok := taskStateFlags(b)
		if !ok {
			return true
		}
		if state == 'Z' || state == 'X' || flags&pfExiting != 0 {
			continue
		}
		killed, err := sigkillPending(filepath.Join(dir, n.Name(), "status"))
		if err != nil && errors.Is(err, fs.ErrNotExist) {
			continue // the thread has ended since its stat was read
		}
		if err != nil || !killed {
			return true
		}
	}
	return false
}

// sigkillPending reports whether the task whose status is at path has a
// SIGKILL pending, to it (SigPnd) or to its process (ShdPnd).
func sigkillPending(path string) (bool, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return false, err
	}
	seen := 0
	for _, line := range strings.Split(string(b), "\n") {
		for _, key := range []string{"SigPnd:", "ShdPnd:"} {
			v, ok := strings.CutPrefix(line, key)
			if !ok {
				continue
			}
			mask, err := strconv.ParseUint(strings.TrimSpace(v), 16, 64)
			if err != nil {
				return false, fmt.Errorf("%s: %s %w", path, key, err)
			}
			if mask&sigkillBit != 0 {
				return true, nil
			}
			seen++
		}
	}
	if seen != 2 {
		return false, fmt.Errorf("%s: no pending signal masks", path)
	}
	return false, nil
}

// taskStateFlags returns the state (field 3) and flags (field 9) of a
// task's stat.
func taskStateFlags(b []byte) (byte, uint64, bool) {
	s := string(b)
	i := strings.LastIndexByte(s, ')')
	if i < 0 {
		return 0, 0, false
	}
	f := strings.Fields(s[i+1:])
	const stateField, flagsField = 0, 9 - 3
	if len(f) <= flagsField || f[stateField] == "" {
		return 0, 0, false
	}
	flags, err := strconv.ParseUint(f[flagsField], 10, 64)
	if err != nil {
		return 0, 0, false
	}
	return f[stateField][0], flags, true
}

// containerPIDs returns the processes of the container whose init is host
// pid initPID: those of its cgroup. A cgroup that cannot be read is an
// error, never the init alone: a check over an incomplete list would pass
// a process it never read.
func containerPIDs(procBase string, initPID int) ([]int, error) {
	cg, err := containerCgroupOf(procBase, initPID)
	if err != nil {
		return nil, err
	}
	pids, err := cgroupPIDs(filepath.Join(cgroupRoot(), cg))
	if err != nil {
		return nil, err
	}
	if len(pids) == 0 {
		return nil, fmt.Errorf("cgroup %s lists no process", cg)
	}
	return pids, nil
}

// cgroupPIDs lists the processes of cgroup dir and of every cgroup below
// it. CRIU dumps a container's whole process tree, and a workload may move
// its processes into child cgroups (a delegated layout): checks over
// dir's own cgroup.procs alone would pass a worker they never read. A
// child cgroup removed while it is read has no processes; any other read
// that fails is an error, never a shorter list.
func cgroupPIDs(dir string) ([]int, error) {
	var pids []int
	err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			if path != dir && errors.Is(err, fs.ErrNotExist) {
				return nil // removed since its parent was read
			}
			return err
		}
		if !d.IsDir() {
			return nil
		}
		if path != dir && threadedCgroup(path) {
			// A threaded cgroup's cgroup.procs is not readable
			// (EOPNOTSUPP); its processes are listed in its threaded
			// domain's, an ancestor read already.
			return fs.SkipDir
		}
		b, err := os.ReadFile(filepath.Join(path, "cgroup.procs"))
		if err != nil {
			if path != dir && errors.Is(err, fs.ErrNotExist) {
				return nil
			}
			return err
		}
		for _, f := range strings.Fields(string(b)) {
			if n, err := strconv.Atoi(f); err == nil {
				pids = append(pids, n)
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return pids, nil
}

// threadedCgroup reports a cgroup v2 directory whose cgroup.type is
// "threaded". A domain, a threaded domain, or a type not read is not.
func threadedCgroup(path string) bool {
	b, err := os.ReadFile(filepath.Join(path, "cgroup.type"))
	return err == nil && strings.TrimSpace(string(b)) == "threaded"
}

// deletedFiles adds the deleted regular files process pid holds open or
// mapped to ghosts, keyed by device and inode. memfd files are not ghost
// files (criu dumps them as memfd) and are left out. It returns the first
// error statting such a file, other than one gone since it was listed:
// the file was left out, which a size estimate must not ignore.
func deletedFiles(procBase string, pid int, ghosts map[string]ghostFile) error {
	base := filepath.Join(procBase, strconv.Itoa(pid))
	mounts := readMountinfo(filepath.Join(base, "mountinfo"))
	var firstErr error
	see := func(link, target string) {
		if !strings.HasSuffix(target, " (deleted)") || strings.HasPrefix(target, "/memfd:") || !strings.HasPrefix(target, "/") {
			return
		}
		var st syscall.Stat_t
		if err := syscall.Stat(link, &st); err != nil {
			if !errors.Is(err, syscall.ENOENT) && firstErr == nil {
				firstErr = fmt.Errorf("cannot size the deleted file %s of pid %d: %w", strings.TrimSuffix(target, " (deleted)"), pid, err)
			}
			return
		}
		if st.Mode&syscall.S_IFMT != syscall.S_IFREG {
			return
		}
		key := fmt.Sprintf("%d:%d", st.Dev, st.Ino)
		if _, ok := ghosts[key]; !ok {
			path := strings.TrimSuffix(target, " (deleted)")
			ghosts[key] = ghostFile{path: path, allocated: st.Blocks * 512, apparently: st.Size, readOnly: mountReadOnly(mounts, path)}
		}
	}
	if ents, err := os.ReadDir(filepath.Join(base, "fd")); err == nil {
		for _, e := range ents {
			link := filepath.Join(base, "fd", e.Name())
			if t, err := os.Readlink(link); err == nil {
				see(link, t)
			}
		}
	}
	if ents, err := os.ReadDir(filepath.Join(base, "map_files")); err == nil {
		for _, e := range ents {
			link := filepath.Join(base, "map_files", e.Name())
			if t, err := os.Readlink(link); err == nil {
				see(link, t)
			}
		}
	}
	return firstErr
}

// anonymousBytes is the anonymous memory of process pid.
func anonymousBytes(procBase string, pid int) int64 {
	f, err := os.Open(filepath.Join(procBase, strconv.Itoa(pid), "smaps_rollup"))
	if err != nil {
		return 0
	}
	defer func() { _ = f.Close() }()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if rest, ok := strings.CutPrefix(sc.Text(), "Anonymous:"); ok {
			kb, _ := strconv.ParseInt(strings.TrimSuffix(strings.TrimSpace(rest), " kB"), 10, 64)
			return kb << 10
		}
	}
	return 0
}

// capturePreflight runs the spec checks of every member and the host
// checks on each member's node.
func (a *Agent) capturePreflight(ctx context.Context, ranks, companions []*corev1.Pod, companionContainers map[string]string, log *logrus.Entry) []PreflightFinding {
	type member struct {
		pod       *corev1.Pod
		container string
		rank      bool
	}
	members := make([]member, 0, len(ranks)+len(companions))
	for _, r := range ranks {
		members = append(members, member{r, gpuContainer(r), true})
	}
	for _, c := range companions {
		members = append(members, member{c, companionContainers[c.Name], false})
	}
	// The spec checks all run before any host check starts: the host
	// checks append from their goroutines, and the slice is theirs alone
	// (under mu) from then on.
	var fs []PreflightFinding
	for _, m := range members {
		fs = append(fs, a.podPreflight(m.pod, m.container, m.rank)...)
	}
	// The capture's rule (nixlSpansNodes): an engine whose GPU ranks run on
	// more than one node is not paused. One rank with its companions is.
	// Only a rank opted in (nixlOptInFromPod) is paused: a rank annotated
	// but admitted without the marker is captured as not opted in.
	if n := rankNodes(ranks); n > 1 && a.nixlPauseOn() {
		for _, r := range ranks {
			if opted, _ := nixlOptInFromPod(a.nixlPauseOn(), r, gpuContainer(r)); opted {
				fs = append(fs, PreflightFinding{Pod: r.Name, Container: gpuContainer(r), Severity: preflightBlock, Check: "nixl-pause",
					Detail: fmt.Sprintf("the pod opted in to nixl-pause, but its engine spans nodes (its GPU ranks run on %d nodes); nixl-pause is not supported for an engine that spans nodes yet", n)})
			}
		}
	}
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, m := range members {
		wg.Add(1)
		go func(m member) {
			defer wg.Done()
			host, err := a.fetchHostPreflight(ctx, m.pod, m.container)
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				log.WithError(err).WithField("pod", m.pod.Name).Warn("capture preflight: cannot run the host checks of a member")
				fs = append(fs, PreflightFinding{Pod: m.pod.Name, Container: m.container, Severity: preflightWarn, Check: "host",
					Detail: "host checks did not run: " + err.Error(), agentUnreachable: agentUnreachable(err)})
				// The disk check is one of them, and does not fail open
				// (capture_disk.go).
				if a.config.CaptureDiskKeepPercent > 0 {
					fs = append(fs, PreflightFinding{Pod: m.pod.Name, Container: m.container, Severity: preflightBlock, Check: diskCheck,
						Detail: "the checkpoint disk of the member's node was not checked: " + err.Error()})
				}
				return
			}
			fs = append(fs, host...)
			// Every member's node must have checked its disk: one whose
			// agent has the check off, or predates it, sends none.
			if a.config.CaptureDiskKeepPercent > 0 && !hasDiskFinding(host, m.pod.Name, m.pod.Spec.NodeName) {
				fs = append(fs, PreflightFinding{Pod: m.pod.Name, Container: m.container, Severity: preflightBlock, Check: diskCheck,
					Detail: "the member's node did not check its checkpoint disk (its agent has the check off or predates it)"})
			}
		}(m)
	}
	wg.Wait()
	return append(fs, nodeDiskFindings(fs)...)
}

// hostPreflightOf is the node's host checks podPreflightHandler runs; a
// variable for tests.
var hostPreflightOf = (*Agent).hostPreflight

// captureQuery marks the per-pod preflight a capture runs, as opposed to an
// on-demand report: the member's node then notes the room the capture
// lacks (noteCaptureShortfall).
const captureQuery = "capture"

type captureIntentKey struct{}

// withCaptureIntent marks ctx as a capture's own preflight.
func withCaptureIntent(ctx context.Context) context.Context {
	return context.WithValue(ctx, captureIntentKey{}, true)
}

func captureIntent(ctx context.Context) bool {
	v, _ := ctx.Value(captureIntentKey{}).(bool)
	return v
}

// fetchHostPreflight runs the host checks of a member on its node's agent.
func (a *Agent) fetchHostPreflight(ctx context.Context, pod *corev1.Pod, container string) ([]PreflightFinding, error) {
	base, err := a.peerAgentURL(ctx, pod.Spec.NodeName)
	if err != nil {
		return nil, err
	}
	u := fmt.Sprintf("%s/v1/capture-preflight/pod/%s/%s?container=%s", base, url.PathEscape(pod.Namespace), url.PathEscape(pod.Name), url.QueryEscape(container))
	if captureIntent(ctx) {
		u += "&" + captureQuery + "=1"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, http.NoBody)
	if err != nil {
		return nil, err
	}
	resp, err := fabricHTTPClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	b, _ := io.ReadAll(io.LimitReader(resp.Body, peerBodyLimit(resp)))
	if resp.StatusCode != http.StatusOK {
		return nil, peerBodyFailure(ctx, "preflight", resp.StatusCode, b)
	}
	var fs []PreflightFinding
	if err := json.Unmarshal(b, &fs); err != nil {
		return nil, err
	}
	return fs, nil
}

// podPreflightHandler serves the host checks of a pod on this node.
func (a *Agent) podPreflightHandler(w http.ResponseWriter, r *http.Request) {
	v := mux.Vars(r)
	fs, err := hostPreflightOf(a, r.Context(), v["namespace"], v["pod"], r.URL.Query().Get("container"))
	if err != nil {
		failErr(w, http.StatusNotFound, err, codeNotFound)
		return
	}
	// Only a capture's own preflight asks this node to make room for it
	// (record_retire.go); an on-demand report changes nothing.
	if r.URL.Query().Get(captureQuery) == "1" {
		a.noteCaptureShortfall(fs, time.Now())
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(fs)
}

// instancePreflightHandler reports on the instance whose rank 0 is the
// pod: its members as a capture would find them, and every finding.
func (a *Agent) instancePreflightHandler(w http.ResponseWriter, r *http.Request) {
	v := mux.Vars(r)
	ctx := r.Context()
	log := a.log.WithFields(logrus.Fields{"pod": v["namespace"] + "/" + v["pod"], "op": "capture-preflight"})
	leader, err := a.kubeClient.CoreV1().Pods(v["namespace"]).Get(ctx, v["pod"], metav1.GetOptions{})
	if err != nil {
		failErr(w, http.StatusNotFound, err, codeNotFound)
		return
	}
	o, size, ok := podRank(leader, modelvolume.CacheOrdinalAnnotation, modelvolume.CacheGroupSizeAnnotation)
	if !ok || o != 0 {
		fail(w, http.StatusBadRequest, codeRequestInvalid, report.Msg("the pod is not rank 0 of an instance"))
		return
	}
	pods, err := a.kubeClient.CoreV1().Pods(leader.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		failErr(w, http.StatusInternalServerError, err, codeInternal)
		return
	}
	ranks, err := instanceRanks(pods.Items, leader, size, modelvolume.CacheOrdinalAnnotation, modelvolume.CacheGroupSizeAnnotation, func(p *corev1.Pod) bool {
		return p.Annotations[webhook.CRIURestoreAnnotation] == "" && rootfsonly.IsPodReady(p)
	})
	if err != nil {
		writeFailure(w, http.StatusConflict, report.FailureOf(err, codeConflict))
		return
	}
	companions, containers, err := a.discoverCompanions(ctx, ranks, log)
	if err != nil {
		writeFailure(w, http.StatusConflict, report.FailureOf(err, codeConflict))
		return
	}
	rep := PreflightReport{Namespace: leader.Namespace, Findings: a.capturePreflight(ctx, ranks, companions, containers, log)}
	for _, p := range ranks {
		rep.Ranks = append(rep.Ranks, p.Name+"/"+gpuContainer(p))
	}
	for _, p := range companions {
		rep.Companions = append(rep.Companions, p.Name+"/"+containers[p.Name])
	}
	rep.Capturable = len(blocking(rep.Findings)) == 0
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(rep)
}

// mountEntry is one line of a mountinfo: a mount point and whether it is
// read-only.
type mountEntry struct {
	point    string
	readOnly bool
	root     string // the mounted directory, within its filesystem
}

// readMountinfo reads the mount points of a mount namespace; nil when it
// cannot.
func readMountinfo(path string) []mountEntry {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var out []mountEntry
	for _, line := range strings.Split(string(b), "\n") {
		// id parent major:minor root mount-point options ...
		f := strings.Fields(line)
		if len(f) < 6 {
			continue
		}
		ro := false
		for _, o := range strings.Split(f[5], ",") {
			ro = ro || o == "ro"
		}
		out = append(out, mountEntry{point: unescapeMountinfo(f[4]), readOnly: ro, root: unescapeMountinfo(f[3])})
	}
	return out
}

// mountReadOnly reports whether path's mount (the longest mount point
// above it; the last mounted wins) is read-only.
func mountReadOnly(mounts []mountEntry, path string) bool {
	best, ro := -1, false
	for _, m := range mounts {
		if (path == m.point || strings.HasPrefix(path, strings.TrimSuffix(m.point, "/")+"/") || m.point == "/") && len(m.point) >= best {
			best, ro = len(m.point), m.readOnly
		}
	}
	return ro
}

// gpushareStoreOutside is the host path of pod's gpushare store volume
// when it lies outside the checkpoint host root, "" otherwise (or without
// the volume).
func gpushareStoreOutside(pod *corev1.Pod, root string) string {
	for _, v := range pod.Spec.Volumes {
		if v.Name != webhook.GPUShareStoreVolume || v.HostPath == nil {
			continue
		}
		p, r := filepath.Clean(v.HostPath.Path), filepath.Clean(root)
		if p != r && !strings.HasPrefix(p, r+"/") {
			return v.HostPath.Path
		}
	}
	return ""
}
