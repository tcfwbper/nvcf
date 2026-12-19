// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/unix"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

func findingFor(fs []PreflightFinding, check string) (PreflightFinding, bool) {
	for _, f := range fs {
		if f.Check == check {
			return f, true
		}
	}
	return PreflightFinding{}, false
}

func TestPodPreflight(t *testing.T) {
	a := &Agent{config: Config{Webhook: WebhookConfig{CaptureLivenessBudget: 300}}}
	share, always := true, corev1.ContainerRestartPolicyAlways
	execProbe := &corev1.Probe{ProbeHandler: corev1.ProbeHandler{Exec: &corev1.ExecAction{Command: []string{"check"}}}, PeriodSeconds: 10, FailureThreshold: 30}
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "w"}, Spec: corev1.PodSpec{
		ShareProcessNamespace: &share,
		InitContainers:        []corev1.Container{{Name: "beacon", RestartPolicy: &always}},
		Containers: []corev1.Container{
			{Name: "main", ReadinessProbe: execProbe, Env: []corev1.EnvVar{{Name: "LD_PRELOAD", Value: webhook.GPUShareLibPath}}},
			{Name: "sidecar", LivenessProbe: execProbe},
		},
	}}
	fs := a.podPreflight(pod, "main", true)
	if len(blocking(fs)) != 0 {
		t.Fatalf("no blocking findings expected: %+v", fs)
	}
	for check, sev := range map[string]string{"shared-pid-namespace": preflightInfo, "native-sidecar": preflightInfo} {
		if f, ok := findingFor(fs, check); !ok || f.Severity != sev {
			t.Errorf("%s: %+v %v", check, f, ok)
		}
	}
	var mainExec, sideExec string
	for _, f := range fs {
		if f.Check == "exec-probe" && f.Container == "main" {
			mainExec = f.Severity
		}
		if f.Check == "exec-probe" && f.Container == "sidecar" {
			sideExec = f.Severity
		}
	}
	if mainExec != preflightWarn || sideExec != preflightInfo {
		t.Errorf("exec probes: dumped container %q, sidecar %q; want warn, info", mainExec, sideExec)
	}

	// A rank without gpushare, a probe too tight for the capture.
	tight := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "w2"}, Spec: corev1.PodSpec{Containers: []corev1.Container{
		{Name: "main", LivenessProbe: &corev1.Probe{PeriodSeconds: 10, FailureThreshold: 6}},
	}}}
	b := blocking(a.podPreflight(tight, "main", true))
	if len(b) != 2 {
		t.Fatalf("want liveness and gpushare to block, got %+v", b)
	}
}

func TestGhostFindings(t *testing.T) {
	ghosts := map[string]ghostFile{
		"1:1": {path: "/dev/shm/kv.mmap", allocated: 600 << 30},
		"1:2": {path: "/dev/shm/small", allocated: 4096},
		"1:3": {path: "/dev/shm/tier", allocated: 2 << 30},
	}
	fs := ghostFindings("w", "main", ghosts, 20<<30, 512<<30)
	var block, warn int
	for _, f := range fs {
		switch {
		case f.Check == "ghost-file" && f.Severity == preflightBlock:
			block++
			if !strings.Contains(f.Detail, "/dev/shm/kv.mmap") {
				t.Errorf("block names the file: %s", f.Detail)
			}
		case f.Check == "ghost-file" && f.Severity == preflightWarn:
			warn++
		}
	}
	if block != 1 || warn != 1 {
		t.Errorf("block=%d warn=%d, want 1 and 1: %+v", block, warn, fs)
	}
	if f, ok := findingFor(fs, "memory"); !ok || !strings.Contains(f.Detail, "20.0 GiB") {
		t.Errorf("memory finding: %+v", f)
	}
}

// A deleted file this process holds open is found, keyed by its inode,
// with its allocated size.
func TestDeletedFiles(t *testing.T) {
	f, err := os.Create(filepath.Join(t.TempDir(), "held"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	if _, err := f.Write(make([]byte, 1<<20)); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(f.Name()); err != nil {
		t.Fatal(err)
	}
	ghosts := map[string]ghostFile{}
	if err := deletedFiles("/proc", os.Getpid(), ghosts); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, g := range ghosts {
		if g.path == f.Name() {
			found = true
			if g.apparently != 1<<20 || g.allocated <= 0 {
				t.Errorf("sizes: %+v", g)
			}
		}
	}
	if !found {
		t.Fatalf("held deleted file not found among %v", ghosts)
	}
}

func TestCgroupPIDs(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cgroup.procs"), []byte("45\n591\n\n675\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := cgroupPIDs(dir); err != nil || len(got) != 3 || got[0] != 45 || got[2] != 675 {
		t.Errorf("got %v %v", got, err)
	}
}

// The webhook's pid floor is what the agent writes.
func TestPIDReserveFloorMatchesTheAgent(t *testing.T) {
	if webhook.PIDReserveFloor != reservedPIDFloor*2 {
		t.Fatalf("webhook.PIDReserveFloor %d, agent writes %d", webhook.PIDReserveFloor, reservedPIDFloor*2)
	}
	pod := &corev1.Pod{Status: corev1.PodStatus{InitContainerStatuses: []corev1.ContainerStatus{
		{Name: webhook.PIDReserveInit, State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}}}}}
	if !initRunning(pod, webhook.PIDReserveInit) || initRunning(pod, "other") {
		t.Error("initRunning")
	}
}

// A deleted file on a read-only mount (a node bundle replaced under a
// running pod) blocks: a restore cannot recreate it there.
func TestGhostOnReadOnlyMountBlocks(t *testing.T) {
	mounts := readMountinfoFrom(t, `22 1 0:1 / / rw,relatime - overlay overlay rw
30 22 259:1 /bundle/nvsnap /nvsnap ro,relatime - ext4 /dev/x rw
31 30 0:2 / /nvsnap/scratch rw - tmpfs tmpfs rw
32 22 0:3 / /dev/shm rw - tmpfs shm rw`)
	for path, want := range map[string]bool{
		"/nvsnap/libnvsnap_gpushare.so": true,
		"/nvsnap/scratch/x":             false,
		"/dev/shm/kv.mmap":              false,
		"/usr/lib/x":                    false,
	} {
		if got := mountReadOnly(mounts, path); got != want {
			t.Errorf("%s: read-only = %v, want %v", path, got, want)
		}
	}
	fs := ghostFindings("w", "main", map[string]ghostFile{"1:1": {path: "/nvsnap/libnvsnap_gpushare.so", allocated: 4 << 20, readOnly: true}}, 0, 1<<40)
	if b := blocking(fs); len(b) != 1 || !strings.Contains(b[0].Detail, "read-only mount") {
		t.Fatalf("want one blocking finding about the read-only mount: %+v", fs)
	}
}

func readMountinfoFrom(t *testing.T, content string) []mountEntry {
	t.Helper()
	p := filepath.Join(t.TempDir(), "mountinfo")
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return readMountinfo(p)
}

// Every member's findings survive: the spec checks of later members were
// appended while earlier members' host checks appended from their
// goroutines, and findings were lost (review: 255 of 256). Run with -race.
func TestCapturePreflightKeepsEveryFinding(t *testing.T) {
	a := &Agent{config: Config{Webhook: WebhookConfig{CaptureLivenessBudget: 300}}, log: quietLog()}
	// Model a failed peer-client initialization. No rank should attempt
	// to use the developer's kubeconfig or depend on cluster discovery.
	a.peerKubeOnce.Do(func() {})
	const n = 128
	var ranks []*corev1.Pod
	for i := range n {
		ranks = append(ranks, &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: fmt.Sprintf("rank-%d", i)},
			Spec: corev1.PodSpec{NodeName: "node", Containers: []corev1.Container{{Name: "main"}}}})
	}
	var spec int
	for _, r := range ranks {
		spec += len(a.podPreflight(r, "main", true))
	}
	// Without a cluster client every host check fails at once: one
	// warning per member, appended as fast as the loop runs.
	fs := a.capturePreflight(context.Background(), ranks, nil, nil, logrus.NewEntry(logrus.New()))
	if want := spec + n; len(fs) != want {
		t.Errorf("%d findings, want %d (%d spec + %d host)", len(fs), want, spec, n)
	}
}

// fakeRDMAProc writes the /proc entries of process pid that the RDMA check
// reads: its fd links, its maps and its comm.
func fakeRDMAProc(t *testing.T, base string, pid int, comm string, fds map[string]string, maps string) {
	t.Helper()
	dir := filepath.Join(base, fmt.Sprint(pid))
	if err := os.MkdirAll(filepath.Join(dir, "fd"), 0o755); err != nil {
		t.Fatal(err)
	}
	for fd, target := range fds {
		if err := os.Symlink(target, filepath.Join(dir, "fd", fd)); err != nil {
			t.Fatal(err)
		}
	}
	for name, content := range map[string]string{"maps": maps, "comm": comm + "\n"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// RDMA devices are found open and mapped (a doorbell page), once each;
// the GPU's devices and ordinary files are not RDMA devices.
func TestRDMADevices(t *testing.T) {
	proc := t.TempDir()
	fakeRDMAProc(t, proc, 41, "VllmWorker", map[string]string{
		"3": "/dev/infiniband/uverbs0",
		"4": "/dev/nvidia0",
		"5": "/dev/infiniband/rdma_cm",
		"6": "socket:[123]",
	}, `7f0000000000-7f0000001000 rw-s 00000000 00:06 512 /dev/infiniband/uverbs0
7f0000001000-7f0000002000 rw-s 00001000 00:06 513 /dev/infiniband/uverbs1
7f0000002000-7f0000003000 r-xp 00000000 103:01 77 /usr/lib/libibverbs.so.1
7f0000003000-7f0000004000 rw-p 00000000 00:00 0
`)
	got := strings.Join(rdmaDevices(proc, 41), " ")
	if want := "/dev/infiniband/rdma_cm /dev/infiniband/uverbs0 /dev/infiniband/uverbs1"; got != want {
		t.Errorf("devices %q, want %q", got, want)
	}
	// libibverbs loaded but no device open: the process holds no RDMA
	// state.
	fakeRDMAProc(t, proc, 42, "EngineCore", map[string]string{"3": "/dev/nvidia0", "4": "/dev/shm/pool"},
		"7f0000002000-7f0000003000 r-xp 00000000 103:01 77 /usr/lib/libibverbs.so.1\n")
	if devs := rdmaDevices(proc, 42); len(devs) != 0 {
		t.Errorf("a process without RDMA devices: %v", devs)
	}
	// A process gone by the time it is read holds nothing.
	if devs := rdmaDevices(proc, 43); len(devs) != 0 {
		t.Errorf("a missing process: %v", devs)
	}
}

// Each process holding RDMA devices blocks the capture, named with its
// devices; none, nothing.
func TestRDMAFindingsBlock(t *testing.T) {
	proc := t.TempDir()
	fakeRDMAProc(t, proc, 41, "VllmWorker", nil, "")
	fakeRDMAProc(t, proc, 9, "nixl", nil, "")
	fs := rdmaFindings(proc, "w-0", "main", map[int][]string{
		41: {"/dev/infiniband/uverbs0", "/dev/infiniband/uverbs1"},
		9:  {"/dev/infiniband/uverbs2"},
	})
	if b := blocking(fs); len(b) != 2 {
		t.Fatalf("want 2 blocking findings: %+v", fs)
	}
	for i, want := range []string{"process 9 (nixl) holds RDMA devices /dev/infiniband/uverbs2:",
		"process 41 (VllmWorker) holds RDMA devices /dev/infiniband/uverbs0, /dev/infiniband/uverbs1:"} {
		if f := fs[i]; f.Check != "rdma" || f.Pod != "w-0" || f.Container != "main" || !strings.HasPrefix(f.Detail, want) {
			t.Errorf("finding %d: %+v, want detail starting %q", i, f, want)
		}
	}
	if fs := rdmaFindings(proc, "w-0", "main", map[int][]string{}); len(fs) != 0 {
		t.Errorf("findings without RDMA devices: %+v", fs)
	}
}

// A process whose NCCL takes its verbs from libnvsnap_ibv.so warns instead
// of blocking: the GPU suspend releases NCCL's RDMA state.
func TestRDMAFindingsIBVLibWarns(t *testing.T) {
	proc := t.TempDir()
	fakeRDMAProc(t, proc, 41, "VllmWorker", nil,
		"7f0000002000-7f0000003000 r-xp 00000000 103:01 78 /opt/nvsnap/bin/libnvsnap_ibv.so\n")
	fakeRDMAProc(t, proc, 9, "nixl", nil, "7f0000002000-7f0000003000 r-xp 00000000 103:01 77 /usr/lib/libibverbs.so.1\n")
	fs := rdmaFindings(proc, "w-0", "main", map[int][]string{
		41: {"/dev/infiniband/uverbs0"},
		9:  {"/dev/infiniband/uverbs2"},
	})
	if len(fs) != 2 || fs[0].Severity != preflightBlock || fs[1].Severity != preflightWarn {
		t.Fatalf("want process 9 blocking and process 41 warning: %+v", fs)
	}
	if !strings.Contains(fs[1].Detail, "process 41 (VllmWorker) holds RDMA devices /dev/infiniband/uverbs0 through libnvsnap_ibv.so") {
		t.Errorf("warning detail: %s", fs[1].Detail)
	}
}

// DEVX channel files do not block, through the production scan
// (processFindings): a vLLM worker whose NIXL (UCX's IB transport) keeps
// one, beside NCCL's verbs through libnvsnap_ibv.so, warns as before,
// naming only its device file; a process that holds nothing but a DEVX
// channel, with no libnvsnap_ibv.so, has no RDMA finding at all. A loaded
// NCCL net plugin is named in the warning.
func TestRDMAFindingsDEVXDoesNotBlock(t *testing.T) {
	stubSocketProtocols(t, func(int, int) (int, error) { return unix.IPPROTO_TCP, nil })
	proc := t.TempDir()
	fakeRDMAProc(t, proc, 41, "VLLM::Worker_DP", map[string]string{
		"3": "/dev/infiniband/uverbs0",
		"4": "anon_inode:[devx_async_event]",
		"5": "anon_inode:[infinibandevent]",
	}, `7f0000002000-7f0000003000 r-xp 00000000 103:01 78 /opt/nvsnap/bin/libnvsnap_ibv.so
7f0000003000-7f0000004000 r-xp 00000000 103:01 79 /usr/lib/python3/site-packages/nixl_cu12.libs/libuct_ib.so.0
`)
	fakeRDMAProc(t, proc, 42, "trtllm-serve", map[string]string{"3": "/dev/infiniband/uverbs1"},
		`7f0000002000-7f0000003000 r-xp 00000000 103:01 78 /opt/nvsnap/bin/libnvsnap_ibv.so
7f0000003000-7f0000004000 r-xp 00000000 103:01 80 /opt/hpcx/nccl_spcx/lib/libnccl-net-spcx.so
`)
	fakeRDMAProc(t, proc, 43, "nixl-agent", map[string]string{
		"3": "anon_inode:[devx_async_event]",
		"4": "anon_inode:[devx_async_cmd]",
	}, "7f0000003000-7f0000004000 r-xp 00000000 103:01 79 /usr/lib/libuct_ib.so.0\n")
	var fs []PreflightFinding
	for _, f := range processFindings(proc, []int{41, 42, 43}, "w-0", "main", 1<<40) {
		if f.Check == "rdma" {
			fs = append(fs, f)
		}
	}
	if b := blocking(fs); len(b) != 0 || len(fs) != 2 {
		t.Fatalf("want 2 rdma warnings (processes 41, 42) and no block: %+v", fs)
	}
	for _, f := range fs {
		if f.PID == 43 {
			t.Errorf("a process holding only DEVX channel files has an RDMA finding: %+v", f)
		}
	}
	if !strings.Contains(fs[0].Detail, "holds RDMA devices /dev/infiniband/uverbs0 through") {
		t.Errorf("process 41's devices are not only its device file: %s", fs[0].Detail)
	}
	if strings.Contains(fs[0].Detail, "net plugin") {
		t.Errorf("a plugin named for a process without one: %s", fs[0].Detail)
	}
	if !strings.Contains(fs[1].Detail, "NCCL net plugin libnccl-net-spcx.so is loaded") {
		t.Errorf("plugin not named: %s", fs[1].Detail)
	}
}

// A process whose environment names its own NCCL_IBVERBS_LIB (its image
// set one, so the preloaded library did not point NCCL at libnvsnap_ibv.so)
// blocks with that reason named: nvsnap never replaces a workload's verbs
// library. A process that names libnvsnap_ibv.so, names none, or whose
// environment cannot be read blocks with the plain reason.
func TestRDMAFindingsNamesTheWorkloadsVerbsLib(t *testing.T) {
	proc := t.TempDir()
	env := map[int]string{
		41: "PATH=/usr/bin\x00NCCL_IBVERBS_LIB=/opt/vendor/lib/libibverbs.so.1\x00NVSNAP_IBV_LIB=/nvsnap/libnvsnap_ibv.so\x00",
		42: "NCCL_IBVERBS_LIB=/nvsnap/libnvsnap_ibv.so\x00",
		43: "PATH=/usr/bin\x00",
	}
	for _, pid := range []int{41, 42, 43, 44} {
		fakeRDMAProc(t, proc, pid, "VllmWorker", nil, "")
		if e, ok := env[pid]; ok {
			if err := os.WriteFile(filepath.Join(proc, fmt.Sprint(pid), "environ"), []byte(e), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	fs := rdmaFindings(proc, "w-0", "main", map[int][]string{
		41: {"/dev/infiniband/uverbs0"}, 42: {"/dev/infiniband/uverbs0"},
		43: {"/dev/infiniband/uverbs0"}, 44: {"/dev/infiniband/uverbs0"},
	})
	if b := blocking(fs); len(b) != 4 {
		t.Fatalf("want 4 blocking findings: %+v", fs)
	}
	const named = "NCCL_IBVERBS_LIB names /opt/vendor/lib/libibverbs.so.1"
	if !strings.Contains(fs[0].Detail, named) {
		t.Errorf("process 41: detail does not name the workload's verbs library: %s", fs[0].Detail)
	}
	for _, f := range fs[1:] {
		if strings.Contains(f.Detail, "NCCL_IBVERBS_LIB") {
			t.Errorf("process %d: %s", f.PID, f.Detail)
		}
	}
}

// CodeRabbit on #4188: an environment read cut at the limit inside
// NCCL_IBVERBS_LIB gave the cut value as the library; one whose last whole
// entry names it still reports it. A very long value is quoted short.
func TestOwnIBVerbsLibAtTheReadLimit(t *testing.T) {
	proc := t.TempDir()
	write := func(pid int, env string) {
		dir := filepath.Join(proc, fmt.Sprint(pid))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "environ"), []byte(env), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	const lib = "/opt/vendor/lib/libibverbs.so.1"
	pad := "PAD=" + strings.Repeat("x", maxEnvironBytes-len("PAD=")-1-len("NCCL_IBVERBS_LIB=/opt/v")) + "\x00"
	write(51, pad+"NCCL_IBVERBS_LIB="+lib+"\x00")                                                                  // cut at "/opt/v"
	write(52, pad[len("NCCL_IBVERBS_LIB="+lib+"\x00"):]+"NCCL_IBVERBS_LIB="+lib+"\x00X="+strings.Repeat("y", 100)) // whole, then cut
	if got := ownIBVerbsLib(proc, 51); got != "" {
		t.Errorf("a value cut at the read limit was reported: %q", got)
	}
	if got := ownIBVerbsLib(proc, 52); got != lib {
		t.Errorf("a whole entry before the limit: got %q, want %q", got, lib)
	}
	long := "/" + strings.Repeat("d", 4096) + "/libibverbs.so.1"
	if got := detailLib(long); len(got) > maxDetailLibBytes+32 || !strings.HasSuffix(got, fmt.Sprintf("(%d bytes)", len(long))) {
		t.Errorf("long library quoted as %d bytes: %.80q", len(got), got)
	}
	if got := detailLib(lib); got != lib {
		t.Errorf("short library quoted as %q", got)
	}
}

// The host checks of a container block its capture when one of its
// processes holds an RDMA device, and only then; the other checks still
// report.
func TestProcessFindingsRDMA(t *testing.T) {
	stubSocketProtocols(t, func(int, int) (int, error) { return unix.IPPROTO_TCP, nil })
	proc := t.TempDir()
	fakeRDMAProc(t, proc, 41, "VllmWorker", map[string]string{"3": "/dev/nvidia0"}, "")
	fakeRDMAProc(t, proc, 42, "frontend", map[string]string{"3": "socket:[9]"}, "")
	fs := processFindings(proc, []int{41, 42}, "w-0", "main", 1<<40)
	if b := blocking(fs); len(b) != 0 {
		t.Fatalf("a container without RDMA devices blocked: %+v", b)
	}
	if _, ok := findingFor(fs, "memory"); !ok {
		t.Errorf("no memory finding: %+v", fs)
	}

	fakeRDMAProc(t, proc, 43, "nixl", map[string]string{"3": "/dev/infiniband/uverbs0"}, "")
	fs = processFindings(proc, []int{41, 42, 43}, "w-0", "main", 1<<40)
	b := blocking(fs)
	if len(b) != 1 || b[0].Check != "rdma" || !strings.Contains(b[0].Detail, "process 43 (nixl)") {
		t.Fatalf("want one rdma block for process 43: %+v", fs)
	}
	if _, ok := findingFor(fs, "memory"); !ok {
		t.Errorf("the RDMA block hid the other findings: %+v", fs)
	}
}

// stubSocketProtocols makes the preflight read socket protocols from f for
// the rest of the test: the fake /proc trees' pids are not real processes.
func stubSocketProtocols(t *testing.T, f func(pid, fd int) (int, error)) {
	t.Helper()
	prev := socketProtocolOf
	socketProtocolOf = f
	t.Cleanup(func() { socketProtocolOf = prev })
}

// A container whose process holds an MPTCP socket blocks its capture,
// named with the process and the fd; TCP, UDP and Unix sockets do not.
// When no socket's protocol can be read, the check says it did not run;
// when some can, the unreadable ones are not reported.
func TestProcessFindingsMPTCP(t *testing.T) {
	proc := t.TempDir()
	fakeRDMAProc(t, proc, 41, "VllmWorker", map[string]string{"3": "socket:[10]", "4": "/dev/nvidia0"}, "")
	fakeRDMAProc(t, proc, 42, "nats-server", map[string]string{"5": "socket:[11]", "6": "socket:[12]", "7": "socket:[13]"}, "")
	protos := map[[2]int]int{{41, 3}: unix.IPPROTO_TCP, {42, 5}: unix.IPPROTO_UDP, {42, 6}: ipprotoMPTCP, {42, 7}: ipprotoMPTCP}
	stubSocketProtocols(t, func(pid, fd int) (int, error) {
		if p, ok := protos[[2]int{pid, fd}]; ok {
			return p, nil
		}
		return 0, fmt.Errorf("no such socket %d/%d", pid, fd)
	})
	fs := processFindings(proc, []int{41, 42}, "nats-0", "nats", 1<<40)
	b := blocking(fs)
	if len(b) != 1 || b[0].Check != "socket" || !strings.Contains(b[0].Detail, "process 42 holds MPTCP sockets") ||
		!strings.Contains(b[0].Detail, "(fd 6, fd 7)") || strings.Contains(b[0].Detail, "nats-server") {
		t.Fatalf("want one socket block for process 42's fds 6 and 7: %+v", fs)
	}
	if _, ok := findingFor(fs, "memory"); !ok {
		t.Errorf("the socket block hid the other findings: %+v", fs)
	}

	protos[[2]int{42, 6}], protos[[2]int{42, 7}] = unix.IPPROTO_TCP, unix.IPPROTO_TCP
	if b := blocking(processFindings(proc, []int{41, 42}, "nats-0", "nats", 1<<40)); len(b) != 0 {
		t.Errorf("TCP and UDP sockets blocked: %+v", b)
	}

	delete(protos, [2]int{42, 5})
	for _, f := range processFindings(proc, []int{41, 42}, "nats-0", "nats", 1<<40) {
		if f.Check == "socket" {
			t.Errorf("an unreadable socket beside readable ones was reported: %+v", f)
		}
	}

	stubSocketProtocols(t, func(pid, fd int) (int, error) {
		return 0, fmt.Errorf("pidfd_getfd %d/%d: operation not permitted", pid, fd)
	})
	fs = processFindings(proc, []int{41, 42}, "nats-0", "nats", 1<<40)
	if len(blocking(fs)) != 0 {
		t.Fatalf("an unreadable protocol blocked: %+v", fs)
	}
	if f, ok := findingFor(fs, "socket"); !ok || f.Severity != preflightWarn || !strings.Contains(f.Detail, "operation not permitted") {
		t.Errorf("want a warning that the socket check did not run: %+v", fs)
	}
}

// The protocol of a real socket of this process, read through pidfd_getfd:
// TCP reads as TCP, and an MPTCP socket, where the kernel has MPTCP, as
// MPTCP. The process's own fd stays open.
func TestPidfdSocketProtocol(t *testing.T) {
	tcp, err := unix.Socket(unix.AF_INET, unix.SOCK_STREAM, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = unix.Close(tcp) }()
	got, err := pidfdSocketProtocol(os.Getpid(), tcp)
	if err != nil {
		t.Skipf("pidfd_getfd unavailable here: %v", err)
	}
	if got != unix.IPPROTO_TCP {
		t.Errorf("TCP socket reads as protocol %d", got)
	}
	if _, err := unix.GetsockoptInt(tcp, unix.SOL_SOCKET, unix.SO_TYPE); err != nil {
		t.Errorf("the socket was closed by the check: %v", err)
	}
	mp, err := unix.Socket(unix.AF_INET, unix.SOCK_STREAM, ipprotoMPTCP)
	if err != nil {
		t.Skipf("no MPTCP in this kernel: %v", err)
	}
	defer func() { _ = unix.Close(mp) }()
	if got, err := pidfdSocketProtocol(os.Getpid(), mp); err != nil || got != ipprotoMPTCP {
		t.Errorf("MPTCP socket reads as %d, %v", got, err)
	}
}

// ucxToolText is a GPU tool whose bundle's shim releases UCX at the
// quiesce (its "ucx" verb), with nixl-pause too.
const ucxToolText = nixlToolText + "ok ucx %d\n"

// ucxShim puts a shim at testShim in process pid's root that exports UCX's
// calls (exports) or not: a real ELF when a C compiler is at hand, else a
// file the stubbed shimReleasesUCX reads.
func ucxShim(t *testing.T, base string, pid int, exports bool) {
	t.Helper()
	dst := filepath.Join(base, fmt.Sprint(pid), "root", strings.TrimPrefix(testShim, "/"))
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		t.Fatal(err)
	}
	if cc, err := exec.LookPath("cc"); err == nil {
		src := filepath.Join(t.TempDir(), "shim.c")
		code := "int cuInit(unsigned f) { return (int)f; }\n"
		if exports {
			code += "int ucp_init_version(void) { return 0; }\nint ucp_worker_create(void) { return 0; }\n"
		}
		if err := os.WriteFile(src, []byte(code), 0o644); err != nil {
			t.Fatal(err)
		}
		if out, err := exec.Command(cc, "-shared", "-fPIC", "-o", dst, src).CombinedOutput(); err != nil {
			t.Fatalf("cc: %v: %s", err, out)
		}
		return
	}
	marker := "no-ucx"
	if exports {
		marker = "ucx"
	}
	if err := os.WriteFile(dst, []byte(marker), 0o644); err != nil {
		t.Fatal(err)
	}
	old := shimReleasesUCX
	shimReleasesUCX = func(f *os.File) bool { b, _ := io.ReadAll(f); return string(b) == "ucx" }
	t.Cleanup(func() { shimReleasesUCX = old })
}

// RDMA a GPU process holds through UCX, under a shim that releases UCX at
// the quiesce, does not refuse the capture, with nixl-pause off on the
// cluster: the shim releases it at the one quiesce boundary, and refuses
// there, with the workload running on, what it cannot release. RDMA that
// nothing releases still blocks: a process without UCX, a shim without
// the UCX release, an older bundle's tool, or a process the capture does
// not suspend (no GPU state).
func TestReleaseFindings_ShimReleasesUCX(t *testing.T) {
	for _, tc := range []struct {
		name      string
		rdmaPID   int    // the process holding RDMA
		ucxLib    string // mapped by 5100; "" none
		exports   bool   // the shim exports UCX's calls
		toolText  string
		wantBlock bool
	}{
		{"UCX under a releasing shim", 5100, "/opt/venv/lib/python3.12/site-packages/.nixl.mesonpy.libs/libucp-3a6f1b2c.so.0.0.0", true, ucxToolText, false},
		{"libucp.so.0", 5100, "/usr/lib/x86_64-linux-gnu/libucp.so.0", true, ucxToolText, false},
		{"no UCX in the process", 5100, "", true, ucxToolText, true},
		{"shim without the UCX release", 5100, "/usr/lib/libucp.so.0", false, ucxToolText, true},
		{"older bundle's tool", 5100, "/usr/lib/libucp.so.0", true, nixlToolText, true},
		{"process without GPU state", 5000, "/usr/lib/libucp.so.0", true, ucxToolText, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base := t.TempDir()
			maps := []string{testShim, "/dev/nvidia1"}
			if tc.ucxLib != "" {
				maps = append(maps, tc.ucxLib)
			}
			fakeGPUProc(t, base, 5000, 1, 5000, []string{testShim, "/usr/lib/libucp.so.0"}, nil) // the API server: no GPU state
			fakeGPUProc(t, base, 5100, 2, 5000, maps, nil)
			for _, pid := range []int{5000, 5100} {
				ucxShim(t, base, pid, tc.exports)
				setMapsIdentity(t, base, pid, testShim)
			}
			rdma := rdmaFindings(base, "w", "engine", map[int][]string{tc.rdmaPID: {"/dev/infiniband/uverbs4", "/dev/infiniband/uverbs5"}})
			// The cluster leaves nixl-pause off; the pod asked for it.
			a := &Agent{config: Config{Webhook: WebhookConfig{NIXLPause: false}}, kubeClient: fake.NewSimpleClientset(nixlPod(true, true))}
			fs := a.releaseFindings(context.Background(), rdma, tc.toolText, base, 5000, "ns", "w", "engine")
			if got := preflightBlocked(fs, "rdma"); got != tc.wantBlock {
				t.Fatalf("rdma blocks %v, want %v: %+v", got, tc.wantBlock, fs)
			}
			// The nixl-pause finding only explains RDMA that still blocks.
			if got := preflightBlocked(fs, "nixl-pause"); got != tc.wantBlock {
				t.Errorf("nixl-pause blocks %v, want %v: %+v", got, tc.wantBlock, fs)
			}
			if !tc.wantBlock {
				if b := blocking(fs); len(b) != 0 {
					t.Errorf("namespace capture refused: %v", preflightRefusal(b))
				}
				if !strings.Contains(fs[0].Detail, "releases UCX's RDMA at the quiesce") {
					t.Errorf("detail does not say who releases it: %s", fs[0].Detail)
				}
			}
		})
	}
}

// elfExports finds UCX's calls defined in a shared object, and not ones it
// only imports or does not have.
func TestElfExports(t *testing.T) {
	if _, err := exec.LookPath("cc"); err != nil {
		t.Skip("no C compiler")
	}
	base := t.TempDir()
	fakeGPUProc(t, base, 5100, 2, 5000, []string{testShim}, nil)
	ucxShim(t, base, 5100, true)
	setMapsIdentity(t, base, 5100, testShim)
	fh := openMappedShim(base, 5100)
	if fh == nil {
		t.Fatal("the mapped shim was not found")
	}
	lib := fh.Name()
	_ = fh.Close()
	if !elfExports(lib, "ucp_init_version", "ucp_worker_create") {
		t.Errorf("%s: UCX's calls not found", lib)
	}
	if elfExports(lib, "ucp_init_version", "ucp_ep_create") {
		t.Error("a call the library does not define was found")
	}
	src := filepath.Join(t.TempDir(), "imp.c")
	if err := os.WriteFile(src, []byte("extern int ucp_init_version(void);\nint f(void) { return ucp_init_version(); }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	imp := filepath.Join(t.TempDir(), "libimp.so")
	if out, err := exec.Command("cc", "-shared", "-fPIC", "-o", imp, src).CombinedOutput(); err != nil {
		t.Fatalf("cc: %v: %s", err, out)
	}
	if elfExports(imp, "ucp_init_version") {
		t.Error("an imported call counted as exported")
	}
	if elfExports(filepath.Join(base, "missing.so"), "ucp_init_version") || openMappedShim(base, 4242) != nil {
		t.Error("a missing file or process exports something")
	}
}

// setMapsIdentity writes, on process pid's maps line for path, the device
// and inode of path's file in the process's root, as the kernel shows the
// mapped file's.
func setMapsIdentity(t *testing.T, base string, pid int, path string) {
	t.Helper()
	var st unix.Stat_t
	if err := unix.Stat(filepath.Join(base, fmt.Sprint(pid), "root", strings.TrimPrefix(path, "/")), &st); err != nil {
		t.Fatal(err)
	}
	mp := filepath.Join(base, fmt.Sprint(pid), "maps")
	b, err := os.ReadFile(mp)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(string(b), "\n")
	for i, l := range lines {
		f := strings.Fields(l)
		if len(f) >= 6 && f[5] == path {
			f[3], f[4] = fmt.Sprintf("%02x:%02x", unix.Major(uint64(st.Dev)), unix.Minor(uint64(st.Dev))), fmt.Sprint(st.Ino) //nolint:unconvert // Dev's type differs by arch
			lines[i] = strings.Join(f, " ")
		}
	}
	if err := os.WriteFile(mp, []byte(strings.Join(lines, "\n")), 0o644); err != nil {
		t.Fatal(err)
	}
}

// Without map_files, the shim's path in the process's root stands for the
// mapping only when it is the same file (device and inode, as maps shows
// them). A shim replaced since the process loaded it (another inode at
// the path) does not downgrade the process's RDMA: it may not be what the
// process runs. The control: the same file releases it.
func TestReleaseFindings_ReplacedShimKeepsTheRDMABlock(t *testing.T) {
	if _, err := exec.LookPath("cc"); err != nil {
		t.Skip("no C compiler")
	}
	for _, same := range []bool{true, false} {
		t.Run(fmt.Sprintf("same-file=%v", same), func(t *testing.T) {
			base := t.TempDir()
			fakeGPUProc(t, base, 5000, 1, 5000, []string{testShim}, nil)
			fakeGPUProc(t, base, 5100, 2, 5000, []string{testShim, "/dev/nvidia1", "/usr/lib/libucp.so.0"}, nil)
			for _, pid := range []int{5000, 5100} {
				ucxShim(t, base, pid, true)
			}
			if same {
				setMapsIdentity(t, base, 5100, testShim)
			}
			rdma := rdmaFindings(base, "w", "engine", map[int][]string{5100: {"/dev/infiniband/uverbs4"}})
			a := &Agent{config: Config{Webhook: WebhookConfig{NIXLPause: false}}, kubeClient: fake.NewSimpleClientset(nixlPod(true, true))}
			fs := a.releaseFindings(context.Background(), rdma, ucxToolText, base, 5000, "ns", "w", "engine")
			if got := preflightBlocked(fs, "rdma"); got == same {
				t.Fatalf("same file %v: rdma blocks %v: %+v", same, got, fs)
			}
		})
	}
}

// M1: a pod started before nvsnap's data moved mounts its gpushare store
// from the old checkpoint directory; the agent saves stores and opens
// fabric sessions under the new one, which the pod does not see. Its
// capture is refused with the reason, instead of failing or saving the
// wrong store.
func TestPodPreflightStoreOutsideCheckpointDir(t *testing.T) {
	a := &Agent{config: Config{CheckpointHostDir: "/var/lib/kubelet/nvsnap/checkpoints", Webhook: WebhookConfig{CaptureLivenessBudget: 300}}}
	pod := func(store string) *corev1.Pod {
		return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "w"}, Spec: corev1.PodSpec{
			Containers: []corev1.Container{{Name: "main", Env: []corev1.EnvVar{{Name: "LD_PRELOAD", Value: webhook.GPUShareLibPath}}}},
			Volumes: []corev1.Volume{{Name: webhook.GPUShareStoreVolume, VolumeSource: corev1.VolumeSource{
				HostPath: &corev1.HostPathVolumeSource{Path: store}}}},
		}}
	}
	for store, want := range map[string]bool{
		"/var/lib/kubelet/nvsnap/checkpoints/gpushare-pods":      false,
		"/var/lib/kubelet/nvsnap/checkpoints/abc__1/gpushare":    false, // a restore placeholder's
		"/var/lib/kubelet//nvsnap/checkpoints/gpushare-pods/":    false,
		"/var/lib/containerd/nvsnap-checkpoints/gpushare-pods":   true,
		"/var/lib/containerd/nvsnap-checkpoints/abc__1/gpushare": true,
		"/var/lib/kubelet/nvsnap/checkpoints-old/gpushare-pods":  true,
	} {
		fs := a.podPreflight(pod(store), "main", true)
		if got := preflightBlocked(fs, "gpushare-store"); got != want {
			t.Errorf("store %s: blocked=%v, want %v (%+v)", store, got, want, fs)
		}
		if f, _ := findingFor(fs, "gpushare-store"); want && !strings.Contains(f.Detail, "recreate") {
			t.Errorf("store %s: detail %q does not say to recreate the pod", store, f.Detail)
		}
	}
	// A pod without the store volume is not judged by it.
	if preflightBlocked(a.podPreflight(&corev1.Pod{Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main",
		Env: []corev1.EnvVar{{Name: "LD_PRELOAD", Value: webhook.GPUShareLibPath}}}}}}, "main", true), "gpushare-store") {
		t.Error("a pod without a store volume was refused")
	}
}
