// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	goruntime "runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/gorilla/mux"
	"golang.org/x/sys/unix"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"

	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/runtime"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

func podNICsRailsConfig(t *testing.T) RailsConfig {
	cfg := resourceRailsConfig()
	cfg.ToolsDir = t.TempDir()
	cfg.AgentPod, cfg.AgentPodNamespace, cfg.AgentPodUID = "nvsnap-agent-x", "nvsnap-system", "agent-uid"
	cfg.SecretFile = "/run/nvsnap-rails-secret/secret"
	return cfg
}

// fakeIB writes a /sys/class/infiniband: per device, GID index → (GID,
// type).
func fakeIB(t *testing.T, devs map[string]map[int][2]string) string {
	t.Helper()
	root := t.TempDir()
	for dev, gids := range devs {
		port := filepath.Join(root, dev, "ports", "1")
		for _, d := range []string{"gids", "gid_attrs/types"} {
			if err := os.MkdirAll(filepath.Join(port, d), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		for i, g := range gids {
			_ = os.WriteFile(filepath.Join(port, "gids", strconv.Itoa(i)), []byte(g[0]+"\n"), 0o600)
			_ = os.WriteFile(filepath.Join(port, "gid_attrs", "types", strconv.Itoa(i)), []byte(g[1]+"\n"), 0o600)
		}
	}
	return root
}

// fakeProcNet writes <procBase>/<pid>/net/{if_inet6,fib_trie}.
func fakeProcNet(t *testing.T, procBase string, pid int, ifInet6, fibTrie string) {
	t.Helper()
	d := filepath.Join(procBase, strconv.Itoa(pid), "net")
	if err := os.MkdirAll(d, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(d, "if_inet6"), []byte(ifInet6), 0o600)
	_ = os.WriteFile(filepath.Join(d, "fib_trie"), []byte(fibTrie), 0o600)
}

const zeroGID = "0000:0000:0000:0000:0000:0000:0000:0000"

// The pod's NICs are the devices whose routable RoCE v2 GID is an address
// of its network namespace, read on a GB300 cluster 2026-12-04: this pod's four VFs,
// not another pod's VF, not the physical functions (no GIDs), not a
// link-local or RoCE v1 entry.
func TestRailsNetnsNICs_ThePodsVFsOnly(t *testing.T) {
	ib := fakeIB(t, map[string]map[int][2]string{
		"rdma_vf_rail0": {
			0: {"fe80:0000:0000:0000:009f:6bff:fef9:309d", "IB/RoCE v1"},
			1: {"fe80:0000:0000:0000:009f:6bff:fef9:309d", "RoCE v2"},
			2: {"2001:db8:3957:40ea:009f:6bff:fef9:309d", "IB/RoCE v1"},
			3: {"2001:db8:3957:40ea:009f:6bff:fef9:309d", "RoCE v2"},
		},
		"rdma_vf_rail1": {3: {"2001:db8:3a57:40ea:004c:dfff:fe8e:3dcd", "RoCE v2"}},
		"other_pod_vf":  {3: {"2001:db8:3957:40de:003a:2fff:fe4c:65f3", "RoCE v2"}},
		"rdma_rail0":    {0: {zeroGID, ""}},
		"ipv4_vf":       {3: {"0000:0000:0000:0000:0000:ffff:c0a8:0105", "RoCE v2"}},
	})
	proc := t.TempDir()
	fakeProcNet(t, proc, 42,
		"fe80000000000000009f6bfffef9309d 1c 40 20 80     net3\n"+
			"20010db8395740ea009f6bfffef9309d 1c 40 00 00     net3\n"+
			"20010db83a5740ea004cdffffe8e3dcd 1d 40 00 00     net4\n",
		"Local:\n  +-- 0.0.0.0/0 3 0 5\n     |-- 192.168.1.5\n        /32 host LOCAL\n     |-- 192.168.1.0\n        /24 link UNICAST\n")
	nics, err := railsNetnsNICs(proc, ib, 42, sameNetns)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, n := range nics {
		got = append(got, n.dev+"="+n.addr.String())
	}
	want := []string{
		"ipv4_vf=192.168.1.5",
		"rdma_vf_rail0=2001:db8:3957:40ea:9f:6bff:fef9:309d",
		"rdma_vf_rail1=2001:db8:3a57:40ea:4c:dfff:fe8e:3dcd",
	}
	if !slices.Equal(got, want) {
		t.Errorf("NICs %v, want %v", got, want)
	}
}

func TestFibTrieLocal(t *testing.T) {
	got := fibTrieLocal("Main:\n  +-- 0.0.0.0/0\n     |-- 10.245.46.75\n        /32 host LOCAL\n     |-- 10.245.46.0\n        /24 link UNICAST\n")
	if !got["10.245.46.75"] || len(got) != 1 {
		t.Errorf("local %v, want only 10.245.46.75", got)
	}
}

// A pod on the node's network namespace is refused: its NICs are the
// node's.
func TestNotHostNetns(t *testing.T) {
	proc := t.TempDir()
	for _, p := range []string{"1", "7", "8"} {
		_ = os.MkdirAll(filepath.Join(proc, p, "ns"), 0o755)
	}
	_ = os.WriteFile(filepath.Join(proc, "1", "ns", "net"), nil, 0o600)
	_ = os.WriteFile(filepath.Join(proc, "7", "ns", "net"), nil, 0o600)
	if err := os.Link(filepath.Join(proc, "1", "ns", "net"), filepath.Join(proc, "8", "ns", "net")); err != nil {
		t.Fatal(err)
	}
	if err := notHostNetns(proc, 7); err != nil {
		t.Errorf("own namespace refused: %v", err)
	}
	if err := notHostNetns(proc, 8); err == nil {
		t.Error("the node's namespace accepted")
	}
}

// selfContainer is a "container id" this test process's cgroup holds, for
// pidInContainer.
func selfContainer(t *testing.T) railsProc {
	t.Helper()
	b, err := os.ReadFile("/proc/self/cgroup")
	if err != nil {
		t.Skipf("no /proc/self/cgroup: %v", err)
	}
	last := strings.TrimSpace(string(b))
	last = last[strings.LastIndexAny(last, "/:")+1:]
	if len(last) < 12 {
		t.Skipf("this process's cgroup %q is too short to stand for a container id", last)
	}
	return railsProc{pid: os.Getpid(), container: last}
}

// fakeRailsProc lays out <base>/<pid>/{ns/net,ns/mnt,ns/user,status,cgroup}
// for railsNetnsArgs: namespaces as plain files of their own (distinct from
// <base>/1/ns/net, the node's), the user namespace this process's, no
// CAP_SYS_ADMIN, and a cgroup naming container id.
func fakeRailsProc(t *testing.T, base string, pid int, id string) railsProc {
	t.Helper()
	dir := filepath.Join(base, strconv.Itoa(pid))
	if err := os.MkdirAll(filepath.Join(dir, "ns"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"net", "mnt"} {
		if err := os.WriteFile(filepath.Join(dir, "ns", k), nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink("/proc/self/ns/user", filepath.Join(dir, "ns", "user")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "status"), []byte("Name:\tx\nCapEff:\t0000000000000000\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "cgroup"), []byte("0::/kubepods.slice/crio-"+id+".scope\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	return railsProc{pid: pid, container: id}
}

// fakeNodeNetns gives <base>/1 the node's network namespace (a plain file).
func fakeNodeNetns(t *testing.T, base string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(base, "1", "ns"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(base, "1", "ns", "net"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
}

// nvstor-peer runs in the pod's network namespace and the tools mount
// namespace, both by descriptor, with no new privileges and only the
// capabilities a copy needs. On a controlled /proc, so any error from
// building the command fails the test.
func TestRailsNetnsArgs(t *testing.T) {
	base := t.TempDir()
	fakeNodeNetns(t, base)
	pod := fakeRailsProc(t, base, 100, "4f1c2a9e8b7d6c5b4a39281706f5e4d3c2b1a0918273645546372819a0b1c2d3")
	tools := fakeRailsProc(t, base, 200, "5e2d3b0f9c8e7d6c5b4a39281706f5e4d3c2b1a0918273645546372819a0b1c2")
	argv, files, err := railsNetnsArgs(base, pod, tools, []string{"fetch", "--json"})
	if err != nil {
		t.Fatal(err)
	}
	defer closeFiles(files)
	want := []string{"nsenter", "--net=/proc/self/fd/3", "--mount=/proc/self/fd/4", "--",
		"setpriv", "--no-new-privs", "--inh-caps=-all", "--bounding-set=" + railsNetnsCaps, "--", "nvstor-peer", "fetch", "--json"}
	if !slices.Equal(argv, want) {
		t.Errorf("argv %q\nwant %q", argv, want)
	}
	if len(files) != 2 {
		t.Fatalf("%d descriptors, want 2", len(files))
	}
	// Descriptor 3 is the pod's network namespace, 4 the tools' mount one.
	for i, path := range []string{filepath.Join(base, "100", "ns", "net"), filepath.Join(base, "200", "ns", "mnt")} {
		var want, got syscall.Stat_t
		if err := syscall.Stat(path, &want); err != nil {
			t.Fatal(err)
		}
		if err := syscall.Fstat(int(files[i].Fd()), &got); err != nil {
			t.Fatal(err)
		}
		if want.Ino != got.Ino {
			t.Errorf("descriptor %d is not %s", 3+i, path)
		}
	}
	env := railsNetnsEnv("s3cret")
	if len(env) != 2 || !slices.Contains(env, "NVSTOR_PEER_SECRET=s3cret") {
		t.Errorf("env %v: want only PATH and the secret", env)
	}
	// A pod on the node's network namespace is refused, nothing left open.
	if err := os.Remove(filepath.Join(base, "100", "ns", "net")); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(filepath.Join(base, "1", "ns", "net"), filepath.Join(base, "100", "ns", "net")); err != nil {
		t.Fatal(err)
	}
	if _, files, err := railsNetnsArgs(base, pod, tools, []string{"fetch"}); err == nil || !strings.Contains(err.Error(), "node's network namespace") || files != nil {
		t.Errorf("the node's namespace: %v (%d files), want a refusal", err, len(files))
	}
}

// The bounding set keeps nothing that reads what file modes forbid beyond
// the checkpoint copy, administers the system or the network.
func TestRailsNetnsCaps(t *testing.T) {
	for _, c := range []string{"dac_read_search", "sys_admin", "net_admin", "net_raw", "sys_ptrace", "setuid", "setgid"} {
		if strings.Contains(railsNetnsCaps, "+"+c) {
			t.Errorf("bounding set keeps %s", c)
		}
	}
}

// A process that is not the container the runtime named (its pid reused,
// or a stale record) is refused before any namespace is entered.
func TestRailsNetnsArgs_RefusesAProcessOutsideItsContainer(t *testing.T) {
	self := selfContainer(t)
	stale := railsProc{pid: self.pid, container: "0123456789abcdef0123456789abcdef"}
	if _, _, err := railsNetnsArgs("/proc", self, stale, []string{"fetch"}); err == nil || !strings.Contains(err.Error(), "is not container") {
		t.Errorf("a tools process outside its container: %v", err)
	}
	if _, _, err := railsNetnsArgs("/proc", stale, self, []string{"fetch"}); err == nil || !strings.Contains(err.Error(), "is not container") {
		t.Errorf("a pod process outside its container: %v", err)
	}
}

func TestPidInContainer(t *testing.T) {
	proc := t.TempDir()
	const id = "4f1c2a9e8b7d6c5b4a39281706f5e4d3c2b1a0918273645546372819a0b1c2d3"
	write := func(pid int, text string) {
		_ = os.MkdirAll(filepath.Join(proc, strconv.Itoa(pid)), 0o755)
		_ = os.WriteFile(filepath.Join(proc, strconv.Itoa(pid), "cgroup"), []byte(text), 0o600)
	}
	write(10, "0::/kubepods.slice/kubepods-pod1.slice/crio-"+id+".scope\n")
	write(11, "0::/kubepods/burstable/pod1/"+id+"\n")
	write(12, "0::/kubepods.slice/kubepods-pod2.slice/crio-ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff.scope\n")
	for pid, want := range map[int]bool{10: true, 11: true, 12: false, 13: false} {
		if got := pidInContainer(proc, pid, id); got != want {
			t.Errorf("pid %d: %v, want %v", pid, got, want)
		}
	}
	if pidInContainer(proc, 10, "") || pidInContainer(proc, 10, "crio") {
		t.Error("an empty or short id matched")
	}
	if pidInContainer(proc, 1, id) {
		t.Error("pid 1 matched")
	}
}

// labelRuntime answers FindContainerByPod with one container.
type labelRuntime struct {
	pidRuntime
	podUID string
}

func (r labelRuntime) FindContainerByPod(_ context.Context, _, _, name string) (*runtime.ContainerInfo, error) {
	return &runtime.ContainerInfo{Name: name, PID: r.pid, ID: r.id, Labels: map[string]string{"io.kubernetes.pod.uid": r.podUID}}, nil
}

// The tools container is found through the runtime by the agent's pod and
// checked: another pod of that name, or a pid no longer the container's
// (a stale record), is refused.
func TestRailsToolsProc(t *testing.T) {
	proc := t.TempDir()
	const id = "4f1c2a9e8b7d6c5b4a39281706f5e4d3c2b1a0918273645546372819a0b1c2d3"
	_ = os.MkdirAll(filepath.Join(proc, "77"), 0o755)
	_ = os.WriteFile(filepath.Join(proc, "77", "cgroup"), []byte("0::/kubepods.slice/crio-"+id+".scope\n"), 0o600)
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	for name, tc := range map[string]struct {
		rt   labelRuntime
		want bool
	}{
		"the tools container": {labelRuntime{pidRuntime{pid: 77, id: id}, "agent-uid"}, true},
		"another pod":         {labelRuntime{pidRuntime{pid: 77, id: id}, "other-uid"}, false},
		"stale pid":           {labelRuntime{pidRuntime{pid: 77, id: "ffffffffffffffffffffffffffffffff"}, "agent-uid"}, false},
		"not running":         {labelRuntime{pidRuntime{pid: 0, id: id}, "agent-uid"}, false},
	} {
		a.runtime = tc.rt
		p, err := a.railsContainerProc(t.Context(), proc, "nvsnap-system", "nvsnap-agent-x", "agent-uid", railsToolsContainer)
		if (err == nil) != tc.want || (tc.want && p.pid != 77) {
			t.Errorf("%s: %+v %v, want ok=%v", name, p, err, tc.want)
		}
	}
}

// lookupRuntime records the pod and container looked up and answers with
// proc, labelled with podUID.
type lookupRuntime struct {
	runtime.Runtime
	proc   railsProc
	podUID string
	asked  []string
}

func (r *lookupRuntime) FindContainerByPod(_ context.Context, ns, name, container string) (*runtime.ContainerInfo, error) {
	r.asked = append(r.asked, ns+"/"+name+"/"+container)
	return &runtime.ContainerInfo{Name: container, PID: uint32(r.proc.pid), ID: r.proc.container, //nolint:gosec // a test pid
		Labels: map[string]string{"io.kubernetes.pod.uid": r.podUID}}, nil
}

// railsToolsProc looks up the agent's own pod (namespace, name and UID
// from the downward API) and its rails-tools container, and refuses a
// container of another pod of that name.
func TestRailsToolsProc_LooksUpTheAgentsOwnPod(t *testing.T) {
	self := selfContainer(t)
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	r := &lookupRuntime{proc: self, podUID: "agent-uid"}
	a.runtime = r
	p, err := a.railsToolsProc(t.Context())
	if err != nil || p != self {
		t.Fatalf("proc %+v %v, want this process", p, err)
	}
	if want := []string{"nvsnap-system/nvsnap-agent-x/rails-tools"}; !slices.Equal(r.asked, want) {
		t.Errorf("looked up %v, want %v", r.asked, want)
	}
	r.podUID = "other-uid"
	if _, err := a.railsToolsProc(t.Context()); err == nil || !strings.Contains(err.Error(), "another pod") {
		t.Errorf("another pod of the agent's name: %v, want a refusal", err)
	}
}

// Pdeathsig fires when the thread that started the child exits. A copy
// started from a goroutine whose locked thread then exits must live on.
func TestStartPinned_SurvivesTheStartersThread(t *testing.T) {
	cmd := exec.Command("sleep", "30")
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	started := make(chan (<-chan error), 1)
	go func() {
		goruntime.LockOSThread()
		// Never unlocked: the runtime ends this thread when the goroutine
		// returns, as companion_tools.go's does.
		done, err := startPinned(cmd)
		if err != nil {
			t.Error(err)
			close(started)
			return
		}
		started <- done
	}()
	done, ok := <-started
	if !ok {
		return
	}
	select {
	case err := <-done:
		t.Fatalf("the copy died with its starter's thread: %v", err)
	case <-time.After(500 * time.Millisecond):
	}
	_ = cmd.Process.Kill()
	<-done
}

// A copy or a server in a pod's namespace stops once its pod is gone,
// being deleted, or replaced by another of that name.
func TestStopWhenPodGone(t *testing.T) {
	defer func(d time.Duration) { railsPodCheck = d }(railsPodCheck)
	railsPodCheck = 10 * time.Millisecond
	live := nicWorker("decode", "receiver-node", 4, corev1.PodRunning)
	live.UID = "u1"
	for name, tc := range map[string]struct {
		mut  func(*railsCluster)
		want string
	}{
		"deleted": {func(c *railsCluster) {
			_ = c.kube.CoreV1().Pods("workload").Delete(context.Background(), "decode", metav1.DeleteOptions{})
		}, "gone"},
		"replaced": {func(c *railsCluster) {
			p := live.DeepCopy()
			p.UID = "u2"
			_, _ = c.kube.CoreV1().Pods("workload").Update(context.Background(), p, metav1.UpdateOptions{})
		}, "replaced"},
		"ended": {func(c *railsCluster) {
			p := live.DeepCopy()
			p.Status.Phase = corev1.PodFailed
			_, _ = c.kube.CoreV1().Pods("workload").Update(context.Background(), p, metav1.UpdateOptions{})
		}, "ended"},
	} {
		c := newRailsCluster(t, live.DeepCopy())
		a, _ := railsAgent(t, "", c)
		got := make(chan string, 1)
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		go a.stopWhenPodGone(ctx, "workload", "decode", "u1", func(why string) { got <- why })
		select {
		case why := <-got:
			t.Errorf("%s: stopped before the change: %s", name, why)
		case <-time.After(50 * time.Millisecond):
		}
		tc.mut(c)
		select {
		case why := <-got:
			if !strings.Contains(why, tc.want) {
				t.Errorf("%s: why %q", name, why)
			}
		case <-ctx.Done():
			t.Errorf("%s: not stopped", name)
		}
		cancel()
	}
}

// A server in a pod's namespace is killed when its pod goes, not at the
// end of its claim.
func TestReapPodServe_StopsWithItsPod(t *testing.T) {
	defer func(d time.Duration) { railsPodCheck = d }(railsPodCheck)
	railsPodCheck = 10 * time.Millisecond
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	cmd := exec.Command("sleep", "30")
	waited, err := startPinned(cmd)
	if err != nil {
		t.Fatal(err)
	}
	srv := &railsPodServe{pod: "u1", ns: "workload", name: "decode", until: time.Now().Add(time.Hour), cmd: cmd, done: make(chan struct{})}
	go func() { <-waited; close(srv.done) }()
	a.railsPodServes.m = map[string]*railsPodServe{"ck": srv}
	go a.reapPodServe("ck", srv)
	select {
	case <-srv.done:
	case <-time.After(5 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatal("the server outlived its pod")
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		a.railsPodServes.mu.Lock()
		_, listed := a.railsPodServes.m["ck"]
		a.railsPodServes.mu.Unlock()
		if !listed {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the stopped server is still listed")
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// A server's time is capped at what a fetch of its checkpoint may take,
// not the 12 h a rails pod may live.
func TestPodServeLimit(t *testing.T) {
	now := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
	got := podServeLimit(now, 500<<30).Sub(now)
	want := railsNetnsServeReady + railsNetnsWait + 500*time.Second + railsFetchSlack + railsServeClaimSlack
	if got != want || got > time.Hour {
		t.Errorf("limit %s, want %s", got, want)
	}
}

// A source pod serves only the checkpoint's own directory, as that
// directory, on its rail address and the slot's ports, from its devices.
func TestRailsPodServeArgs(t *testing.T) {
	cfg := podNICsRailsConfig(t)
	nics := []railsNIC{{dev: "rdma_vf_rail0", addr: mustIP("2001:db8:3957:40ea::1")}, {dev: "rdma_vf_rail1", addr: mustIP("2001:db8:3a57:40ea::1")}}
	got := strings.Join(railsPodServeArgs(cfg, "ck-1", nics, 9894, "/run/nvsnap-rails/serve-ck-1.ready"), " ")
	want := "serve --root /data/ck-1 --export-as ck-1 --listen 2001:db8:3957:40ea::1 --port 9894 --devices rdma_vf_rail0,rdma_vf_rail1 --max-fetchers 4 --slots 32 --ready-file /run/nvsnap-rails/serve-ck-1.ready"
	if got != want {
		t.Errorf("serve args %q\nwant %q", got, want)
	}
}

// Only a Ready pod on this node, on its own network, holding NICs, of the
// checkpoint's tenant scope, not a placeholder still restoring, and not
// nvsnap's own, may serve.
func TestRailsServeCandidates(t *testing.T) {
	running := func(name, ns string, nics int64) *corev1.Pod {
		p := nicWorker(name, "receiver-node", nics, corev1.PodRunning)
		p.Namespace = ns
		p.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}
		return p
	}
	notReady := func(p *corev1.Pod) *corev1.Pod {
		p.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionFalse}}
		return p
	}
	// A group placeholder under restore (its network locked until the
	// group is restored), and a lone one: never entered.
	groupRestoring := notReady(running("group-restoring", "tenant-a", 4))
	groupRestoring.Annotations = map[string]string{webhook.CRIUGroupAnnotation: "k1", webhook.CRIURestoredAnnotation: "2026-12-05T00:00:00Z"}
	loneRestoring := notReady(running("lone-restoring", "tenant-a", 4))
	loneRestoring.Annotations = map[string]string{webhook.CRIURestoreAnnotation: "ck__1"}
	// A placeholder whose restore is done (Ready): a tenant pod like any.
	restored := running("restored", "tenant-a", 4)
	restored.Annotations = map[string]string{webhook.CRIUGroupAnnotation: "k1", webhook.CRIURestoredAnnotation: "2026-12-05T00:00:00Z"}
	unready := notReady(running("unready", "tenant-a", 4))
	hostNet := running("hostnet", "tenant-a", 4)
	hostNet.Spec.HostNetwork = true
	pending := notReady(running("pending", "tenant-a", 4))
	pending.Status.Phase = corev1.PodPending
	gone := running("gone", "tenant-a", 4)
	now := metav1.Now()
	gone.DeletionTimestamp = &now
	gone.Finalizers = []string{"x"}
	ended := running("ended", "tenant-a", 4)
	ended.Status.Phase = corev1.PodSucceeded
	elsewhere := nicWorker("elsewhere", "node-B", 4, corev1.PodRunning)
	elsewhere.Namespace = "tenant-a"
	c := newRailsCluster(t,
		running("decode", "tenant-a", 4), running("prefill", "tenant-a", 2), running("cpu-only", "tenant-a", 0),
		running("other-tenant", "tenant-b", 4), running("rails", "nvsnap-system", 4),
		hostNet, pending, gone, elsewhere, ended, groupRestoring, loneRestoring, restored, unready)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	scopeOf := func(ns string) (string, error) {
		if ns == "tenant-a" || ns == "nvsnap-system" {
			return "", nil
		}
		return "the capture belongs to another tenant scope", nil
	}
	pods, err := a.railsServeCandidates(t.Context(), scopeOf)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, p := range pods {
		got = append(got, p.Namespace+"/"+p.Name)
	}
	// A pod not Ready (starting, or a placeholder under restore) is not a
	// candidate; a Ready one, a restored placeholder included, is.
	if want := []string{"tenant-a/decode", "tenant-a/prefill", "tenant-a/restored"}; !slices.Equal(got, want) {
		t.Errorf("candidates %v, want %v", got, want)
	}
	// A scope that cannot be read refuses the pod.
	pods, _ = a.railsServeCandidates(t.Context(), func(string) (string, error) { return "", errors.New("no labels") })
	if len(pods) != 0 {
		t.Errorf("candidates %d with an unreadable scope, want none", len(pods))
	}
}

// The restoring pod's process never shows: the copy gives up within the
// bound and falls through, without starting anything.
func TestFetchInPodNetns_NoProcessFallsThroughInTime(t *testing.T) {
	defer func(d time.Duration) { railsNetnsWait = d }(railsNetnsWait)
	railsNetnsWait = 100 * time.Millisecond
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	a.runtime = pidRuntime{}
	pod := nicWorker("decode", "receiver-node", 4, corev1.PodPending)
	start := time.Now()
	_, err := a.fetchInPodNetns(t.Context(), pod, "ck", []string{"[fdcd::1]:9890"}, time.Minute)
	if !errors.Is(err, errRailsUnavailable) {
		t.Errorf("err %v, want errRailsUnavailable", err)
	}
	if d := time.Since(start); d > 2*time.Second {
		t.Errorf("gave up after %s, want about %s", d, railsNetnsWait)
	}
}

// A fetch for an admitted restoring pod asks the source nodes' agents for
// a server in a pod of theirs; when none has one, the fetch goes on to the
// rails pods (here: none free, so the next tier) without entering the pod.
func TestFetchOverRails_PodNICsNoSourcePodFallsBack(t *testing.T) {
	peerURL, id, _ := newPeerAgent(t)
	var asked []string
	target, _ := url.Parse(peerURL)
	proxy := httputil.NewSingleHostReverseProxy(target)
	src := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/v1/rails/pod-serve/") {
			asked = append(asked, r.URL.Path)
			http.Error(w, "no running pod on this node holds nvidia.com/mlnxnics in the checkpoint's tenant scope", http.StatusConflict)
			return
		}
		proxy.ServeHTTP(w, r)
	}))
	defer src.Close()
	c := newRailsCluster(t,
		nicNode("receiver-node", 4), nicNode("node-A", 4),
		nicWorker("decode", "receiver-node", 4, corev1.PodRunning))
	a, dir := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	local := filepath.Join(dir, id)
	if err := os.MkdirAll(local, 0o755); err != nil {
		t.Fatal(err)
	}
	pod := nicWorker("decode", "receiver-node", 4, corev1.PodRunning)
	ctx := withRailsPod(t.Context(), pod)
	// node-A's agent: lists the checkpoint, has no pod to serve it from.
	peers := []peerInfo{{NodeName: "node-A", AgentURL: src.URL}}
	err := a.fetchOverRails(ctx, id, local, peers)
	if !errors.Is(err, errRailsNoNICs) {
		t.Errorf("err %v, want the rails pods' no-NIC fall-through", err)
	}
	if len(asked) != 1 || asked[0] != "/v1/rails/pod-serve/"+id {
		t.Errorf("pod-serve requests %v, want one for %s", asked, id)
	}
	if len(c.createdNames()) != 0 {
		t.Errorf("created %v, want no pod", c.createdNames())
	}
}

// The pod-serve endpoint is off unless the agent copies over pod NICs.
func TestRailsPodServeHandler_Off(t *testing.T) {
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	w := httptest.NewRecorder()
	r := httptest.NewRequest(http.MethodPost, "/v1/rails/pod-serve/ck", strings.NewReader(`{"until":"2030-01-01T00:00:00Z"}`))
	r = mux.SetURLVars(r, map[string]string{"id": "ck"})
	a.railsPodServeHandler(w, r)
	if w.Code != http.StatusNotFound {
		t.Errorf("status %d, want 404 with pod NICs off", w.Code)
	}
}

func TestRequestPodServe(t *testing.T) {
	var body string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b := make([]byte, 256)
		n, _ := r.Body.Read(b)
		body = string(b[:n])
		_, _ = w.Write([]byte(`{"address":"[2001:db8:3957:40ea::1]:9890"}`))
	}))
	defer srv.Close()
	until := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
	addr, err := requestPodServe(context.Background(), srv.Client(), srv.URL, "ck", until)
	if err != nil || addr != "[2001:db8:3957:40ea::1]:9890" {
		t.Errorf("addr %q %v", addr, err)
	}
	if !strings.Contains(body, "2026-12-04T12:00:00Z") {
		t.Errorf("body %q does not carry until", body)
	}
	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"address":"not an address"}`))
	}))
	defer bad.Close()
	if _, err := requestPodServe(context.Background(), bad.Client(), bad.URL, "ck", until); err == nil {
		t.Error("a malformed address was taken")
	}
}

func mustIP(s string) net.IP {
	ip := net.ParseIP(s)
	if ip == nil {
		panic(s)
	}
	return ip
}

func TestRailsPodNICsValidate(t *testing.T) {
	cfg := podNICsRailsConfig(t)
	if err := cfg.Validate(); err != nil {
		t.Errorf("pod NICs: %v", err)
	}
	// A tools directory means copies over pods' NICs: they need the
	// resource mode, the secret and the agent's own pod.
	claim := testRailsConfig()
	claim.ToolsDir = "/run/nvsnap-rails"
	noSecret := cfg
	noSecret.SecretFile = ""
	noPod := cfg
	noPod.AgentPodUID = ""
	for name, c := range map[string]RailsConfig{"claim mode": claim, "no secret": noSecret, "no agent pod": noPod} {
		if c.Validate() == nil {
			t.Errorf("%s validated", name)
		}
	}
}

// A server being started holds up a second request for that checkpoint,
// which waits for it, but no request for another one.
func TestPodServes_StartHoldsNoOtherRequest(t *testing.T) {
	var s railsPodServes
	s.m = map[string]*railsPodServe{}
	ph, err := s.reserve("ck-a", "u1", 2)
	if err != nil || ph == nil {
		t.Fatalf("reserve: %v %v", ph, err)
	}
	// Another checkpoint: answered at once, the lock is free.
	done := make(chan struct{})
	go func() {
		defer close(done)
		if cur, err := s.current(context.Background(), "ck-b"); cur != nil || err != nil {
			t.Errorf("ck-b: %v %v", cur, err)
		}
	}()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("a request for another checkpoint waited for a start")
	}
	// The same checkpoint: waits, then gets the server.
	got := make(chan *railsPodServe, 1)
	go func() {
		cur, _ := s.current(context.Background(), "ck-a")
		got <- cur
	}()
	select {
	case cur := <-got:
		t.Fatalf("answered %v before the server was up", cur)
	case <-time.After(50 * time.Millisecond):
	}
	if _, err := s.reserve("ck-a", "u1", 2); !errors.Is(err, errServeBusy) {
		t.Errorf("a second start of ck-a: %v, want errServeBusy", err)
	}
	srv := &railsPodServe{pod: "u1", slot: ph.slot, addr: "[fdcd::1]:9890", until: time.Now(), size: 1 << 30, done: make(chan struct{})}
	s.settle("ck-a", ph, srv)
	select {
	case cur := <-got:
		if cur != srv {
			t.Errorf("waiter got %+v", cur)
		}
	case <-time.After(time.Second):
		t.Fatal("the waiter was not woken")
	}
	// A running server is not started again: the request reuses it.
	if _, err := s.reserve("ck-a", "u1", 2); !errors.Is(err, errServeBusy) {
		t.Errorf("a start of a running ck-a: %v, want errServeBusy", err)
	}
}

// A node runs at most podServeMax servers, and a pod at most four
// checkpoints' worth of ports.
func TestPodServes_Limits(t *testing.T) {
	var s railsPodServes
	s.m = map[string]*railsPodServe{}
	for i := range 2 {
		if ph, err := s.reserve("ck-"+strconv.Itoa(i), "u1", 2); err != nil || ph == nil {
			t.Fatalf("reserve %d: %v %v", i, ph, err)
		}
	}
	if _, err := s.reserve("ck-2", "u2", 2); err == nil || !strings.Contains(err.Error(), "limit") {
		t.Errorf("third server on the node: %v, want the limit", err)
	}
	var t2 railsPodServes
	t2.m = map[string]*railsPodServe{}
	for i := range railsPodServeSlots {
		if ph, _ := t2.reserve("ck-"+strconv.Itoa(i), "u1", 99); ph == nil || ph.slot != i {
			t.Fatalf("slot %d: %+v", i, ph)
		}
	}
	if ph, err := t2.reserve("ck-x", "u1", 99); ph != nil || err != nil {
		t.Errorf("fifth checkpoint in one pod: %+v %v, want no slot", ph, err)
	}
	if ph, _ := t2.reserve("ck-x", "u2", 99); ph == nil || ph.slot != 0 {
		t.Errorf("another pod: %+v, want slot 0", ph)
	}
}

// A server whose time has passed is marked stopping in the same locked
// step that decides it: a request after that neither renews it nor gets
// its address, and its slot stays taken until its process has exited.
func TestPodServes_ExpiredServerIsNotRenewed(t *testing.T) {
	var s railsPodServes
	srv := &railsPodServe{pod: "u1", slot: 0, addr: "[fdcd::1]:9890", until: time.Now().Add(-time.Second), size: 1 << 30, done: make(chan struct{})}
	s.m = map[string]*railsPodServe{"ck": srv}
	if !s.expire(srv, time.Now()) {
		t.Fatal("an expired server was not marked stopping")
	}
	if s.expire(srv, time.Now()) {
		t.Error("marked stopping twice")
	}
	if addr, ok, _ := s.renew("ck", srv, time.Now().Add(time.Hour)); ok || addr != "" {
		t.Errorf("a stopping server renewed: %q", addr)
	}
	if _, err := s.reserve("ck", "u1", 9); !errors.Is(err, errServeBusy) {
		t.Errorf("a start while ck stops: %v, want errServeBusy", err)
	}
	if slot := s.freeSlot("u1"); slot != 1 {
		t.Errorf("free slot %d while the server stops, want 1 (slot 0 still held)", slot)
	}
	// A request waits for the stop, then finds no server.
	got := make(chan *railsPodServe, 1)
	go func() {
		cur, _ := s.current(context.Background(), "ck")
		got <- cur
	}()
	select {
	case cur := <-got:
		t.Fatalf("answered %v before the process exited", cur)
	case <-time.After(50 * time.Millisecond):
	}
	close(srv.done)
	select {
	case cur := <-got:
		if cur != nil {
			t.Errorf("got the stopped server %+v", cur)
		}
	case <-time.After(time.Second):
		t.Fatal("the waiter was not woken by the exit")
	}
	if ph, err := s.reserve("ck", "u1", 9); err != nil || ph == nil || ph.slot != 0 {
		t.Errorf("a start after the exit: %+v %v, want slot 0", ph, err)
	}
	// A running server is renewed up to its checkpoint's limit, never
	// shortened.
	live := &railsPodServe{pod: "u2", addr: "[fdcd::2]:9890", until: time.Now().Add(time.Minute), size: 1 << 30, done: make(chan struct{})}
	s.m["ck-live"] = live
	if addr, ok, _ := s.renew("ck-live", live, time.Now().Add(24*time.Hour)); !ok || addr != live.addr {
		t.Fatalf("renew: %q %v", addr, ok)
	}
	if limit := podServeLimit(time.Now(), live.size); live.until.After(limit) {
		t.Errorf("renewed to %s, past the limit %s", live.until, limit)
	}
	before := live.until
	s.renew("ck-live", live, time.Now())
	if !live.until.Equal(before) {
		t.Error("a renewal shortened the server's time")
	}
}

// A running server is reused only while its pod's namespace is of the
// checkpoint's scope; one whose namespace left the scope is stopped, and an
// unreadable scope refuses the request without stopping the server.
func TestReusePodServe_RechecksTheScope(t *testing.T) {
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	start := func() *railsPodServe {
		cmd := exec.Command("sleep", "30")
		waited, err := startPinned(cmd)
		if err != nil {
			t.Fatal(err)
		}
		srv := &railsPodServe{pod: "u1", ns: "tenant-a", name: "decode", addr: "[fdcd::1]:9890", until: time.Now().Add(time.Minute),
			size: 1 << 30, cmd: cmd, done: make(chan struct{})}
		go func() { <-waited; close(srv.done) }()
		t.Cleanup(func() { _ = cmd.Process.Kill() })
		a.railsPodServes.mu.Lock()
		a.railsPodServes.m = map[string]*railsPodServe{"ck": srv}
		a.railsPodServes.mu.Unlock()
		return srv
	}
	srv := start()
	in := func(string) (string, error) { return "", nil }
	if addr, ok, err := a.reusePodServe(t.Context(), "ck", time.Now().Add(time.Hour), in); !ok || err != nil || addr != srv.addr {
		t.Fatalf("own scope: %q %v %v", addr, ok, err)
	}
	unreadable := func(string) (string, error) { return "", errors.New("namespaces is forbidden") }
	if _, ok, err := a.reusePodServe(t.Context(), "ck", time.Now().Add(time.Hour), unreadable); ok || err == nil {
		t.Errorf("unreadable scope: %v %v, want an error", ok, err)
	}
	if !srv.running() || srv.stopping {
		t.Error("an unreadable scope stopped the server")
	}
	out := func(string) (string, error) { return "the capture belongs to another tenant scope", nil }
	if addr, ok, err := a.reusePodServe(t.Context(), "ck", time.Now().Add(time.Hour), out); ok || err != nil || addr != "" {
		t.Errorf("namespace out of scope: %q %v %v, want no server", addr, ok, err)
	}
	select {
	case <-srv.done:
	case <-time.After(5 * time.Second):
		t.Fatal("the server of a namespace out of scope still runs")
	}
	a.railsPodServes.mu.Lock()
	_, listed := a.railsPodServes.m["ck"]
	a.railsPodServes.mu.Unlock()
	if listed {
		t.Error("the stopped server is still listed")
	}
}

// The scope check reads the namespace from the API server, not from a
// cached scope: a namespace recreated for another function version within
// the cache's life is refused.
func TestCheckpointScope_ReadsTheNamespaceFresh(t *testing.T) {
	const hash = "c9a846172fb1663b4e26ea05c4425ab454386b7dd45d5c01bafbd42445439f93"
	local, err := checkpointstore.NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	c := newRailsCluster(t, &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "fn-ns", Labels: map[string]string{"function-version-id": "v2"}}})
	a, dir := railsAgent(t, "", c)
	cm := checkpointstore.NewConfigMapBackend(local, c.kube, "nvsnap-system", logrus.New())
	a.captureBackend = cm
	if err := cm.RecordManifest(t.Context(), hash, checkpointstore.Manifest{Hash: hash, CaptureMethod: "criu",
		SourcePodMeta: map[string]string{"engine": "criu", "checkpoint_id": "ck-v1",
			checkpointstore.CRIUScopeMetaKey: "function-version/v1"}}); err != nil {
		t.Fatal(err)
	}
	_ = os.MkdirAll(filepath.Join(dir, "ck-v1"), 0o755)
	b, _ := json.Marshal(CheckpointMetadata{Hash: hash})
	_ = os.WriteFile(filepath.Join(dir, "ck-v1", "metadata.json"), b, 0o600)
	// The cache still holds the namespace's old scope.
	criuScopeCache.Store("fn-ns", criuScopeEntry{scope: "function-version/v1", at: time.Now()})
	t.Cleanup(func() { criuScopeCache.Delete("fn-ns") })
	scopeOf, err := a.checkpointScope(t.Context(), "ck-v1")
	if err != nil {
		t.Fatal(err)
	}
	if why, err := scopeOf("fn-ns"); err != nil || why == "" {
		t.Errorf("namespace now of v2: %q %v, want a refusal", why, err)
	}
	// A namespace that cannot be read is an error, not a pass.
	if why, err := scopeOf("gone-ns"); err == nil {
		t.Errorf("unreadable namespace: %q, want an error", why)
	}
	// Each call reads the namespace again, not an answer from earlier in
	// the request: the decisions to start or renew a server are taken on
	// the scope as it is then.
	ns, err := c.kube.CoreV1().Namespaces().Get(t.Context(), "fn-ns", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	ns.Labels["function-version-id"] = "v1"
	if _, err := c.kube.CoreV1().Namespaces().Update(t.Context(), ns, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if why, err := scopeOf("fn-ns"); err != nil || why != "" {
		t.Errorf("namespace now of v1: %q %v, want it in scope (read again)", why, err)
	}
	// memoScope, for the candidate list only, answers once per namespace.
	calls := 0
	memo := memoScope(func(string) (string, error) { calls++; return "", nil })
	_, _ = memo("a")
	_, _ = memo("a")
	_, _ = memo("b")
	if calls != 2 {
		t.Errorf("memoScope read %d times, want once per namespace (2)", calls)
	}
}

// A read for a pod-serve decision neither uses nor fills the
// group-admission cache: a namespace the serve path read must not have its
// scope served from the cache after its label changed. Group admission
// fills the cache on its own miss.
func TestCriuGroupScopeFresh_LeavesTheGroupCacheAlone(t *testing.T) {
	c := newRailsCluster(t, &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "fresh-ns", Labels: map[string]string{"function-version-id": "v1"}}})
	a, _ := railsAgent(t, "", c)
	criuScopeCache.Delete("fresh-ns")
	t.Cleanup(func() { criuScopeCache.Delete("fresh-ns") })
	if scope, err := a.criuGroupScopeFresh(t.Context(), "fresh-ns"); err != nil || scope != "function-version/v1" {
		t.Fatalf("fresh: %q %v", scope, err)
	}
	if _, ok := criuScopeCache.Load("fresh-ns"); ok {
		t.Fatal("a fresh read filled the group-admission cache")
	}
	ns, err := c.kube.CoreV1().Namespaces().Get(t.Context(), "fresh-ns", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	ns.Labels["function-version-id"] = "v2"
	if _, err := c.kube.CoreV1().Namespaces().Update(t.Context(), ns, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if scope, err := a.criuGroupScope(t.Context(), "fresh-ns"); err != nil || scope != "function-version/v2" {
		t.Errorf("group admission after the label changed: %q %v, want function-version/v2", scope, err)
	}
	if e, ok := criuScopeCache.Load("fresh-ns"); !ok || e.(criuScopeEntry).scope != "function-version/v2" {
		t.Errorf("group admission did not cache its own read: %+v %v", e, ok)
	}
}

// The request ending is not the wait running out: no grace lookup runs,
// and no process is returned for a server no one is waiting for.
func TestWaitRailsNetnsNICs_RequestEndIsNotGraced(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	one := []railsNIC{{dev: "rdma_vf_rail0", addr: net.ParseIP("fdcd::1")}}
	dead := func(p railsProc) bool { return p.pid != 7 }
	calls := 0
	resolve := func(rctx context.Context) (railsProc, error) {
		calls++
		switch {
		case calls == 1:
			return railsProc{pid: 7}, nil
		case ctx.Err() != nil: // a lookup after the request ended
			return railsProc{pid: 8}, nil
		}
		<-rctx.Done()
		return railsProc{}, rctx.Err()
	}
	time.AfterFunc(100*time.Millisecond, cancel)
	start := time.Now()
	p, _, err := waitRailsNetnsNICs(ctx, 5*time.Second, resolve, func(int) ([]railsNIC, error) { return one, nil }, dead, 4)
	if err == nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("got pid=%d err=%v, want the request's cancellation", p.pid, err)
	}
	if d := time.Since(start); d > 2*time.Second {
		t.Errorf("returned %s after the request ended", d)
	}
}

// A server whose time has passed is not renewed even before the reaper has
// seen it: the request stops it and gets no address.
func TestPodServes_RenewAfterTheClaimEndedStopsTheServer(t *testing.T) {
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	cmd := exec.Command("sleep", "30")
	waited, err := startPinned(cmd)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill() })
	until := time.Now().Add(-time.Second)
	srv := &railsPodServe{pod: "u1", ns: "tenant-a", name: "decode", addr: "[fdcd::1]:9890", until: until,
		size: 1 << 30, cmd: cmd, done: make(chan struct{})}
	go func() { <-waited; close(srv.done) }()
	a.railsPodServes.mu.Lock()
	a.railsPodServes.m = map[string]*railsPodServe{"ck": srv}
	a.railsPodServes.mu.Unlock()
	if addr, ok, expired := a.railsPodServes.renew("ck", srv, time.Now().Add(time.Hour)); ok || !expired || addr != "" {
		t.Fatalf("renew of an expired server: %q ok=%v expired=%v", addr, ok, expired)
	}
	if !srv.until.Equal(until) {
		t.Errorf("an expired server's time was extended to %s", srv.until)
	}
	in := func(string) (string, error) { return "", nil }
	if addr, ok, err := a.reusePodServe(t.Context(), "ck", time.Now().Add(time.Hour), in); ok || err != nil || addr != "" {
		t.Errorf("reuse of an expired server: %q %v %v, want none", addr, ok, err)
	}
	select {
	case <-srv.done:
	case <-time.After(5 * time.Second):
		t.Fatal("the expired server still runs")
	}
	a.railsPodServes.mu.Lock()
	_, listed := a.railsPodServes.m["ck"]
	a.railsPodServes.mu.Unlock()
	if listed {
		t.Error("the expired server is still listed")
	}
}

// A claim that has already ended starts nothing; and just before a start,
// the request, the claim and the pod's namespace's scope are checked
// again, a scope that cannot be read refusing.
func TestPodServe_ChecksBeforeTheStart(t *testing.T) {
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	if _, err := a.podServe(t.Context(), "ck", time.Now().Add(-time.Second)); err == nil || !strings.Contains(err.Error(), "claim ended") {
		t.Errorf("ended claim: %v", err)
	}
	in := func(string) (string, error) { return "", nil }
	later := time.Now().Add(time.Minute)
	if err := podServeMayLaunch(t.Context(), "tenant-a", later, in); err != nil {
		t.Errorf("live request, in scope: %v", err)
	}
	ended, cancel := context.WithCancel(t.Context())
	cancel()
	if err := podServeMayLaunch(ended, "tenant-a", later, in); err == nil {
		t.Error("a request that ended may start a server")
	}
	if err := podServeMayLaunch(t.Context(), "tenant-a", time.Now().Add(-time.Second), in); err == nil {
		t.Error("a claim that ended may start a server")
	}
	out := func(string) (string, error) { return "the capture belongs to another tenant scope", nil }
	if err := podServeMayLaunch(t.Context(), "tenant-a", later, out); err == nil {
		t.Error("a namespace that left the scope may start a server")
	}
	unreadable := func(string) (string, error) { return "", errors.New("namespaces is forbidden") }
	if err := podServeMayLaunch(t.Context(), "tenant-a", later, unreadable); err == nil {
		t.Error("an unreadable scope may start a server")
	}
}

// With pod NICs, every slot's ports must fit under 65535.
func TestRailsConfig_PodServePortsFit(t *testing.T) {
	cfg := podNICsRailsConfig(t)
	cfg.Port = 65535 - railsPodServeRails*railsPodServeSlots + 1
	if err := cfg.Validate(); err != nil {
		t.Errorf("port %d (last slot ends at 65535): %v", cfg.Port, err)
	}
	cfg.Port++
	if err := cfg.Validate(); err == nil {
		t.Errorf("port %d: the last slot's ports pass 65535, validated", cfg.Port)
	}
	cfg.ToolsDir = "" // no rails-tools container: no copies over pods' NICs
	if err := cfg.Validate(); err != nil {
		t.Errorf("port %d without pod NICs: %v", cfg.Port, err)
	}
}

// Without a Kubernetes client the source serves from no pod, and the
// destination copies over no pod's NICs: errors, not a panic.
func TestPodNICs_NoKubeClient(t *testing.T) {
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	a.kubeClient = nil
	if _, err := a.podServe(t.Context(), "ck", time.Now().Add(time.Minute)); err == nil || !strings.Contains(err.Error(), "Kubernetes client") {
		t.Errorf("serve: %v", err)
	}
	if _, err := a.railsServeCandidates(t.Context(), func(string) (string, error) { return "", nil }); err == nil {
		t.Error("candidates without a client: no error")
	}
	_, err := a.fetchInPodNetns(t.Context(), nicWorker("decode", "receiver-node", 4, corev1.PodRunning), "ck", []string{"[fdcd::1]:9890"}, time.Minute)
	if !errors.Is(err, errRailsUnavailable) {
		t.Errorf("fetch: %v, want errRailsUnavailable", err)
	}
}

// An explicit device list holds on pods' NICs; "", "all" and "netns" keep
// what the pod holds.
func TestSelectNICs(t *testing.T) {
	nics := []railsNIC{{dev: "rdma_vf_rail0", addr: mustIP("fdcd::1")}, {dev: "rdma_vf_rail1", addr: mustIP("fdcd::2")}}
	cfg := podNICsRailsConfig(t)
	for _, d := range []string{"", "all", "netns"} {
		cfg.Devices = d
		if got, err := selectNICs(cfg, nics); err != nil || len(got) != 2 {
			t.Errorf("%q: %v %v, want both", d, got, err)
		}
	}
	cfg.Devices = "rdma_vf_rail1, mlx5_9"
	if got, err := selectNICs(cfg, nics); err != nil || nicNames(got) != "rdma_vf_rail1" {
		t.Errorf("list: %v %v, want rdma_vf_rail1", got, err)
	}
	cfg.Devices = "mlx5_9"
	if _, err := selectNICs(cfg, nics); err == nil {
		t.Error("no listed device held: no error")
	}
}

// Each slot's ports end before the next slot's: a server serves on at most
// railsPodServeRails rails.
func TestRailsPodServePorts_DoNotOverlap(t *testing.T) {
	cfg := podNICsRailsConfig(t)
	for slot := range railsPodServeSlots - 1 {
		last := railsPodServePort(cfg, slot) + railsPodServeRails - 1
		if next := railsPodServePort(cfg, slot+1); last >= next {
			t.Errorf("slot %d ends at port %d, slot %d starts at %d", slot, last, slot+1, next)
		}
	}
}

// Copies over pods' NICs past the node's limit go to the next tier
// without touching any pod.
func TestFetchInPodNetns_Limit(t *testing.T) {
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	a.config.Rails.PodFetchMax = 1
	a.railsNetnsFetches.Store(1)
	a.runtime = nil // reaching the runtime would panic the test
	_, err := a.fetchInPodNetns(t.Context(), nicWorker("decode", "receiver-node", 4, corev1.PodRunning), "ck", []string{"[fdcd::1]:9890"}, time.Minute)
	if !errors.Is(err, errRailsUnavailable) || !strings.Contains(err.Error(), "limit") {
		t.Errorf("err %v, want the limit", err)
	}
	if a.railsNetnsFetches.Load() != 1 {
		t.Errorf("count %d after a refused copy, want 1", a.railsNetnsFetches.Load())
	}
}

// The rails secret is read from its file when a command is built, never
// from the agent's environment.
func TestRailsNetnsCommand_SecretFromFile(t *testing.T) {
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	a.config.Rails.SecretFile = filepath.Join(t.TempDir(), "secret")
	t.Setenv("NVSTOR_PEER_SECRET", "from-env")
	if _, _, err := a.railsNetnsCommand(t.Context(), t.Context(), railsProc{pid: 99}, []string{"fetch"}); err == nil || !strings.Contains(err.Error(), "no rails secret") {
		t.Errorf("without the file: %v, want no rails secret (the environment is not read)", err)
	}
}

// A checkpoint not complete on this node is not served.
func TestPodServe_IncompleteCheckpoint(t *testing.T) {
	c := newRailsCluster(t)
	a, dir := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	_ = os.MkdirAll(filepath.Join(dir, "ck-partial"), 0o755)
	if _, err := a.podServe(t.Context(), "ck-partial", time.Now().Add(time.Minute)); err == nil || !strings.Contains(err.Error(), "not complete") {
		t.Errorf("err %v, want not complete", err)
	}
}

// A malformed id is refused by the agent's router guard and by the
// handler itself.
func TestRailsPodServeHandler_BadID(t *testing.T) {
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	r := mux.NewRouter()
	r.Use(pathVarGuard)
	r.HandleFunc("/v1/rails/pod-serve/{id}", a.railsPodServeHandler).Methods("POST")
	for _, path := range []string{"/v1/rails/pod-serve/..", "/v1/rails/pod-serve/%2E%2E", "/v1/rails/pod-serve/a%2Fb"} {
		w := httptest.NewRecorder()
		r.ServeHTTP(w, httptest.NewRequest(http.MethodPost, path, strings.NewReader(`{"until":"2030-01-01T00:00:00Z"}`)))
		if w.Code == http.StatusOK {
			t.Errorf("%s: served", path)
		}
	}
	w := httptest.NewRecorder()
	req := mux.SetURLVars(httptest.NewRequest(http.MethodPost, "/x", strings.NewReader(`{"until":"2030-01-01T00:00:00Z"}`)), map[string]string{"id": ".."})
	a.railsPodServeHandler(w, req)
	if w.Code != http.StatusBadRequest {
		t.Errorf("handler with id ..: %d, want 400", w.Code)
	}
}

// The scope check reads the checkpoint's capture record through the real
// lookup: no hash, no record, a record naming another checkpoint are
// refusals; a namespace of the captured scope passes and another does not.
func TestCheckpointScope(t *testing.T) {
	const hash = "d9a846172fb1663b4e26ea05c4425ab454386b7dd45d5c01bafbd42445439f93"
	local, err := checkpointstore.NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	c := newRailsCluster(t,
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "tenant-a"}},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "tenant-b"}})
	a, dir := railsAgent(t, "", c)
	cm := checkpointstore.NewConfigMapBackend(local, c.kube, "nvsnap-system", logrus.New())
	a.captureBackend = cm
	writeMeta := func(id, h string) {
		_ = os.MkdirAll(filepath.Join(dir, id), 0o755)
		b, _ := json.Marshal(CheckpointMetadata{Hash: h})
		_ = os.WriteFile(filepath.Join(dir, id, "metadata.json"), b, 0o600)
	}
	writeMeta("ck-nohash", "")
	if _, err := a.checkpointScope(t.Context(), "ck-nohash"); err == nil {
		t.Error("no hash: scoped")
	}
	writeMeta("ck-norecord", hash)
	if _, err := a.checkpointScope(t.Context(), "ck-norecord"); err == nil {
		t.Error("no record: scoped")
	}
	// The record recordCRIUCapture writes for a capture in tenant-a.
	if err := cm.RecordManifest(t.Context(), hash, checkpointstore.Manifest{Hash: hash, CaptureMethod: "criu",
		SourcePodMeta: map[string]string{"engine": "criu", "checkpoint_id": "ck-recorded",
			checkpointstore.CRIUScopeMetaKey: webhook.CRIUNamespaceScope("tenant-a")}}); err != nil {
		t.Fatal(err)
	}
	if _, err := a.checkpointScope(t.Context(), "ck-norecord"); err == nil || !strings.Contains(err.Error(), "names") {
		t.Errorf("record of another checkpoint: %v", err)
	}
	writeMeta("ck-recorded", hash)
	scopeOf, err := a.checkpointScope(t.Context(), "ck-recorded")
	if err != nil {
		t.Fatal(err)
	}
	if why, err := scopeOf("tenant-a"); err != nil || why != "" {
		t.Errorf("own scope: %q %v", why, err)
	}
	if why, err := scopeOf("tenant-b"); err != nil || why == "" {
		t.Errorf("other tenant: %q %v, want a refusal", why, err)
	}
	// A rank of an instance (group) capture: served from pods of its scope
	// (the lone-pod restore guard refuses such ranks; rails must not).
	const rankHash = "e9a846172fb1663b4e26ea05c4425ab454386b7dd45d5c01bafbd42445439f93"
	if err := cm.RecordManifest(t.Context(), rankHash, checkpointstore.Manifest{Hash: rankHash, CaptureMethod: "criu",
		SourcePodMeta: map[string]string{"engine": "criu", "checkpoint_id": "ck-rank",
			checkpointstore.InstanceCaptureMetaKey: "true",
			checkpointstore.CRIUScopeMetaKey:       webhook.CRIUNamespaceScope("tenant-a")}}); err != nil {
		t.Fatal(err)
	}
	writeMeta("ck-rank", rankHash)
	scopeOf, err = a.checkpointScope(t.Context(), "ck-rank")
	if err != nil {
		t.Fatal(err)
	}
	if why, err := scopeOf("tenant-a"); err != nil || why != "" {
		t.Errorf("instance-capture rank, own scope: %q %v", why, err)
	}
	if why, err := scopeOf("tenant-b"); err != nil || why == "" {
		t.Errorf("instance-capture rank, other tenant: %q %v, want a refusal", why, err)
	}
	// A record without a scope serves from no pod.
	const noScopeHash = "f9a846172fb1663b4e26ea05c4425ab454386b7dd45d5c01bafbd42445439f93"
	if err := cm.RecordManifest(t.Context(), noScopeHash, checkpointstore.Manifest{Hash: noScopeHash, CaptureMethod: "criu",
		SourcePodMeta: map[string]string{"engine": "criu", "checkpoint_id": "ck-noscope"}}); err != nil {
		t.Fatal(err)
	}
	writeMeta("ck-noscope", noScopeHash)
	if _, err := a.checkpointScope(t.Context(), "ck-noscope"); err == nil {
		t.Error("no scope recorded: scoped")
	}
}

// initOnlyRuntime has one running container in the pod: an init one.
type initOnlyRuntime struct {
	runtime.Runtime
	proc   railsProc
	podUID string
}

func (r initOnlyRuntime) FindContainerByPod(_ context.Context, _, _, name string) (*runtime.ContainerInfo, error) {
	if name != "nvsnap-reserve-pids" {
		return nil, runtime.ErrNotFound
	}
	return &runtime.ContainerInfo{Name: name, PID: uint32(r.proc.pid), ID: r.proc.container, //nolint:gosec // a test pid
		Labels: map[string]string{"io.kubernetes.pod.uid": r.podUID}}, nil
}

// A restoring placeholder (destination) or a new instance's placeholder
// (source) still in its init containers is entered through its running
// init container: its network namespace is the sandbox's, VFs and all.
func TestRailsPodProc_InitContainerOfAStartingPod(t *testing.T) {
	self := selfContainer(t)
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	pod := nicWorker("placeholder", "receiver-node", 4, corev1.PodPending)
	pod.UID = "p1"
	pod.Spec.InitContainers = []corev1.Container{{Name: "nvsnap-reserve-pids"}}
	a.runtime = initOnlyRuntime{proc: self, podUID: "p1"}
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	p, err := a.railsPodProc(ctx, pod)
	if err != nil || p.pid != self.pid {
		t.Errorf("proc %+v %v, want the init container's", p, err)
	}
}

// sameNetns is the netnsEnterer of tests: the fake sysfs is read as is.
func sameNetns(_ string, _ int, fn func() error) error { return fn() }

// enterProcNetns runs fn in the namespace of the pid given and returns the
// thread to its own: entering this process's own namespace (needs
// CAP_SYS_ADMIN) leaves the namespace of later code unchanged, and fn sees
// the target's namespace on its thread.
func TestEnterProcNetns(t *testing.T) {
	before, err := os.Readlink("/proc/thread-self/ns/net")
	if err != nil {
		t.Skip(err)
	}
	target, _ := os.Readlink("/proc/" + strconv.Itoa(os.Getpid()) + "/ns/net")
	var inside string
	err = enterProcNetns("/proc", os.Getpid(), func() error {
		inside, _ = os.Readlink("/proc/thread-self/ns/net")
		return errors.New("fn's error")
	})
	if errors.Is(err, unix.EPERM) {
		t.Skip("no CAP_SYS_ADMIN")
	}
	if err == nil || err.Error() != "fn's error" || inside != target {
		t.Fatalf("got %v inside=%q, want fn's error in %q", err, inside, target)
	}
	if after, _ := os.Readlink("/proc/thread-self/ns/net"); after != before {
		t.Errorf("namespace changed: %s -> %s", before, after)
	}
	if err := enterProcNetns(t.TempDir(), 42, func() error { return nil }); err == nil {
		t.Error("no such process: entered")
	}
}

// The order of setns calls around fn, unprivileged: enter the target's
// namespace, run fn there, go back to the thread's own; a failed enter runs
// nothing, a failed return is an error even when fn succeeded.
func TestEnterProcNetnsWith_Order(t *testing.T) {
	type call struct{ fd, nstype int }
	run := func(fail int) (calls []call, ranAt int, err error) {
		ranAt = -1
		setns := func(fd, nstype int) error {
			calls = append(calls, call{fd, nstype})
			if len(calls) == fail {
				return unix.EINVAL
			}
			return nil
		}
		err = enterProcNetnsWith(setns, "/proc", os.Getpid(), func() error { ranAt = len(calls); return nil })
		return calls, ranAt, err
	}
	calls, ranAt, err := run(0)
	if err != nil || len(calls) != 2 || ranAt != 1 {
		t.Fatalf("ok path: calls=%v ranAt=%d err=%v, want 2 calls with fn between", calls, ranAt, err)
	}
	for _, c := range calls {
		if c.nstype != unix.CLONE_NEWNET {
			t.Errorf("setns type %#x, want CLONE_NEWNET", c.nstype)
		}
	}
	if calls[0].fd == calls[1].fd {
		t.Errorf("entered and left through the same fd %d", calls[0].fd)
	}
	if calls, ranAt, err := run(1); err == nil || ranAt != -1 || len(calls) != 1 {
		t.Errorf("failed enter: calls=%v ranAt=%d err=%v, want error and fn not run", calls, ranAt, err)
	}
	if _, ranAt, err := run(2); err == nil || !strings.Contains(err.Error(), "leave") || ranAt != 1 {
		t.Errorf("failed leave: ranAt=%d err=%v, want a leave error after fn ran", ranAt, err)
	}
}

// Time runs out while the process is being looked up again: the NICs an
// earlier try found are still used (fewer than wanted beats none).
func TestWaitRailsNetnsNICs_KeepsPartialNICsWhenLookupTimesOut(t *testing.T) {
	calls := 0
	resolve := func(ctx context.Context) (railsProc, error) {
		calls++
		if calls == 1 {
			return railsProc{pid: 7}, nil
		}
		<-ctx.Done()
		return railsProc{}, ctx.Err()
	}
	one := []railsNIC{{dev: "rdma_vf_rail0", addr: net.ParseIP("fdcd::1")}}
	read := func(int) ([]railsNIC, error) { return one, nil }
	proc, nics, err := waitRailsNetnsNICs(t.Context(), 2*time.Second, resolve, read, func(railsProc) bool { return true }, 4)
	if err != nil || proc.pid != 7 || len(nics) != 1 {
		t.Fatalf("got pid=%d nics=%v err=%v, want pid 7 with 1 NIC", proc.pid, nics, err)
	}
}

// Time runs out with some NICs found by a process that has since exited
// (an init container): that process is not returned, as the copy could
// not enter its namespace. The pod's process is found again and read; with
// none found, the wait fails.
func TestWaitRailsNetnsNICs_PartialNICsOfAnExitedProcess(t *testing.T) {
	defer func(d time.Duration) { railsNetnsRecheck = d }(railsNetnsRecheck)
	railsNetnsRecheck = 200 * time.Millisecond
	one := []railsNIC{{dev: "rdma_vf_rail0", addr: net.ParseIP("fdcd::1")}}
	dead := func(p railsProc) bool { return p.pid != 7 }
	// The app container (pid 8) has started by the end: it is read again.
	const wait = 300 * time.Millisecond
	end := time.Now().Add(wait)
	calls := 0
	resolve := func(rctx context.Context) (railsProc, error) {
		calls++
		switch {
		case calls == 1:
			return railsProc{pid: 7}, nil
		case !time.Now().Before(end): // the recheck after the wait
			return railsProc{pid: 8}, nil
		}
		<-rctx.Done()
		return railsProc{}, rctx.Err()
	}
	proc, nics, err := waitRailsNetnsNICs(t.Context(), wait, resolve, func(int) ([]railsNIC, error) { return one, nil }, dead, 4)
	if err != nil || proc.pid != 8 || len(nics) != 1 {
		t.Fatalf("got pid=%d nics=%v err=%v, want pid 8 read again", proc.pid, nics, err)
	}
	// No process of the pod runs any more: an error, not pid 7.
	calls = 0
	gone := func(ctx context.Context) (railsProc, error) {
		calls++
		if calls == 1 {
			return railsProc{pid: 7}, nil
		}
		<-ctx.Done()
		return railsProc{}, ctx.Err()
	}
	if p, _, err := waitRailsNetnsNICs(t.Context(), wait, gone, func(int) ([]railsNIC, error) { return one, nil }, dead, 4); err == nil || !strings.Contains(err.Error(), "exited") {
		t.Errorf("got pid=%d err=%v, want an error naming the exited process", p.pid, err)
	}
}

// The process found first ends (a starting pod's init container): the
// wait finds the pod's process again and reads that one's namespace.
func TestWaitRailsNetnsNICs_FindsTheProcessAgain(t *testing.T) {
	procs := []int{101, 202}
	calls := 0
	resolve := func(context.Context) (railsProc, error) {
		p := procs[min(calls, len(procs)-1)]
		calls++
		return railsProc{pid: p}, nil
	}
	read := func(pid int) ([]railsNIC, error) {
		if pid == 101 {
			return nil, os.ErrNotExist // the init container ended
		}
		return []railsNIC{{dev: "rdma_vf_rail0", addr: net.ParseIP("fdcd::1")}, {dev: "rdma_vf_rail1", addr: net.ParseIP("fdcd::2")}}, nil
	}
	p, nics, err := waitRailsNetnsNICs(t.Context(), 5*time.Second, resolve, read, func(railsProc) bool { return true }, 2)
	if err != nil || p.pid != 202 || len(nics) != 2 {
		t.Fatalf("got %+v %v %v, want pid 202 and 2 NICs", p, nics, err)
	}
	// A namespace that never shows a NIC: an error once ctx ends.
	if _, _, err := waitRailsNetnsNICs(t.Context(), 600*time.Millisecond, resolve, func(int) ([]railsNIC, error) { return nil, nil }, func(railsProc) bool { return true }, 1); err == nil {
		t.Error("no NIC: no error")
	}
	// The first read's ended process is not returned when ctx ends.
	if _, _, err := waitRailsNetnsNICs(t.Context(), 600*time.Millisecond, func(context.Context) (railsProc, error) { return railsProc{pid: 101}, nil }, read, func(railsProc) bool { return true }, 1); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("ended process: %v, want ErrNotExist", err)
	}
}

// An app container is looked up before an init one, which may end.
func TestRailsPodProc_PrefersAppContainers(t *testing.T) {
	self := selfContainer(t)
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	pod := nicWorker("placeholder", "receiver-node", 4, corev1.PodRunning)
	pod.UID = "p1"
	pod.Spec.InitContainers = []corev1.Container{{Name: "nvsnap-reserve-pids"}}
	r := &orderRuntime{proc: self, podUID: "p1"}
	a.runtime = r
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	if _, err := a.railsPodProc(ctx, pod); err != nil {
		t.Fatal(err)
	}
	if len(r.asked) == 0 || r.asked[0] != pod.Spec.Containers[0].Name {
		t.Errorf("looked up %v, want the app container first", r.asked)
	}
}

// orderRuntime records the containers looked up; every one is self.
type orderRuntime struct {
	runtime.Runtime
	proc   railsProc
	podUID string
	asked  []string
}

func (r *orderRuntime) FindContainerByPod(_ context.Context, _, _, name string) (*runtime.ContainerInfo, error) {
	r.asked = append(r.asked, name)
	return &runtime.ContainerInfo{Name: name, PID: uint32(r.proc.pid), ID: r.proc.container, //nolint:gosec // a test pid
		Labels: map[string]string{"io.kubernetes.pod.uid": r.podUID}}, nil
}

// A source node where a pod of the restoring pod's namespace is scheduled
// but not serving yet (its sandbox still starting) is asked again, within
// railsPodSourceWait, before the fetch falls through: on a fresh restore
// the source's tenant pod is often a placeholder admitted moments before.
func TestFetchOverRails_PodNICsAsksAStartingSourceAgain(t *testing.T) {
	defer func(w, e time.Duration) { railsPodSourceWait, railsPodSourceRetry = w, e }(railsPodSourceWait, railsPodSourceRetry)
	railsPodSourceWait, railsPodSourceRetry = 300*time.Millisecond, 50*time.Millisecond
	alwaysWaitForPodSources(t)
	peerURL, id, _ := newPeerAgent(t)
	var asked atomic.Int32
	target, _ := url.Parse(peerURL)
	proxy := httputil.NewSingleHostReverseProxy(target)
	src := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/v1/rails/pod-serve/") {
			asked.Add(1)
			http.Error(w, "no running pod on this node holds nvidia.com/mlnxnics in the checkpoint's tenant scope", http.StatusConflict)
			return
		}
		proxy.ServeHTTP(w, r)
	}))
	defer src.Close()
	starting := nicWorker("prefill-src", "node-A", 4, corev1.PodPending)
	c := newRailsCluster(t,
		nicNode("receiver-node", 4), nicNode("node-A", 4),
		nicWorker("decode", "receiver-node", 4, corev1.PodRunning), starting)
	a, dir := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	local := filepath.Join(dir, id)
	if err := os.MkdirAll(local, 0o755); err != nil {
		t.Fatal(err)
	}
	pod := nicWorker("decode", "receiver-node", 4, corev1.PodRunning)
	ctx := withRailsPod(t.Context(), pod)
	start := time.Now()
	err := a.fetchOverRails(ctx, id, local, []peerInfo{{NodeName: "node-A", AgentURL: src.URL}})
	if !errors.Is(err, errRailsNoNICs) {
		t.Errorf("err %v, want the fall-through once the wait is over", err)
	}
	if n := asked.Load(); n < 3 {
		t.Errorf("asked the source %d times, want it asked again while its tenant pod starts", n)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("waited %s, want about %s", d, railsPodSourceWait)
	}
}

// Of the nodes holding the checkpoint, one running a pod of the restoring
// pod's namespace comes first: only it can serve from a pod's NICs.
func TestRailsSources_PrefersANodeWithATenantPod(t *testing.T) {
	has, id, _ := newPeerAgent(t)
	other := nicWorker("other-tenant", "node-other", 4, corev1.PodRunning)
	other.Namespace = "someone-else"
	c := newRailsCluster(t, nicWorker("prefill-src", "node-tenant", 4, corev1.PodRunning), other)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	a.config.Rails.MaxSources = 1
	pod := nicWorker("decode", "receiver-node", 4, corev1.PodRunning)
	ctx := withRailsPod(t.Context(), pod)
	peers := []peerInfo{{NodeName: "node-plain", AgentURL: has}, {NodeName: "node-other", AgentURL: has}, {NodeName: "node-tenant", AgentURL: has}}
	got, _ := a.railsSources(ctx, id, peers, nil, a.log.WithField("t", "tenant"))
	if strings.Join(got, ",") != "node-tenant" {
		t.Errorf("sources %v, want node-tenant", got)
	}
	// Without a restoring pod (not a pod-NIC fetch): catalog order.
	got, _ = a.railsSources(t.Context(), id, peers, nil, a.log.WithField("t", "plain"))
	if strings.Join(got, ",") != "node-plain" {
		t.Errorf("sources %v, want node-plain", got)
	}
}

// A source node whose tenant pod is Ready and did not serve is not asked
// again: being asked again will not change its answer.
func TestFetchOverRails_PodNICsDoesNotWaitOnAReadySource(t *testing.T) {
	defer func(w, e time.Duration) { railsPodSourceWait, railsPodSourceRetry = w, e }(railsPodSourceWait, railsPodSourceRetry)
	railsPodSourceWait, railsPodSourceRetry = 2*time.Second, 50*time.Millisecond
	alwaysWaitForPodSources(t)
	peerURL, id, _ := newPeerAgent(t)
	var asked atomic.Int32
	target, _ := url.Parse(peerURL)
	proxy := httputil.NewSingleHostReverseProxy(target)
	src := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/v1/rails/pod-serve/") {
			asked.Add(1)
			http.Error(w, "the capture belongs to another tenant scope", http.StatusConflict)
			return
		}
		proxy.ServeHTTP(w, r)
	}))
	defer src.Close()
	ready := nicWorker("prefill-src", "node-A", 4, corev1.PodRunning)
	ready.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "main", Ready: true}}
	c := newRailsCluster(t, nicNode("receiver-node", 4), nicNode("node-A", 4),
		nicWorker("decode", "receiver-node", 4, corev1.PodRunning), ready)
	a, dir := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	local := filepath.Join(dir, id)
	if err := os.MkdirAll(local, 0o755); err != nil {
		t.Fatal(err)
	}
	ctx := withRailsPod(t.Context(), nicWorker("decode", "receiver-node", 4, corev1.PodRunning))
	_ = a.fetchOverRails(ctx, id, local, []peerInfo{{NodeName: "node-A", AgentURL: src.URL}})
	if n := asked.Load(); n != 1 {
		t.Errorf("asked %d times, want once", n)
	}
}

// A node fetching for itself stays last behind any other node, tenant or
// not, and is taken only alone.
func TestRailsSources_BusyNodeStaysLastWithTenantRanking(t *testing.T) {
	has, id, _ := newPeerAgent(t)
	busy := fetchPodReading("f1", corev1.PodRunning)
	busy.Labels[railsLabelFor] = "node-busy"
	c := newRailsCluster(t, busy, nicWorker("prefill-src", "node-busy", 4, corev1.PodRunning))
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	a.config.Rails.MaxSources = 2
	ctx := withRailsPod(t.Context(), nicWorker("decode", "receiver-node", 4, corev1.PodRunning))
	peers := []peerInfo{{NodeName: "node-busy", AgentURL: has}, {NodeName: "node-plain", AgentURL: has}}
	got, _ := a.railsSources(ctx, id, peers, nil, a.log.WithField("t", "busy"))
	if strings.Join(got, ",") != "node-plain" {
		t.Errorf("sources %v, want node-plain only", got)
	}
}

// Each ask of a source gives a server it starts the whole budget from that
// ask, and the asks again end with the wait for the source: one still
// running when the wait ends is cut off, and the fetch goes on at once.
func TestFetchOverRails_PodNICsAsksAgainWithinTheWait(t *testing.T) {
	defer func(w, e time.Duration) { railsPodSourceWait, railsPodSourceRetry = w, e }(railsPodSourceWait, railsPodSourceRetry)
	railsPodSourceWait, railsPodSourceRetry = 400*time.Millisecond, 100*time.Millisecond
	alwaysWaitForPodSources(t)
	peerURL, id, _ := newPeerAgent(t)
	var mu sync.Mutex
	var untils []time.Time
	cut := make(chan struct{}, 8)
	target, _ := url.Parse(peerURL)
	proxy := httputil.NewSingleHostReverseProxy(target)
	src := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, "/v1/rails/pod-serve/") {
			proxy.ServeHTTP(w, r)
			return
		}
		var req podServeRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		untils = append(untils, req.Until)
		n := len(untils)
		mu.Unlock()
		if n >= 2 {
			// A server that takes long to start: the ask outlives the wait.
			select {
			case <-r.Context().Done():
				cut <- struct{}{}
			case <-time.After(10 * time.Second):
			}
			return
		}
		http.Error(w, "no running pod on this node holds nvidia.com/mlnxnics in the checkpoint's tenant scope", http.StatusConflict)
	}))
	defer src.Close()
	c := newRailsCluster(t, nicNode("receiver-node", 4), nicNode("node-A", 4),
		nicWorker("decode", "receiver-node", 4, corev1.PodRunning), nicWorker("prefill-src", "node-A", 4, corev1.PodPending))
	a, dir := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	local := filepath.Join(dir, id)
	if err := os.MkdirAll(local, 0o755); err != nil {
		t.Fatal(err)
	}
	ctx := withRailsPod(t.Context(), nicWorker("decode", "receiver-node", 4, corev1.PodRunning))
	start := time.Now()
	_ = a.fetchOverRails(ctx, id, local, []peerInfo{{NodeName: "node-A", AgentURL: src.URL}})
	if d := time.Since(start); d > 3*time.Second {
		t.Errorf("fetch went on after %s, want about %s", d, railsPodSourceWait)
	}
	select {
	case <-cut:
	case <-time.After(2 * time.Second):
		t.Error("the ask running when the wait ended was not cut off")
	}
	mu.Lock()
	defer mu.Unlock()
	if len(untils) < 2 {
		t.Fatalf("asked %d times, want 2", len(untils))
	}
	if !untils[1].After(untils[0].Add(railsPodSourceRetry / 2)) {
		t.Errorf("second ask until %s, first %s: want a budget counted from the second ask", untils[1], untils[0])
	}
}

// A pod's request of the NIC resource counts as the scheduler does: an
// init container runs with the sidecars started before it, so its request
// adds theirs.
func TestPodResourceRequest_SidecarsAddToLaterInitContainers(t *testing.T) {
	const res = corev1.ResourceName("nvidia.com/mlnxnics")
	req := func(name string, n int64, always bool) corev1.Container {
		c := corev1.Container{Name: name, Resources: corev1.ResourceRequirements{Requests: corev1.ResourceList{}}}
		if n > 0 {
			c.Resources.Requests[res] = *resource.NewQuantity(n, resource.DecimalSI)
		}
		if always {
			p := corev1.ContainerRestartPolicyAlways
			c.RestartPolicy = &p
		}
		return c
	}
	for name, tc := range map[string]struct {
		init, app []corev1.Container
		want      int64
	}{
		"app only":                    {nil, []corev1.Container{req("a", 2, false)}, 2},
		"init larger than app":        {[]corev1.Container{req("i", 3, false)}, []corev1.Container{req("a", 1, false)}, 3},
		"sidecar then init":           {[]corev1.Container{req("s", 1, true), req("i", 3, false)}, nil, 4},
		"init then sidecar":           {[]corev1.Container{req("i", 3, false), req("s", 1, true)}, nil, 3},
		"sidecar and app beat init":   {[]corev1.Container{req("s", 1, true), req("i", 1, false)}, []corev1.Container{req("a", 4, false)}, 5},
		"two sidecars before an init": {[]corev1.Container{req("s1", 1, true), req("s2", 1, true), req("i", 2, false)}, nil, 4},
	} {
		pod := &corev1.Pod{Spec: corev1.PodSpec{InitContainers: tc.init, Containers: tc.app}}
		if got := podResourceRequest(pod, res); got != tc.want {
			t.Errorf("%s: %d, want %d", name, got, tc.want)
		}
	}
}

// The restorer's prefetch of an admitted placeholder carries the pod to
// the rails tier, which asks the source's agent for a server in a pod of
// its node: the wiring from prefetch, not a context set by the test.
func TestPrefetch_CarriesThePlaceholderToThePodNICs(t *testing.T) {
	defer func(w time.Duration) { railsPodSourceWait = w }(railsPodSourceWait)
	railsPodSourceWait = 100 * time.Millisecond
	peerURL, id, _ := newPeerAgent(t)
	asked := make(chan string, 8)
	target, _ := url.Parse(peerURL)
	proxy := httputil.NewSingleHostReverseProxy(target)
	src := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/v1/rails/pod-serve/") {
			asked <- r.URL.Path
			http.Error(w, "no running pod on this node holds nvidia.com/mlnxnics in the checkpoint's tenant scope", http.StatusConflict)
			return
		}
		proxy.ServeHTTP(w, r)
	}))
	defer src.Close()
	catalogURL, _ := fakeCatalog(t, []map[string]string{{"node_name": "node-A", "agent_url": src.URL}})
	pod := nicWorker("decode", "receiver-node", 4, corev1.PodPending)
	pod.UID = "placeholder-uid"
	pod.Annotations = map[string]string{webhook.CRIURestoreAnnotation: id}
	c := newRailsCluster(t, nicNode("receiver-node", 4), nicNode("node-A", 4), pod.DeepCopy())
	a, _ := railsAgent(t, catalogURL, c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	r := a.criuRestorer()
	r.prefetch(t.Context(), pod)
	select {
	case path := <-asked:
		if path != "/v1/rails/pod-serve/"+id {
			t.Errorf("asked %s, want the pod-serve of %s", path, id)
		}
	case <-time.After(10 * time.Second):
		t.Error("the prefetch asked no source for a server in a pod: the placeholder did not reach the rails tier")
	}
	// Let the prefetch finish before the test's directories go.
	deadline := time.Now().Add(30 * time.Second)
	for {
		if _, busy := r.attempted.Load("fetch/" + id); !busy {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the prefetch did not finish")
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// alwaysWaitForPodSources makes podSourceWait railsPodSourceWait whatever
// the checkpoint's size (the tests' checkpoints are a few bytes).
func alwaysWaitForPodSources(t *testing.T) {
	t.Helper()
	h, f := railsHTTPRateEstimate, railsPodSourceWaitFloor
	t.Cleanup(func() { railsHTTPRateEstimate, railsPodSourceWaitFloor = h, f })
	railsHTTPRateEstimate, railsPodSourceWaitFloor = 1, 0
}

// The wait for a source's tenant pod is what the rails copy saves over
// HTTP, at most railsPodSourceWait; none when that saving is small.
func TestPodSourceWait(t *testing.T) {
	const gib = int64(1) << 30
	// At 5 GiB/s HTTP and 10 GiB/s rails, rails saves size/(10 GiB/s).
	if w := podSourceWait(20 * gib); w != 0 {
		t.Errorf("20 GiB: waits %s, want none (saves 2 s)", w)
	}
	if w := podSourceWait(50 * gib); w != 0 {
		t.Errorf("50 GiB: waits %s, want none (saves 5 s, the floor)", w)
	}
	if w := podSourceWait(110 * gib); w != 11*time.Second {
		t.Errorf("110 GiB (a decode rank, ~22 s over HTTP): waits %s, want 11s, not the 2 min cap", w)
	}
	if w := podSourceWait(400 * gib); w != 40*time.Second {
		t.Errorf("400 GiB: waits %s, want 40s", w)
	}
	if w := podSourceWait(680e9); w <= 50*time.Second || w > railsPodSourceWait {
		t.Errorf("680 GB (a prefill rank): waits %s, want about 63s", w)
	}
	for _, size := range []int64{2000 * gib, 1 << 50} {
		if w := podSourceWait(size); w != railsPodSourceWait {
			t.Errorf("%d bytes: waits %s, want the cap %s", size, w, railsPodSourceWait)
		}
	}
	if w := podSourceWait(0); w != 0 {
		t.Errorf("unknown size: waits %s", w)
	}
}

// A small checkpoint does not wait for a source's tenant pod that is
// still starting: one ask, then the next tier at once.
func TestFetchOverRails_PodNICsSmallCheckpointDoesNotWait(t *testing.T) {
	defer func(w, e time.Duration) { railsPodSourceWait, railsPodSourceRetry = w, e }(railsPodSourceWait, railsPodSourceRetry)
	railsPodSourceWait, railsPodSourceRetry = 2*time.Second, 50*time.Millisecond
	peerURL, id, _ := newPeerAgent(t)
	var asked atomic.Int32
	target, _ := url.Parse(peerURL)
	proxy := httputil.NewSingleHostReverseProxy(target)
	src := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/v1/rails/pod-serve/") {
			asked.Add(1)
			http.Error(w, "no running pod on this node holds nvidia.com/mlnxnics in the checkpoint's tenant scope", http.StatusConflict)
			return
		}
		proxy.ServeHTTP(w, r)
	}))
	defer src.Close()
	c := newRailsCluster(t, nicNode("receiver-node", 4), nicNode("node-A", 4),
		nicWorker("decode", "receiver-node", 4, corev1.PodRunning), nicWorker("prefill-src", "node-A", 4, corev1.PodPending))
	a, dir := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	local := filepath.Join(dir, id)
	if err := os.MkdirAll(local, 0o755); err != nil {
		t.Fatal(err)
	}
	ctx := withRailsPod(t.Context(), nicWorker("decode", "receiver-node", 4, corev1.PodRunning))
	start := time.Now()
	_ = a.fetchOverRails(ctx, id, local, []peerInfo{{NodeName: "node-A", AgentURL: src.URL}})
	if n := asked.Load(); n != 1 {
		t.Errorf("asked %d times, want once", n)
	}
	if d := time.Since(start); d >= railsPodSourceWait {
		t.Errorf("went on after %s: waited for the source", d)
	}
}

// The destination never waits on, nor ranks first, a node whose only pod
// of the namespace is a placeholder still restoring: the source will not
// serve from it, and it is Ready only once the restore that may need this
// fetch is done. A plain starting pod is still waited on, and a Ready pod
// still ranks its node.
func TestTenantPodNodes_SkipsRestoringPlaceholders(t *testing.T) {
	restoring := nicWorker("prefill-0", "node-A", 4, corev1.PodRunning)
	restoring.Annotations = map[string]string{webhook.CRIUGroupAnnotation: "k1", webhook.CRIUGroupOrdinalAnnotation: "0", webhook.CRIUGroupSizeAnnotation: "11"}
	lone := nicWorker("decode-1", "node-D", 4, corev1.PodPending)
	lone.Annotations = map[string]string{webhook.CRIURestoreAnnotation: "ck__1"}
	starting := nicWorker("decode-2", "node-B", 4, corev1.PodPending)
	ready := nicWorker("decode-3", "node-C", 4, corev1.PodRunning)
	ready.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "main", Ready: true}}
	ready.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}
	cold := nicWorker("decode-4", "node-E", 4, corev1.PodPending)
	cold.Annotations = map[string]string{webhook.CRIURestoreAnnotation: "ck__2", webhook.ColdStartedAnnotation: "true"}
	c := newRailsCluster(t, restoring, lone, starting, ready, cold)
	a, _ := railsAgent(t, "", c)
	a.config.Rails = keepJobsDir(a, podNICsRailsConfig(t))
	self := nicWorker("decode", "receiver-node", 4, corev1.PodRunning)
	nodes := []string{"node-A", "node-B", "node-C", "node-D", "node-E"}
	if got := a.tenantPodNodes(t.Context(), self, nodes, true); !slices.Equal(got, []string{"node-B", "node-E"}) {
		t.Errorf("starting: %v, want node-B and node-E (not the restoring placeholders, not the Ready pod)", got)
	}
	if got := a.tenantPodNodes(t.Context(), self, nodes, false); !slices.Equal(got, []string{"node-B", "node-C", "node-E"}) {
		t.Errorf("ranking: %v, want node-B, node-C and node-E", got)
	}
}

// A server that exits before listening reports its exit status, and its
// stderr is in the tool log, not the error.
func TestServeExitError_CarriesTheReason(t *testing.T) {
	t.Cleanup(toollog.Configure(t.TempDir(), "n0"))
	cmd := exec.Command("sh", "-c", "echo 'nvstor-peer: opening devices' >&2; echo 'nvstor-peer: bind [fdcd::1]:9890: Cannot assign requested address' >&2; exit 1")
	var stderr bytes.Buffer
	cmd.Stderr = &limitedBuffer{buf: &stderr, max: 64 << 10}
	_ = cmd.Run()
	err := serveExitError(t.Context(), cmd, stderr.String())
	if strings.Contains(err.Error(), "Cannot assign requested address") || !strings.Contains(err.Error(), "exit=1") ||
		!report.HasCode(err, codeRailsServeExited) {
		t.Errorf("error %q, want its code and exit, not its stderr", err)
	}
	if refs := report.RefsOf(err); len(refs) != 1 {
		t.Errorf("error %q names no tool log", err)
	} else if b, rerr := os.ReadFile(toollog.Path(refs[0])); rerr != nil || !strings.Contains(string(b), "Cannot assign requested address") {
		t.Errorf("tool log %q, %v", b, rerr)
	}
	quiet := exec.Command("true")
	_ = quiet.Run()
	if err := serveExitError(t.Context(), quiet, ""); !strings.Contains(err.Error(), "nothing on stderr") {
		t.Errorf("error %q", err)
	}
}
