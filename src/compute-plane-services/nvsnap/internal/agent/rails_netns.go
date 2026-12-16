// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Rails over the NICs pods already hold (RailsConfig.podNICs: device-plugin
// NICs and the agent's rails-tools container). On a cluster
// whose workers take every device-plugin NIC of their node (OCI GB300:
// nvidia.com/mlnxnics, 4 SR-IOV VFs per node, one per GPU), no rails pod
// can get a NIC on a node that runs a worker, and the restoring pod holds
// its node's VFs before the restore fetches. So nvstor-peer runs inside
// pods' own network namespaces instead:
//
//   - destination: the restore placeholder the restorer admitted for this
//     checkpoint (restore_trust.go). Its VFs are in its network namespace
//     from the moment its sandbox exists, before its app starts.
//   - source: a running pod on the source node that holds VFs and whose
//     namespace has the tenant scope the checkpoint was captured under
//     (the capture record's criu_scope, checkpointScope). Only
//     that checkpoint's directory is served, on the pod's rail address,
//     for the time a fetch asked for.
//
// The agent starts nvstor-peer with nsenter: the pod's network namespace,
// and the mount namespace of the agent pod's rails-tools container (the
// nvstor-peer image: its binary and libraries, the checkpoint directory
// at /data, the node's /dev/infiniband). The process stays in the agent's
// cgroup, which may open the device files; it is told the exact devices of
// that pod (railsNetnsNICs), and nvstor-peer opens only those (nvstor
// --devices NAME,...). It runs with no new privileges and a capability
// bounding set of what a copy needs. It writes nothing into the pod and
// sees nothing of it but its network namespace.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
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
	"time"

	"github.com/gorilla/mux"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"golang.org/x/sys/unix"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/tracing"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// railsNetnsWait bounds finding a pod's process and its VFs' routable GIDs
// before a copy over the pod's NICs is given up for the next tier. The VFs
// are moved into the pod when its sandbox is created; their IPv6 GID comes
// from SLAAC: a router advertisement answered within 0.5 s of the link
// coming up (RFC 4861, MAX_RA_DELAY_TIME) and 1 s of duplicate address
// detection. 15 s is several times that, and small against the minutes an
// HTTP copy of a rails-sized checkpoint takes. A variable for tests.
var railsNetnsWait = 15 * time.Second

// railsNetnsServeReady bounds a server's start in a source pod: opening
// the devices and registering its buffers (about 9 GB). A variable for
// tests.
var railsNetnsServeReady = time.Minute

// railsNetnsSourceWait bounds how long a fetch in a pod's namespace waits
// for its sources (nvstor-peer --wait-s; its default is 30 min).
const railsNetnsSourceWait = time.Minute

// railsNetnsCaps is the capability bounding set of nvstor-peer started in
// a pod's network namespace: lock its registered buffers, and read and
// write checkpoint files with their owners and modes.
const railsNetnsCaps = "-all,+ipc_lock,+chown,+fowner,+dac_override,+fsetid"

const railsSysfsIB = "/sys/class/infiniband"

// railsPodKey carries, in a fetch's context, the restore placeholder the
// restorer admitted for the checkpoint being fetched.
type railsPodKey struct{}

func withRailsPod(ctx context.Context, pod *corev1.Pod) context.Context {
	return context.WithValue(ctx, railsPodKey{}, pod)
}

func railsPodFrom(ctx context.Context) *corev1.Pod {
	p, _ := ctx.Value(railsPodKey{}).(*corev1.Pod)
	return p
}

// podNICs: copies run over pods' NICs whenever the NICs are a device-plugin
// resource and the agent has its rails-tools container. There is no switch.
func (c RailsConfig) podNICs() bool { return c.resourceNICs() && c.ToolsDir != "" }

// railsNIC is an RDMA device of a pod's network namespace and its routable
// RoCE v2 address there.
type railsNIC struct {
	dev  string
	addr net.IP
}

// railsNetnsNICs lists the RDMA devices whose routable RoCE v2 GID is an
// address of process pid's network namespace: that pod's VFs, by device
// name. sysfsIB is /sys/class/infiniband; procBase the node's /proc.
//
// The GID table is read from inside pid's network namespace (enter): the
// kernel answers a GID attribute of a netdev in another namespace with
// EINVAL, so the agent (on the host's) would see no RoCE v2 GID at all.
func railsNetnsNICs(procBase, sysfsIB string, pid int, enter netnsEnterer) ([]railsNIC, error) {
	addrs, err := netnsAddrs(procBase, pid)
	if err != nil {
		return nil, err
	}
	var out []railsNIC
	err = enter(procBase, pid, func() error {
		out, err = railsGIDNICs(sysfsIB, addrs)
		return err
	})
	return out, err
}

// netnsEnterer runs fn with the calling thread in process pid's network
// namespace.
type netnsEnterer func(procBase string, pid int, fn func() error) error

// enterProcNetns is the netnsEnterer of the agent: fn runs on a locked OS
// thread moved into pid's network namespace and back. A thread that cannot
// be moved back is left locked, so the runtime retires it with its
// goroutine instead of reusing it in the pod's namespace.
func enterProcNetns(procBase string, pid int, fn func() error) error {
	return enterProcNetnsWith(unix.Setns, procBase, pid, fn)
}

// enterProcNetnsWith is enterProcNetns with setns given (tests).
func enterProcNetnsWith(setns func(fd int, nstype int) error, procBase string, pid int, fn func() error) error {
	return enterProcNsWith(setns, procBase, pid, "net", unix.CLONE_NEWNET, fn)
}

// enterProcNsWith runs fn on a locked OS thread moved into pid's namespace
// ns (nstype) and back; a thread that cannot be moved back stays locked
// and is retired with its goroutine.
func enterProcNsWith(setns func(fd int, nstype int) error, procBase string, pid int, ns string, nstype int, fn func() error) error {
	target, err := os.Open(filepath.Join(procBase, strconv.Itoa(pid), "ns", ns))
	if err != nil {
		return err
	}
	defer func() { _ = target.Close() }()
	errc := make(chan error, 1)
	go func() {
		goruntime.LockOSThread()
		own, err := os.Open("/proc/thread-self/ns/" + ns)
		if err != nil {
			goruntime.UnlockOSThread()
			errc <- err
			return
		}
		defer func() { _ = own.Close() }()
		if err := setns(int(target.Fd()), nstype); err != nil {
			goruntime.UnlockOSThread()
			errc <- fmt.Errorf("enter the %s namespace of pid %d: %w", ns, pid, err)
			return
		}
		ferr := fn()
		if err := setns(int(own.Fd()), nstype); err != nil {
			errc <- fmt.Errorf("leave the %s namespace of pid %d: %w", ns, pid, err) // thread stays locked: retired
			return
		}
		goruntime.UnlockOSThread()
		errc <- ferr
	}()
	return <-errc
}

// railsGIDNICs lists the devices of sysfsIB whose routable RoCE v2 GID is
// one of addrs.
func railsGIDNICs(sysfsIB string, addrs map[string]bool) ([]railsNIC, error) {
	devs, err := os.ReadDir(sysfsIB)
	if err != nil {
		return nil, err
	}
	var out []railsNIC
	for _, d := range devs {
		port := filepath.Join(sysfsIB, d.Name(), "ports", "1")
		gids, err := os.ReadDir(filepath.Join(port, "gids"))
		if err != nil {
			continue
		}
		var best net.IP
		for _, g := range gids {
			t, _ := os.ReadFile(filepath.Join(port, "gid_attrs", "types", g.Name())) //nolint:gosec // sysfs, names from its listing
			if strings.TrimSpace(string(t)) != "RoCE v2" {
				continue
			}
			b, err := os.ReadFile(filepath.Join(port, "gids", g.Name())) //nolint:gosec // as above
			if err != nil {
				continue
			}
			ip := net.ParseIP(strings.TrimSpace(string(b)))
			if ip == nil || ip.IsUnspecified() || ip.IsLinkLocalUnicast() || !addrs[ip.String()] {
				continue
			}
			// An IPv4 GID (::ffff:a.b.c.d) is preferred, as nvstor-peer
			// prefers it.
			if best == nil || (ip.To4() != nil && best.To4() == nil) {
				best = ip
			}
		}
		if best != nil {
			out = append(out, railsNIC{dev: d.Name(), addr: best})
		}
	}
	slices.SortFunc(out, func(x, y railsNIC) int { return strings.Compare(x.dev, y.dev) })
	return out, nil
}

// netnsAddrs is the set of addresses (net.IP.String) of process pid's
// network namespace: IPv6 from net/if_inet6, IPv4 from the local host
// routes of net/fib_trie.
func netnsAddrs(procBase string, pid int) (map[string]bool, error) {
	base := filepath.Join(procBase, strconv.Itoa(pid), "net")
	addrs := map[string]bool{}
	b, err := os.ReadFile(filepath.Join(base, "if_inet6")) //nolint:gosec // the node's /proc
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	for _, line := range strings.Split(string(b), "\n") {
		f := strings.Fields(line)
		if len(f) < 6 || len(f[0]) != 32 {
			continue
		}
		raw, err := hex.DecodeString(f[0])
		if err != nil {
			continue
		}
		addrs[net.IP(raw).String()] = true
	}
	if t, err := os.ReadFile(filepath.Join(base, "fib_trie")); err == nil { //nolint:gosec // the node's /proc
		for a := range fibTrieLocal(string(t)) {
			addrs[a] = true
		}
	}
	return addrs, nil
}

// fibTrieLocal reads the local addresses (/32 host LOCAL) of a
// /proc/<pid>/net/fib_trie.
func fibTrieLocal(text string) map[string]bool {
	out := map[string]bool{}
	var last string
	sc := bufio.NewScanner(strings.NewReader(text))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		switch {
		case strings.HasPrefix(line, "|-- "):
			last = strings.TrimPrefix(line, "|-- ")
		case strings.HasPrefix(line, "/32 host LOCAL") && last != "":
			if ip := net.ParseIP(last); ip != nil {
				out[ip.String()] = true
			}
		}
	}
	return out
}

// notHostNetns refuses a process that shares the node's network namespace
// (a hostNetwork pod): its NICs are not the pod's own.
func notHostNetns(procBase string, pid int) error {
	var host, theirs syscall.Stat_t
	if err := syscall.Stat(filepath.Join(procBase, "1", "ns", "net"), &host); err != nil {
		return err
	}
	if err := syscall.Stat(filepath.Join(procBase, strconv.Itoa(pid), "ns", "net"), &theirs); err != nil {
		return err
	}
	if host.Ino == theirs.Ino && host.Dev == theirs.Dev {
		return errors.New("the pod shares the node's network namespace")
	}
	return nil
}

// railsProc is a container's process as the runtime named it, checked to
// run in that container.
type railsProc struct {
	pid       int
	container string
}

// pidInContainer reports whether process pid runs in container id's
// cgroup (CRI-O "crio-<id>.scope", containerd "cri-containerd-<id>.scope"
// or ".../<id>"): a pid the runtime reported that has since exited and been
// reused by another process fails it.
func pidInContainer(procBase string, pid int, id string) bool {
	if pid <= 1 || len(id) < 12 {
		return false
	}
	b, err := os.ReadFile(filepath.Join(procBase, strconv.Itoa(pid), "cgroup")) //nolint:gosec // the node's /proc
	return err == nil && strings.Contains(string(b), id)
}

// railsContainerProc asks the runtime for the running container of pod
// ns/name (with uid, when not empty) named container ("" = the first), and
// checks its process.
func (a *Agent) railsContainerProc(ctx context.Context, procBase, ns, name string, uid types.UID, container string) (railsProc, error) {
	if a.runtime == nil {
		return railsProc{}, errors.New("no container runtime client")
	}
	info, err := a.runtime.FindContainerByPod(ctx, ns, name, container)
	if err != nil {
		return railsProc{}, err
	}
	if info == nil || info.PID == 0 {
		return railsProc{}, fmt.Errorf("container %s of %s/%s is not running", container, ns, name)
	}
	if uid != "" && info.Labels["io.kubernetes.pod.uid"] != string(uid) {
		return railsProc{}, fmt.Errorf("container %s of %s/%s belongs to another pod of that name", container, ns, name)
	}
	if !pidInContainer(procBase, int(info.PID), info.ID) {
		return railsProc{}, fmt.Errorf("process %d is not container %s's", info.PID, info.ID)
	}
	return railsProc{pid: int(info.PID), container: info.ID}, nil
}

// railsPodProc finds a running container's process of pod, waiting for one
// to start until ctx ends. Every container of a pod shares its network
// namespace; the placeholder's first init container starts right after its
// sandbox.
func (a *Agent) railsPodProc(ctx context.Context, pod *corev1.Pod) (railsProc, error) {
	// App containers first: they run as long as the pod; an init one (a
	// restore placeholder's nvsnap-reserve-pids) may end a moment later.
	var names []string
	for _, c := range pod.Spec.Containers {
		names = append(names, c.Name)
	}
	for _, c := range pod.Spec.InitContainers {
		names = append(names, c.Name)
	}
	var last error
	for {
		for _, n := range names {
			p, err := a.railsContainerProc(ctx, hostProcBase(), pod.Namespace, pod.Name, pod.UID, n)
			if err == nil {
				return p, nil
			}
			last = err
		}
		select {
		case <-ctx.Done():
			return railsProc{}, fmt.Errorf("no running container of pod %s/%s (%v): %w", pod.Namespace, pod.Name, last, ctx.Err())
		case <-time.After(250 * time.Millisecond):
		}
	}
}

// railsToolsContainer is the agent pod's container of the nvstor-peer
// image, whose mount namespace nvstor-peer runs in.
const railsToolsContainer = "rails-tools"

// railsToolsProc is the rails-tools container's process, found through the
// runtime by the agent's own pod (name and UID from the downward API).
func (a *Agent) railsToolsProc(ctx context.Context) (railsProc, error) {
	cfg := a.config.Rails
	return a.railsContainerProc(ctx, hostProcBase(), cfg.AgentPodNamespace, cfg.AgentPod, types.UID(cfg.AgentPodUID), railsToolsContainer)
}

// railsNetnsArgs is the command that runs nvstor-peer with args in the
// network namespace of net and the mount namespace of tools, with no new
// privileges and the railsNetnsCaps bounding set. files go at descriptors
// 3 onward (exec.Cmd.ExtraFiles). The namespaces are opened once; then the
// network one is checked not to be the node's, and each process to still
// be its container's, so a pid reused in between is refused.
func railsNetnsArgs(procBase string, net, tools railsProc, args []string) (cmd []string, files []*os.File, err error) {
	for _, p := range []railsProc{net, tools} {
		if !pidInContainer(procBase, p.pid, p.container) {
			return nil, nil, fmt.Errorf("process %d is not container %s's", p.pid, p.container)
		}
	}
	netArgs, netFiles, err := nsenterByFD(procBase, net.pid, []string{"net"}, false, 3)
	if err != nil {
		return nil, nil, fmt.Errorf("the pod's network namespace: %w", err)
	}
	mntArgs, mntFiles, err := nsenterByFD(procBase, tools.pid, []string{"mnt"}, false, 3+len(netFiles))
	if err != nil {
		closeFiles(netFiles)
		return nil, nil, fmt.Errorf("the rails-tools mount namespace: %w", err)
	}
	files = append(netFiles, mntFiles...)
	if err := notHostNetnsFile(procBase, netFiles[0]); err != nil {
		closeFiles(files)
		return nil, nil, err
	}
	for _, p := range []railsProc{net, tools} {
		if !pidInContainer(procBase, p.pid, p.container) {
			closeFiles(files)
			return nil, nil, fmt.Errorf("process %d left container %s while its namespaces were opened", p.pid, p.container)
		}
	}
	cmd = append(cmd, "nsenter")
	cmd = append(cmd, netArgs...)
	cmd = append(cmd, mntArgs...)
	cmd = append(cmd, "--", "setpriv", "--no-new-privs", "--inh-caps=-all", "--bounding-set="+railsNetnsCaps,
		"--", railsPeerBinary)
	cmd = append(cmd, args...)
	return cmd, files, nil
}

// notHostNetnsFile refuses an opened network namespace that is the node's.
func notHostNetnsFile(procBase string, f *os.File) error {
	var host, theirs syscall.Stat_t
	if err := syscall.Stat(filepath.Join(procBase, "1", "ns", "net"), &host); err != nil {
		return err
	}
	if err := syscall.Fstat(int(f.Fd()), &theirs); err != nil {
		return err
	}
	if host.Ino == theirs.Ino && host.Dev == theirs.Dev {
		return errors.New("the pod shares the node's network namespace")
	}
	return nil
}

// railsNetnsEnv is nvstor-peer's environment: the rails secret and a
// path; nothing else of the agent's.
func railsNetnsEnv(secret string) []string {
	return []string{"PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", railsPeerSecretEnv + "=" + secret}
}

// railsNetnsCommand builds the exec.Cmd of railsNetnsArgs. ctx bounds the
// preparation (the rails-tools lookup); run bounds the process's life, and
// may outlive ctx (a server outlives its request). The caller closes files
// once the command has started (startPinned).
func (a *Agent) railsNetnsCommand(ctx, run context.Context, net railsProc, args []string) (*exec.Cmd, []*os.File, error) {
	// Read when needed, from the mounted Secret: never in the agent's own
	// environment, where every process it starts would inherit it.
	b, err := os.ReadFile(a.config.Rails.SecretFile)
	secret := strings.TrimSpace(string(b))
	if err != nil || secret == "" {
		return nil, nil, fmt.Errorf("no rails secret at %s: %v", a.config.Rails.SecretFile, err)
	}
	tools, err := a.railsToolsProc(ctx)
	if err != nil {
		return nil, nil, fmt.Errorf("the rails-tools container: %w", err)
	}
	argv, files, err := railsNetnsArgs(hostProcBase(), net, tools, args)
	if err != nil {
		return nil, nil, err
	}
	cmd := exec.CommandContext(run, argv[0], argv[1:]...) //nolint:gosec // fixed tool; the arguments are built here
	cmd.ExtraFiles = files
	cmd.Env = railsNetnsEnv(secret)
	// Gone with the agent: nothing keeps a copy or a server in a pod's
	// namespace once the agent that bounds it is gone. The signal is sent
	// when the OS thread that started the process exits, so startPinned
	// keeps that thread for the process's life.
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	return cmd, files, nil
}

// startPinned starts cmd from a goroutine locked to its OS thread until
// cmd has been waited for, and returns cmd.Wait's result on the channel.
// Pdeathsig fires when the starting thread exits, not the process
// (golang/go#27505): started on any goroutine's thread, the child would be
// killed whenever the runtime retires that thread, as it does with a
// goroutine that exits while locked (companion_tools.go).
func startPinned(cmd *exec.Cmd) (<-chan error, error) {
	started := make(chan error, 1)
	done := make(chan error, 1)
	go func() {
		goruntime.LockOSThread()
		defer goruntime.UnlockOSThread()
		if err := cmd.Start(); err != nil {
			started <- err
			return
		}
		started <- nil
		done <- cmd.Wait()
	}()
	if err := <-started; err != nil {
		return nil, err
	}
	return done, nil
}

// railsPodCheck is how often a copy or a server in a pod's namespace
// checks that its pod is still there. A variable for tests.
var railsPodCheck = 2 * time.Second

// stopWhenPodGone calls stop once pod ns/name is gone, is being deleted,
// has ended, or is another pod (UID) of that name, until ctx ends.
func (a *Agent) stopWhenPodGone(ctx context.Context, ns, name string, uid types.UID, stop func(why string)) {
	t := time.NewTicker(railsPodCheck)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		p, err := a.kubeClient.CoreV1().Pods(ns).Get(ctx, name, metav1.GetOptions{})
		switch {
		case apierrors.IsNotFound(err):
			stop("the pod is gone")
		case err != nil:
			continue
		case p.UID != uid:
			stop("the pod was replaced")
		case p.DeletionTimestamp != nil:
			stop("the pod is being deleted")
		case podEnded(p):
			stop("the pod has ended")
		default:
			continue
		}
		return
	}
}

// railsNetnsRecheck bounds finding the pod's process again when the one
// that showed some of its NICs has exited by the end of the wait. A
// variable for tests.
var railsNetnsRecheck = 2 * time.Second

// waitRailsNetnsNICs waits, for up to wait, for the namespace of the
// process resolve finds to show want NICs with a routable GID (read), and
// returns that process and the NICs it shows then (none is an error). The
// process is found again after each failed try: the one found first may be
// a container's that has since ended (a starting pod's init container).
// When the wait runs out with only some NICs found, the process that
// showed them is returned only if it still runs (alive): the caller enters
// its namespace through it. Otherwise the pod's process is found and read
// once more, for up to railsNetnsRecheck. That grace is for the wait
// running out, not for ctx (the request) ending: then the wait stops, with
// ctx's error, and nothing is looked up again.
func waitRailsNetnsNICs(ctx context.Context, wait time.Duration, resolve func(context.Context) (railsProc, error),
	read func(pid int) ([]railsNIC, error), alive func(railsProc) bool, want int64) (railsProc, []railsNIC, error) {
	wctx, cancel := context.WithTimeout(ctx, wait)
	defer cancel()
	// The last read that found some NICs: returned when time runs out, even
	// if a later try failed (a resolve cut off by the deadline).
	var bestNICs []railsNIC
	var bestProc railsProc
	var err error
	for {
		var proc railsProc
		proc, err = resolve(wctx)
		if err == nil {
			var nics []railsNIC
			nics, err = read(proc.pid)
			if err == nil && int64(len(nics)) >= max(want, 1) {
				return proc, nics, nil
			}
			if err == nil && len(nics) > 0 {
				bestProc, bestNICs = proc, nics
			}
		}
		select {
		case <-wctx.Done():
			if ctx.Err() != nil {
				// The request has ended: no one is waiting for the NICs.
				return railsProc{}, nil, fmt.Errorf("finding the pod's NICs: %w", ctx.Err())
			}
			if len(bestNICs) > 0 {
				if alive(bestProc) {
					return bestProc, bestNICs, nil
				}
				gctx, gcancel := context.WithTimeout(ctx, railsNetnsRecheck)
				proc, rerr := resolve(gctx)
				gcancel()
				if rerr == nil {
					if nics, rerr := read(proc.pid); rerr == nil && len(nics) > 0 {
						return proc, nics, nil
					}
				}
				err = fmt.Errorf("process %d, which showed %d of the pod's NICs, has exited, and no other process of the pod shows them", bestProc.pid, len(bestNICs))
			}
			if err == nil {
				err = errors.New("no RDMA NIC with a routable RoCE v2 address")
			}
			return railsProc{}, nil, fmt.Errorf("%w after %s", err, wait)
		case <-time.After(250 * time.Millisecond):
		}
	}
}

// podNetnsNICs is waitRailsNetnsNICs for pod, on the node, for up to
// railsNetnsWait.
func (a *Agent) podNetnsNICs(ctx context.Context, pod *corev1.Pod) (railsProc, []railsNIC, error) {
	procBase := hostProcBase()
	return waitRailsNetnsNICs(ctx, railsNetnsWait, func(ctx context.Context) (railsProc, error) { return a.railsPodProc(ctx, pod) },
		func(pid int) ([]railsNIC, error) { return railsNetnsNICs(procBase, railsSysfsIB, pid, enterProcNetns) },
		func(p railsProc) bool { return pidInContainer(procBase, p.pid, p.container) },
		podResourceRequest(pod, corev1.ResourceName(a.config.Rails.NICResource)))
}

// selectNICs keeps, of a pod's nics, those an explicit Devices list names
// (RailsConfig.Devices other than "", "all" and "netns"): the operator's
// restriction holds on pods' NICs as on a rails pod's. None left is an
// error.
func selectNICs(cfg RailsConfig, nics []railsNIC) ([]railsNIC, error) {
	switch cfg.Devices {
	case "", "all", "netns":
		return nics, nil
	}
	want := map[string]bool{}
	for _, d := range strings.Split(cfg.Devices, ",") {
		if d = strings.TrimSpace(d); d != "" {
			want[d] = true
		}
	}
	var out []railsNIC
	for _, n := range nics {
		if want[n.dev] {
			out = append(out, n)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("none of the pod's NICs (%s) is one of the configured devices (%s)", nicNames(nics), cfg.Devices)
	}
	return out, nil
}

func nicNames(nics []railsNIC) string {
	n := make([]string, len(nics))
	for i, x := range nics {
		n[i] = x.dev
	}
	return strings.Join(n, ",")
}

// fetchInPodNetns copies checkpointID from sources into localDir with
// nvstor-peer in pod's network namespace, on pod's NICs.
func (a *Agent) fetchInPodNetns(ctx context.Context, pod *corev1.Pod, checkpointID string, sources []string, timeout time.Duration) (*railsFetchResult, error) {
	if a.kubeClient == nil {
		// The copy is tied to its pod's life (stopWhenPodGone).
		return nil, fmt.Errorf("%w: the agent has no Kubernetes client", errRailsUnavailable)
	}
	// Each copy registers about 2 GiB in the agent's cgroup: a bounded
	// number at once, the rest go to the next tier.
	if n := a.railsNetnsFetches.Add(1); int(n) > a.config.Rails.podFetchMax() {
		a.railsNetnsFetches.Add(-1)
		return nil, fmt.Errorf("%w: this node runs %d copies over pods' NICs, its limit", errRailsUnavailable, n-1)
	}
	defer a.railsNetnsFetches.Add(-1)
	proc, nics, err := a.podNetnsNICs(ctx, pod)
	if err == nil {
		nics, err = selectNICs(a.config.Rails, nics)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: pod %s/%s: %w", errRailsUnavailable, pod.Namespace, pod.Name, err)
	}
	args := []string{"fetch"}
	for _, s := range sources {
		args = append(args, "--source", s)
	}
	// --wait-s: the sources reported listening just before; one that
	// cannot be reached in a minute will not be, and the next tier is
	// waiting.
	args = append(args, "--wait-s", strconv.Itoa(int(railsNetnsSourceWait/time.Second)), "--prefix", checkpointID, "--devices", nicNames(nics),
		"--dest", railsMountPath+"/"+checkpointID, "--connections", strconv.Itoa(a.config.Rails.connections()), "--json")
	fctx, fcancel := context.WithTimeout(ctx, timeout)
	defer fcancel()
	// The copy is the pod's: it ends with the pod.
	var gone atomic.Value
	go a.stopWhenPodGone(fctx, pod.Namespace, pod.Name, pod.UID, func(why string) { gone.Store(why); fcancel() })
	cmd, files, err := a.railsNetnsCommand(fctx, fctx, proc, args)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", errRailsUnavailable, err)
	}
	// The fetch's output is tool output: collected in a Capture, bounded,
	// and kept in the tool log when the fetch fails.
	c := toollog.NewCapture(64 << 10)
	cmd.Stdout = c.Out()
	cmd.Stderr = c.Err()
	a.log.WithFields(map[string]interface{}{"checkpoint_id": checkpointID, "pod": pod.Namespace + "/" + pod.Name,
		"devices": nicNames(nics), "sources": sources}).Info("rails: fetch started in the restoring pod's network namespace")
	done, err := startPinned(cmd)
	closeFiles(files)
	if err != nil {
		return nil, fmt.Errorf("%w: start nvstor-peer: %w", errRailsUnavailable, err)
	}
	werr := <-done
	if why, ok := gone.Load().(string); ok {
		return nil, fmt.Errorf("%w: stopped the copy: %s", errRailsUnavailable, why)
	}
	exit := 0
	var ee *exec.ExitError
	if errors.As(werr, &ee) {
		exit = ee.ExitCode()
	} else if werr != nil {
		exit = -1
	}
	reason := ""
	if fctx.Err() != nil {
		reason = "timed out after " + timeout.String()
	}
	res, perr := parseFetchOutput(ctx, exit, c.Stdout(), reason)
	if perr != nil {
		perr = &logFileError{err: perr, ref: toollog.Write(ctx, "nvstor-peer-fetch", c)}
	}
	return res, perr
}

func lastLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.LastIndexByte(s, '\n'); i >= 0 {
		return s[i+1:]
	}
	return s
}

// limitedBuffer keeps the last max bytes written to it: a process's last
// lines (its final error) are what its caller reports.
type limitedBuffer struct {
	buf *bytes.Buffer
	max int
}

func (l *limitedBuffer) Write(p []byte) (int, error) {
	n := len(p)
	if len(p) > l.max {
		p = p[len(p)-l.max:]
	}
	l.buf.Write(p)
	if over := l.buf.Len() - l.max; over > 0 {
		l.buf.Next(over)
	}
	return n, nil
}

// ── Source side ─────────────────────────────────────────────────────────

// railsPodServe is a nvstor-peer server this agent runs in a pod's
// network namespace for one checkpoint.
type railsPodServe struct {
	pod      types.UID
	ns, name string
	slot     int
	addr     string
	until    time.Time
	size     int64
	// starting is set on a placeholder while its server starts; closed
	// once it is settled.
	starting chan struct{}
	// stopping is set, under railsPodServes.mu, once the server is being
	// stopped (its time passed, its pod went, its pod's namespace left the
	// checkpoint's scope): it is neither renewed nor handed out again, and
	// keeps its slot until its process has exited.
	stopping bool
	cmd      *exec.Cmd
	done     chan struct{}
}

// railsPodServes are the servers this agent runs, by checkpoint id.
type railsPodServes struct {
	mu sync.Mutex
	m  map[string]*railsPodServe
}

// railsPodServeSlotsPerRail is a pod server's registered slots per rail
// (nvstor-peer --slots, 16 MiB each): 512 MiB a rail, 2 GiB on 4 rails,
// half nvstor-peer's default; the server runs in the agent's cgroup.
const railsPodServeSlotsPerRail = 32

// railsPodServeSlots is how many checkpoints one pod serves at once; each
// takes its own ports: railsPodServeRails of them from Port +
// railsPodServeRails·slot (nvstor-peer serves rail k on port + k).
const railsPodServeSlots = 4

// railsPodServeRails is the most rails one pod server serves on (a GB300
// node's 4 VFs, one per GPU), so a slot's ports never reach the next
// slot's. A pod holding more serves on its first railsPodServeRails.
const railsPodServeRails = 4

// podServeRequest is the body of POST /v1/rails/pod-serve/{id}.
type podServeRequest struct {
	Until time.Time `json:"until"`
}

// podServeResponse names the server: the pod's rail address and port.
type podServeResponse struct {
	Address string `json:"address"`
}

// railsPodServeHandler serves a checkpoint of this node from the network
// namespace of a pod here that holds NICs and is of the checkpoint's
// tenant scope, until the time asked (at most the rails pod's limit).
func (a *Agent) railsPodServeHandler(w http.ResponseWriter, r *http.Request) {
	id := mux.Vars(r)["id"]
	var req podServeRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 4096)).Decode(&req); err != nil || id == "" {
		fail(w, http.StatusBadRequest, codeRequestInvalid, report.Msg("checkpoint id and until required"))
		return
	}
	if !a.config.Rails.podNICs() {
		fail(w, http.StatusNotFound, codeNotFound, report.Msg("rails over pod NICs is off"))
		return
	}
	// pathVarGuard checks it on the agent's router; checked here too, as
	// the id becomes a path under the checkpoint directory.
	if err := validPathSegment("id", id); err != nil {
		failErr(w, http.StatusBadRequest, err, codeRequestInvalid)
		return
	}
	addr, err := a.podServe(r.Context(), id, req.Until)
	if err != nil {
		a.log.WithError(err).WithField("checkpoint_id", id).Info("rails: cannot serve the checkpoint from a pod's NICs")
		failErr(w, http.StatusConflict, err, codeConflict)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(podServeResponse{Address: addr})
}

// podServe starts, or extends, a server of checkpoint id in a pod of its
// scope on this node, and returns its address. The lock is held only to
// read and change the table: a server's start (up to a minute) holds no
// other request up; a second request for the same checkpoint waits for it.
// Every request checks the scope afresh, the renewal of a running server
// included: a server whose pod's namespace no longer holds the
// checkpoint's scope is stopped, not renewed. The scope of the pod a
// server is started in is read again just before the start.
//
// A claim (until) that has already passed is refused: its fetcher has
// given up on it.
func (a *Agent) podServe(ctx context.Context, id string, until time.Time) (string, error) {
	if a.kubeClient == nil {
		return "", errors.New("rails over pod NICs: the agent has no Kubernetes client")
	}
	if !until.After(time.Now()) {
		return "", fmt.Errorf("checkpoint %s: the claim ended at %s", id, until.UTC().Format(time.RFC3339))
	}
	s := &a.railsPodServes
	if !localCheckpointComplete(a.config.CheckpointDir, id) {
		return "", fmt.Errorf("checkpoint %s is not complete on this node", id)
	}
	scopeOf, err := a.checkpointScope(ctx, id)
	if err != nil {
		return "", err
	}
	if addr, ok, err := a.reusePodServe(ctx, id, until, scopeOf); ok || err != nil {
		return addr, err
	}
	// At most what a fetch of it may take, from now: a fetcher cannot keep
	// a server in a tenant's pod longer than its copy needs.
	size, err := dirSize(filepath.Join(a.config.CheckpointDir, id))
	if err != nil {
		return "", err
	}
	if limit := podServeLimit(time.Now(), size); until.After(limit) {
		until = limit
	}
	// The list is a filter: read once per namespace. The pod a server
	// starts in is checked again, afresh, before the start (startPodServe).
	pods, err := a.railsServeCandidates(ctx, memoScope(scopeOf))
	if err != nil {
		return "", err
	}
	for _, p := range pods {
		var ph *railsPodServe
		// Another request is starting a server of id, or one is being
		// stopped: wait for it, use it if it runs, else claim a slot again.
		for try := 0; ; try++ {
			ph, err = s.reserve(id, p.UID, a.config.Rails.podServeMax())
			if !errors.Is(err, errServeBusy) {
				break
			}
			if addr, ok, err := a.reusePodServe(ctx, id, until, scopeOf); ok || err != nil {
				return addr, err
			}
			if try == 2 {
				return "", fmt.Errorf("checkpoint %s: the server another request started did not come up", id)
			}
		}
		if err != nil {
			return "", err
		}
		if ph == nil {
			continue // this pod serves as many checkpoints as it may
		}
		srv, err := a.startPodServe(ctx, p, id, ph.slot, until, size, scopeOf)
		s.settle(id, ph, srv)
		if err != nil && ctx.Err() != nil {
			return "", err // the request has ended: no other pod is tried
		}
		if err != nil {
			a.log.WithError(err).WithFields(map[string]interface{}{"pod": p.Namespace + "/" + p.Name, "checkpoint_id": id}).
				Info("rails: cannot serve from this pod's NICs; trying the next")
			continue
		}
		go a.reapPodServe(id, srv)
		return srv.addr, nil
	}
	return "", fmt.Errorf("no running pod on this node holds %s in the checkpoint's tenant scope with a slot free", a.config.Rails.NICResource)
}

// reusePodServe returns the address of a running server of id, after
// checking its pod's namespace against the checkpoint's scope (scopeOf,
// read after any wait for the server, never a decision from before it)
// and extending its time to until (capped). A server whose pod's namespace
// is no longer of the scope is stopped; a scope that cannot be read
// refuses the request and leaves the server as it is. A server whose time
// has passed is stopped, not renewed: a new one is started.
func (a *Agent) reusePodServe(ctx context.Context, id string, until time.Time, scopeOf func(ns string) (string, error)) (string, bool, error) {
	s := &a.railsPodServes
	for {
		cur, err := s.current(ctx, id)
		if cur == nil || err != nil {
			return "", false, err
		}
		why, err := scopeOf(cur.ns)
		if err != nil {
			return "", false, fmt.Errorf("checkpoint %s: the scope of namespace %s: %w", id, cur.ns, err)
		}
		if why != "" {
			a.stopPodServe(id, cur, "its pod's namespace left the checkpoint's scope: "+why)
			continue
		}
		addr, ok, expired := s.renew(id, cur, until)
		if ok {
			return addr, true, nil
		}
		if expired {
			a.stopPodServe(id, cur, "its time passed")
		}
	}
}

// current returns the server of id that runs and is not being stopped,
// after waiting for one being started or stopped; nil when there is none.
func (s *railsPodServes) current(ctx context.Context, id string) (*railsPodServe, error) {
	for {
		s.mu.Lock()
		if s.m == nil {
			s.m = map[string]*railsPodServe{}
		}
		cur, ok := s.m[id]
		if !ok {
			s.mu.Unlock()
			return nil, nil
		}
		wait := cur.starting
		if wait == nil {
			if !cur.running() {
				delete(s.m, id) // its process has exited
				s.mu.Unlock()
				return nil, nil
			}
			if cur.stopping {
				wait = cur.done
			}
		}
		s.mu.Unlock()
		if wait == nil {
			return cur, nil
		}
		select {
		case <-wait:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

// renew extends srv's time to until, capped at what a fetch of its
// checkpoint may take from now, and returns its address; false when srv is
// no longer id's running server or is being stopped. A server whose time
// has passed is not renewed, even before the reaper has seen it (expired:
// the caller stops it): the clock is read once the lock is held, so the
// expiry is decided under the same lock as the renewal, as in expire, and
// a wait for the lock cannot carry a server past its time.
func (s *railsPodServes) renew(id string, srv *railsPodServe, until time.Time) (addr string, ok, expired bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now()
	if s.m[id] != srv || srv.stopping || !srv.running() {
		return "", false, false
	}
	if now.After(srv.until) {
		return "", false, true
	}
	if limit := podServeLimit(now, srv.size); until.After(limit) {
		until = limit
	}
	if until.After(srv.until) {
		srv.until = until
	}
	return srv.addr, true, false
}

// reserve claims a slot of pod for a server of id being started: the
// placeholder keeps the slot and makes other requests for id wait. Nil
// when pod has no slot free. errServeBusy when id has a server, running,
// starting or being stopped (reusePodServe decides about it); an error
// when the node runs as many servers as it may.
func (s *railsPodServes) reserve(id string, pod types.UID, maxServes int) (*railsPodServe, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.m == nil {
		s.m = map[string]*railsPodServe{}
	}
	if cur, ok := s.m[id]; ok {
		if cur.running() {
			return nil, errServeBusy
		}
		delete(s.m, id)
	}
	active := 0
	for _, v := range s.m {
		if v.running() {
			active++
		}
	}
	if active >= maxServes {
		return nil, fmt.Errorf("this node serves %d checkpoints from pods' NICs, its limit", active)
	}
	slot := s.freeSlot(pod)
	if slot < 0 {
		return nil, nil
	}
	ph := &railsPodServe{pod: pod, slot: slot, starting: make(chan struct{}), done: make(chan struct{})}
	s.m[id] = ph
	return ph, nil
}

// errServeBusy: the checkpoint has a server that runs, is being started or
// is being stopped.
var errServeBusy = report.Sentinel(report.NewCode("SERVE_BUSY"), report.Msg("the checkpoint has a server running, starting or stopping"))

// settle replaces placeholder ph of id with srv (nil: the start failed)
// and wakes the requests waiting for it. srv is complete (its size
// included) before it is published.
func (s *railsPodServes) settle(id string, ph, srv *railsPodServe) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.m[id] == ph {
		if srv != nil {
			s.m[id] = srv
		} else {
			delete(s.m, id)
		}
	}
	close(ph.starting)
}

// running reports a server that runs or is being started.
func (v *railsPodServe) running() bool {
	if v.starting != nil {
		return true
	}
	select {
	case <-v.done:
		return false
	default:
		return true
	}
}

func (s *railsPodServes) freeSlot(pod types.UID) int {
	used := map[int]bool{}
	for _, v := range s.m {
		if !v.running() {
			continue
		}
		if v.pod == pod {
			used[v.slot] = true
		}
	}
	for i := range railsPodServeSlots {
		if !used[i] {
			return i
		}
	}
	return -1
}

// checkpointScope returns a check of a namespace's tenant scope against
// the capture record of checkpoint id: "" when the namespace may hold it.
func (a *Agent) checkpointScope(ctx context.Context, id string) (func(ns string) (string, error), error) {
	c := a.criuRestorer()
	hash, err := c.checkpointHash(ctx, id)
	if err != nil || hash == "" {
		return nil, fmt.Errorf("checkpoint %s: no content hash to find its capture record (%v)", id, err)
	}
	man, found, err := c.captureRecord(ctx, hash)
	if err != nil || !found {
		return nil, fmt.Errorf("checkpoint %s: no capture record (%v)", id, err)
	}
	if got := webhook.CRIUCheckpointID(man); got != id {
		return nil, fmt.Errorf("the capture record of checkpoint %s names %q", id, got)
	}
	// Only the tenant scope matters here, not CRIUScopeMismatch: that is
	// the guard of a lone pod restoring from the checkpoint, and it refuses
	// every rank of an instance (group) capture, which would leave no pod
	// to serve a group capture's checkpoints from.
	captured := man.SourcePodMeta[checkpointstore.CRIUScopeMetaKey]
	if captured == "" {
		return nil, fmt.Errorf("checkpoint %s: the capture records no tenant scope", id)
	}
	// The namespace is read afresh on every call, not from
	// criuGroupScope's cache: a namespace deleted and created again for
	// another function version within the cache's life would pass on its
	// old scope. memoScope reads once per namespace where a decision is
	// only a filter.
	return func(ns string) (string, error) {
		scope, err := a.criuGroupScopeFresh(ctx, ns)
		if err != nil {
			return "", err
		}
		if scope != captured {
			return "the capture belongs to another tenant scope", nil
		}
		return "", nil
	}, nil
}

// memoScope is scopeOf answered once per namespace: for a pass over many
// pods (railsServeCandidates), not for the decision to start or renew a
// server. Not safe for concurrent use.
func memoScope(scopeOf func(ns string) (string, error)) func(ns string) (string, error) {
	type answer struct {
		why string
		err error
	}
	read := map[string]answer{}
	return func(ns string) (string, error) {
		r, ok := read[ns]
		if !ok {
			r.why, r.err = scopeOf(ns)
			read[ns] = r
		}
		return r.why, r.err
	}
}

// podConditionReady reports a pod whose PodReady condition is True: for a
// restore placeholder, only once its restore is done (the restored
// condition gates its readiness).
func podConditionReady(p *corev1.Pod) bool {
	for _, c := range p.Status.Conditions {
		if c.Type == corev1.PodReady {
			return c.Status == corev1.ConditionTrue
		}
	}
	return false
}

// podRestoring reports a restore placeholder (a lone restore's or a
// group's, the webhook's annotations) that is not Ready and was not
// started cold: its restore is under way, or done but held behind its
// group's network lock until every member is restored. Its network
// namespace serves no copy, and waiting for it can need the very copy
// being waited on.
func podRestoring(p *corev1.Pod) bool {
	placeholder := p.Annotations[webhook.CRIURestoreAnnotation] != "" || p.Annotations[webhook.CRIUGroupAnnotation] != ""
	return placeholder && !coldStarted(p) && !podConditionReady(p)
}

// railsServeCandidates are the pods on this node whose network namespace
// may serve a checkpoint: bound here and not ended or being deleted, not
// on the host network, holding NICResource, of the checkpoint's tenant
// scope, and Ready (PodReady True) and not a restore placeholder still
// restoring (podRestoring). A pod still starting, or a placeholder under
// restore, is never entered: a group placeholder holds its network
// namespace locked until every member of its group is restored, and the
// restore may need this very copy. The namespace is entered through any
// running container (railsPodProc, which waits railsNetnsWait for one).
func (a *Agent) railsServeCandidates(ctx context.Context, scopeOf func(ns string) (string, error)) ([]*corev1.Pod, error) {
	if a.kubeClient == nil {
		return nil, errors.New("rails over pod NICs: the agent has no Kubernetes client")
	}
	list, err := a.kubeClient.CoreV1().Pods("").List(ctx, metav1.ListOptions{FieldSelector: "spec.nodeName=" + a.config.NodeName})
	if err != nil {
		return nil, err
	}
	res := corev1.ResourceName(a.config.Rails.NICResource)
	var out []*corev1.Pod
	for i := range list.Items {
		p := &list.Items[i]
		if p.Spec.NodeName != a.config.NodeName || podEnded(p) || p.DeletionTimestamp != nil ||
			p.Spec.HostNetwork || podResourceRequest(p, res) < 1 || p.Namespace == a.config.Rails.Namespace ||
			!podConditionReady(p) || podRestoring(p) {
			continue
		}
		why, err := scopeOf(p.Namespace)
		if err != nil || why != "" {
			continue
		}
		out = append(out, p)
	}
	slices.SortFunc(out, func(x, y *corev1.Pod) int {
		xr, yr := x.Status.Phase == corev1.PodRunning, y.Status.Phase == corev1.PodRunning
		if xr != yr {
			if xr {
				return -1
			}
			return 1
		}
		return strings.Compare(x.Namespace+"/"+x.Name, y.Namespace+"/"+y.Name)
	})
	return out, nil
}

// startPodServe starts nvstor-peer serve of checkpoint id (size bytes) in
// pod's network namespace: that directory only, on the pod's first rail
// address, on the ports of slot, and waits for it to listen. Just before
// the start, pod's namespace is checked against the checkpoint's scope
// again (scopeOf, read afresh): the wait for its NICs, and for earlier
// candidates', may have outlasted the scope the candidate list was built
// on; an unreadable scope refuses the start. The request's end (ctx) or
// its claim's (until) stops the start, and a server already started is
// killed and waited for: no server is left for a fetcher that has gone.
func (a *Agent) startPodServe(ctx context.Context, pod *corev1.Pod, id string, slot int, until time.Time, size int64,
	scopeOf func(ns string) (string, error)) (*railsPodServe, error) {
	cfg := a.config.Rails
	proc, nics, err := railsPodNetnsNICs(a, ctx, pod)
	if err == nil {
		nics, err = selectNICs(cfg, nics)
	}
	if err != nil {
		return nil, err
	}
	nics = nics[:min(len(nics), railsPodServeRails)]
	if err := podServeMayLaunch(ctx, pod.Namespace, until, scopeOf); err != nil {
		return nil, err
	}
	port := railsPodServePort(cfg, slot)
	ready := railsServeReadyFile(cfg, id)
	_ = os.Remove(ready)
	// The marker is only read here; left behind, one per checkpoint served
	// would fill the small rails-tools volume.
	defer func() { _ = os.Remove(ready) }()
	args := railsPodServeArgs(cfg, id, nics, port, ready)
	// The preparation ends with the request; the server's life does not:
	// it outlives the request.
	cmd, files, err := a.railsNetnsCommand(ctx, context.WithoutCancel(ctx), proc, args)
	if err != nil {
		return nil, err
	}
	// The preparation may have outlasted the request or the claim.
	if err := podServeMayStart(ctx, until, time.Now()); err != nil {
		closeFiles(files)
		return nil, err
	}
	var stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = io.Discard, &limitedBuffer{buf: &stderr, max: 64 << 10}
	waited, err := startPinned(cmd)
	closeFiles(files)
	if err != nil {
		return nil, err
	}
	srv := &railsPodServe{pod: pod.UID, ns: pod.Namespace, name: pod.Name, slot: slot, until: until, size: size, cmd: cmd, done: make(chan struct{}),
		addr: net.JoinHostPort(nics[0].addr.String(), strconv.Itoa(port))}
	go func() { <-waited; close(srv.done) }()
	if err := waitPodServeListening(ctx, srv, ready, &stderr); err != nil {
		return nil, err
	}
	a.log.WithFields(map[string]interface{}{"pod": pod.Namespace + "/" + pod.Name, "checkpoint_id": id,
		"address": srv.addr, "devices": nicNames(nics), "until": until.UTC().Format(time.RFC3339)}).
		Info("rails: serving a checkpoint from a pod's network namespace")
	return srv, nil
}

// railsPodNetnsNICs is (*Agent).podNetnsNICs; a variable for tests.
var railsPodNetnsNICs = (*Agent).podNetnsNICs

// waitPodServeListening waits for srv's process to write ready, for up to
// railsNetnsServeReady. It ends, killing the process and waiting for it,
// when the request ends (ctx) or srv's claim (srv.until) passes, listening
// or not: a server is not kept for a fetcher that has gone, nor past its
// claim. stderr is the process's, read for its reason if it exits.
func waitPodServeListening(ctx context.Context, srv *railsPodServe, ready string, stderr *bytes.Buffer) error {
	stop := func(err error) error {
		_ = srv.cmd.Process.Kill()
		<-srv.done
		return err
	}
	deadline := time.Now().Add(railsNetnsServeReady)
	for {
		if err := podServeMayStart(ctx, srv.until, time.Now()); err != nil {
			return stop(fmt.Errorf("while nvstor-peer serve started: %w", err))
		}
		if _, err := os.Stat(ready); err == nil {
			return nil
		}
		poll := 250 * time.Millisecond
		if left := time.Until(srv.until); left < poll {
			poll = max(left, time.Millisecond)
		}
		select {
		case <-srv.done:
			// Read after the exit: Wait has copied all of stderr.
			return serveExitError(ctx, srv.cmd, stderr.String())
		case <-ctx.Done():
		case <-time.After(poll):
		}
		if time.Now().After(deadline) {
			return stop(fmt.Errorf("nvstor-peer serve not listening after %s", railsNetnsServeReady))
		}
	}
}

// serveExitError is the error of a nvstor-peer serve that exited before
// listening: its exit status, and its stderr kept in the tool log.
func serveExitError(ctx context.Context, cmd *exec.Cmd, stderr string) error {
	exit := -1
	if cmd.ProcessState != nil {
		exit = cmd.ProcessState.ExitCode()
	}
	e := report.New(codeRailsServeExited, report.Msg("nvstor-peer serve exited before listening"), report.KV("exit", report.Int(exit)))
	if strings.TrimSpace(stderr) == "" {
		return report.New(codeRailsServeExited, report.Msg("nvstor-peer serve exited before listening, nothing on stderr"), report.KV("exit", report.Int(exit)))
	}
	return e.WithRefs(toollog.WriteBytes(ctx, "nvstor-peer-serve", []byte(stderr)))
}

// podServeMayStart: a server may be started, or published once listening,
// only while its request (ctx) is live and its claim (until) has not
// passed at now.
func podServeMayStart(ctx context.Context, until, now time.Time) error {
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("the request ended: %w", err)
	}
	if !until.After(now) {
		return fmt.Errorf("the claim ended at %s", until.UTC().Format(time.RFC3339))
	}
	return nil
}

// podServeMayLaunch is the check just before a server is started in a pod
// of namespace ns: the request live, its claim not passed, and ns of the
// checkpoint's scope, read now (scopeOf); an unreadable scope refuses.
func podServeMayLaunch(ctx context.Context, ns string, until time.Time, scopeOf func(ns string) (string, error)) error {
	if err := podServeMayStart(ctx, until, time.Now()); err != nil {
		return err
	}
	why, err := scopeOf(ns)
	if err != nil {
		return fmt.Errorf("the scope of namespace %s: %w", ns, err)
	}
	if why != "" {
		return fmt.Errorf("namespace %s: %s", ns, why)
	}
	return nil
}

// railsPodServePort is the first port of slot: its rails take the next
// railsPodServeRails.
func railsPodServePort(cfg RailsConfig, slot int) int {
	return cfg.port() + railsPodServeRails*slot
}

// railsServeReadyFile is the file nvstor-peer serve of checkpoint id
// writes in the rails-tools directory once it listens.
func railsServeReadyFile(cfg RailsConfig, id string) string {
	return filepath.Join(cfg.ToolsDir, "serve-"+id+".ready")
}

// railsPodServeArgs serves checkpoint id's directory only, as the
// directory id (so a fetch names it with --prefix as from a rails pod), on
// the pod's first rail address, from the exact devices of the pod.
func railsPodServeArgs(cfg RailsConfig, id string, nics []railsNIC, port int, ready string) []string {
	return []string{"serve", "--root", railsMountPath + "/" + id, "--export-as", id,
		"--listen", nics[0].addr.String(), "--port", strconv.Itoa(port), "--devices", nicNames(nics),
		"--max-fetchers", strconv.Itoa(cfg.serveMaxFetchers()), "--slots", strconv.Itoa(railsPodServeSlotsPerRail), "--ready-file", ready}
}

// reapPodServe stops srv once its time has passed or its pod is gone.
func (a *Agent) reapPodServe(id string, srv *railsPodServe) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	gone := make(chan string, 1)
	go a.stopWhenPodGone(ctx, srv.ns, srv.name, srv.pod, func(why string) { gone <- why })
	t := time.NewTicker(time.Second)
	defer t.Stop()
	for {
		select {
		case <-srv.done:
			a.dropPodServe(id, srv)
			return
		case why := <-gone:
			a.stopPodServe(id, srv, why)
			return
		case <-t.C:
		}
		// The expiry and the stop are decided together, under the lock: a
		// request renewing srv either does so before (and it is not over)
		// or finds it stopping.
		if a.railsPodServes.expire(srv, time.Now()) {
			a.killPodServe(id, srv, "its time passed")
			return
		}
	}
}

// expire marks srv stopping when its time has passed at now; true when it
// did (the caller stops the process).
func (s *railsPodServes) expire(srv *railsPodServe, now time.Time) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if srv.stopping || !now.After(srv.until) {
		return false
	}
	srv.stopping = true
	return true
}

// stopPodServe marks srv stopping and stops it, unless it is already being
// stopped.
func (a *Agent) stopPodServe(id string, srv *railsPodServe, why string) {
	a.railsPodServes.mu.Lock()
	first := !srv.stopping
	srv.stopping = true
	a.railsPodServes.mu.Unlock()
	if first {
		a.killPodServe(id, srv, why)
	}
}

// killPodServe ends srv's process (marked stopping), waits for it, and
// frees its entry and slot.
func (a *Agent) killPodServe(id string, srv *railsPodServe, why string) {
	_ = srv.cmd.Process.Kill()
	<-srv.done
	a.dropPodServe(id, srv)
	a.log.WithFields(map[string]interface{}{"checkpoint_id": id, "pod": srv.ns + "/" + srv.name, "why": why}).
		Info("rails: stopped serving a checkpoint from a pod's network namespace")
}

func (a *Agent) dropPodServe(id string, srv *railsPodServe) {
	a.railsPodServes.mu.Lock()
	defer a.railsPodServes.mu.Unlock()
	if a.railsPodServes.m[id] == srv {
		delete(a.railsPodServes.m, id)
	}
}

// requestPodServe asks the agent at base to serve checkpoint id from a pod
// of its node until until; it returns the server's address.
func requestPodServe(ctx context.Context, client *http.Client, base, id string, until time.Time) (addr string, err error) {
	ctx, span := tracing.Tracer().Start(ctx, "rails.pod_serve", trace.WithSpanKind(trace.SpanKindClient),
		trace.WithAttributes(attribute.String("checkpoint_id", id)))
	defer func() {
		if err != nil {
			spanFailed(span, report.Join(report.Msg("ask a source agent for a pod-NIC server"), report.SafeOf(err, codeInternal)))
		}
		span.End()
	}()
	body, _ := json.Marshal(podServeRequest{Until: until})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/rails/pod-serve/"+url.PathEscape(id), bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	otel.GetTextMapPropagator().Inject(ctx, propagation.HeaderCarrier(req.Header))
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer func() { _ = resp.Body.Close() }()
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
	if resp.StatusCode != http.StatusOK {
		return "", peerBodyFailure(ctx, "pod-serve", resp.StatusCode, b)
	}
	var out podServeResponse
	if err := json.Unmarshal(b, &out); err != nil || out.Address == "" {
		return "", report.New(codePeerFailed, report.Msg("no server address in the reply")).WithRefs(toollog.WriteBytes(ctx, "pod-serve", b))
	}
	if _, _, err := net.SplitHostPort(out.Address); err != nil {
		return "", fmt.Errorf("server address %q: %w", out.Address, err)
	}
	return out.Address, nil
}

// podServeLimit is the latest a server of a size-byte checkpoint started
// at now may run: its start, the fetcher's wait for its pod's NICs, the
// fetch's own budget (railsFetchTimeout) and the claim slack.
func podServeLimit(now time.Time, size int64) time.Time {
	return now.Add(railsNetnsServeReady + railsNetnsWait + railsFetchTimeout(size) + railsServeClaimSlack)
}

// dirSize is the bytes of the regular files under dir.
func dirSize(dir string) (int64, error) {
	var n int64
	err := filepath.WalkDir(dir, func(_ string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.Type().IsRegular() {
			fi, err := d.Info()
			if err != nil {
				return err
			}
			n += fi.Size()
		}
		return nil
	})
	return n, err
}

func (c RailsConfig) podServeMax() int {
	if c.PodServeMax > 0 {
		return c.PodServeMax
	}
	return railsDefaultPodServeMax
}

func (c RailsConfig) podFetchMax() int {
	if c.PodFetchMax > 0 {
		return c.PodFetchMax
	}
	return railsDefaultPodFetchMax
}

// The defaults of the servers and copies one node runs over pods' NICs at
// once: each takes about 2 GiB of registered memory in the agent's cgroup
// (docs/design/RAILS-FETCH-CONCURRENCY.md, 2.3).
const (
	railsDefaultPodServeMax = 2
	railsDefaultPodFetchMax = 2
)
