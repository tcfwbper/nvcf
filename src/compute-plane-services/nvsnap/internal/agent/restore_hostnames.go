// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Names follow the new pod, as addresses do (instance_nat.go). The pods of a
// multi-pod engine reach each other by DNS name: a Grove gang's workers join
// their leader at <leader>.<headless service>.<namespace>.svc.<domain>
// (vLLM's --data-parallel-address, torch's init address), and keep that name
// in memory. Restored into another instance, the name still names the
// captured instance: a reconnect would reach nothing, or the captured
// instance while it runs. So the capture records each pod's own names, which
// kubelet writes into the pod's /etc/hosts beside its address, and the group
// restore writes them into every restored pod's /etc/hosts with the new
// pod's address, before the processes resume. glibc reads /etc/hosts before
// DNS, so a lookup of a captured name reaches the pod that now holds it.
//
// kubelet rewrites a pod's /etc/hosts from the pod spec each time one of
// its containers starts (ensureHostsFile), a sidecar's restart among them,
// and the restore's lines go with it while the restored engine runs on. So
// the agent keeps them (hostAliasKeeper): it puts them back whenever they
// are gone, for as long as the placeholder runs, and an agent that starts
// again takes up the keeping from its record.
//
// The restore's lines are one marked block; nothing else in the file is
// the restore's, so nothing else is ever written (withHostAliases): kubelet's
// lines, a hostAliases entry and a sidecar's later addition stay byte for
// byte. A captured name the destination's own lines give another address
// fails the restore (hostNameCollision): no place in the file makes the
// restored peer the only answer in both glibc and Go, and a block without
// that name would leave it resolving elsewhere. Nothing is written; the
// error names the colliding names, and the pod falls back (cachedir or a
// cold start).

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/netip"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/sirupsen/logrus"
	"golang.org/x/sys/unix"
)

// hostNamesProcBase is the /proc the capture and the restore read the
// workload's /etc/hosts under (a variable for tests).
var hostNamesProcBase = hostProcBase

// maxHostsBytes bounds a read of the workload's /etc/hosts. kubelet's file
// for a pod is a few hundred bytes, a host's a few KiB; the workload can
// write the file (kubelet mounts it writable), so one past this is
// refused, not read into the agent's memory.
const maxHostsBytes = 1 << 20

const (
	hostsBlockBegin = "# nvsnap restore: names of the captured instance (begin)"
	hostsBlockEnd   = "# nvsnap restore: names of the captured instance (end)"
)

// podHostNames returns the names kubelet's /etc/hosts gives ip (the pod's
// own line: "<ip> <hostname>.<subdomain>.<namespace>.svc.<domain>
// <hostname>"), in file order, without duplicates. A pod with no line for
// its address has none.
func podHostNames(hosts []byte, ip string) []string {
	want := net.ParseIP(ip)
	if want == nil {
		return nil
	}
	var names []string
	seen := map[string]bool{}
	sc := hostsScanner(hosts)
	for sc.Scan() {
		line := sc.Text()
		if i := strings.IndexByte(line, '#'); i >= 0 {
			line = line[:i]
		}
		f := strings.Fields(line)
		if len(f) < 2 || !net.ParseIP(f[0]).Equal(want) {
			continue
		}
		for _, n := range f[1:] {
			if !seen[n] {
				seen[n] = true
				names = append(names, n)
			}
		}
	}
	if sc.Err() != nil {
		// Not every line was read: the names found may not be all of them.
		return nil
	}
	return names
}

// hostsScanner scans the lines of hosts, a file of at most maxHostsBytes:
// no line of it is longer than the scanner's buffer.
func hostsScanner(hosts []byte) *bufio.Scanner {
	sc := bufio.NewScanner(bytes.NewReader(hosts))
	sc.Buffer(make([]byte, 0, 4096), maxHostsBytes+1)
	return sc
}

// readHostsFile reads the /etc/hosts of process pid (a regular file of at
// most maxHostsBytes), confined to the process's root.
func readHostsFile(procBase string, pid int) ([]byte, error) {
	d, err := openWorkloadDir(procBase, pid, "/etc")
	if err != nil {
		return nil, err
	}
	defer func() { _ = d.Close() }()
	return d.readFile("hosts", maxHostsBytes)
}

// errPlaceholderGone is a placeholder process that is not running any
// more (its pid free, or another process's): nothing of it is written.
var errPlaceholderGone = errors.New("the placeholder process is gone")

// procLookupErr is err from looking up where under a process's /proc
// directory: errPlaceholderGone when the process is gone (ENOENT, ESRCH),
// else the error as it is (no permission, no free descriptor: the process
// may well run, and nothing is known of it). Only for a lookup whose
// ENOENT is the whole thread group gone (/proc/<pid> itself, its stat):
// a leader-only entry such as root is ENOENT while other threads run
// (openRootThroughLiveTask).
func procLookupErr(where string, err error) error {
	if errors.Is(err, fs.ErrNotExist) || errors.Is(err, unix.ESRCH) {
		return fmt.Errorf("%s: %w: %w", where, errPlaceholderGone, err)
	}
	return fmt.Errorf("%s: %w", where, err)
}

// openPlaceholderEtc opens the /etc of placeholder process pid, proven to
// be the process that started at start (0: whichever runs now), and
// returns that start. The proof and every later access go through one
// handle on /proc/<pid> opened first: the kernel binds it to that process,
// so once its start time matches, the root opened through it is that
// process's, and a pid taken by another process later cannot redirect a
// read or a write (lookups through the handle of an ended process fail).
// A process that cannot be proven to be the placeholder is
// errPlaceholderGone: nothing is written.
//
// The process is gone only on proof that its whole thread group is
// (placeholderRuns), never on a sign of its leader thread alone. A leader
// that exited (pthread_exit) while other threads serve is a zombie whose
// /proc/<pid>/root is ENOENT (the kernel dropped the leader's fs), yet the
// process runs: its root is reached through a live thread instead
// (openRootThroughLiveTask).
func openPlaceholderEtc(procBase string, pid int, start uint64) (*confinedDir, uint64, error) {
	procDir := path.Join(procBase, strconv.Itoa(pid))
	pd, err := os.Open(procDir)
	if err != nil {
		return nil, 0, procLookupErr(procDir, err)
	}
	defer func() { _ = pd.Close() }()
	pfd := int(pd.Fd())
	st, err := placeholderRuns(pfd, procDir, start)
	if err != nil {
		return nil, 0, err
	}
	top, err := openProcessRoot(pfd, procDir, pid, st.start)
	if err != nil {
		return nil, 0, err
	}
	defer func() { _ = top.Close() }()
	etc, err := top.OpenRoot("etc")
	if err != nil {
		return nil, 0, err
	}
	return &confinedDir{root: etc, host: procDir + "/root/etc"}, st.start, nil
}

// openProcessRoot opens the root of process pid, whose /proc directory is
// pfd (procDir in messages), for the capture and the restore alike: every
// access to a workload's files goes through it (openWorkloadDir,
// openPlaceholderEtc). It is the leader's root while the leader runs, else
// a live thread's (openRootThroughLiveTask): a process whose main thread
// exited while other threads serve runs, and its root is theirs. start is
// the process's start time when the caller proved it (0: any). Only a
// process no thread of which can be read is refused.
func openProcessRoot(pfd int, procDir string, pid int, start uint64) (*os.Root, error) {
	rfd, err := unix.Openat(pfd, "root", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if errors.Is(err, unix.ENOENT) || errors.Is(err, unix.ESRCH) {
		// The leader's root, not the process's: its leader may have
		// exited while other threads run.
		rfd, err = openRootThroughLiveTask(pfd, procDir, pid, start)
		if err != nil {
			return nil, err
		}
	} else if err != nil {
		return nil, procLookupErr(procDir+"/root", err)
	}
	defer func() { _ = unix.Close(rfd) }()
	// os.Root takes a path: the agent's own fd of that root names it.
	return os.OpenRoot(fmt.Sprintf("/proc/self/fd/%d", rfd))
}

// placeholderRuns reads the stat of the process whose /proc directory is
// pfd and proves it is the process that started at start (0: any) and that
// it runs: errPlaceholderGone when its pid is free (the handle's lookups
// fail with ENOENT or ESRCH), it started at another time (another process),
// or it is a zombie with no thread left (field 20 counts a zombie leader
// as long as any thread of its group runs).
func placeholderRuns(pfd int, procDir string, start uint64) (procStat, error) {
	sfd, err := unix.Openat(pfd, "stat", unix.O_RDONLY|unix.O_CLOEXEC|unix.O_NOFOLLOW, 0)
	if err != nil {
		return procStat{}, procLookupErr(procDir+"/stat", err)
	}
	sf := os.NewFile(uintptr(sfd), procDir+"/stat")
	b, err := io.ReadAll(io.LimitReader(sf, 4096))
	_ = sf.Close()
	if err != nil {
		return procStat{}, procLookupErr(procDir+"/stat", err)
	}
	st, err := parseProcStat(b, procDir+"/stat")
	if err != nil {
		return procStat{}, err
	}
	if (start != 0 && st.start != start) || (st.state == 'Z' || st.state == 'X') && st.threads <= 1 {
		return procStat{}, fmt.Errorf("%s: %w (started at %d, want %d, state %c, %d threads)", procDir, errPlaceholderGone, st.start, start, st.state, st.threads)
	}
	return st, nil
}

// openRootThroughLiveTask opens the root of process pid (its /proc
// directory pfd, proven to have started at start) through one of its
// threads other than the leader: /proc/<pid>/task/<tid>/root. Every lookup
// goes through pfd, which the kernel binds to the process (a task
// directory under it is a thread of its group, or no lookup), and the
// thread's status must name pid as its thread group. Once the root is
// open, the process is proven again (placeholderRuns): still the one that
// started at start, still running. Threads share the root (CLONE_FS), so
// any live thread's is the process's.
//
// No live thread's root opening is not, alone, the process gone: if
// placeholderRuns still proves it runs (a thread may have ended between
// the listing and the open), the error is not errPlaceholderGone, and the
// keeper tries again at its next tick. The keeper ends when the process is
// proven gone (processEnded, errPlaceholderGone), so this bounds the
// retries by the placeholder's own lifetime.
func openRootThroughLiveTask(pfd int, procDir string, pid int, start uint64) (int, error) {
	notOpened := func(cause error) (int, error) {
		if _, err := placeholderRuns(pfd, procDir, start); err != nil {
			return -1, err
		}
		return -1, fmt.Errorf("%s: its leader thread has exited and no other thread's root opened (%w); it runs, so it is tried again", procDir, cause)
	}
	tfd, err := unix.Openat(pfd, "task", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if err != nil {
		return notOpened(err)
	}
	td := os.NewFile(uintptr(tfd), procDir+"/task")
	names, err := td.Readdirnames(-1)
	_ = td.Close()
	if err != nil {
		return notOpened(err)
	}
	cause := fmt.Errorf("%s/task: no thread but the leader", procDir)
	for _, n := range names {
		tid, err := strconv.Atoi(n)
		if err != nil || tid <= 0 || tid == pid {
			continue
		}
		rfd, err := openTaskRoot(pfd, procDir, pid, n)
		if err != nil {
			cause = err
			continue
		}
		if h := testHostsHooks.Load(); h != nil && h.pid == pid && h.taskRootOpened != nil {
			h.taskRootOpened()
		}
		if _, err := placeholderRuns(pfd, procDir, start); err != nil {
			_ = unix.Close(rfd)
			return -1, err
		}
		return rfd, nil
	}
	return notOpened(cause)
}

// openTaskRoot opens the root of thread tid of process pid, through pfd
// (the process's /proc directory): the thread's status must name pid as
// its thread group.
func openTaskRoot(pfd int, procDir string, pid int, tid string) (int, error) {
	where := procDir + "/task/" + tid
	dfd, err := unix.Openat(pfd, "task/"+tid, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC|unix.O_NOFOLLOW, 0)
	if err != nil {
		return -1, fmt.Errorf("%s: %w", where, err)
	}
	defer func() { _ = unix.Close(dfd) }()
	sfd, err := unix.Openat(dfd, "status", unix.O_RDONLY|unix.O_CLOEXEC|unix.O_NOFOLLOW, 0)
	if err != nil {
		return -1, fmt.Errorf("%s/status: %w", where, err)
	}
	sf := os.NewFile(uintptr(sfd), where+"/status")
	b, err := io.ReadAll(io.LimitReader(sf, 16384))
	_ = sf.Close()
	if err != nil {
		return -1, fmt.Errorf("%s/status: %w", where, err)
	}
	tgid := -1
	sc := bufio.NewScanner(bytes.NewReader(b))
	for sc.Scan() {
		if v, ok := strings.CutPrefix(sc.Text(), "Tgid:"); ok {
			if tgid, err = strconv.Atoi(strings.TrimSpace(v)); err != nil {
				tgid = -1
			}
			break
		}
	}
	if tgid != pid {
		return -1, fmt.Errorf("%s: thread group %d, not %d", where, tgid, pid)
	}
	rfd, err := unix.Openat(dfd, "root", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if err != nil {
		return -1, fmt.Errorf("%s/root: %w", where, err)
	}
	return rfd, nil
}

// appendHosts appends b to the hosts file of etc (a placeholder's /etc,
// openPlaceholderEtc), in place: the file is kubelet's, bind-mounted into
// the container, so it keeps its inode. It never truncates and never
// writes over a byte already there, so a line another writer added at any
// time stays. A name that is not a regular file is refused without
// blocking on it.
func appendHosts(d *confinedDir, b []byte) error {
	f, err := d.root.OpenFile("hosts", os.O_WRONLY|os.O_APPEND|syscall.O_NONBLOCK|syscall.O_NOCTTY, 0)
	if err != nil {
		return err
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return err
	}
	if !st.Mode().IsRegular() {
		_ = f.Close()
		return fmt.Errorf("%s/hosts: not a regular file", d.host)
	}
	if _, err := f.Write(b); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

// kubeletPodHostsHeader opens the /etc/hosts kubelet writes for a
// pod-network pod, which always has a line for the pod's address. A
// host-network pod's file opens with "(host network)" instead: the node's
// file, with no line of the pod's own.
const kubeletPodHostsHeader = "# Kubernetes-managed hosts file.\n"

// kubeletHostNetworkHostsHeader opens the /etc/hosts kubelet writes for a
// host-network pod: a copy of the node's file. Its lines are the node's
// names, not the pod's own, even one for the pod's (the node's) address.
const kubeletHostNetworkHostsHeader = "# Kubernetes-managed hosts file (host network).\n"

// capturedHostNames reads the container's /etc/hosts for the pod's names.
// An unreadable or oversized file, or kubelet's pod-network file without a
// line for podIP, is an error: the capture cannot say what the pod's names
// are, and a restore without them would leave them resolving to the
// captured pod. A host-network pod has none of its own.
func capturedHostNames(procBase string, pid int, podIP string) ([]string, error) {
	if podIP == "" {
		return nil, nil
	}
	p := fmt.Sprintf("%s/%d/root/etc/hosts", procBase, pid)
	b, err := readHostsFile(procBase, pid)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", p, err)
	}
	if len(b) == 0 {
		// Read between kubelet's truncate and its write: the names
		// cannot be known.
		return nil, fmt.Errorf("%s: empty (read within a kubelet rewrite?)", p)
	}
	if bytes.HasPrefix(b, []byte(kubeletHostNetworkHostsHeader)) {
		return nil, nil
	}
	names := podHostNames(b, podIP)
	if len(names) == 0 && strings.HasPrefix(string(b), kubeletPodHostsHeader) {
		return nil, fmt.Errorf("%s: kubelet's file has no line for the pod address %s", p, podIP)
	}
	return names, nil
}

// captureHostNames is the capture's step for the pod's names
// (capturedHostNames). A member of a group capture whose names cannot be
// read is not captured: the group restore points every member's names at
// the new pods, and its names would keep resolving to this pod. A lone
// capture goes on without them: its restore writes no names.
func captureHostNames(procBase string, pid int, podIP string, req CheckpointRequest, log *logrus.Entry) ([]string, error) {
	names, err := capturedHostNames(procBase, pid, podIP)
	if err == nil {
		return names, nil
	}
	if req.GPUShareFabricSession != "" || req.GroupSession != "" {
		return nil, fmt.Errorf("group capture of %s/%s: host names: %w", req.Namespace, req.PodName, err)
	}
	log.WithError(err).Warn("Could not read the pod's host names")
	return nil, nil
}

// hostNameKey is the form under which both resolvers match a hosts-file
// name: without case, and without a trailing dot (Go drops it).
func hostNameKey(n string) string { return strings.TrimSuffix(strings.ToLower(n), ".") }

// family is "4 " or "6 ", a key prefix by ip's address family.
func family(ip netip.Addr) string {
	if ip.Is4() {
		return "4 "
	}
	return "6 "
}

// hostAlias is one /etc/hosts line a restore writes.
type hostAlias struct {
	IP    string   `json:"ip"`
	Names []string `json:"names"`
	// InClusterDomain are names the restoring agent completes with the
	// cluster domain (name + "." + domain) and adds to Names: the domain
	// read from the restored pod's resolver configuration, which the
	// capture could not tell (restoreClusterDomain). Unreadable there,
	// the restore fails rather than guess it (completeClusterDomain).
	InClusterDomain []string `json:"inClusterDomain,omitempty"`
}

// groupHostAliases returns, for a group restore, each member's captured
// names with its new address. A name two members claim for different new
// addresses is ambiguous and fails the plan: the restore must not guess
// which pod a remembered name meant. A member without names beside members
// with them fails the plan too: its name (a gang's leader's, say) would
// still resolve to the captured pod. With no member's names (a capture
// from before names were recorded, or host-network pods), there are none.
func groupHostAliases(names [][]string, newIPs []string) ([]hostAlias, error) {
	if len(names) != len(newIPs) {
		return nil, fmt.Errorf("host names for %d members, addresses for %d", len(names), len(newIPs))
	}
	named := slices.IndexFunc(names, func(ns []string) bool { return len(ns) > 0 })
	if named < 0 {
		return nil, nil
	}
	if i := slices.IndexFunc(names, func(ns []string) bool { return len(ns) == 0 }); i >= 0 {
		return nil, fmt.Errorf("member %d was captured without its host names, member %d with them: its names would still resolve to the captured pod", i, named)
	}
	owner := map[string]string{}
	var out []hostAlias
	for i, ns := range names {
		if net.ParseIP(newIPs[i]) == nil {
			return nil, fmt.Errorf("member %d: new address %q", i, newIPs[i])
		}
		var keep []string
		for _, n := range ns {
			if o, ok := owner[hostNameKey(n)]; ok {
				if o != newIPs[i] {
					return nil, fmt.Errorf("name %s belongs to two captured pods (%s, %s)", n, o, newIPs[i])
				}
				continue
			}
			owner[hostNameKey(n)] = newIPs[i]
			keep = append(keep, n)
		}
		if len(keep) > 0 {
			out = append(out, hostAlias{IP: newIPs[i], Names: keep})
		}
	}
	sort.SliceStable(out, func(a, b int) bool { return out[a].IP < out[b].IP })
	return out, nil
}

// hostNameCollision is a restore whose captured names the destination's own
// /etc/hosts lines already give another address (withHostAliases).
type hostNameCollision struct{ Names []string }

func (e *hostNameCollision) Error() string {
	return fmt.Sprintf("captured host names %s: the placeholder's /etc/hosts already gives them another address", strings.Join(e.Names, ","))
}

// withHostAliases returns hosts with the restore's block holding aliases
// (removed when there are none). Only the block
// is the restore's: every other line, kubelet's, a hostAliases entry's or
// a sidecar's, stays byte for byte, wherever it is. The block keeps its
// place; one that is not there yet goes at the end (after a newline ending
// the last line, if it has none). An unchanged block leaves hosts as it is.
//
// A name a line outside the block gives another address is a
// *hostNameCollision, and nothing is returned to write: glibc's
// gethostbyname returns the first line naming it, getaddrinfo and Go's
// resolver every line's address (getaddrinfo then sorts them by RFC 6724),
// so no place in the file makes the restored peer's address the only answer
// in each, and a block without the name is a partial one. Names are matched
// as both resolvers match them (hostNameKey). A result over maxHostsBytes
// is refused: the file could not be read back.
func withHostAliases(hosts []byte, aliases []hostAlias) ([]byte, error) {
	if len(hosts) > maxHostsBytes {
		// Writing back what was read would truncate the file.
		return nil, fmt.Errorf("/etc/hosts: over %d bytes", maxHostsBytes)
	}
	lines := bytes.SplitAfter(hosts, []byte("\n"))
	if len(lines[len(lines)-1]) == 0 {
		lines = lines[:len(lines)-1]
	}
	isLine := func(l []byte, s string) bool { return string(bytes.TrimSuffix(l, []byte("\n"))) == s }
	var outside [][]byte
	at := -1 // index in outside where the (first) block was
	in := false
	for _, l := range lines {
		switch {
		case isLine(l, hostsBlockBegin):
			if at < 0 {
				at = len(outside)
			}
			in = true
		case in && isLine(l, hostsBlockEnd):
			in = false
		case !in:
			// An end line outside a block is what a kubelet rewrite
			// left of an earlier block (ensureHostAliases): another
			// writer's line now, kept like any other.
			outside = append(outside, l)
		}
	}
	if in {
		return nil, errors.New("/etc/hosts has an unterminated nvsnap block")
	}
	// Every address another line gives each name.
	other := map[string][]netip.Addr{}
	for _, l := range outside {
		line := string(l)
		if k := strings.IndexByte(line, '#'); k >= 0 {
			line = line[:k]
		}
		f := strings.Fields(line)
		if len(f) < 2 {
			continue
		}
		// netip, as Go's resolver: it takes a scoped IPv6 address too.
		ip, err := netip.ParseAddr(f[0])
		if err != nil {
			continue // neither resolver takes the line
		}
		for _, n := range f[1:] {
			other[hostNameKey(n)] = append(other[hostNameKey(n)], ip.Unmap())
		}
	}
	var block strings.Builder
	var collide []string
	// The address of each family the block gives each name: a name it
	// gives two of one family (a pod alias and a Service alias that
	// became one name) collides, since a resolver takes the first. An
	// IPv4 and an IPv6 address (a dual-stack pod) do not.
	mine := map[string]netip.Addr{}
	for _, a := range aliases {
		ip, err := netip.ParseAddr(a.IP)
		if err != nil || ip.Zone() != "" {
			return nil, fmt.Errorf("host alias address %q", a.IP)
		}
		ip = ip.Unmap()
		for _, n := range a.Names {
			if n == "" || strings.ContainsAny(n, " \t\r\n#") {
				return nil, fmt.Errorf("host name %q", n)
			}
			if slices.ContainsFunc(other[hostNameKey(n)], func(o netip.Addr) bool { return o != ip }) {
				collide = append(collide, n)
			} else if was, ok := mine[family(ip)+hostNameKey(n)]; ok && was != ip {
				collide = append(collide, n)
			}
			mine[family(ip)+hostNameKey(n)] = ip
		}
		if len(a.Names) > 0 {
			block.WriteString(a.IP + "\t" + strings.Join(a.Names, " ") + "\n")
		}
	}
	if len(collide) > 0 {
		sort.Strings(collide)
		return nil, &hostNameCollision{Names: collide}
	}
	var b bytes.Buffer
	b.Grow(len(hosts) + block.Len() + len(hostsBlockBegin) + len(hostsBlockEnd) + 3)
	put := func() {
		if block.Len() == 0 {
			return
		}
		b.WriteString(hostsBlockBegin + "\n" + block.String() + hostsBlockEnd + "\n")
	}
	for k, l := range outside {
		if k == at {
			put()
		}
		b.Write(l)
	}
	if at < 0 || at == len(outside) {
		if b.Len() > 0 && !bytes.HasSuffix(b.Bytes(), []byte("\n")) && block.Len() > 0 {
			b.WriteByte('\n')
		}
		put()
	}
	if b.Len() > maxHostsBytes {
		return nil, fmt.Errorf("/etc/hosts with the restore's names: over %d bytes", maxHostsBytes)
	}
	return b.Bytes(), nil
}

// kubeletHostsHeader opens every /etc/hosts kubelet writes (pod network
// or host network).
const kubeletHostsHeader = "# Kubernetes-managed hosts file"

// kubeletHostsReadTries bounds the reads ensureHostAliases makes of a file
// being rewritten (kubelet's os.WriteFile truncates, then writes: a read
// in between sees an empty file; or a writer changed it between the
// restore's read and its write).
const kubeletHostsReadTries = 10

// Test seams in ensureHostAliases: each read of the file of pid, and the
// moment before the write (unset outside tests). Atomic: keepers of other
// tests' placeholders run beside the test setting them.
type hostsHooks struct {
	pid         int
	read        func(cur []byte)
	beforeWrite func()
	afterWrite  func()
	// taskRootOpened runs once a live thread's root is open, before the
	// process is proven again (openRootThroughLiveTask).
	taskRootOpened func()
}

var testHostsHooks atomic.Pointer[hostsHooks]

// errHostsChanging is a hosts file another writer is changing: it is left
// alone, and tried again.
var errHostsChanging = errors.New("being rewritten")

// ensureHostAliases puts the aliases' block into the placeholder's
// /etc/hosts, on the file as it is now: nothing but the block is ever
// written (withHostAliases), and nothing at all when the block is already
// as wanted. The block is only ever appended (appendHostsFile): a write
// over the file could drop a line another writer added after the read,
// so a block that is there but not as wanted (or not at the end of what
// was read) is refused, never rewritten. A read within a kubelet rewrite
// (an empty file, no kubelet header) is never written on; it is tried
// again, a bounded number of times. kubelet writes a pod's file (a few
// hundred bytes) in one write(2), so a read sees it empty or whole. After
// the append the file is read back and must be kubelet's with the whole
// block as wanted; otherwise (a kubelet rewrite cut the block) the block
// is appended again from a fresh read, and the next call (keeper tick)
// repairs a cut that lands after the read-back the same way. The tail of
// a cut block stays (it is not the restore's to remove); one that names a
// restored name with another address is a collision: reported, never
// written over. A collision (withHostAliases) writes nothing.
//
// The placeholder is the process pid that started at start (0: whichever
// runs now); every read and the append go through one handle proven to be
// it (openPlaceholderEtc), and the start it had is returned. One that is
// not running any more is errPlaceholderGone, with nothing written.
func ensureHostAliases(procBase string, pid int, start uint64, aliases []hostAlias) (uint64, error) {
	p := fmt.Sprintf("%s/%d/root/etc/hosts", procBase, pid)
	etc, start, err := openPlaceholderEtc(procBase, pid, start)
	if err != nil {
		return 0, err
	}
	defer func() { _ = etc.Close() }()
	return start, ensureHostAliasesIn(etc, p, pid, aliases)
}

func ensureHostAliasesIn(etc *confinedDir, p string, pid int, aliases []hostAlias) error {
	var n int
	for i := 0; i < kubeletHostsReadTries; i++ {
		if i > 0 {
			time.Sleep(20 * time.Millisecond)
		}
		cur, err := etc.readFile("hosts", maxHostsBytes)
		if err != nil {
			return fmt.Errorf("read %s: %w", p, err)
		}
		if h := testHostsHooks.Load(); h != nil && h.pid == pid && h.read != nil {
			h.read(cur)
		}
		n = len(cur)
		if !bytes.HasPrefix(cur, []byte(kubeletHostsHeader)) {
			continue
		}
		want, err := withHostAliases(cur, aliases)
		if err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		if bytes.Equal(cur, want) {
			return nil
		}
		if !bytes.HasPrefix(want, cur) {
			return fmt.Errorf("%s: holds an nvsnap block other than this restore's; not rewritten (a rewrite could drop another writer's line)", p)
		}
		if h := testHostsHooks.Load(); h != nil && h.pid == pid && h.beforeWrite != nil {
			h.beforeWrite()
		}
		// The block starts on a line of its own even when another
		// writer added a line without a final newline after the read.
		suffix := want[len(cur):]
		if !bytes.HasPrefix(suffix, []byte("\n")) {
			suffix = append([]byte("\n"), suffix...)
		}
		if len(cur)+len(suffix) > maxHostsBytes {
			return fmt.Errorf("%s: with the restore's names: over %d bytes", p, maxHostsBytes)
		}
		if err := appendHosts(etc, suffix); err != nil {
			return fmt.Errorf("write %s: %w", p, err)
		}
		if h := testHostsHooks.Load(); h != nil && h.pid == pid && h.afterWrite != nil {
			h.afterWrite()
		}
		// Read back: a kubelet rewrite around the append (its truncate
		// before it, its write at offset 0 after) leaves the file empty
		// but for the block, or kubelet's lines and the block's tail.
		// Either is repaired from a fresh read, by appending again.
		now, err := etc.readFile("hosts", maxHostsBytes)
		if err != nil {
			return fmt.Errorf("read back %s: %w", p, err)
		}
		if !bytes.HasPrefix(now, []byte(kubeletHostsHeader)) {
			continue
		}
		again, err := withHostAliases(now, aliases)
		if err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		if !bytes.Equal(again, now) {
			continue
		}
		return nil
	}
	return fmt.Errorf("%s: %w: not kubelet's file, or changing, at each of %d reads (%d bytes)", p, errHostsChanging, kubeletHostsReadTries, n)
}

// hostAliasKeepInterval is how often the keeper checks a kept
// placeholder's /etc/hosts. It does not bound how long a lookup can miss
// the names after kubelet rewrites the file: a check can fail, and a
// resolver may cache the file (Go's for up to 5 s). One small bounded read
// per restored pod per interval.
var hostAliasKeepInterval = time.Second

// hostAliasRecord is what the agent keeps on disk of one kept placeholder,
// for an agent that starts again to take up the keeping.
type hostAliasRecord struct {
	PID     int         `json:"pid"`
	Start   uint64      `json:"start"`
	Aliases []hostAlias `json:"aliases"`
}

// hostAliasKeeper keeps restored names in placeholders' /etc/hosts, one
// goroutine per placeholder process, until the process ends.
type hostAliasKeeper struct {
	mu      sync.Mutex
	running map[string]*hostAliasRecord // by record key: what to keep
}

// hostAliasRecordDir is where this run records its kept placeholders (a
// recovery record: hostAliasRecords).
func (a *Agent) hostAliasRecordDir() string { return a.recordDirs(hostAliasRecords)[0] }

func hostAliasKey(pid int, start uint64) string {
	return strconv.Itoa(pid) + "-" + strconv.FormatUint(start, 10)
}

// pointRestoredHostNames writes aliases into the /etc/hosts of placeholder
// process pid and keeps them there for as long as it runs (kubelet rewrites
// the file when any container of the pod starts). A captured name the
// placeholder's own lines give another address fails it, with nothing
// written, recorded or kept (hostNameCollision).
//
// start is the placeholder's start time when the restore found it: the
// names go into that process's /etc/hosts or nowhere (openPlaceholderEtc).
func (a *Agent) pointRestoredHostNames(procBase string, pid int, start uint64, aliases []hostAlias, log *logrus.Entry) error {
	if len(aliases) == 0 {
		return nil
	}
	aliases, err := completeClusterDomain(procBase, pid, start, aliases)
	if err != nil {
		return err
	}
	start, err = ensureHostAliases(procBase, pid, start, aliases)
	if err != nil {
		return err
	}
	rec := hostAliasRecord{PID: pid, Start: start, Aliases: aliases}
	if err := a.writeHostAliasRecord(rec); err != nil {
		return fmt.Errorf("keep the names in the placeholder's /etc/hosts: %w", err)
	}
	a.keepHostAliases(procBase, rec, log)
	return nil
}

// writeHostAliasRecord writes rec under every directory of its kind
// (recordPaths): a data root change, forward or back, keeps it readable.
func (a *Agent) writeHostAliasRecord(rec hostAliasRecord) error {
	b, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	return writeRecordCopies(a.recordPaths(hostAliasRecords, hostAliasKey(rec.PID, rec.Start)+".json"), b, 0o755, 0o644)
}

// dropHostAliasRecord removes every copy of the record of key.
func (a *Agent) dropHostAliasRecord(key string) {
	for _, p := range a.recordPaths(hostAliasRecords, key+".json") {
		_ = os.Remove(p)
	}
}

// keepHostAliases starts keeping rec's aliases, or hands the latest ones to
// the goroutine already keeping that placeholder's.
func (a *Agent) keepHostAliases(procBase string, rec hostAliasRecord, log *logrus.Entry) {
	key := hostAliasKey(rec.PID, rec.Start)
	k := &a.hostAliases
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.running == nil {
		k.running = map[string]*hostAliasRecord{}
	}
	if cur, ok := k.running[key]; ok {
		*cur = rec
		return
	}
	cur := rec
	k.running[key] = &cur
	go a.runHostAliasKeeper(procBase, rec.PID, rec.Start, key, hostAliasKeepInterval, log.WithField("placeholderPid", rec.PID))
}

// runHostAliasKeeper puts the kept aliases back into the placeholder's
// /etc/hosts whenever they are gone, until the placeholder process ends. A
// name another line claims after the restore (a sidecar's) is logged, and
// the file is left as it is: the keeper never writes a partial block.
func (a *Agent) runHostAliasKeeper(procBase string, pid int, start uint64, key string, every time.Duration, log *logrus.Entry) {
	k := &a.hostAliases
	defer func() {
		k.mu.Lock()
		delete(k.running, key)
		k.mu.Unlock()
		a.dropHostAliasRecord(key)
	}()
	t := time.NewTicker(every)
	defer t.Stop()
	failing := false
	for range t.C {
		if processEnded(procBase, pid, start) {
			return
		}
		k.mu.Lock()
		rec := *k.running[key]
		k.mu.Unlock()
		_, err := ensureHostAliases(procBase, pid, start, rec.Aliases)
		if errors.Is(err, errPlaceholderGone) {
			// Not proven to be the placeholder: nothing written, and the
			// keeping ends.
			log.WithError(err).Info("restore: the placeholder is gone; no longer keeping its names")
			return
		}
		switch {
		case err != nil && !failing:
			// Logged once per failing spell; the next tick tries again.
			log.WithError(err).Warn("restore: cannot put the captured instance's names back into the placeholder's /etc/hosts")
		case err == nil && failing:
			log.Info("restore: captured instance's names are back in the placeholder's /etc/hosts")
		}
		failing = err != nil
	}
}

// recoverHostAliasKeepers takes up the keeping an earlier run of the agent
// did, for the placeholders still running, from every directory of the
// records (recordDirs: a data root change hides none); the others' records
// go. A record being written is left alone.
func (a *Agent) recoverHostAliasKeepers(procBase string, log *logrus.Entry) {
	for _, d := range a.recordDirs(hostAliasRecords) {
		a.recoverHostAliasKeepersIn(procBase, d, log)
	}
}

func (a *Agent) recoverHostAliasKeepersIn(procBase, recDir string, log *logrus.Entry) {
	dir, err := openConfinedDir(recDir)
	if err != nil {
		return
	}
	defer func() { _ = dir.Close() }()
	entries, err := os.ReadDir(recDir)
	if err != nil {
		return
	}
	for _, e := range entries {
		if isRecordTemp(e.Name()) {
			continue
		}
		p := filepath.Join(recDir, e.Name())
		var rec hostAliasRecord
		b, err := dir.readFile(e.Name(), maxHostsBytes)
		if err != nil {
			// Not known to be invalid: kept for a later start.
			log.WithError(err).WithField("record", p).Warn("restore: cannot read a kept placeholder's record; left for a later start")
			continue
		}
		if json.Unmarshal(b, &rec) != nil || rec.PID <= 0 || rec.Start == 0 ||
			e.Name() != hostAliasKey(rec.PID, rec.Start)+".json" || processEnded(procBase, rec.PID, rec.Start) {
			_ = os.Remove(p)
			continue
		}
		log.WithField("placeholderPid", rec.PID).Info("restore: keeping the captured instance's names in a placeholder restored by an earlier run of the agent")
		a.keepHostAliases(procBase, rec, log)
	}
}

// maxResolvConfBytes bounds the read of a pod's /etc/resolv.conf.
const maxResolvConfBytes = 64 << 10

// completeClusterDomain completes each alias's InClusterDomain names with
// the cluster domain of placeholder process pid (proven to have started at
// start, as openPlaceholderEtc): the domain of the "svc.<domain>" entry of
// its resolver's search list, which kubelet writes for every pod with
// cluster DNS. Without one, the restore fails: a name left out would still
// resolve to the captured instance. The aliases given are not changed.
func completeClusterDomain(procBase string, pid int, start uint64, aliases []hostAlias) ([]hostAlias, error) {
	need := false
	for _, a := range aliases {
		need = need || len(a.InClusterDomain) > 0
	}
	if !need {
		return aliases, nil
	}
	etc, _, err := openPlaceholderEtc(procBase, pid, start)
	if err != nil {
		return nil, fmt.Errorf("the cluster domain of the restored names: %w", err)
	}
	b, err := etc.readFile("resolv.conf", maxResolvConfBytes)
	_ = etc.Close()
	if err != nil {
		return nil, fmt.Errorf("the cluster domain of the restored names: %w", err)
	}
	domain := ""
	for _, line := range strings.Split(string(b), "\n") {
		f := strings.Fields(line)
		if len(f) == 0 || f[0] != "search" {
			continue
		}
		for _, e := range f[1:] {
			if d, ok := strings.CutPrefix(e, "svc."); ok && d != "" && domain == "" {
				domain = strings.TrimSuffix(d, ".")
			}
		}
	}
	if domain == "" {
		return nil, fmt.Errorf("the cluster domain of the restored names: the placeholder's /etc/resolv.conf has no svc.<domain> search entry, and the capture's names did not say it")
	}
	out := make([]hostAlias, len(aliases))
	for i, a := range aliases {
		a.Names = append([]string(nil), a.Names...)
		for _, n := range a.InClusterDomain {
			a.Names = append(a.Names, n+"."+domain)
		}
		a.InClusterDomain = nil
		out[i] = a
	}
	return out, nil
}
