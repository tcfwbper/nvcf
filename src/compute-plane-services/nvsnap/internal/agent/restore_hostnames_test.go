// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	logrustest "github.com/sirupsen/logrus/hooks/test"
)

// kubelet's /etc/hosts for a pod of a Grove gang (hostname + subdomain).
const kubeletHosts = `# Kubernetes-managed hosts file.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
10.245.21.34	dsv-0-decode-0-decode-ldr-0.dsv-0.kd-dsv.svc.cluster.local	dsv-0-decode-0-decode-ldr-0
`

func TestPodHostNames(t *testing.T) {
	got := podHostNames([]byte(kubeletHosts), "10.245.21.34")
	want := []string{"dsv-0-decode-0-decode-ldr-0.dsv-0.kd-dsv.svc.cluster.local", "dsv-0-decode-0-decode-ldr-0"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("names = %v, want %v", got, want)
	}
	if got := podHostNames([]byte(kubeletHosts), "10.245.99.9"); got != nil {
		t.Errorf("another address: %v, want none", got)
	}
	if got := podHostNames([]byte(kubeletHosts), "not-an-ip"); got != nil {
		t.Errorf("bad address: %v, want none", got)
	}
	// A comment on the line is not a name.
	if got := podHostNames([]byte("10.0.0.1 a # b c\n"), "10.0.0.1"); !reflect.DeepEqual(got, []string{"a"}) {
		t.Errorf("comment: %v", got)
	}
}

func TestCapturedHostNames_ReadsTheContainersHostsFile(t *testing.T) {
	base := t.TempDir()
	dir := filepath.Join(base, "42", "root", "etc")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "hosts"), []byte(kubeletHosts), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := capturedHostNames(base, 42, "10.245.21.34"); err != nil || len(got) != 2 {
		t.Errorf("names = %v (%v), want 2", got, err)
	}
	if got, err := capturedHostNames(base, 42, ""); err != nil || got != nil {
		t.Errorf("no pod address: %v (%v), want none", got, err)
	}
	// An unreadable file is not a pod without names.
	if got, err := capturedHostNames(base, 43, "10.245.21.34"); err == nil {
		t.Errorf("no hosts file: %v, want an error", got)
	}
	// kubelet writes a line for the pod's address into every pod-network
	// pod's file: none for the captured address is a capture that cannot
	// say what the pod's names are, not a pod without names.
	if got, err := capturedHostNames(base, 42, "10.245.99.9"); err == nil {
		t.Errorf("kubelet's file without the pod's line: %v, want an error", got)
	}
	// A host-network pod's file is the node's: no line of its own.
	hostNet := "# Kubernetes-managed hosts file (host network).\n127.0.0.1 localhost\n"
	if err := os.WriteFile(filepath.Join(dir, "hosts"), []byte(hostNet), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := capturedHostNames(base, 42, "10.245.21.34"); err != nil || got != nil {
		t.Errorf("host network: %v (%v), want none", got, err)
	}
}

func TestGroupHostAliases(t *testing.T) {
	names := [][]string{
		{"ldr-0.dsv-0.a.svc.cluster.local", "ldr-0"},
		{"wkr-0.dsv-0.a.svc.cluster.local", "wkr-0"},
		{"cmp-0"}, // a companion without a subdomain: its hostname alone
	}
	got, err := groupHostAliases(names, []string{"10.0.0.2", "10.0.0.1", "10.0.0.3"})
	if err != nil {
		t.Fatal(err)
	}
	want := []hostAlias{
		{IP: "10.0.0.1", Names: []string{"wkr-0.dsv-0.a.svc.cluster.local", "wkr-0"}},
		{IP: "10.0.0.2", Names: []string{"ldr-0.dsv-0.a.svc.cluster.local", "ldr-0"}},
		{IP: "10.0.0.3", Names: []string{"cmp-0"}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("aliases = %v, want %v", got, want)
	}
	// One name, two captured pods, two new addresses: refused, not guessed.
	if _, err := groupHostAliases([][]string{{"x"}, {"x"}}, []string{"10.0.0.1", "10.0.0.2"}); err == nil {
		t.Error("a name two pods claim: no error")
	}
	if _, err := groupHostAliases([][]string{{"x"}}, []string{"10.0.0.1", "10.0.0.2"}); err == nil {
		t.Error("count mismatch: no error")
	}
	if _, err := groupHostAliases([][]string{{"x"}}, []string{""}); err == nil {
		t.Error("member with names but no new address: no error")
	}
	if got, err := groupHostAliases([][]string{nil, nil}, []string{"10.0.0.1", "10.0.0.2"}); err != nil || got != nil {
		t.Errorf("no names: %v, %v; want none", got, err)
	}
	// A member without names beside members with them (its line missing at
	// capture): its name would still resolve to the captured pod. Refused,
	// never restored without its alias.
	if got, err := groupHostAliases([][]string{nil, {"wkr-0"}}, []string{"10.0.0.1", "10.0.0.2"}); err == nil {
		t.Errorf("leader without names: aliases %v, want an error", got)
	}
}

func TestWithHostAliases_KeepsKubeletsLinesAndReplacesItsOwnBlock(t *testing.T) {
	a1 := []hostAlias{{IP: "10.0.0.9", Names: []string{"ldr-0.dsv-0.old.svc.cluster.local", "ldr-0"}}}
	out, err := withHostAliases([]byte(kubeletHosts), a1)
	if err != nil {
		t.Fatal(err)
	}
	s := string(out)
	if !strings.HasPrefix(s, kubeletHosts) {
		t.Errorf("kubelet's lines changed:\n%s", s)
	}
	if !strings.Contains(s, "10.0.0.9\tldr-0.dsv-0.old.svc.cluster.local ldr-0\n") {
		t.Errorf("alias missing:\n%s", s)
	}
	// A second restore of the same pod replaces the block, not appends.
	a2 := []hostAlias{{IP: "10.0.0.7", Names: []string{"ldr-0.dsv-0.old.svc.cluster.local"}}}
	out2, err := withHostAliases(out, a2)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(out2), "10.0.0.9") || strings.Count(string(out2), hostsBlockBegin) != 1 {
		t.Errorf("block not replaced:\n%s", out2)
	}
	// No aliases removes the block.
	out3, err := withHostAliases(out2, nil)
	if err != nil || string(out3) != kubeletHosts {
		t.Errorf("block not removed (%v):\n%s", err, out3)
	}
	if _, err := withHostAliases([]byte(kubeletHosts+hostsBlockBegin+"\n10.0.0.1 x\n"), a1); err == nil {
		t.Error("unterminated block: no error")
	}
	if _, err := withHostAliases([]byte(kubeletHosts), []hostAlias{{IP: "10.0.0.1", Names: []string{"a b"}}}); err == nil {
		t.Error("name with a space: no error")
	}
}

func TestWriteRestoredHostNames_RewritesInPlace(t *testing.T) {
	base := t.TempDir()
	p := fakeHostsProc(t, base, 7, kubeletHosts, 1)
	before, _ := os.Stat(p)
	aliases := []hostAlias{{IP: "10.0.0.9", Names: []string{"ldr-0.dsv-0.old.svc.cluster.local"}}}
	if _, err := ensureHostAliases(base, 7, 0, aliases); err != nil {
		t.Fatal(err)
	}
	after, _ := os.Stat(p)
	if !os.SameFile(before, after) {
		t.Error("hosts file replaced, not rewritten: a bind mount would keep the old inode")
	}
	b, _ := os.ReadFile(p)
	if !strings.Contains(string(b), "10.0.0.9\tldr-0.dsv-0.old.svc.cluster.local") {
		t.Errorf("not written:\n%s", b)
	}
	if _, err := ensureHostAliases(base, 8, 0, aliases); err == nil {
		t.Error("missing placeholder hosts file: no error (the restore must fail, not run with stale names)")
	}
	if err := (&Agent{}).pointRestoredHostNames(base, 8, 0, nil, quietFabricLog()); err != nil {
		t.Errorf("nothing to write: %v", err)
	}
}

// fakeHostsProc lays out base/<pid>/root/etc/hosts holding hosts and a
// /proc/<pid>/stat whose start time is start; it returns the hosts path.
func fakeHostsProc(t *testing.T, base string, pid int, hosts string, start uint64) string {
	t.Helper()
	dir := filepath.Join(base, strconv.Itoa(pid), "root", "etc")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(dir, "hosts")
	if err := os.WriteFile(p, []byte(hosts), 0o644); err != nil {
		t.Fatal(err)
	}
	setFakeStart(t, base, pid, start)
	return p
}

// setFakeStart writes base/<pid>/stat with start time start (field 22).
func setFakeStart(t *testing.T, base string, pid int, start uint64) {
	t.Helper()
	stat := fmt.Sprintf("%d (nvsnap-idle) S%s 1 0 %d\n", pid, strings.Repeat(" 1", 16), start)
	if err := os.WriteFile(filepath.Join(base, strconv.Itoa(pid), "stat"), []byte(stat), 0o644); err != nil {
		t.Fatal(err)
	}
}

// A host-network pod's file is the node's /etc/hosts, which may well have a
// line for the node's address, the pod's too: those are the node's names,
// not the pod's. Its capture records none, so the guard for a member
// without names refuses a group that mixes it with pod-network members.
func TestCapturedHostNames_HostNetworkFileHasNoNames(t *testing.T) {
	base := t.TempDir()
	hostNet := "# Kubernetes-managed hosts file (host network).\n127.0.0.1 localhost\n10.0.0.1 node-a node-a.example\n"
	fakeHostsProc(t, base, 42, hostNet, 1)
	if got, err := capturedHostNames(base, 42, "10.0.0.1"); err != nil || got != nil {
		t.Errorf("host network: names %v (%v), want none", got, err)
	}
}

// The workload can write its /etc/hosts (kubelet mounts it writable): a
// file grown past any real hosts file is refused, not read into the
// agent's memory, by the capture and the restore alike, and the restore
// leaves it as it was.
func TestHostsFileReads_AreBounded(t *testing.T) {
	base := t.TempDir()
	huge := kubeletHosts + "#" + strings.Repeat("x", 4<<20) + "\n"
	p := fakeHostsProc(t, base, 42, huge, 1)
	if got, err := capturedHostNames(base, 42, "10.245.21.34"); err == nil {
		t.Errorf("4 MiB hosts file: names %v, want an error", got)
	}
	aliases := []hostAlias{{IP: "10.0.0.9", Names: []string{"ldr-0"}}}
	if _, err := ensureHostAliases(base, 42, 0, aliases); err == nil {
		t.Error("4 MiB hosts file: restore wrote it, want an error")
	}
	if b, _ := os.ReadFile(p); string(b) != huge {
		t.Error("the refused file was changed")
	}
}

// A line longer than bufio.Scanner's default 64 KiB token neither ends the
// scan early nor truncates the file the restore writes back: every line
// after it is kept, and the pod's own line after it is found.
func TestHostsFile_LongLineNeitherTruncatesNorHidesNames(t *testing.T) {
	long := "# " + strings.Repeat("c", 70<<10) + "\n"
	// A 68 kB alias line (not a comment) and entries after it.
	alias := "10.9.9.9\t" + strings.Repeat("a", 68<<10) + "\n"
	hosts := "# Kubernetes-managed hosts file.\n" + long + alias + "10.245.21.34\tldr-0.g.ns.svc.cluster.local\tldr-0\n" +
		"10.245.21.35\tafter-1\n10.245.21.36\tafter-2\n"
	if got := podHostNames([]byte(hosts), "10.245.21.34"); len(got) != 2 {
		t.Errorf("names after a 70 KiB line: %v, want 2", got)
	}
	base := t.TempDir()
	p := fakeHostsProc(t, base, 42, hosts, 1)
	if _, err := ensureHostAliases(base, 42, 0, []hostAlias{{IP: "10.0.0.9", Names: []string{"old-ldr"}}}); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(p)
	if !strings.HasPrefix(string(b), hosts) || !strings.Contains(string(b), "10.0.0.9\told-ldr\n") {
		t.Errorf("rewritten file lost lines after the long one (%d bytes, want > %d)", len(b), len(hosts))
	}
	// A line longer than the whole bound: refused, never written back cut.
	if out, err := withHostAliases([]byte("# x\n"+strings.Repeat("y", maxHostsBytes+2)+"\n10.0.0.1 z\n"),
		[]hostAlias{{IP: "10.0.0.9", Names: []string{"n"}}}); err == nil {
		t.Errorf("line over the bound: %d bytes back, want an error", len(out))
	}
}

// restoreIntoFakePlaceholder runs the production Restore up to its end for
// a checkpoint of a capture path Restore does not run (so it stops before
// CRIU), against a placeholder whose /proc is under base. It returns the
// restore's error, which is the unsupported capture path.
func restoreIntoFakePlaceholder(t *testing.T, a *Agent, pid int, aliases []hostAlias) error {
	t.Helper()
	dir := filepath.Join(a.config.CheckpointDir, "ckpt-1")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	md, _ := json.Marshal(CheckpointMetadata{ID: "ckpt-1", CapturePath: "test-not-run"})
	if err := os.WriteFile(filepath.Join(dir, "metadata.json"), md, 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := a.Restore(context.Background(), RestoreRequest{
		CheckpointID: "ckpt-1", PlaceholderNamespace: "ns", PlaceholderPodName: "new-0",
		HostAliases: aliases,
	})
	return err
}

func hostNamesTestAgent(t *testing.T, base string, pid int) *Agent {
	t.Helper()
	old := hostNamesProcBase
	hostNamesProcBase = func() string { return base }
	t.Cleanup(func() { hostNamesProcBase = old })
	l := logrus.New()
	l.SetOutput(io.Discard)
	return &Agent{log: l, config: Config{CheckpointDir: t.TempDir()},
		runtime: pidRuntime{pid: uint32(pid), id: "0123456789abcdef0123"}}
}

// The wiring: Restore itself writes the request's names into the
// placeholder's /etc/hosts (remove the call in Restore and this fails).
func TestRestore_WritesCapturedNamesIntoThePlaceholder(t *testing.T) {
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4242, kubeletHosts, 777)
	a := hostNamesTestAgent(t, base, 4242)
	aliases := []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0.g-0.old.svc.cluster.local", "ldr-0"}}}
	err := restoreIntoFakePlaceholder(t, a, 4242, aliases)
	if err == nil || !strings.Contains(err.Error(), "test-not-run") {
		t.Fatalf("restore: %v, want it to stop at the capture path", err)
	}
	b, _ := os.ReadFile(p)
	if !strings.Contains(string(b), "10.1.0.10\tldr-0.g-0.old.svc.cluster.local ldr-0\n") {
		t.Errorf("Restore did not write the names:\n%s", b)
	}
	setFakeStart(t, base, 4242, 778) // the placeholder ends
}

// kubelet rewrites a pod's /etc/hosts from the pod spec whenever any of
// its containers starts (a sidecar's restart among them), dropping the
// restore's lines while the restored engine runs on. The names are put
// back, and stay, for as long as the placeholder runs.
func TestRestore_CapturedNamesSurviveKubeletRewritingTheHostsFile(t *testing.T) {
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4242, kubeletHosts, 777)
	a := hostNamesTestAgent(t, base, 4242)
	aliases := []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0.g-0.old.svc.cluster.local"}}}
	_ = restoreIntoFakePlaceholder(t, a, 4242, aliases)
	t.Cleanup(func() { setFakeStart(t, base, 4242, 778) })
	const want = "10.1.0.10\tldr-0.g-0.old.svc.cluster.local\n"
	// kubelet's ensureHostsFile: os.WriteFile of the spec's content.
	if err := os.WriteFile(p, []byte(kubeletHosts), 0o644); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		b, _ := os.ReadFile(p)
		if strings.Contains(string(b), want) && strings.HasPrefix(string(b), kubeletHosts) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("names not put back 5s after kubelet rewrote the file:\n%s", b)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// Checkpoint's step for the pod's names: a group member whose names cannot
// be read is not captured; a lone capture goes on without them.
func TestCaptureHostNames_GroupMemberWithoutNamesIsNotCaptured(t *testing.T) {
	base := t.TempDir()
	fakeHostsProc(t, base, 42, kubeletHosts, 1)
	log := quietFabricLog()
	group := CheckpointRequest{Namespace: "ns", PodName: "ldr-0", GroupSession: "s1"}
	if got, err := captureHostNames(base, 42, "10.245.21.34", group, log); err != nil || len(got) != 2 {
		t.Errorf("group member: names %v (%v), want 2", got, err)
	}
	if _, err := captureHostNames(base, 43, "10.245.21.34", group, log); err == nil {
		t.Error("group member without a readable /etc/hosts: captured, want an error")
	}
	fabric := CheckpointRequest{Namespace: "ns", PodName: "ldr-0", GPUShareFabricSession: "f1"}
	if _, err := captureHostNames(base, 42, "10.245.99.9", fabric, log); err == nil {
		t.Error("fabric member without its line: captured, want an error")
	}
	lone := CheckpointRequest{Namespace: "ns", PodName: "one"}
	if got, err := captureHostNames(base, 43, "10.245.21.34", lone, log); err != nil || got != nil {
		t.Errorf("lone capture: %v (%v), want no names and no error", got, err)
	}
}

// The keeping ends with the placeholder: its record goes and nothing is
// written into the file any more.
func TestHostAliasKeeper_EndsWithThePlaceholder(t *testing.T) {
	old := hostAliasKeepInterval
	hostAliasKeepInterval = 10 * time.Millisecond
	t.Cleanup(func() { hostAliasKeepInterval = old })
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4242, kubeletHosts, 777)
	a := hostNamesTestAgent(t, base, 4242)
	aliases := []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}}
	if err := a.pointRestoredHostNames(base, 4242, 0, aliases, quietFabricLog()); err != nil {
		t.Fatal(err)
	}
	rec := filepath.Join(a.hostAliasRecordDir(), "4242-777.json")
	if _, err := os.Stat(rec); err != nil {
		t.Fatalf("no record of the kept placeholder: %v", err)
	}
	setFakeStart(t, base, 4242, 778) // pid 4242 is now another process
	waitHostsCond(t, func() bool { _, err := os.Stat(rec); return os.IsNotExist(err) }, "record removed")
	if err := os.WriteFile(p, []byte(kubeletHosts), 0o644); err != nil {
		t.Fatal(err)
	}
	time.Sleep(10 * hostAliasKeepInterval)
	if b, _ := os.ReadFile(p); string(b) != kubeletHosts {
		t.Errorf("written after the placeholder ended:\n%s", b)
	}
}

// An agent that starts again takes up the keeping from the record of the
// one before it, and drops the records of placeholders that ended.
func TestRecoverHostAliasKeepers_TakesUpTheKeeping(t *testing.T) {
	old := hostAliasKeepInterval
	hostAliasKeepInterval = 10 * time.Millisecond
	t.Cleanup(func() { hostAliasKeepInterval = old })
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4242, kubeletHosts, 777)
	fakeHostsProc(t, base, 5151, kubeletHosts, 900)
	a := hostNamesTestAgent(t, base, 4242)
	aliases := []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}}
	if err := a.writeHostAliasRecord(hostAliasRecord{PID: 4242, Start: 777, Aliases: aliases}); err != nil {
		t.Fatal(err)
	}
	ended := hostAliasRecord{PID: 5151, Start: 899, Aliases: aliases} // 5151 now started at 900
	if err := a.writeHostAliasRecord(ended); err != nil {
		t.Fatal(err)
	}
	a.recoverHostAliasKeepers(base, quietFabricLog())
	t.Cleanup(func() { setFakeStart(t, base, 4242, 778) })
	if _, err := os.Stat(filepath.Join(a.hostAliasRecordDir(), "5151-899.json")); !os.IsNotExist(err) {
		t.Errorf("record of an ended placeholder kept: %v", err)
	}
	waitHostsCond(t, func() bool {
		b, _ := os.ReadFile(p)
		return strings.Contains(string(b), "10.1.0.10\tldr-0\n")
	}, "names written by the recovered keeper")
}

func waitHostsCond(t *testing.T, cond func() bool, what string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting: %s", what)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// kubelet's rewrite (os.WriteFile) truncates the file, then writes it: a
// keeper's read in between sees an empty file. The keeper must not write
// on it (its block alone, or a copy of kubelet's lines from earlier, would
// be lines that are not the restore's): it leaves the file alone, and puts
// the block back on kubelet's file once kubelet's write lands.
func TestHostAliasKeeper_EmptyReadMidKubeletRewriteWritesNothingUntilKubeletsWriteLands(t *testing.T) {
	old := hostAliasKeepInterval
	hostAliasKeepInterval = 10 * time.Millisecond
	t.Cleanup(func() { hostAliasKeepInterval = old })
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4242, kubeletHosts, 777)
	a := hostNamesTestAgent(t, base, 4242)
	aliases := []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}}
	if err := a.pointRestoredHostNames(base, 4242, 0, aliases, quietFabricLog()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { setFakeStart(t, base, 4242, 778) })
	// kubelet truncated the file; the keeper's next ticks read it empty.
	if err := os.Truncate(p, 0); err != nil {
		t.Fatal(err)
	}
	time.Sleep(5 * kubeletHostsReadTries * 20 * time.Millisecond) // several ticks' bounded retries
	if b, _ := os.ReadFile(p); len(b) != 0 {
		t.Fatalf("written on a file mid-rewrite:\n%s", b)
	}
	if err := os.WriteFile(p, []byte(kubeletHosts), 0o644); err != nil {
		t.Fatal(err)
	}
	// The block is appended after a blank line: it starts on a line of
	// its own whatever another writer added.
	want := kubeletHosts + "\n" + hostsBlockBegin + "\n10.1.0.10\tldr-0\n" + hostsBlockEnd + "\n"
	waitHostsCond(t, func() bool { b, _ := os.ReadFile(p); return string(b) == want }, "block back on kubelet's file")
}

// A read within a kubelet rewrite (empty) is tried again until kubelet's
// write lands; a file that is not kubelet's is refused after a bounded
// number of reads, never written on.
func TestEnsureHostAliases_RetriesARewriteAndRefusesAnotherFile(t *testing.T) {
	base := t.TempDir()
	p := fakeHostsProc(t, base, 42, "", 1)
	aliases := []hostAlias{{IP: "10.0.0.9", Names: []string{"x"}}}
	// kubelet's write lands right after the first read, which saw the
	// file empty: the retry, not the order of goroutines, finds it.
	var reads []int
	testHostsHooks.Store(&hostsHooks{pid: 42, read: func(cur []byte) {
		reads = append(reads, len(cur))
		if len(reads) == 1 {
			_ = os.WriteFile(p, []byte(kubeletHosts), 0o644)
		}
	}})
	t.Cleanup(func() { testHostsHooks.Store(nil) })
	_, err := ensureHostAliases(base, 42, 0, aliases)
	testHostsHooks.Store(nil)
	if len(reads) < 2 || reads[0] != 0 {
		t.Fatalf("reads %v: want an empty read, then another", reads)
	}
	want := kubeletHosts + "\n" + hostsBlockBegin + "\n10.0.0.9\tx\n" + hostsBlockEnd + "\n"
	if b, _ := os.ReadFile(p); err != nil || string(b) != want {
		t.Fatalf("after kubelet's write landed: %q (%v), want %q", b, err, want)
	}
	other := "127.0.0.1 localhost\n"
	if err := os.WriteFile(p, []byte(other), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ensureHostAliases(base, 42, 0, aliases); err == nil {
		t.Error("a file without kubelet's header written on")
	}
	if b, _ := os.ReadFile(p); string(b) != other {
		t.Errorf("a file without kubelet's header changed: %q", b)
	}
}

// resolveFirst is glibc's gethostbyname over a hosts file (files, the
// default "multi off"): the address of the first line naming name, names
// compared without case.
func resolveFirst(hosts, name string) string {
	for _, line := range strings.Split(hosts, "\n") {
		if i := strings.IndexByte(line, '#'); i >= 0 {
			line = line[:i]
		}
		f := strings.Fields(line)
		if len(f) < 2 || net.ParseIP(f[0]) == nil {
			continue // neither resolver takes a line without an address
		}
		for _, n := range f[1:] {
			if strings.EqualFold(n, name) {
				return f[0]
			}
		}
	}
	return ""
}

// resolveAll is Go's hosts-file lookup and glibc's getaddrinfo (files):
// every address of every line naming name, in file order, without case;
// getaddrinfo may reorder them (RFC 6724), so only one address is a win.
func resolveAll(hosts, name string) []string {
	var out []string
	for _, line := range strings.Split(hosts, "\n") {
		if i := strings.IndexByte(line, '#'); i >= 0 {
			line = line[:i]
		}
		f := strings.Fields(line)
		if len(f) < 2 || net.ParseIP(f[0]) == nil {
			continue // neither resolver takes a line without an address
		}
		for _, n := range f[1:] {
			if strings.EqualFold(n, name) && !slices.Contains(out, f[0]) {
				out = append(out, f[0])
			}
		}
	}
	return out
}

// A destination pod's own lines (kubelet's, a hostAliases entry, a
// sidecar's) may name a captured name with another address. glibc returns
// the first match and getaddrinfo and Go return every match, so no line the
// restore writes makes the restored peer the only answer. The restore fails:
// it writes nothing (no partial block), records nothing, keeps nothing, and
// its error names every colliding name. The pod then falls back (cachedir or
// a cold start).
func TestPointRestoredHostNames_DestinationCollisionFailsTheRestore(t *testing.T) {
	dest := kubeletHosts + "# Entries added by HostAliases.\n10.7.7.7\tLDR-0\tmetrics\n"
	aliases := []hostAlias{
		{IP: "10.1.0.10", Names: []string{"ldr-0.g-0.old.svc.cluster.local", "ldr-0"}},
		{IP: "10.1.0.11", Names: []string{"metrics", "wkr-0"}},
	}
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4242, dest, 777)
	a := hostNamesTestAgent(t, base, 4242)
	t.Cleanup(func() { setFakeStart(t, base, 4242, 778) })
	err := a.pointRestoredHostNames(base, 4242, 0, aliases, quietFabricLog())
	if err == nil {
		t.Fatal("a captured name the destination gives another address: restore went on, want it to fail")
	}
	for _, n := range []string{"ldr-0", "metrics"} {
		if !strings.Contains(err.Error(), n) {
			t.Errorf("error does not name the colliding name %s: %v", n, err)
		}
	}
	if b, _ := os.ReadFile(p); string(b) != dest {
		t.Errorf("the placeholder's /etc/hosts was written on a collision:\n%s", b)
	}
	if ents, _ := os.ReadDir(a.hostAliasRecordDir()); len(ents) != 0 {
		t.Errorf("a failed restore left %d keeper records", len(ents))
	}
	a.hostAliases.mu.Lock()
	kept := len(a.hostAliases.running)
	a.hostAliases.mu.Unlock()
	if kept != 0 {
		t.Errorf("a failed restore left %d keepers running", kept)
	}
}

// The destination's own line for the restored pod itself (same address) is
// no collision, and a name matched without case is one.
func TestPointRestoredHostNames_SameAddressIsNoCollision(t *testing.T) {
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4242, kubeletHosts, 777)
	a := hostNamesTestAgent(t, base, 4242)
	t.Cleanup(func() { setFakeStart(t, base, 4242, 778) })
	aliases := []hostAlias{
		{IP: "10.1.0.10", Names: []string{"ldr-0"}},
		{IP: "10.245.21.34", Names: []string{"DSV-0-decode-0-decode-ldr-0"}},
	}
	if err := a.pointRestoredHostNames(base, 4242, 0, aliases, quietFabricLog()); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(p)
	for _, al := range aliases {
		for _, n := range al.Names {
			if got := resolveFirst(string(b), n); !strings.EqualFold(got, al.IP) {
				t.Errorf("glibc first match for %s: %s, want %s", n, got, al.IP)
			}
			if got := resolveAll(string(b), n); !reflect.DeepEqual(got, []string{al.IP}) {
				t.Errorf("getaddrinfo/Go for %s: %v, want %s alone", n, got, al.IP)
			}
		}
	}
	other := kubeletHosts + "10.9.9.9 dsv-0-DECODE-0-decode-ldr-0\n"
	fakeHostsProc(t, base, 4343, other, 1)
	t.Cleanup(func() { setFakeStart(t, base, 4343, 2) })
	if err := a.pointRestoredHostNames(base, 4343, 0, aliases, quietFabricLog()); err == nil {
		t.Error("a name another line gives another address, in other case: written, want a collision")
	}
}

// The wiring: Restore itself fails on a collision, with the collision as
// its reason, before anything else of the restore runs.
func TestRestore_DestinationCollisionIsTheFailureReason(t *testing.T) {
	base := t.TempDir()
	dest := kubeletHosts + "10.7.7.7\tldr-0\n"
	p := fakeHostsProc(t, base, 4242, dest, 777)
	a := hostNamesTestAgent(t, base, 4242)
	t.Cleanup(func() { setFakeStart(t, base, 4242, 778) })
	err := restoreIntoFakePlaceholder(t, a, 4242, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0", "wkr-0"}}})
	if err == nil || strings.Contains(err.Error(), "test-not-run") || !strings.Contains(err.Error(), "ldr-0") {
		t.Fatalf("restore: %v, want it to fail on the collision of ldr-0", err)
	}
	if b, _ := os.ReadFile(p); string(b) != dest {
		t.Errorf("the placeholder's /etc/hosts was written on a collision:\n%s", b)
	}
}

// After the restore, a sidecar may claim a restored name for another
// address. The keeper never writes a partial block: it leaves the file as
// it is and says which name collides.
func TestHostAliasKeeper_WritesNoPartialBlockOnALaterCollision(t *testing.T) {
	old := hostAliasKeepInterval
	hostAliasKeepInterval = 10 * time.Millisecond
	t.Cleanup(func() { hostAliasKeepInterval = old })
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4242, kubeletHosts, 777)
	a := hostNamesTestAgent(t, base, 4242)
	l, logged := logrustest.NewNullLogger()
	aliases := []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0", "wkr-0"}}}
	if err := a.pointRestoredHostNames(base, 4242, 0, aliases, logrus.NewEntry(l)); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { setFakeStart(t, base, 4242, 778) })
	f, err := os.OpenFile(p, os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = f.WriteString("10.8.8.8 WKR-0\n")
	_ = f.Close()
	want, _ := os.ReadFile(p)
	waitHostsCond(t, func() bool {
		for _, e := range logged.AllEntries() {
			if e.Level == logrus.WarnLevel && e.Data[logrus.ErrorKey] != nil && strings.Contains(fmt.Sprint(e.Data[logrus.ErrorKey]), "wkr-0") {
				return true
			}
		}
		return false
	}, "the keeper says wkr-0 collides")
	time.Sleep(10 * hostAliasKeepInterval)
	if b, _ := os.ReadFile(p); string(b) != string(want) {
		t.Errorf("the keeper rewrote the file on a collision:\n%s\nwant:\n%s", b, want)
	}
}

// Only the restore's own block is ever written: a line a sidecar adds
// after the restore, before or after the block, with or without a final
// newline or with CRLF, stays byte for byte across the keeper's ticks, and
// across the keeper putting the block back after kubelet rewrites the file.
func TestHostAliasKeeper_KeepsASidecarsLaterAddition(t *testing.T) {
	old := hostAliasKeepInterval
	hostAliasKeepInterval = 10 * time.Millisecond
	t.Cleanup(func() { hostAliasKeepInterval = old })
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4242, kubeletHosts, 777)
	a := hostNamesTestAgent(t, base, 4242)
	aliases := []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}}
	if err := a.pointRestoredHostNames(base, 4242, 0, aliases, quietFabricLog()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { setFakeStart(t, base, 4242, 778) })
	block := hostsBlockBegin + "\n10.1.0.10\tldr-0\n" + hostsBlockEnd + "\n"
	for _, sidecar := range []string{
		kubeletHosts + "10.9.9.1\tbefore\r\n" + block + "10.9.9.2 after\r\n10.9.9.3 nonl",
		kubeletHosts + block + "10.9.9.4\tmesh-alias\n",
	} {
		if err := os.WriteFile(p, []byte(sidecar), 0o644); err != nil {
			t.Fatal(err)
		}
		time.Sleep(10 * hostAliasKeepInterval)
		if b, _ := os.ReadFile(p); string(b) != sidecar {
			t.Fatalf("a sidecar's addition was changed by the keeper:\n%q\nwant:\n%q", b, sidecar)
		}
	}
	// kubelet rewrites the file (its lines only); a sidecar then adds one.
	// The block comes back after them, and the sidecar's line stays.
	rewritten := kubeletHosts + "10.9.9.5\tlate\n"
	if err := os.WriteFile(p, []byte(rewritten), 0o644); err != nil {
		t.Fatal(err)
	}
	waitHostsCond(t, func() bool { b, _ := os.ReadFile(p); return string(b) == rewritten+"\n"+block }, "block put back after the sidecar's line")
}

// kubelet's rewrite truncates the file, then writes it: a capture's read in
// between sees an empty file. That is not a pod without names: the capture
// cannot say what the pod's names are.
func TestCapturedHostNames_EmptyFileMidRewriteIsAnError(t *testing.T) {
	base := t.TempDir()
	fakeHostsProc(t, base, 42, "", 1)
	if got, err := capturedHostNames(base, 42, "10.245.21.34"); err == nil {
		t.Errorf("empty hosts file: names %v, want an error", got)
	}
}

// A sidecar's line added between the restore's look at the file and its
// write is kept: the restore never writes over what it did not read.
func TestEnsureHostAliases_KeepsALineAddedBeforeTheWrite(t *testing.T) {
	base := t.TempDir()
	p := fakeHostsProc(t, base, 42, kubeletHosts, 1)
	before, _ := os.Stat(p)
	const sidecar = "10.9.9.9\tmesh-peer\n"
	testHostsHooks.Store(&hostsHooks{pid: 42, beforeWrite: func() {
		f, err := os.OpenFile(p, os.O_APPEND|os.O_WRONLY, 0)
		if err != nil {
			t.Error(err)
			return
		}
		_, _ = f.WriteString(sidecar)
		_ = f.Close()
	}})
	t.Cleanup(func() { testHostsHooks.Store(nil) })
	if _, err := ensureHostAliases(base, 42, 0, []hostAlias{{IP: "10.0.0.9", Names: []string{"ldr-0"}}}); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(p)
	if !strings.Contains(string(b), sidecar) {
		t.Errorf("the sidecar's line added before the write was lost:\n%s", b)
	}
	if got := resolveAll(string(b), "ldr-0"); !reflect.DeepEqual(got, []string{"10.0.0.9"}) {
		t.Errorf("ldr-0 -> %v\n%s", got, b)
	}
	if after, _ := os.Stat(p); !os.SameFile(before, after) {
		t.Error("hosts file replaced: a bind mount would keep the old inode")
	}
}

// A block of the restore's that is there but not as wanted is never
// rewritten (a rewrite could drop another writer's line): refused.
func TestEnsureHostAliases_RefusesToRewriteADifferentBlock(t *testing.T) {
	base := t.TempDir()
	cur := kubeletHosts + hostsBlockBegin + "\n10.0.0.8\tldr-0\n" + hostsBlockEnd + "\n10.9.9.9 after\n"
	p := fakeHostsProc(t, base, 42, cur, 1)
	if _, err := ensureHostAliases(base, 42, 0, []hostAlias{{IP: "10.0.0.9", Names: []string{"ldr-0"}}}); err == nil {
		t.Error("a different block rewritten, want a refusal")
	}
	if b, _ := os.ReadFile(p); string(b) != cur {
		t.Errorf("file changed:\n%s", b)
	}
}

// Names match without case in the group plan as in both resolvers.
func TestGroupHostAliases_NameCaseVariantsAreOneName(t *testing.T) {
	if _, err := groupHostAliases([][]string{{"Peer"}, {"peer"}}, []string{"10.0.0.1", "10.0.0.2"}); err == nil {
		t.Error("one name in two cases at two addresses: accepted, want ambiguous")
	}
	got, err := groupHostAliases([][]string{{"Peer", "peer"}}, []string{"10.0.0.1"})
	if err != nil || len(got) != 1 || len(got[0].Names) != 1 {
		t.Errorf("case variants on one pod: %v (%v), want one name", got, err)
	}
}

// Go's resolver drops a trailing dot: "a.b." and "a.b" are one name.
func TestWithHostAliases_TrailingDotIsTheSameName(t *testing.T) {
	for _, tc := range []struct{ dest, captured string }{
		{"ldr-0.g.ns.svc.cluster.local.", "ldr-0.g.ns.svc.cluster.local"},
		{"ldr-0.g.ns.svc.cluster.local", "ldr-0.g.ns.svc.cluster.local."},
	} {
		hosts := kubeletHosts + "10.7.7.7 " + tc.dest + "\n"
		if _, err := withHostAliases([]byte(hosts), []hostAlias{{IP: "10.0.0.9", Names: []string{tc.captured}}}); err == nil {
			t.Errorf("dest %q, captured %q: no collision", tc.dest, tc.captured)
		}
	}
}

// A block that would take the file past the read bound is refused: the
// keeper could never read the file back.
func TestWithHostAliases_OutputWithinTheReadBound(t *testing.T) {
	hosts := kubeletHosts + "# " + strings.Repeat("y", maxHostsBytes-len(kubeletHosts)-4) + "\n"
	if len(hosts) > maxHostsBytes {
		t.Fatalf("setup: %d bytes", len(hosts))
	}
	if out, err := withHostAliases([]byte(hosts), []hostAlias{{IP: "10.0.0.9", Names: []string{"n"}}}); err == nil {
		t.Errorf("%d bytes out, over the %d-byte bound: want an error", len(out), maxHostsBytes)
	}
}

// Host-alias records outlive a data root change, forward and back: the
// agent after it takes up the keeping.
func TestHostAliasRecordsAfterTheRootChanged(t *testing.T) {
	old := hostAliasKeepInterval
	hostAliasKeepInterval = 10 * time.Millisecond
	t.Cleanup(func() { hostAliasKeepInterval = old })
	for _, tc := range []struct {
		name          string
		before, after func(state, r1, r2 string) Config
	}{
		{"older agent, then a new root", func(_, r1, _ string) Config { return Config{CheckpointDir: r1} },
			func(state, r1, r2 string) Config {
				return Config{CheckpointDir: r2, RecordDir: state, PreviousCheckpointDirs: []string{r1}}
			}},
		{"rolled back to the old root and image", func(state, r1, r2 string) Config {
			return Config{CheckpointDir: r2, RecordDir: state, PreviousCheckpointDirs: []string{r1}}
		}, func(_, r1, _ string) Config { return Config{CheckpointDir: r1} }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			state, r1, r2 := t.TempDir(), t.TempDir(), t.TempDir()
			base := t.TempDir()
			p := fakeHostsProc(t, base, 4242, kubeletHosts, 777)
			t.Cleanup(func() { setFakeStart(t, base, 4242, 778) })
			before := &Agent{config: tc.before(state, r1, r2)}
			if err := before.writeHostAliasRecord(hostAliasRecord{PID: 4242, Start: 777,
				Aliases: []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}}}); err != nil {
				t.Fatal(err)
			}
			after := &Agent{config: tc.after(state, r1, r2)}
			after.recoverHostAliasKeepers(base, quietFabricLog())
			waitHostsCond(t, func() bool {
				b, _ := os.ReadFile(p)
				return strings.Contains(string(b), "10.1.0.10\tldr-0\n")
			}, "names kept by the agent after the root change")
		})
	}
}

// kubelet's rewrite (open with O_TRUNC, then one write at offset 0) can
// land around the restore's append: the append goes onto the emptied
// file, and kubelet's write then covers its first bytes, leaving the tail
// of the block after kubelet's lines. That partial block is repaired by
// the same call or the next one (one keeper tick), append-only: every name
// then resolves to its restored peer alone, and kubelet's lines stay.
func TestEnsureHostAliases_RepairsABlockKubeletsRewriteCut(t *testing.T) {
	long := strings.TrimSuffix(strings.Repeat(strings.Repeat("a", 60)+".", 5), ".")
	aliases := []hostAlias{
		{IP: "10.1.0.10", Names: []string{long, "ldr-0"}},
		{IP: "10.1.0.11", Names: []string{"wkr-0"}},
		{IP: "10.1.0.12", Names: []string{"wkr-1"}},
	}
	whole, err := withHostAliases([]byte(kubeletHosts), aliases)
	if err != nil {
		t.Fatal(err)
	}
	block := whole[len(kubeletHosts):]
	if len(block) <= len(kubeletHosts) || len(kubeletHosts) <= len(hostsBlockBegin)+len("10.1.0.10\t") {
		t.Fatalf("setup: kubelet's write must end inside the long name (%d, %d)", len(kubeletHosts), len(block))
	}
	check := func(t *testing.T, p string) {
		t.Helper()
		b, _ := os.ReadFile(p)
		s := string(b)
		if !strings.HasPrefix(s, kubeletHosts) || !strings.Contains(s, string(block)) {
			t.Fatalf("not repaired to kubelet's lines and the whole block:\n%s", s)
		}
		for _, a := range aliases {
			for _, n := range a.Names {
				if got := resolveFirst(s, n); got != a.IP {
					t.Errorf("glibc first match for %s: %q, want %s", n, got, a.IP)
				}
				if got := resolveAll(s, n); !reflect.DeepEqual(got, []string{a.IP}) {
					t.Errorf("getaddrinfo/Go for %s: %v, want %s alone", n, got, a.IP)
				}
			}
		}
	}

	t.Run("cut within the call", func(t *testing.T) {
		base := t.TempDir()
		p := fakeHostsProc(t, base, 77, kubeletHosts, 1)
		once := false
		testHostsHooks.Store(&hostsHooks{pid: 77,
			beforeWrite: func() {
				if !once {
					_ = os.Truncate(p, 0) // kubelet's open(O_TRUNC)
				}
			},
			afterWrite: func() {
				if once {
					return
				}
				once = true
				f, err := os.OpenFile(p, os.O_WRONLY, 0) // kubelet's write, at offset 0
				if err != nil {
					t.Error(err)
					return
				}
				_, _ = f.WriteAt([]byte(kubeletHosts), 0)
				_ = f.Close()
			}})
		t.Cleanup(func() { testHostsHooks.Store(nil) })
		// The same call reads the cut back and repairs it.
		if _, err := ensureHostAliases(base, 77, 0, aliases); err != nil {
			t.Fatalf("the call around the cut: %v", err)
		}
		testHostsHooks.Store(nil)
		check(t, p)
	})

	t.Run("cut after the read-back", func(t *testing.T) {
		base := t.TempDir()
		cut := kubeletHosts + string(block[len(kubeletHosts):])
		p := fakeHostsProc(t, base, 78, cut, 1)
		if _, err := ensureHostAliases(base, 78, 0, aliases); err != nil {
			t.Fatalf("one tick: %v", err)
		}
		check(t, p)
	})
}

// A cut that leaves a line naming a restored name with a wrong address (a
// digit of the address covered) cannot be repaired by appending: refused
// and reported, the file left as it is.
func TestEnsureHostAliases_RefusesACutThatMisnamesAPeer(t *testing.T) {
	base := t.TempDir()
	cut := kubeletHosts + "0.1.0.10\tldr-0\n" + hostsBlockEnd + "\n"
	p := fakeHostsProc(t, base, 79, cut, 1)
	_, err := ensureHostAliases(base, 79, 0, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}})
	if err == nil || !strings.Contains(err.Error(), "ldr-0") {
		t.Errorf("a misnamed peer: %v, want an error naming ldr-0", err)
	}
	if b, _ := os.ReadFile(p); string(b) != cut {
		t.Errorf("file changed:\n%s", b)
	}
}

// Go's resolver takes a scoped IPv6 line (netip.ParseAddr keeps the zone):
// a destination line giving a captured name one is a collision.
func TestWithHostAliases_ScopedIPv6IsACollision(t *testing.T) {
	hosts := kubeletHosts + "fe80::1%eth0 ldr-0\n"
	if _, err := withHostAliases([]byte(hosts), []hostAlias{{IP: "10.0.0.9", Names: []string{"ldr-0"}}}); err == nil {
		t.Error("a scoped IPv6 line for ldr-0: no collision")
	}
}

// A sidecar's line added without a final newline between the read and the
// append: the block still starts on its own line, and the sidecar's line
// stays whole.
func TestEnsureHostAliases_BlockStartsOnItsOwnLineAfterAnUnterminatedAddition(t *testing.T) {
	base := t.TempDir()
	p := fakeHostsProc(t, base, 80, kubeletHosts, 1)
	testHostsHooks.Store(&hostsHooks{pid: 80, beforeWrite: func() {
		f, err := os.OpenFile(p, os.O_APPEND|os.O_WRONLY, 0)
		if err != nil {
			t.Error(err)
			return
		}
		_, _ = f.WriteString("10.9.9.9 mesh-peer")
		_ = f.Close()
	}})
	t.Cleanup(func() { testHostsHooks.Store(nil) })
	aliases := []hostAlias{{IP: "10.0.0.9", Names: []string{"ldr-0"}}}
	if _, err := ensureHostAliases(base, 80, 0, aliases); err != nil {
		t.Fatal(err)
	}
	testHostsHooks.Store(nil)
	b, _ := os.ReadFile(p)
	if n := strings.Count(string(b), hostsBlockBegin); n != 1 {
		t.Errorf("%d blocks, want 1:\n%s", n, b)
	}
	if !strings.Contains(string(b), "\n"+hostsBlockBegin+"\n") {
		t.Errorf("the block's first line is not its own:\n%s", b)
	}
	if got := resolveAll(string(b), "mesh-peer"); !reflect.DeepEqual(got, []string{"10.9.9.9"}) {
		t.Errorf("the sidecar's line: mesh-peer -> %v\n%s", got, b)
	}
}

// A record the agent cannot read at startup is kept (a later start may
// read it), not taken for an invalid one and deleted.
func TestRecoverHostAliasKeepers_KeepsAnUnreadableRecord(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores file permissions")
	}
	base := t.TempDir()
	fakeHostsProc(t, base, 4242, kubeletHosts, 777)
	t.Cleanup(func() { setFakeStart(t, base, 4242, 778) })
	a := hostNamesTestAgent(t, base, 4242)
	if err := a.writeHostAliasRecord(hostAliasRecord{PID: 4242, Start: 777, Aliases: []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}}}); err != nil {
		t.Fatal(err)
	}
	rec := filepath.Join(a.hostAliasRecordDir(), "4242-777.json")
	if err := os.Chmod(rec, 0); err != nil {
		t.Fatal(err)
	}
	a.recoverHostAliasKeepers(base, quietFabricLog())
	if _, err := os.Lstat(rec); err != nil {
		t.Errorf("an unreadable record was removed: %v", err)
	}
}

// The block's leading newline counts toward the read bound: an append that
// would take the file one byte past it is refused, the file left as it is.
func TestEnsureHostAliases_SeparatorWithinTheReadBound(t *testing.T) {
	aliases := []hostAlias{{IP: "10.0.0.9", Names: []string{"n"}}}
	block := hostsBlockBegin + "\n10.0.0.9\tn\n" + hostsBlockEnd + "\n"
	pad := maxHostsBytes - len(kubeletHosts) - len(block) - len("# \n")
	hosts := kubeletHosts + "# " + strings.Repeat("y", pad) + "\n"
	if out, err := withHostAliases([]byte(hosts), aliases); err != nil || len(out) != maxHostsBytes {
		t.Fatalf("setup: %d bytes (%v), want exactly %d", len(out), err, maxHostsBytes)
	}
	base := t.TempDir()
	p := fakeHostsProc(t, base, 81, hosts, 1)
	if _, err := ensureHostAliases(base, 81, 0, aliases); err == nil {
		t.Error("an append past the read bound: no error")
	}
	if b, _ := os.ReadFile(p); string(b) != hosts {
		t.Errorf("file changed (%d bytes)", len(b))
	}
}

// The placeholder's pid is taken by another process between the restore's
// check of it and its write: the block goes to the placeholder's file or
// nowhere, never into the other process's /etc/hosts.
func TestPointRestoredHostNames_PidTakenBeforeTheWriteLeavesTheOtherFileAlone(t *testing.T) {
	base := t.TempDir()
	old := fakeHostsProc(t, base, 4343, kubeletHosts, 777)
	a := hostNamesTestAgent(t, base, 4343)
	other := kubeletHosts + "10.5.5.5\tsomeone-else\n"
	swapped := false
	testHostsHooks.Store(&hostsHooks{pid: 4343, read: func([]byte) {
		if swapped {
			return
		}
		swapped = true
		// The placeholder ends; pid 4343 now belongs to another pod's
		// container, started later, with its own kubelet file.
		if err := os.Rename(filepath.Join(base, "4343"), filepath.Join(base, "4343-ended")); err != nil {
			t.Error(err)
		}
		fakeHostsProc(t, base, 4343, other, 999)
	}})
	t.Cleanup(func() { testHostsHooks.Store(nil); setFakeStart(t, base, 4343, 1000) })
	_ = a.pointRestoredHostNames(base, 4343, 0, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}}, quietFabricLog())
	testHostsHooks.Store(nil)
	if b, _ := os.ReadFile(filepath.Join(base, "4343", "root", "etc", "hosts")); string(b) != other {
		t.Errorf("another process's /etc/hosts was written:\n%s", b)
	}
	_ = old
}

// The keeper proves the placeholder at each check: a pid another process
// holds (another start time) is the placeholder gone; nothing is written,
// and ensureHostAliases says so.
func TestEnsureHostAliases_AnotherProcessUnderThePidIsGone(t *testing.T) {
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4444, kubeletHosts, 999)
	_, err := ensureHostAliases(base, 4444, 777, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}})
	if !errors.Is(err, errPlaceholderGone) {
		t.Errorf("another process under the pid: %v, want errPlaceholderGone", err)
	}
	if b, _ := os.ReadFile(p); string(b) != kubeletHosts {
		t.Errorf("written:\n%s", b)
	}
}

// The startup wiring: Run's recovery (recoverAtStart) takes up the keeping
// of a placeholder an earlier run of the agent recorded, and Run calls it.
func TestRecoverAtStart_TakesUpHostAliasKeeping(t *testing.T) {
	old := hostAliasKeepInterval
	hostAliasKeepInterval = 10 * time.Millisecond
	t.Cleanup(func() { hostAliasKeepInterval = old })
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4545, kubeletHosts, 777)
	a := hostNamesTestAgent(t, base, 4545)
	// The placeholder ends, and the keeper is gone before the fixture is
	// removed (cleanups run last-registered first).
	t.Cleanup(func() {
		setFakeStart(t, base, 4545, 778)
		deadline := time.Now().Add(5 * time.Second)
		for {
			a.hostAliases.mu.Lock()
			n := len(a.hostAliases.running)
			a.hostAliases.mu.Unlock()
			if n == 0 {
				return
			}
			if time.Now().After(deadline) {
				t.Error("the keeper still runs after the placeholder ended")
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
	})
	if err := a.writeHostAliasRecord(hostAliasRecord{PID: 4545, Start: 777, Aliases: []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}}}); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	a.recoverAtStart(ctx)
	waitHostsCond(t, func() bool {
		b, _ := os.ReadFile(p)
		return strings.Contains(string(b), "10.1.0.10\tldr-0\n")
	}, "names kept after the agent's start")

	fset := token.NewFileSet()
	af, err := parser.ParseFile(fset, "agent.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	// Run recovers before it serves: the call comes before any server
	// start (a call named Serve or ListenAndServe).
	var recoverAt, serveAt token.Pos
	for _, d := range af.Decls {
		if fn, ok := d.(*ast.FuncDecl); ok && fn.Name.Name == "Run" && fn.Recv != nil {
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				if c, ok := n.(*ast.CallExpr); ok {
					if s, ok := c.Fun.(*ast.SelectorExpr); ok {
						switch {
						case s.Sel.Name == "recoverAtStart" && recoverAt == 0:
							recoverAt = c.Pos()
						case strings.HasSuffix(s.Sel.Name, "Serve") && serveAt == 0:
							serveAt = c.Pos()
						}
					}
				}
				return true
			})
		}
	}
	if recoverAt == 0 {
		t.Error("Agent.Run does not call recoverAtStart")
	}
	if serveAt == 0 || recoverAt > serveAt {
		t.Errorf("Agent.Run serves before it recovers (recoverAtStart at %v, serve at %v)", fset.Position(recoverAt), fset.Position(serveAt))
	}
}

// A /proc that cannot be inspected for another reason than the process
// being gone (permission, no free descriptors) is not the placeholder
// gone: nothing is written, and the error is not errPlaceholderGone (the
// keeper keeps its record and tries again).
func TestEnsureHostAliases_UninspectableProcIsNotGone(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores file permissions")
	}
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4646, kubeletHosts, 777)
	stat := filepath.Join(base, "4646", "stat")
	if err := os.Chmod(stat, 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(stat, 0o644) })
	_, err := ensureHostAliases(base, 4646, 777, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}})
	if err == nil || errors.Is(err, errPlaceholderGone) {
		t.Errorf("unreadable stat: %v, want an error that is not errPlaceholderGone", err)
	}
	if b, _ := os.ReadFile(p); string(b) != kubeletHosts {
		t.Errorf("written:\n%s", b)
	}
}

// The restore's first write goes to the placeholder it found (its start
// time) or nowhere: a later process under the pid is the placeholder gone.
func TestPointRestoredHostNames_WritesOnlyIntoThePlaceholderFound(t *testing.T) {
	base := t.TempDir()
	p := fakeHostsProc(t, base, 4747, kubeletHosts, 999)
	a := hostNamesTestAgent(t, base, 4747)
	err := a.pointRestoredHostNames(base, 4747, 777, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0"}}}, quietFabricLog())
	if !errors.Is(err, errPlaceholderGone) {
		t.Errorf("another process under the placeholder's pid: %v, want errPlaceholderGone", err)
	}
	if b, _ := os.ReadFile(p); string(b) != kubeletHosts {
		t.Errorf("written:\n%s", b)
	}
}

// A name the capture could not complete (a Service's, InClusterDomain) is
// completed with the domain of the restored pod's resolver search list
// before it is written; a resolver without one fails the restore and
// leaves /etc/hosts as it was. The request's aliases are not changed.
func TestCompleteClusterDomain_FromThePlaceholdersResolver(t *testing.T) {
	base := t.TempDir()
	p := fakeHostsProc(t, base, 7, kubeletHosts, 1)
	resolv := filepath.Join(filepath.Dir(p), "resolv.conf")
	if err := os.WriteFile(resolv, []byte("search sr-b.svc.example.org svc.example.org example.org\nnameserver 10.96.0.10\noptions ndots:5\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	a := []hostAlias{{IP: "10.96.1.10", Names: []string{"backend.sr-a", "backend.sr-a.svc"}, InClusterDomain: []string{"backend.sr-a.svc"}}}
	got, err := completeClusterDomain(base, 7, 1, a)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"backend.sr-a", "backend.sr-a.svc", "backend.sr-a.svc.example.org"}; len(got) != 1 || !reflect.DeepEqual(got[0].Names, want) || got[0].InClusterDomain != nil {
		t.Fatalf("completed = %+v, want names %v", got, want)
	}
	if !reflect.DeepEqual(a[0].Names, []string{"backend.sr-a", "backend.sr-a.svc"}) {
		t.Errorf("the request's aliases were changed: %v", a[0].Names)
	}
	if _, err := ensureHostAliases(base, 7, 1, got); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(p); !strings.Contains(string(b), "10.96.1.10\tbackend.sr-a backend.sr-a.svc backend.sr-a.svc.example.org\n") {
		t.Errorf("hosts:\n%s", b)
	}

	// No svc.<domain> search entry: refused, nothing completed.
	if err := os.WriteFile(resolv, []byte("nameserver 8.8.8.8\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := completeClusterDomain(base, 7, 1, a); err == nil || !strings.Contains(err.Error(), "cluster domain") {
		t.Errorf("a resolver without the cluster domain: %v, want a failure", err)
	}
	// Another process at the pid (another start time): refused.
	if _, err := completeClusterDomain(base, 7, 2, a); !errors.Is(err, errPlaceholderGone) {
		t.Errorf("another process at the pid: %v, want errPlaceholderGone", err)
	}
	// Nothing to complete: no read at all, the aliases as they are.
	plain := []hostAlias{{IP: "10.0.0.9", Names: []string{"ldr-0"}}}
	if got, err := completeClusterDomain(base, 99, 0, plain); err != nil || !reflect.DeepEqual(got, plain) {
		t.Errorf("no InClusterDomain: %v (%v), want the aliases unchanged", got, err)
	}
}
