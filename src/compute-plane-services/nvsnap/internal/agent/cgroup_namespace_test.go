// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// An agent in a private cgroup namespace (the default for a container on
// cgroup v2) reads another container's cgroup relative to its own: the
// path is read again in the host's cgroup namespace, and a capture only
// fails closed when that cannot be done.

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

func writeProcCgroup(t *testing.T, content string) (string, int) {
	t.Helper()
	base := t.TempDir()
	pid := 4242
	dir := filepath.Join(base, strconv.Itoa(pid))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "cgroup"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return base, pid
}

func stubHostCgroupNS(t *testing.T, content string, err error) *int {
	t.Helper()
	saved := readCgroupInHostNS
	t.Cleanup(func() { readCgroupInHostNS = saved })
	calls := 0
	readCgroupInHostNS = func(string, int) ([]byte, error) {
		calls++
		return []byte(content), err
	}
	return &calls
}

const hostScope = "/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod1a2b.slice/cri-containerd-abc.scope"

func TestProcessCgroup_PrivateCgroupNamespaceReadsTheHostsView(t *testing.T) {
	base, pid := writeProcCgroup(t, "0::/../../kubepods-burstable-pod1a2b.slice/cri-containerd-abc.scope\n")
	calls := stubHostCgroupNS(t, "0::"+hostScope+"\n", nil)
	got, err := processCgroup(base, pid)
	if err != nil || got != hostScope {
		t.Fatalf("processCgroup = %q, %v; want the host's view %q", got, err, hostScope)
	}
	if *calls != 1 {
		t.Errorf("host namespace read %d times, want 1", *calls)
	}
	if cg, err := containerCgroup(got); err != nil || cg != hostScope {
		t.Errorf("containerCgroup(%q) = %q, %v", got, cg, err)
	}
}

func TestProcessCgroup_HostCgroupNamespaceIsReadOnce(t *testing.T) {
	base, pid := writeProcCgroup(t, "0::"+hostScope+"/init\n")
	calls := stubHostCgroupNS(t, "", errors.New("must not be read"))
	if got, err := processCgroup(base, pid); err != nil || got != hostScope+"/init" {
		t.Fatalf("processCgroup = %q, %v", got, err)
	}
	if *calls != 0 {
		t.Errorf("host namespace read %d times for a path already the host's", *calls)
	}
}

// Fails closed only on a real error: the host's namespace cannot be
// entered, or still shows a path outside it.
func TestProcessCgroup_FailsClosedWhenTheHostsViewCannotBeRead(t *testing.T) {
	base, pid := writeProcCgroup(t, "0::/../x/cri-containerd-abc.scope\n")
	stubHostCgroupNS(t, "", errors.New("operation not permitted"))
	if got, err := processCgroup(base, pid); err == nil {
		t.Errorf("processCgroup = %q, nil; want an error", got)
	}
	stubHostCgroupNS(t, "0::/../x\n", nil)
	if got, err := processCgroup(base, pid); err == nil {
		t.Errorf("processCgroup = %q, nil for a path outside the host's namespace", got)
	}
}

// A hybrid host (v1 controllers beside the unified hierarchy) has a v2
// entry and resolves. A v1-only host has none: cgroup v2 is a prerequisite
// (docs/operate/INSTALL.md), so it is an error, never a guessed path.
func TestProcessCgroup_HybridResolvesAndV1OnlyIsAnError(t *testing.T) {
	stubHostCgroupNS(t, "", errors.New("must not be read"))
	base, pid := writeProcCgroup(t, "12:memory:"+hostScope+"\n1:name=systemd:"+hostScope+"\n0::"+hostScope+"\n")
	if got, err := processCgroup(base, pid); err != nil || got != hostScope {
		t.Errorf("hybrid: processCgroup = %q, %v", got, err)
	}
	base, pid = writeProcCgroup(t, "12:memory:"+hostScope+"\n1:name=systemd:"+hostScope+"\n")
	if got, err := processCgroup(base, pid); err == nil {
		t.Errorf("v1 only: processCgroup = %q, nil; want an error", got)
	}
}
