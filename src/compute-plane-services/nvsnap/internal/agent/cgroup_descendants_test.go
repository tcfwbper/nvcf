// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// Pass-17 review, finding 5: CRIU dumps a container's whole process tree,
// so the checks before a capture read every process of the container: those
// of its cgroup and of every cgroup below it (a delegated layout, where
// the engine moves its workers into child cgroups).

// fakeCgroups writes cgroup.procs files under root: each key is a cgroup
// path relative to root, its value the file's contents.
func fakeCgroups(t *testing.T, root string, procs map[string]string) {
	t.Helper()
	for dir, body := range procs {
		d := filepath.Join(root, dir)
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(d, "cgroup.procs"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestCgroupPIDs_IncludesDescendantCgroups(t *testing.T) {
	root := t.TempDir()
	fakeCgroups(t, root, map[string]string{
		".":                 "100\n",
		"workers":           "",
		"workers/rank-0":    "200\n201\n",
		"workers/rank-0/io": "300\n",
	})
	if err := os.WriteFile(filepath.Join(root, "memory.max"), []byte("max\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := cgroupPIDs(root)
	if err != nil {
		t.Fatal(err)
	}
	slices.Sort(got)
	if want := []int{100, 200, 201, 300}; !slices.Equal(got, want) {
		t.Errorf("processes %v, want %v: a worker in a child cgroup is missed", got, want)
	}
}

// A descendant cgroup whose processes cannot be read is an error: a check
// over an incomplete list would pass a process it never read.
func TestCgroupPIDs_UnreadableDescendantIsAnError(t *testing.T) {
	root := t.TempDir()
	fakeCgroups(t, root, map[string]string{".": "100\n"})
	// A cgroup.procs that cannot be read as a file.
	if err := os.MkdirAll(filepath.Join(root, "workers", "cgroup.procs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if pids, err := cgroupPIDs(root); err == nil {
		t.Errorf("processes %v with a child cgroup unread, want an error", pids)
	}
}

// The wiring: the capture's list of a container's processes
// (containerPIDs, from its init's cgroup) includes a worker in a nested
// cgroup.
func TestContainerPIDs_DelegatedCgroupLayout(t *testing.T) {
	root, proc := t.TempDir(), t.TempDir()
	saved := cgroupRoot
	t.Cleanup(func() { cgroupRoot = saved })
	cgroupRoot = func() string { return root }
	const cg = "/kubepods.slice/pod1/cri-ctr"
	fakeCgroups(t, root, map[string]string{
		cg:                    "4242\n",
		cg + "/engine":        "4300\n",
		cg + "/engine/worker": "4301\n",
	})
	if err := os.MkdirAll(filepath.Join(proc, "4242"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(proc, "4242", "cgroup"), []byte("0::"+cg+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	pids, err := containerPIDs(proc, 4242)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []int{4242, 4300, 4301} {
		if !slices.Contains(pids, want) {
			t.Errorf("processes %v lack %d", pids, want)
		}
	}
}
