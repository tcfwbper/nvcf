// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// A threaded subtree under a threaded-domain root is not read: its
// cgroup.procs is not readable (here: a directory in its place, which
// a read fails on), and the root's lists its processes. A domain child
// that cannot be read still fails closed.
func TestCgroupPIDs_SkipsAThreadedSubtree(t *testing.T) {
	root := t.TempDir()
	write := func(rel, body string) {
		t.Helper()
		p := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("cgroup.procs", "10\n11\n")
	write("cgroup.type", "domain threaded\n")
	write("t1/cgroup.type", "threaded\n")
	if err := os.MkdirAll(filepath.Join(root, "t1", "cgroup.procs"), 0o755); err != nil { // unreadable as a file
		t.Fatal(err)
	}
	write("td/cgroup.type", "domain threaded\n") // a threaded domain of its own: read
	write("td/cgroup.procs", "20\n")
	pids, err := cgroupPIDs(root)
	if err != nil || !slices.Equal(pids, []int{10, 11, 20}) {
		t.Fatalf("cgroupPIDs = %v, %v; want the threaded domains' [10 11 20]", pids, err)
	}
	write("d1/cgroup.type", "domain\n")
	if err := os.MkdirAll(filepath.Join(root, "d1", "cgroup.procs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := cgroupPIDs(root); err == nil {
		t.Error("an unreadable domain child passed")
	}
}
