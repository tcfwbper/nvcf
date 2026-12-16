// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// exitingGroupHelperEnv makes this test binary a multi-threaded process
// with touched memory that calls exit_group(2) from its main thread: the
// ordinary end of any process (a probe, a tool, a worker being replaced).
const exitingGroupHelperEnv = "NVSNAP_TEST_GROUP_EXITS"

func init() {
	if os.Getenv(exitingGroupHelperEnv) != "1" {
		return
	}
	b := make([]byte, 256<<20)
	for i := 0; i < len(b); i += 4096 {
		b[i] = 1
	}
	done := make(chan struct{})
	go func() { // another thread holds the mm too
		b[0]++
		close(done)
		select {}
	}()
	<-done
	fmt.Println("ready")
	time.Sleep(100 * time.Millisecond)
	os.Exit(0) // exit_group: the leader exits first, the last thread frees the memory
}

// A process that is merely exiting (exit_group) shows its leader a zombie
// counting live threads while the last thread tears its memory down: the
// live thread is PF_EXITING. That is not a main thread that exited while
// others serve, and must not be recorded as a refusal of the whole
// configuration (configurationRefusal persists per namespace and bundle).
// Fails today: mainThreadExited reports the exiting process.
func TestMainThreadExited_ExitingGroupIsNotRefused(t *testing.T) {
	for try := 0; try < 3; try++ {
		cmd := exec.Command(os.Args[0], "-test.run=^$")
		cmd.Env = append(os.Environ(), exitingGroupHelperEnv+"=1")
		out, err := cmd.StdoutPipe()
		if err != nil {
			t.Fatal(err)
		}
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		buf := make([]byte, 6)
		_, _ = out.Read(buf)
		pid := cmd.Process.Pid
		seen := 0
		for {
			st, err := readProcStat("/proc", pid)
			if err != nil || (st.state == 'Z' && st.threads <= 1) {
				break
			}
			if mainThreadExited("/proc", []int{pid}) == pid {
				seen++
			}
		}
		_ = cmd.Wait()
		if seen > 0 {
			t.Fatalf("an exiting process (exit_group) was reported as one whose main thread exited (%d samples): "+
				"a preflight landing in that window records a configuration refusal", seen)
		}
	}
}

// The same, deterministic: the leader a zombie counting 2 threads, the
// live thread PF_EXITING (stat field 9 has 0x4), as Linux shows a process
// during exit_group. Fails today.
func TestMainThreadExited_FakeProcExitingGroup(t *testing.T) {
	base := t.TempDir()
	fakeStat(t, filepath.Join(base, "20", "stat"), 20, 'Z', 2, 1)
	// The live thread: state R, flags PF_EXITING|PF_... (0x40044c).
	tstat := fmt.Sprintf("21 (w) R 1 1 1 0 -1 %d%s %d 0 1\n", 0x40044c, strings.Repeat(" 1", 10), 2)
	p := filepath.Join(base, "20", "task", "21", "stat")
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(tstat), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := mainThreadExited(base, []int{20}); got != 0 {
		t.Errorf("mainThreadExited of a process in exit_group = %d, want 0 (not a configuration refusal)", got)
	}
}
