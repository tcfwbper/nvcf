/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/containerd"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"

	corev1 "k8s.io/api/core/v1"
	"sigs.k8s.io/yaml"
)

// fakeGPUProc writes the procfs entries gpushareTargets reads for one process.
func fakeGPUProc(t *testing.T, base string, hostPID, nsPID, sid int, maps []string, fds map[string]string) {
	t.Helper()
	dir := filepath.Join(base, fmt.Sprint(hostPID))
	if err := os.MkdirAll(filepath.Join(dir, "fd"), 0o755); err != nil {
		t.Fatal(err)
	}
	stat := fmt.Sprintf("%d (python3) S 1 %d %d 0 -1 0 0 0 0 0\n", hostPID, sid, sid)
	status := fmt.Sprintf("Name:\tpython3\nNSpid:\t%d\t%d\n", hostPID, nsPID)
	var m strings.Builder
	for i, p := range maps {
		fmt.Fprintf(&m, "7f00000%02d000-7f00000%02d100 r-xp 00000000 103:02 %d                       %s\n", i, i, 1000+i, p)
	}
	for f, c := range map[string]string{"stat": stat, "status": status, "maps": m.String()} {
		if err := os.WriteFile(filepath.Join(dir, f), []byte(c), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for fd, target := range fds {
		if err := os.Symlink(target, filepath.Join(dir, "fd", fd)); err != nil {
			t.Fatal(err)
		}
	}
}

const testShim = "/nvsnap/libnvsnap_gpushare.so"

// The session's processes that load the shim and use the GPU are selected,
// leader first then by namespace pid. A shim process without GPU state (the
// API server, a multiprocessing helper) is not: the driver checkpoint API
// refuses a process without a CUDA context. Processes outside the session
// and helpers without either are ignored.
func TestGPUShareTargets(t *testing.T) {
	base := t.TempDir()
	fakeGPUProc(t, base, 5000, 51, 5000, []string{testShim}, nil)                                       // API server, session leader
	fakeGPUProc(t, base, 5300, 689, 5000, []string{testShim, "/dev/nvidia3"}, nil)                      // TP3
	fakeGPUProc(t, base, 5100, 481, 5000, []string{testShim}, map[string]string{"7": "/dev/nvidiactl"}) // EngineCore
	fakeGPUProc(t, base, 5050, 480, 5000, nil, nil)                                                     // resource tracker
	fakeGPUProc(t, base, 7000, 12, 7000, []string{"/dev/nvidia0"}, nil)                                 // another session

	pids, lib, ok, err := gpushareTargets(base, 5000)
	if err != nil || !ok {
		t.Fatalf("ok=%v err=%v", ok, err)
	}
	if want := []int{481, 689}; !slices.Equal(pids, want) {
		t.Errorf("pids = %v, want %v", pids, want)
	}
	if lib != testShim {
		t.Errorf("lib = %q", lib)
	}
}

// A process that uses the GPU without the shim would reach CRIU with live
// driver state: refuse instead of producing a checkpoint that cannot restore.
func TestGPUShareTargets_GPUWithoutShim(t *testing.T) {
	base := t.TempDir()
	fakeGPUProc(t, base, 5000, 51, 5000, []string{testShim}, nil)
	fakeGPUProc(t, base, 5200, 70, 5000, []string{"/dev/nvidia0"}, nil)
	if _, _, _, err := gpushareTargets(base, 5000); err == nil || !strings.Contains(err.Error(), "5200") {
		t.Fatalf("want an error naming pid 5200, got %v", err)
	}
}

// No shim anywhere: a plain criu-v2 capture, not an error.
func TestGPUShareTargets_NoShim(t *testing.T) {
	base := t.TempDir()
	fakeGPUProc(t, base, 5000, 51, 5000, []string{"/dev/nvidia0"}, nil)
	if pids, _, ok, err := gpushareTargets(base, 5000); err != nil || ok || pids != nil {
		t.Fatalf("pids=%v ok=%v err=%v", pids, ok, err)
	}
}

func TestCRIUSupportsDirectImageIO(t *testing.T) {
	if !criuSupportsDirectImageIO("  --image-io-mode MODE   writeback or direct\n") {
		t.Error("help text with the option not recognized")
	}
	if criuSupportsDirectImageIO("  --compress-region SIZE\n") {
		t.Error("older help text taken as supporting direct I/O")
	}
}

// A gpushare checkpoint's placeholder mounts the node bundle where the shim
// was mapped from and the checkpoint's chunk store where the processes saved
// to, requests the checkpoint's GPU count, and names node paths (not the
// agent's in-container checkpoint mount) in every hostPath.
func TestGeneratePlaceholderManifest_GPUShare(t *testing.T) {
	ckptRoot := t.TempDir()
	id := "ckpt-1"
	dir := filepath.Join(ckptRoot, id)
	if err := os.MkdirAll(filepath.Join(dir, GPUShareCheckpointSubdir), 0o755); err != nil {
		t.Fatal(err)
	}
	meta := CheckpointMetadata{
		ID: id, PodName: "vllm", PodNamespace: "ns", NodeName: "node-a", ContainerImage: "vllm:1",
		CapturePath: CapturePathCRIUV2,
		GPUShare:    &GPUShareInfo{PIDs: []int{51, 481}, StorePath: GPUShareStoreInContainer, LibPath: testShim},
	}
	b, _ := json.Marshal(meta)
	if err := os.WriteFile(filepath.Join(dir, "metadata.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	gpuMap := "GPU-a\nGPU-b\nGPU-c\nGPU-d\n"
	if err := os.WriteFile(filepath.Join(dir, GPUShareCheckpointSubdir, gpushareGPUMapFile), []byte(gpuMap), 0o644); err != nil {
		t.Fatal(err)
	}
	a := &Agent{config: Config{CheckpointDir: ckptRoot, CheckpointHostDir: "/var/lib/containerd/nvsnap-checkpoints"}}
	a.config.Webhook.HostBundleRoot = "/var/lib/containerd/nvsnap-bundle"

	out, err := a.GeneratePlaceholderManifest(context.Background(), PlaceholderManifestRequest{CheckpointID: id})
	if err != nil {
		t.Fatal(err)
	}
	var pod corev1.Pod
	if err := yaml.Unmarshal([]byte(out), &pod); err != nil {
		t.Fatalf("placeholder is not a valid pod: %v\n%s", err, out)
	}
	c := pod.Spec.Containers[0]
	if q := c.Resources.Limits["nvidia.com/gpu"]; q.String() != "4" {
		t.Errorf("GPU limit = %s, want 4 (the checkpoint's GPU map)", q.String())
	}
	mounts := map[string]corev1.VolumeMount{}
	for _, vm := range c.VolumeMounts {
		mounts[vm.MountPath] = vm
	}
	if vm, ok := mounts["/nvsnap"]; !ok || !vm.ReadOnly {
		t.Errorf("shim directory not mounted read-only at /nvsnap: %+v", mounts)
	}
	if _, ok := mounts[GPUShareStoreInContainer]; !ok {
		t.Errorf("chunk store not mounted at %s: %+v", GPUShareStoreInContainer, mounts)
	}
	paths := map[string]string{}
	for _, v := range pod.Spec.Volumes {
		if v.HostPath != nil {
			paths[v.Name] = v.HostPath.Path
		}
	}
	want := map[string]string{
		"checkpoints":           "/var/lib/containerd/nvsnap-checkpoints",
		"nvsnap-gpushare-lib":   "/var/lib/containerd/nvsnap-bundle/nvsnap",
		"nvsnap-gpushare-store": "/var/lib/containerd/nvsnap-checkpoints/ckpt-1/gpushare",
	}
	for name, p := range want {
		if paths[name] != p {
			t.Errorf("hostPath %s = %q, want %q", name, paths[name], p)
		}
	}
}

// A checkpoint without gpushare keeps the plain placeholder.
func TestGeneratePlaceholderManifest_Plain(t *testing.T) {
	ckptRoot := t.TempDir()
	dir := filepath.Join(ckptRoot, "c")
	_ = os.MkdirAll(dir, 0o755)
	b, _ := json.Marshal(CheckpointMetadata{ID: "c", PodName: "p", PodNamespace: "ns", NodeName: "n", ContainerImage: "i"})
	_ = os.WriteFile(filepath.Join(dir, "metadata.json"), b, 0o644)
	a := &Agent{config: Config{CheckpointDir: ckptRoot}}
	out, err := a.GeneratePlaceholderManifest(context.Background(), PlaceholderManifestRequest{CheckpointID: "c"})
	if err != nil {
		t.Fatal(err)
	}
	var pod corev1.Pod
	if err := yaml.Unmarshal([]byte(out), &pod); err != nil {
		t.Fatalf("invalid pod: %v", err)
	}
	for _, v := range pod.Spec.Volumes {
		if strings.HasPrefix(v.Name, "nvsnap-gpushare") {
			t.Errorf("plain checkpoint got gpushare volume %s", v.Name)
		}
	}
	if q := pod.Spec.Containers[0].Resources.Limits["nvidia.com/gpu"]; q.String() != "1" {
		t.Errorf("GPU limit = %s, want 1", q.String())
	}
}

func TestVisibleGPUUUIDs(t *testing.T) {
	dir := t.TempDir()
	write := func(env ...string) string {
		p := filepath.Join(dir, fmt.Sprint(len(env), "-environ"))
		if err := os.WriteFile(p, []byte(strings.Join(env, "\x00")+"\x00"), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	for _, tc := range []struct {
		env  []string
		want string
	}{
		{[]string{"PATH=/bin", "NVIDIA_VISIBLE_DEVICES=GPU-a1,GPU-b2"}, "GPU-a1,GPU-b2"},
		{[]string{"NVIDIA_VISIBLE_DEVICES=all", "X=1"}, ""},
		{[]string{"NVIDIA_VISIBLE_DEVICES=0,1", "X=1", "Y=2"}, ""},
		{[]string{"PATH=/bin"}, ""},
	} {
		if got := visibleGPUUUIDs(write(tc.env...)); got != tc.want {
			t.Errorf("env %v: got %q, want %q", tc.env, got, tc.want)
		}
	}
}

func TestCUDAVisibleEnv(t *testing.T) {
	if got := cudaVisibleEnv("GPU-a1\nGPU-b2\n"); len(got) != 1 || got[0] != "CUDA_VISIBLE_DEVICES=GPU-a1,GPU-b2" {
		t.Errorf("two GPUs: got %q", got)
	}
	if got := cudaVisibleEnv("\n"); got != nil {
		t.Errorf("no GPUs: got %q, want nil", got)
	}
}

func TestResumeDiagEnv(t *testing.T) {
	t.Setenv(gpushareResumeDiagVar, "")
	if got := resumeDiagEnv(); got != nil {
		t.Errorf("unset: got %q, want nil", got)
	}
	t.Setenv(gpushareResumeDiagVar, "delay:20")
	if got := resumeDiagEnv(); len(got) != 1 || got[0] != "NVSNAP_GPUSHARE_RESUME_DIAG=delay:20" {
		t.Errorf("set: got %q", got)
	}
}

// Collecting the store moves the pod's chunks and chunk lists into the
// checkpoint and writes the GPU map there. The pod's own directory stays
// (the workload's mount points at it) but is left empty, so a later capture
// of the same pod does not write into this checkpoint.
func TestGPUShareCollectStore(t *testing.T) {
	root := t.TempDir()
	podStore := filepath.Join(root, GPUSharePodStoresSubdir, "uid-1")
	for _, f := range []string{"chunks/ab/abcd", "gpu-51.chunks"} {
		p := filepath.Join(podStore, f)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(f), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	ckptDir := filepath.Join(root, "ckpt-1")
	a := &Agent{config: Config{CheckpointDir: root}}
	ci := &containerd.ContainerInfo{Labels: map[string]string{"io.kubernetes.pod.uid": "uid-1"}}
	if err := a.gpushareCollectStore(ci, ckptDir, "GPU-a\nGPU-b\n"); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"chunks/ab/abcd", "gpu-51.chunks"} {
		if b, err := os.ReadFile(filepath.Join(ckptDir, GPUShareCheckpointSubdir, f)); err != nil || string(b) != f {
			t.Errorf("%s not moved into the checkpoint: %v", f, err)
		}
	}
	if b, err := os.ReadFile(filepath.Join(ckptDir, GPUShareCheckpointSubdir, gpushareGPUMapFile)); err != nil || string(b) != "GPU-a\nGPU-b\n" {
		t.Errorf("GPU map = %q, %v", b, err)
	}
	left, err := os.ReadDir(podStore)
	if err != nil {
		t.Fatalf("the pod's store directory must remain: %v", err)
	}
	if len(left) != 0 {
		t.Errorf("the pod's store must be emptied, still has %d entries", len(left))
	}
}

// The session leader is listed first when it is itself a GPU process.
func TestGPUShareTargets_LeaderFirst(t *testing.T) {
	base := t.TempDir()
	fakeGPUProc(t, base, 5000, 90, 5000, []string{testShim, "/dev/nvidia0"}, nil)
	fakeGPUProc(t, base, 5100, 40, 5000, []string{testShim, "/dev/nvidia1"}, nil)
	pids, _, ok, err := gpushareTargets(base, 5000)
	if err != nil || !ok || !slices.Equal(pids, []int{90, 40}) {
		t.Fatalf("pids=%v ok=%v err=%v; want [90 40]", pids, ok, err)
	}
}

// Processes that inherited the preload but none of which use the GPU: not a
// gpushare capture.
func TestGPUShareTargets_ShimWithoutGPU(t *testing.T) {
	base := t.TempDir()
	fakeGPUProc(t, base, 5000, 51, 5000, []string{testShim}, nil)
	if pids, _, ok, err := gpushareTargets(base, 5000); err != nil || ok || pids != nil {
		t.Fatalf("pids=%v ok=%v err=%v", pids, ok, err)
	}
}

// A group restore needs the tool's GPU gate; a tool from before it, or one
// whose text cannot be read, has none.
func TestGpushareHoldGateSupported(t *testing.T) {
	tool := "--hold-gate: (resume after CRIU restore) ...\n" +
		"         open         (after resume --hold-gate: let the pids' GPU launches through)\n"
	if !gpushareHoldGateSupported(tool) {
		t.Error("a tool with the gate and open")
	}
	for name, text := range map[string]string{
		"before the gate": "--timeout-ms MS --gpu-map FILE --fabric-map DIR suspend resume",
		"gate, no open":   "--hold-gate: (resume after CRIU restore) ...",
		"unreadable":      "",
	} {
		if gpushareHoldGateSupported(text) {
			t.Errorf("%s: reported as supported", name)
		}
	}
}

// A group rank's held GPU launches go through only on "unlock": on an abort
// or an error another rank may not have rebound its memory.
func TestOpenHeldGPUOnUnlock(t *testing.T) {
	waitErr := errors.New("context canceled")
	openErr := errors.New("open failed")
	for _, tc := range []struct {
		name     string
		verdict  string
		err      error
		openErr  error
		wantOpen bool
		wantErr  string
	}{
		{name: "unlock", verdict: fabricVerdictUnlock, wantOpen: true},
		{name: "abort", verdict: fabricVerdictAbort, wantErr: "group restore s1 aborted"},
		{name: "wait error", err: waitErr, wantErr: "context canceled"},
		{name: "unlock, open fails", verdict: fabricVerdictUnlock, openErr: openErr, wantOpen: true, wantErr: "gpushare open: open failed"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opened := false
			err := openHeldGPUOnUnlock("s1", tc.verdict, tc.err, func() error {
				opened = true
				return tc.openErr
			})
			if opened != tc.wantOpen {
				t.Errorf("opened = %v, want %v", opened, tc.wantOpen)
			}
			if tc.wantErr == "" && err != nil {
				t.Errorf("err = %v, want nil", err)
			}
			if tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)) {
				t.Errorf("err = %v, want one containing %q", err, tc.wantErr)
			}
		})
	}
}

// A leave-running group capture asks the tool to hold the GPU launches at
// its resume until every node has resumed (resume --sync-open); only a tool
// that has the option gets it.
func TestGpushareSyncOpen_ArgsAndSupport(t *testing.T) {
	got := gpushareResumeArgs("", "/s/.fabric-x", false, gpushareSyncOpenWait, 0, []int{7, 8})
	want := []string{"--fabric-map", "/s/.fabric-x", "--sync-open", "180000", "resume", "7", "8"}
	if !slices.Equal(got, want) {
		t.Errorf("resume args = %v, want %v", got, want)
	}
	if got := gpushareResumeArgs("", "", false, gpushareSyncOpenWait, 0, []int{7}); slices.Contains(got, "--sync-open") {
		t.Errorf("--sync-open without a fabric session: %v", got)
	}
	if got := gpushareResumeArgs("", "/f", false, 0, 0, []int{7}); slices.Contains(got, "--sync-open") {
		t.Errorf("--sync-open when not asked: %v", got)
	}
	// The suspend's own rollback holds the launches as the resume would
	// (review of #4188, pass 22: a rollback across nodes resumed before the
	// other nodes had rebound).
	if got, want := gpushareSuspendArgs("/s", "/f", gpushareSyncOpenWait, []int{7}),
		[]string{"--timeout-ms", "120000", "--store", "/s", "--ckpt-dir", "/s", "--fabric-map", "/f",
			"--sync-open", strconv.FormatInt(gpushareSyncOpenWait.Milliseconds(), 10), "suspend", "7"}; !slices.Equal(got, want) {
		t.Errorf("suspend args = %v, want %v", got, want)
	}
	if slices.Contains(gpushareSuspendArgs("/s", "/f", 0, []int{7}), "--sync-open") {
		t.Error("the suspend carries --sync-open when not asked")
	}
	if toolVerb(want) != "resume" {
		t.Errorf("toolVerb = %q", toolVerb(want))
	}
	if gpushareSyncOpenWait <= fabricOpenDeadline {
		t.Errorf("the tool's own wait (%s) must outlast the driver's deadline (%s)", gpushareSyncOpenWait, fabricOpenDeadline)
	}
	if !gpushareSyncOpenSupported("--sync-open MS: (suspend, with --fabric-map) ...") {
		t.Error("a tool with --sync-open")
	}
	for _, text := range []string{"--hold-gate --fabric-map DIR", ""} {
		if gpushareSyncOpenSupported(text) {
			t.Errorf("%q: reported as supported", text)
		}
	}
}

// The tool says when it let the launches through before every node
// resumed; the resume then fails as stalled (the workload runs).
func TestResumeOutputErr(t *testing.T) {
	if err := resumeOutputErr(t.Context(), "pid=7 open: ok opened\nsync-open: every node resumed: launches let through\n"); err != nil {
		t.Errorf("synced open: %v", err)
	}
	if err := resumeOutputErr(t.Context(), "thawed all pids\n"); err != nil {
		t.Errorf("plain resume: %v", err)
	}
	line := "sync-open: the driver answered abort (a node did not resume); " + openUnsyncedText
	err := resumeOutputErr(t.Context(), "pid=7 open: ok opened\n"+line+"\nthawed all pids\n")
	if !errors.Is(err, errResumeStalled) || !report.HasCode(err, codeOpenUnsynced) || strings.Contains(err.Error(), "driver answered") {
		t.Errorf("unsynced open: %v; want stalled, coded, without the tool's line", err)
	}
}

// The source's in-place resume (resumeSource, the call the dump's
// settlement makes) fails as stalled, not as left suspended, when its tool
// let the launches through before every node resumed.
func TestResumeSource_UnsyncedOpenIsStalled(t *testing.T) {
	prev := gpushareToolRun
	t.Cleanup(func() { gpushareToolRun = prev })
	out := "thawed all pids\npid=7 open: ok opened\n"
	var args []string
	gpushareToolRun = func(_ context.Context, _ gpuToolTarget, _ []string, _ time.Duration, a ...string) (string, error) {
		args = a
		return out, nil
	}
	log := logrus.NewEntry(logrus.New())
	if err := resumeSource(t.Context(), 1, []int{7}, "/f", gpushareSyncOpenWait, log); err != nil {
		t.Fatalf("synced resume: %v", err)
	}
	if want := []string{"--fabric-map", "/f", "--sync-open", "180000", "resume", "7"}; !slices.Equal(args, want) {
		t.Errorf("resume args = %v, want %v", args, want)
	}
	out += "sync-open: no verdict in /f/o after 180000 ms; " + openUnsyncedText + "\n"
	err := settleSource(true, true, false, func() error { return resumeSource(t.Context(), 1, []int{7}, "/f", gpushareSyncOpenWait, log) })
	if !errors.Is(err, errResumeStalled) || errors.Is(err, errSourceLeftSuspended) || !report.HasCode(err, codeOpenUnsynced) {
		t.Fatalf("unsynced resume: %v; want stalled and coded, not left suspended", err)
	}
	// The stop failed after the suspend: the resume goes through the
	// holder, which opens at once and says so.
	out = "sync-open: only after stop; " + openUnsyncedText + "\nresume requested (signal 10)\nthawed all pids\n"
	err = settleSource(true, true, false, func() error { return resumeSource(t.Context(), 1, []int{7}, "/f", gpushareSyncOpenWait, log) })
	if !errors.Is(err, errResumeStalled) || errors.Is(err, errSourceLeftSuspended) || !report.HasCode(err, codeOpenUnsynced) {
		t.Fatalf("resume through the holder: %v; want stalled, not left suspended", err)
	}
}

// Inspect the live descriptors passed by the resume path, without entering
// anything on the test host. A restored tree can have a boottime offset
// even when no --clock-at budget was set. Rollback uses the source clock.
func TestGPUShareResumeTimeNamespace(t *testing.T) {
	if _, err := os.Stat("/proc/self/ns/time"); os.IsNotExist(err) {
		t.Skip("kernel without time namespaces")
	}
	if admin, err := hasCapability("/proc/self/status", capSysAdmin); err != nil || admin {
		t.Skip("the agent refuses to enter a workload with CAP_SYS_ADMIN")
	}
	dir := t.TempDir()
	t.Setenv("PATH", dir)
	pid := os.Getpid()
	log := logrus.NewEntry(logrus.New())
	run := func(restored bool, clock int64) {
		t.Helper()
		want := "no"
		if restored {
			want = "yes"
		}
		probe := `#!/bin/sh
seen=no
for arg in "$@"; do
  case "$arg" in
    --time=*) [ "${arg#--time=}" -ef /proc/self/ns/time ] || exit 81; seen=yes ;;
    --root=*|--wd=*) [ -d "${arg#*=}" ] || exit 82 ;;
  esac
done
[ "$seen" = ` + want + ` ] || exit 83
echo "thawed all pids"
`
		if err := os.WriteFile(filepath.Join(dir, "nsenter"), []byte(probe), 0o700); err != nil { //nolint:gosec // private executable stand-in for nsenter
			t.Fatal(err)
		}
		var err error
		if restored {
			target, targetErr := restoredGPUTarget(hostProcBase(), pid)
			if targetErr != nil {
				t.Fatal(targetErr)
			}
			_, err = gpushareResumeWithGPUsOf(t.Context(), target, pid, []int{7}, "", "", false, 0, clock, log)
		} else {
			err = gpushareResume(t.Context(), pid, []int{7}, "", "", 0, log)
		}
		if err != nil {
			t.Errorf("restored=%v clock=%d: %v", restored, clock, err)
		}
	}
	run(false, 0)
	run(true, 0)
	run(true, 123)
}
