// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// fakeNvstorPeer is a stand-in for nvstor-peer: "serve" runs until killed,
// "fetch" records its arguments and prints a result line, or, with a
// source of "hang", waits to be stopped.
const fakeNvstorPeer = `#!/bin/sh
case "$1" in
serve) [ -z "$FAKE_SERVE_PID" ] || echo $$ >"$FAKE_SERVE_PID"; exec sleep 600 ;;
fetch)
  shift
  printf '%s\n' "$@" > "$FAKE_ARGS"
  case "$*" in *hang*) exec sleep 600 ;; esac
  case "$*" in *hold*) [ -z "$FAKE_DATA" ] || echo data > "$FAKE_DATA"
    echo "stderr RAILSCANARY9" >&2; echo "stdout RAILSCANARY9"
    while [ ! -e "$FAKE_RELEASE" ]; do sleep 0.05; done; exit 4 ;; esac
  case "$*" in *fail*) echo "stderr RAILSCANARY9" >&2; echo "stdout RAILSCANARY9"
    echo '{"ok":false,"exit_code":4,"error":"RAILSCANARY9 busy","error_kind":"unavailable"}'; exit 4 ;; esac
  echo "progress line"
  echo '{"ok":true,"exit_code":0,"files":2,"bytes":2048,"seconds":0.1,"version":"fake"}'
  ;;
esac`

// The rails pod's real script, run with a stand-in nvstor-peer: a job
// handed over through the jobs directory runs beside the server with its
// arguments intact, its result comes back through the files the agent
// reads, and a cancelled job is stopped while the server keeps running.
func TestRailsPodScript(t *testing.T) {
	if _, err := exec.LookPath("sh"); err != nil {
		t.Skip("no shell")
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "bin")
	if err := os.MkdirAll(bin, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(bin, "nvstor-peer"), []byte(fakeNvstorPeer), 0o755); err != nil {
		t.Fatal(err)
	}
	ckpt := filepath.Join(dir, "ckpt")
	jobs := filepath.Join(dir, "rails-jobs")
	argsFile := filepath.Join(dir, "fetch-args")
	cmd := startRailsPod(t, jobs, ckpt, "PATH="+bin+":"+os.Getenv("PATH"), "FAKE_ARGS="+argsFile)

	kc := fake.NewClientset(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "rails", Namespace: "nvsnap-system"},
		Status: corev1.PodStatus{Phase: corev1.PodRunning}})
	a := &Agent{log: logrus.New(), kubeClient: kc}
	a.config.CheckpointDir = ckpt
	a.config.Rails.JobsDir = jobs
	a.config.Rails.Namespace = "nvsnap-system"
	defer func(d time.Duration) { railsJobPoll = d }(railsJobPoll)
	railsJobPoll = 20 * time.Millisecond

	args := []string{"fetch", "--source", "10.0.0.1:9890", "--prefix", "ck1", "--dest", "/data/ck1", "--json"}
	j, err := a.submitRailsJob("ck1", args)
	if err != nil {
		t.Fatal(err)
	}
	res, err := a.waitRailsJob(t.Context(), "rails", j, 20*time.Second)
	if err != nil || res.Files != 2 || res.Version != "fake" {
		t.Fatalf("job result %+v, %v", res, err)
	}
	got, _ := os.ReadFile(argsFile)
	if strings.TrimSpace(string(got)) != strings.Join(args[1:], "\n") {
		t.Errorf("nvstor-peer got arguments %q, want %q", got, args[1:])
	}
	j.remove()

	hang, err := a.submitRailsJob("ck2", []string{"fetch", "--source", "hang"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.waitRailsJob(t.Context(), "rails", hang, 500*time.Millisecond); err == nil {
		t.Fatal("a fetch that never ends reported a result")
	}
	// The wait returns only once the loop has stopped it: its exit code
	// is there, so the directory can be reused, and the server runs on.
	if _, err := os.Stat(hang.path(".exit")); err != nil {
		t.Fatal("the wait returned before the cancelled fetch stopped")
	}
	if err := cmd.Process.Signal(syscall.Signal(0)); err != nil {
		t.Errorf("the rails pod's script ended with the cancelled fetch: %v", err)
	}
	hang.remove()
}

// An argument the loop could not pass through intact is refused.
func TestSubmitRailsJobRefusesBadArguments(t *testing.T) {
	a := &Agent{}
	a.config.CheckpointDir = t.TempDir()
	for _, bad := range [][]string{{"fetch", ""}, {"fetch", "a\nb"}} {
		if _, err := a.submitRailsJob("ck", bad); err == nil {
			t.Errorf("arguments %q accepted", bad)
		}
	}
}

// A job the pod has not taken is withdrawn; one that does not stop is
// ended with its pod; when neither can be confirmed the fetch is reported
// as possibly running and its files are kept.
func TestStopRailsJob(t *testing.T) {
	defer func(p, s, g time.Duration) { railsJobPoll, railsStopWait, railsPodGoneWait = p, s, g }(railsJobPoll, railsStopWait, railsPodGoneWait)
	railsJobPoll, railsStopWait, railsPodGoneWait = 5*time.Millisecond, 50*time.Millisecond, 100*time.Millisecond
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "rails", Namespace: "nvsnap-system"}, Status: corev1.PodStatus{Phase: corev1.PodRunning}}
	newAgent := func(kc *fake.Clientset) *Agent {
		a := &Agent{log: logrus.New(), kubeClient: kc}
		a.config.CheckpointDir = t.TempDir()
		a.config.Rails.JobsDir = t.TempDir()
		a.config.Rails.Namespace = "nvsnap-system"
		return a
	}

	a := newAgent(fake.NewClientset(pod.DeepCopy()))
	j, err := a.submitRailsJob("ck", []string{"fetch"})
	if err != nil {
		t.Fatal(err)
	}
	if err := a.stopRailsJob("rails", j); err != nil {
		t.Fatalf("a job not taken yet: %v", err)
	}
	if _, err := os.Stat(j.path(".args")); err == nil {
		t.Error("the job was not withdrawn")
	}

	// Taken and stuck: the pod is deleted, which ends it.
	kc := fake.NewClientset(pod.DeepCopy())
	a = newAgent(kc)
	j, _ = a.submitRailsJob("ck", []string{"fetch"})
	if err := os.Rename(j.path(".args"), j.path(".run")); err != nil {
		t.Fatal(err)
	}
	if err := a.stopRailsJob("rails", j); err != nil {
		t.Fatalf("stuck job: %v", err)
	}
	if _, err := kc.CoreV1().Pods("nvsnap-system").Get(t.Context(), "rails", metav1.GetOptions{}); err == nil {
		t.Error("the rails pod of a stuck fetch was kept")
	}

	// The pod cannot be deleted: the fetch may still run.
	kc = fake.NewClientset(pod.DeepCopy())
	kc.PrependReactor("delete", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, errors.New("forbidden")
	})
	a = newAgent(kc)
	j, _ = a.submitRailsJob("ck", []string{"fetch"})
	_ = os.Rename(j.path(".args"), j.path(".run"))
	if err := a.stopRailsJob("rails", j); !errors.Is(err, errRailsFetchRunning) {
		t.Fatalf("got %v, want the fetch reported as possibly running", err)
	}
	if _, err := os.Stat(j.path(".cancel")); err != nil {
		t.Error("the cancel request of a fetch that may run was dropped")
	}
	// EnsureLocal neither fetches again nor touches the directory while it
	// may run; once it has ended, its files go.
	a.railsRunning.Store("ck", railsRunningJob{pod: "rails", job: j})
	if err := a.EnsureLocal(t.Context(), "ck"); !errors.Is(err, errRailsFetchRunning) {
		t.Fatalf("EnsureLocal: %v", err)
	}
	if err := os.WriteFile(j.path(".exit"), []byte("143\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if a.railsFetchStillRunning(t.Context(), "ck") {
		t.Fatal("an ended fetch still counts as running")
	}
	if _, err := os.Stat(j.path(".cancel")); err == nil {
		t.Error("the ended fetch's files were kept")
	}
}

// A fetch's output never sits where the node's rails serve, L2 or any
// other served directory can reach it, not even while the fetch runs: the
// jobs directory is a directory of its own (RailsConfig.JobsDir), apart
// from every served one, and the agent takes a job's stdout and stderr
// out of it as it reads them, keeping a failed one's in the tool log.
// The held fetch has printed and not ended when the served directories
// are swept.
func TestRailsJob_OutputLeavesTheServedRoot(t *testing.T) {
	if _, err := exec.LookPath("sh"); err != nil {
		t.Skip("no shell")
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "bin")
	if err := os.MkdirAll(bin, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(bin, "nvstor-peer"), []byte(fakeNvstorPeer), 0o755); err != nil {
		t.Fatal(err)
	}
	ckpt := filepath.Join(dir, "ckpt")
	logs := filepath.Join(dir, "tool-logs")
	release := filepath.Join(dir, "release")
	kc := fake.NewClientset(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "rails", Namespace: "nvsnap-system"},
		Status: corev1.PodStatus{Phase: corev1.PodRunning}})
	a := &Agent{log: logrus.New(), kubeClient: kc}
	a.config.CheckpointDir = ckpt
	a.config.CheckpointHostDir = ckpt
	a.config.ToolLogDir = logs
	a.config.NodeName = "n0"
	a.config.Rails = testRailsConfig()
	a.config.Rails.JobsDir = filepath.Join(dir, "rails-jobs")
	a.config.Rails.JobsHostDir = a.config.Rails.JobsDir
	if err := a.config.CheckToolLogDir(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ConfigureToolLog(a.config))
	startRailsPod(t, a.railsJobsDir(), ckpt, "PATH="+bin+":"+os.Getenv("PATH"), "FAKE_ARGS="+filepath.Join(dir, "fetch-args"), "FAKE_RELEASE="+release)
	defer func(d time.Duration) { railsJobPoll = d }(railsJobPoll)
	railsJobPoll = 20 * time.Millisecond
	served := append(a.config.servedDirs(), a.config.CheckpointHostDir)
	for _, src := range []string{"ok", "hold"} {
		j, err := a.submitRailsJob("ck-"+src, []string{"fetch", "--source", src, "--json"})
		if err != nil {
			t.Fatal(err)
		}
		if src == "hold" {
			// The fetch has printed, and runs on.
			deadline := time.Now().Add(20 * time.Second)
			for !canaryUnder(t, a.railsJobsDir(), "RAILSCANARY9") {
				if time.Now().After(deadline) {
					t.Fatal("the held fetch never printed")
				}
				time.Sleep(10 * time.Millisecond)
			}
			for _, d := range served {
				if canaryUnder(t, d, "RAILSCANARY9") {
					t.Errorf("while the fetch runs, a file under the served directory %s holds its output", d)
				}
			}
			if err := os.WriteFile(release, nil, 0o600); err != nil {
				t.Fatal(err)
			}
		}
		_, werr := a.waitRailsJob(t.Context(), "rails", j, 20*time.Second)
		if (werr != nil) != (src == "hold") {
			t.Fatalf("%s: %v", src, werr)
		}
		for _, ext := range []string{".out", ".log"} {
			if _, err := os.Stat(j.path(ext)); !os.IsNotExist(err) {
				t.Errorf("%s: %s left in the jobs directory (%v)", src, ext, err)
			}
		}
		if werr != nil && strings.Contains(werr.Error(), "RAILSCANARY9") {
			t.Errorf("the error carries the fetch's output: %v", werr)
		}
	}
	for _, d := range served {
		if canaryUnder(t, d, "RAILSCANARY9") {
			t.Errorf("a file under the served directory %s holds a fetch's output", d)
		}
	}
	if !canaryUnder(t, logs, "stderr RAILSCANARY9") {
		t.Error("the failed fetch's stderr is not in the tool log")
	}
}

// canaryUnder reports whether a regular file under dir holds s.
func canaryUnder(t *testing.T, dir, s string) bool {
	t.Helper()
	found := false
	_ = filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() {
			return nil
		}
		if b, rerr := os.ReadFile(p); rerr == nil && strings.Contains(string(b), s) { //nolint:gosec // the test's own temp dir
			found = true
		}
		return nil
	})
	return found
}

// The rails jobs directory and every file a fetch writes there are
// private while the fetch runs: 0700 and 0600, though the kubelet made the
// directory 0755 and the process umask is 022. The agent makes the
// directory private at startup (SecurePrivateDirs) and the rails pod's
// script makes a job's files 0600 before the fetch writes them; the data
// the fetch writes keeps the pod's umask.
func TestRailsJob_PrivateWhileRunning(t *testing.T) {
	if _, err := exec.LookPath("sh"); err != nil {
		t.Skip("no shell")
	}
	old := syscall.Umask(0o022)
	defer syscall.Umask(old)
	dir := t.TempDir()
	bin := filepath.Join(dir, "bin")
	if err := os.MkdirAll(bin, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(bin, "nvstor-peer"), []byte(fakeNvstorPeer), 0o755); err != nil {
		t.Fatal(err)
	}
	jobs := filepath.Join(dir, "rails-jobs")
	if err := os.Mkdir(jobs, 0o755); err != nil { // as the kubelet makes a DirectoryOrCreate hostPath
		t.Fatal(err)
	}
	kc := fake.NewClientset(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "rails", Namespace: "nvsnap-system"},
		Status: corev1.PodStatus{Phase: corev1.PodRunning}})
	a := &Agent{log: logrus.New(), kubeClient: kc}
	a.config.CheckpointDir = filepath.Join(dir, "ckpt")
	a.config.ToolLogDir = filepath.Join(dir, "tool-logs")
	a.config.Rails = testRailsConfig()
	a.config.Rails.JobsDir, a.config.Rails.JobsHostDir = jobs, jobs
	if err := a.config.SecurePrivateDirs(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ConfigureToolLog(a.config))
	release := filepath.Join(dir, "release")
	data := filepath.Join(dir, "fetched-data")
	startRailsPod(t, jobs, a.config.CheckpointDir, "PATH="+bin+":"+os.Getenv("PATH"), "FAKE_ARGS="+filepath.Join(dir, "fetch-args"), "FAKE_RELEASE="+release, "FAKE_DATA="+data)
	defer func(d time.Duration) { railsJobPoll = d }(railsJobPoll)
	railsJobPoll = 20 * time.Millisecond
	j, err := a.submitRailsJob("ck", []string{"fetch", "--source", "hold", "--json"})
	if err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(20 * time.Second)
	for !canaryUnder(t, jobs, "RAILSCANARY9") {
		if time.Now().After(deadline) {
			t.Fatal("the held fetch never printed")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if fi, err := os.Stat(jobs); err != nil || fi.Mode().Perm() != 0o700 {
		t.Errorf("jobs directory %v, %v: want 0700", fi.Mode(), err)
	}
	ents, _ := os.ReadDir(jobs)
	if len(ents) < 3 {
		t.Fatalf("jobs directory holds %d entries while the fetch runs", len(ents))
	}
	for _, e := range ents {
		if fi, err := e.Info(); err == nil && fi.Mode().Perm()&0o077 != 0 {
			t.Errorf("%s is %v while the fetch runs: want no access but the owner's", e.Name(), fi.Mode())
		}
	}
	// What the fetch writes (its data) keeps the pod's umask: only the
	// job's own files are private.
	if fi, err := os.Stat(data); err != nil || fi.Mode().Perm() != 0o644 {
		t.Errorf("the fetched data is %v (%v): want the pod's umask (0644), not the job files' 0600", fi, err)
	}
	if err := os.WriteFile(release, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := a.waitRailsJob(t.Context(), "rails", j, 20*time.Second); err == nil {
		t.Fatal("the held fetch reported success")
	}
}

// startRailsPod runs the rails pod's script on jobs, serving root, with
// env added, until the test ends. The script runs in a process group of
// its own, killed whole at cleanup: killing the shell alone leaves the
// server and any fetch it started running.
func startRailsPod(t *testing.T, jobs, root string, env ...string) *exec.Cmd {
	t.Helper()
	cmd := exec.Command("/bin/sh", "-c", railsPodScript(jobs), "nvstor-peer", "serve", "--root", root)
	cmd.Env = append(os.Environ(), env...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		_ = cmd.Wait()
	})
	return cmd
}

// gone reports whether pid has exited (or is a zombie): it waits up to 5 s.
func gone(pid int) bool {
	deadline := time.Now().Add(5 * time.Second)
	for {
		b, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
		if err != nil {
			return true
		}
		if f := strings.Fields(string(b)); len(f) > 2 && f[2] == "Z" {
			return true
		}
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// The rails pod's script and what it started end with the test that ran
// it: the server, and a fetch still held.
func TestStartRailsPod_LeavesNoProcess(t *testing.T) {
	if _, err := exec.LookPath("sh"); err != nil {
		t.Skip("no shell")
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "bin")
	if err := os.MkdirAll(bin, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(bin, "nvstor-peer"), []byte(fakeNvstorPeer), 0o755); err != nil {
		t.Fatal(err)
	}
	jobs := filepath.Join(dir, "rails-jobs")
	servePID := filepath.Join(dir, "serve.pid")
	var held string
	t.Run("run", func(t *testing.T) {
		startRailsPod(t, jobs, dir, "PATH="+bin+":"+os.Getenv("PATH"), "FAKE_ARGS="+filepath.Join(dir, "fetch-args"),
			"FAKE_RELEASE="+filepath.Join(dir, "never"), "FAKE_SERVE_PID="+servePID)
		a := &Agent{}
		a.config.Rails.JobsDir = jobs
		j, err := a.submitRailsJob("ck", []string{"fetch", "--source", "hold", "--json"})
		if err != nil {
			t.Fatal(err)
		}
		deadline := time.Now().Add(20 * time.Second)
		for {
			b, _ := os.ReadFile(j.path(".pid"))
			_, serr := os.Stat(servePID)
			if held = strings.TrimSpace(string(b)); held != "" && serr == nil {
				break
			}
			if time.Now().After(deadline) {
				t.Fatal("the server or the held fetch never started")
			}
			time.Sleep(10 * time.Millisecond)
		}
	})
	b, err := os.ReadFile(servePID)
	if err != nil {
		t.Fatal(err)
	}
	for name, p := range map[string]string{"server": strings.TrimSpace(string(b)), "held fetch": held} {
		pid, err := strconv.Atoi(p)
		if err != nil {
			t.Fatalf("%s pid %q", name, p)
		}
		if !gone(pid) {
			_ = syscall.Kill(pid, syscall.SIGKILL)
			t.Errorf("the %s (pid %d) outlived the test that started it", name, pid)
		}
	}
}

// A failed fetch's stdout and stderr are both kept in the tool log before
// the job's files go, and the error names the log, not the output: a
// fetch that printed a diagnostic and no result line, one with a JSON
// error, and an exit file the agent cannot read.
func TestWaitRailsJob_KeepsAFailedFetchsOutput(t *testing.T) {
	for name, c := range map[string]struct{ out, exit string }{
		"no result line": {"stdout RAILSCANARY9 diagnostic\n", "4"},
		"json error":     {"stdout RAILSCANARY9 progress\n" + `{"ok":false,"exit_code":4,"error":"busy","error_kind":"unavailable"}` + "\n", "4"},
		"bad exit file":  {"stdout RAILSCANARY9 diagnostic\n", "not-a-number"},
	} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			a := &Agent{log: logrus.New()}
			a.config.CheckpointDir = filepath.Join(dir, "ckpt")
			a.config.ToolLogDir = filepath.Join(dir, "tool-logs")
			a.config.NodeName = "n0"
			a.config.Rails.JobsDir = filepath.Join(dir, "rails-jobs")
			t.Cleanup(ConfigureToolLog(a.config))
			if err := os.MkdirAll(a.config.Rails.JobsDir, 0o700); err != nil {
				t.Fatal(err)
			}
			j := railsJob{dir: a.config.Rails.JobsDir, id: "ck-1"}
			for ext, body := range map[string]string{".out": c.out, ".log": "stderr RAILSCANARY9\n", ".exit": c.exit + "\n"} {
				if err := os.WriteFile(j.path(ext), []byte(body), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			_, err := a.waitRailsJob(t.Context(), "rails", j, 5*time.Second)
			if err == nil {
				t.Fatal("a failed fetch reported success")
			}
			if strings.Contains(err.Error(), "RAILSCANARY9") || !strings.HasPrefix(err.Error(), "RAILS_FETCH_FAILED") {
				t.Errorf("the error is not a coded failure free of the fetch's output: %v", err)
			}
			for _, ext := range []string{".out", ".log"} {
				if _, serr := os.Stat(j.path(ext)); !os.IsNotExist(serr) {
					t.Errorf("%s left in the jobs directory (%v)", ext, serr)
				}
			}
			refs := report.RefsOf(err)
			var kept string
			for _, r := range refs {
				b, _ := os.ReadFile(toollog.Path(r))
				kept += string(b)
			}
			for _, want := range []string{strings.TrimSpace(c.out), "stderr RAILSCANARY9"} {
				if !strings.Contains(kept, strings.SplitN(want, "\n", 2)[0]) {
					t.Errorf("the logs the error names (%v) do not hold %q:\n%s", refs, want, kept)
				}
			}
		})
	}
}
