// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Fetches run inside the node's rails pod. A rails pod holds every RDMA NIC
// of its node, so a node with a serve pod could not also start a fetch pod:
// a node that had to send one checkpoint and receive another (an instance
// restored onto its own nodes with its ranks swapped) waited out the
// fetch pod's start and copied over HTTP. nvstor-peer processes share the
// NICs, so each node runs one rails pod: it serves the node's checkpoint
// directory, and runs the node's fetches beside the server.
//
// The agent hands a fetch to the pod through files in the jobs directory,
// which both mount (RailsConfig.JobsDir, JobsHostDir): <job>.args holds the
// fetch's arguments, one per line. The pod's loop renames it to .run,
// starts nvstor-peer, writes its pid to .pid, its stdout (the --json line)
// to .out, its stderr to .log and its exit code to .exit. A .cancel file
// stops it. No exec into the pod, no permission beyond creating the pod.
//
// The fetch's output is tool output, and the pod serves the checkpoint
// directory to other nodes: the jobs directory is a directory of its own,
// under and around no served directory (CheckToolLogDir, and the chart's
// loops), mounted by the agent and the rails pod alone. The agent removes
// .out and .log as it reads them, keeping a failed fetch's stdout and
// stderr in the tool log.

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// legacyRailsJobsDir is where agents before RailsConfig.JobsDir kept the
// jobs: under the checkpoint directory, which the rails pod serves
// (removed with the stale jobs at startup).
const legacyRailsJobsDir = ".rails-jobs"

// railsJobPoll is how often the agent looks for a job's result, and
// railsJobPodCheck how often it checks the pod running it is still there.
var (
	railsJobPoll     = time.Second
	railsJobPodCheck = 5 * time.Second
)

// railsPodScript is the rails pod's command: nvstor-peer serve in the
// background ("$0" "$@"), and the loop that runs the jobs in jobsDir (the
// pod's path) until it exits. The jobs directory is 0700 and a job's own
// files are made 0600 (umask 077 in a subshell) before the fetch writes
// them; the fetch itself, and what it fetches, keep the pod's umask.
func railsPodScript(jobsDir string) string {
	return `J=` + jobsDir + `
mkdir -p "$J" || exit 1
chmod 700 "$J" || exit 1
ulimit -l unlimited 2>/dev/null
"$0" "$@" &
S=$!
trap 'kill $S 2>/dev/null' TERM INT
while kill -0 $S 2>/dev/null; do
  for a in "$J"/*.args; do
    [ -e "$a" ] || continue
    j=${a%.args}
    mv "$a" "$j.run" || continue
    (
      IFS='
'
      set -f
      (umask 077; : >"$j.out"; : >"$j.log"; : >"$j.pid"; : >"$j.code")
      "$0" $(cat "$j.run") >"$j.out" 2>"$j.log" &
      echo $! >"$j.pid"
      wait $!
      echo $? >"$j.code"
      mv "$j.code" "$j.exit"
    ) &
  done
  for c in "$J"/*.cancel; do
    [ -e "$c" ] || continue
    j=${c%.cancel}
    [ -e "$j.pid" ] || continue
    kill "$(cat "$j.pid")" 2>/dev/null
    mv "$c" "$j.cancelled"
  done
  sleep 0.2
done
wait $S`
}

// railsJobsDir is the agent's path of the jobs directory.
func (a *Agent) railsJobsDir() string { return a.config.Rails.JobsDir }

// railsJob is one fetch handed to this node's rails pod.
type railsJob struct {
	dir string // the agent's path of the jobs directory
	id  string
}

func (j railsJob) path(ext string) string { return filepath.Join(j.dir, j.id+ext) }

// submitRailsJob hands the pod a fetch with args. The arguments file is
// written beside its final name and renamed into place, so the pod never
// reads it half written.
func (a *Agent) submitRailsJob(checkpointID string, args []string) (railsJob, error) {
	var b [6]byte
	if _, err := rand.Read(b[:]); err != nil {
		return railsJob{}, err
	}
	j := railsJob{dir: a.railsJobsDir(), id: checkpointID + "-" + hex.EncodeToString(b[:])}
	if err := os.MkdirAll(j.dir, 0o700); err != nil {
		return railsJob{}, err
	}
	for _, s := range args {
		if s == "" || strings.ContainsAny(s, "\n\r") {
			return railsJob{}, fmt.Errorf("rails job argument %q", s)
		}
	}
	tmp := j.path(".tmp")
	if err := os.WriteFile(tmp, []byte(strings.Join(args, "\n")+"\n"), 0o600); err != nil {
		return railsJob{}, err
	}
	if err := os.Rename(tmp, j.path(".args")); err != nil {
		_ = os.Remove(tmp)
		return railsJob{}, err
	}
	return j, nil
}

// removeRailsJob removes a job's files. A job still running is asked to
// stop first.
func (j railsJob) remove() {
	for _, ext := range []string{".tmp", ".args", ".run", ".pid", ".out", ".log", ".code", ".exit", ".cancel", ".cancelled"} {
		_ = os.Remove(j.path(ext))
	}
}

// readJobOutput reads a job's output file, without following a symlink,
// within toollog.MaxBytes; nil when it cannot.
func readJobOutput(path string) []byte {
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW, 0) //nolint:gosec // a job file the agent named
	if err != nil {
		return nil
	}
	defer func() { _ = f.Close() }()
	b, _ := io.ReadAll(io.LimitReader(f, toollog.MaxBytes))
	return b
}

// keepJobOutput keeps a failed fetch's stdout and stderr, as read, in one
// tool log of ctx's record, and returns its ref (zero when both are
// empty). The log keeps the head and end of what is past MaxBytes.
func keepJobOutput(ctx context.Context, out, stderr []byte) report.LogRef {
	if len(out) == 0 && len(stderr) == 0 {
		return report.LogRef{}
	}
	b := make([]byte, 0, len(out)+len(stderr)+32)
	b = append(append(append(b, "== stdout ==\n"...), out...), "\n== stderr ==\n"...)
	return toollog.WriteBytes(ctx, "nvstor-peer-fetch.log", append(b, stderr...))
}

// errRailsPodGone marks a fetch whose rails pod ended or was deleted
// before it finished.
var errRailsPodGone = report.Sentinel(report.NewCode("RAILS_POD_GONE"), report.Msg("the rails pod running the fetch is gone"))

// waitRailsJob waits for job, run by rails pod pod, to end and reads its
// result. On timeout or a cancelled ctx it asks the pod to stop the fetch.
func (a *Agent) waitRailsJob(ctx context.Context, pod string, j railsJob, timeout time.Duration) (*railsFetchResult, error) {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	poll := time.NewTicker(railsJobPoll)
	defer poll.Stop()
	lastPodCheck := time.Now()
	for {
		if code, err := os.ReadFile(j.path(".exit")); err == nil {
			// The fetch's output leaves the served directory as it is read.
			out, log := readJobOutput(j.path(".out")), readJobOutput(j.path(".log"))
			_ = os.Remove(j.path(".out"))
			_ = os.Remove(j.path(".log"))
			exit, cerr := strconv.Atoi(strings.TrimSpace(string(code)))
			if cerr != nil {
				return nil, &logFileError{err: report.New(codeRailsFetchFailed, report.Msg("exit code unreadable")), ref: keepJobOutput(ctx, out, log)}
			}
			res, perr := parseFetchOutput(ctx, exit, string(out), "")
			if perr != nil {
				perr = &logFileError{err: perr, ref: keepJobOutput(ctx, out, log)}
			}
			return res, perr
		}
		if time.Since(lastPodCheck) >= railsJobPodCheck {
			lastPodCheck = time.Now()
			p, err := a.kubeClient.CoreV1().Pods(a.config.Rails.Namespace).Get(ctx, pod, metav1.GetOptions{})
			switch {
			case apierrors.IsNotFound(err):
				return nil, fmt.Errorf("%w: %s deleted", errRailsPodGone, pod)
			case err == nil && (podEnded(p) || p.DeletionTimestamp != nil):
				return nil, fmt.Errorf("%w: %s %s", errRailsPodGone, pod, terminationSummary(p))
			}
		}
		select {
		case <-ctx.Done():
			if err := a.stopRailsJob(pod, j); err != nil {
				return nil, fmt.Errorf("rails fetch %s: %w: %w", j.id, ctx.Err(), err)
			}
			return nil, fmt.Errorf("rails fetch %s: %w", j.id, ctx.Err())
		case <-poll.C:
		}
	}
}

// errRailsFetchRunning marks a fetch that was cancelled and may still be
// writing into its checkpoint directory: neither its files nor the
// directory may be touched until it ends (EnsureLocal does not fall
// through to another tier).
var errRailsFetchRunning = report.Sentinel(report.NewCode("RAILS_FETCH_RUNNING"), report.Msg("the cancelled rails fetch may still be running"))

// railsStopWait bounds the wait for a cancelled fetch to end; past it the
// rails pod is deleted, which ends the fetch with it. Variables for tests.
var (
	railsStopWait    = time.Minute
	railsPodGoneWait = 2 * time.Minute
)

// stopRailsJob ends job j on rails pod pod and returns once nothing of it
// runs: a job the pod has not taken yet is withdrawn; a running one is
// asked to stop and waited for, its files kept until it has, as the pod
// stops a job by the pid it recorded. A fetch that does not stop in
// railsStopWait is ended with its pod. It returns errRailsFetchRunning
// when that cannot be confirmed.
func (a *Agent) stopRailsJob(pod string, j railsJob) error {
	if os.Remove(j.path(".args")) == nil {
		return nil // the pod never took it
	}
	if err := os.WriteFile(j.path(".cancel"), nil, 0o600); err != nil {
		return fmt.Errorf("%w: ask it to stop: %w", errRailsFetchRunning, err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), railsStopWait)
	defer cancel()
	if a.waitRailsJobGone(ctx, pod, j) {
		return nil
	}
	a.log.WithFields(map[string]interface{}{"pod": pod, "job": j.id}).Warn("rails: a cancelled fetch did not stop; deleting its rails pod")
	dctx, dcancel := context.WithTimeout(context.Background(), railsPodGoneWait)
	defer dcancel()
	zero := int64(0)
	if err := a.kubeClient.CoreV1().Pods(a.config.Rails.Namespace).Delete(dctx, pod, metav1.DeleteOptions{GracePeriodSeconds: &zero}); err != nil && !apierrors.IsNotFound(err) {
		return fmt.Errorf("%w: delete its rails pod %s: %w", errRailsFetchRunning, pod, err)
	}
	if a.waitRailsJobGone(dctx, pod, j) {
		return nil
	}
	return fmt.Errorf("%w: rails pod %s is still there", errRailsFetchRunning, pod)
}

// waitRailsJobGone waits until job j has exited or its rails pod is gone,
// and reports which happened before ctx ended. A pod being deleted may
// still run the fetch: only a pod that is gone or ended counts.
func (a *Agent) waitRailsJobGone(ctx context.Context, pod string, j railsJob) bool {
	t := time.NewTicker(railsJobPoll)
	defer t.Stop()
	for {
		if _, err := os.Stat(j.path(".exit")); err == nil {
			return true
		}
		p, err := a.kubeClient.CoreV1().Pods(a.config.Rails.Namespace).Get(ctx, pod, metav1.GetOptions{})
		if apierrors.IsNotFound(err) || (err == nil && podEnded(p)) {
			return true
		}
		select {
		case <-ctx.Done():
			return false
		case <-t.C:
		}
	}
}

// parseFetchOutput reads a nvstor-peer fetch's result from its exit code
// and its --json line (the last line of out). reason names how it ended
// when it printed nothing (a signal).
func parseFetchOutput(ctx context.Context, exit int, out, reason string) (*railsFetchResult, error) {
	lines := strings.Split(strings.TrimSpace(out), "\n")
	var res railsFetchResult
	if err := json.Unmarshal([]byte(strings.TrimSpace(lines[len(lines)-1])), &res); err != nil {
		// A fetch killed by a signal prints no line: the exit code decides.
		res = railsFetchResult{ExitCode: exit}
	}
	if exit != 0 || !res.OK {
		kind, msg := "other", reason
		if res.ErrorKind != nil {
			kind = *res.ErrorKind
		}
		if res.Error != nil {
			msg = *res.Error
		}
		e := report.New(codeRailsFetchFailed, report.KV("exit", report.Int(exit)), report.KV("kind", railsErrorKind(kind).Safe()))
		if msg != "" {
			e = e.WithRefs(toollog.WriteBytes(ctx, "nvstor-peer-fetch", []byte(msg)))
		}
		return nil, e
	}
	return &res, nil
}

// The kinds of nvstor-peer's error_kind (nvstor-peer outcome.rs,
// ErrorKind::as_str), as codes: the field is tool output, so its text is
// never passed on, and a kind not on the list is railsKindUnrecognized.
var (
	railsKindOther        = report.NewCode("RAILS_KIND_OTHER")
	railsKindUsage        = report.NewCode("RAILS_KIND_USAGE")
	railsKindAuth         = report.NewCode("RAILS_KIND_AUTH")
	railsKindUnavailable  = report.NewCode("RAILS_KIND_UNAVAILABLE")
	railsKindIntegrity    = report.NewCode("RAILS_KIND_INTEGRITY")
	railsKindDestination  = report.NewCode("RAILS_KIND_DESTINATION")
	railsKindUnrecognized = report.NewCode("RAILS_KIND_UNRECOGNIZED")
)

func railsErrorKind(kind string) report.Code {
	switch kind {
	case "other":
		return railsKindOther
	case "usage":
		return railsKindUsage
	case "auth":
		return railsKindAuth
	case "unavailable":
		return railsKindUnavailable
	case "integrity":
		return railsKindIntegrity
	case "destination":
		return railsKindDestination
	}
	return railsKindUnrecognized
}
