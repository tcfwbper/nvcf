// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The canary test of invariant I1 (docs/design/FAILURE-VISIBILITY.md):
// bytes the agent did not write never leave the node. Every failing tool
// path runs with output that carries a canary token in each format a
// review found the redactor missing, with the redactor switched off
// (redact.SetIdentityForTesting). Every off-node sink is then read in its
// final state: the agent's log and the standard logger, the events it
// recorded or created, every ConfigMap and pod in the fake API server,
// every HTTP reply's body and headers, and every span. The canary must be
// in none of them, and must be in the tool log on the node's data volume:
// the path ran, and an operator can still read what the tool said.
//
// canary_adapt_test.go holds the few calls whose shape the rework changed.

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace/noop"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8sevents "k8s.io/client-go/tools/record"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/redact"
)

// canaryToken is the token planted; canaryForms is it in every format the
// redactor reviews found a leak in, one per line of a tool's output.
const canaryToken = "cnryQ7x9Zt4LmW2pB8vKd3"

func canaryForms() []string {
	esc := `\u00` + strconv.FormatInt(int64(canaryToken[0]), 16) + canaryToken[1:]
	return []string{
		"token: !!str " + canaryToken,                          // YAML tag
		"anchor: &a " + canaryToken,                            // YAML anchor
		`{"detail":"` + esc + `"}`,                             // JSON-escaped
		base64.StdEncoding.EncodeToString([]byte(canaryToken)), // base64
		`password="` + canaryToken,                             // unclosed quote
		"key: |",                                               // block scalar
		"  " + canaryToken,
		"https://store.example/ckpt?sig=" + canaryToken,    // URL query
		"--hf_token " + canaryToken + " -p " + canaryToken, // flags
		"Error (criu/cr-dump.c:1): " + canaryToken,         // a CRIU error line
		"pid=7 quiesce: err busy (" + canaryToken + ")",    // a gpushare reply
	}
}

// canaryOutput is a tool's output carrying every form, ending on a
// failure line the catalogue knows.
func canaryOutput() string { return strings.Join(canaryForms(), "\n") + "\n" }

// canaryNeedles are what a sink must not hold: the token, its part after
// an escaped first byte, and its base64.
func canaryNeedles() []string {
	return []string{canaryToken, canaryToken[1:], base64.StdEncoding.EncodeToString([]byte(canaryToken))}
}

// canaryScript prints the canary output on stdout and stderr and exits
// with code.
func canaryScript(t *testing.T, code int) string {
	t.Helper()
	f := filepath.Join(t.TempDir(), "out.txt")
	if err := os.WriteFile(f, []byte(canaryOutput()), 0o600); err != nil {
		t.Fatal(err)
	}
	return fmt.Sprintf(`cat %q; cat %q >&2; exit %d`, f, f, code)
}

// canarySinks is every off-node sink of one run.
type canarySinks struct {
	t       *testing.T
	a       *Agent
	log     *bytes.Buffer
	std     *bytes.Buffer
	rec     *k8sevents.FakeRecorder
	spans   *tracetest.SpanRecorder
	replies strings.Builder
	extra   map[string]string
}

// newCanarySinks is an agent (fallbackAgent) whose every sink is
// captured, with the redactor off and its tool log on a fresh data
// volume.
func newCanarySinks(t *testing.T) *canarySinks {
	t.Helper()
	t.Cleanup(redact.SetIdentityForTesting())
	a, _ := fallbackAgent(t)
	a.config.CheckpointDir = t.TempDir()
	a.config.ToolLogDir = t.TempDir()
	canaryToolLog(t, a)
	s := &canarySinks{t: t, a: a, log: &bytes.Buffer{}, std: &bytes.Buffer{}, rec: k8sevents.NewFakeRecorder(1024), extra: map[string]string{}}
	a.log = sinkLogger(s.log)
	a.events = s.rec
	prevOut := logrus.StandardLogger().Out
	logrus.SetOutput(s.std)
	t.Cleanup(func() { logrus.SetOutput(prevOut) })
	s.spans = tracetest.NewSpanRecorder()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(s.spans)))
	t.Cleanup(func() { otel.SetTracerProvider(noop.NewTracerProvider()) })
	return s
}

// reply keeps an HTTP reply's status, headers and body.
func (s *canarySinks) reply(rec *httptest.ResponseRecorder) {
	fmt.Fprintf(&s.replies, "%d %v %s\n", rec.Code, rec.Header(), rec.Body.String())
}

// serve is h's reply to a request with body, kept.
func (s *canarySinks) serve(h http.Handler, method, path, body string) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(method, path, strings.NewReader(body)))
	s.reply(rec)
	return rec
}

// all is every sink's final state, by name.
func (s *canarySinks) all() map[string]string {
	t := s.t
	ctx := context.Background()
	out := map[string]string{"agent log": s.log.String(), "standard logger": s.std.String(),
		"recorded events": recorded(s.rec), "spans": spanText(s.spans.Ended()), "http replies": s.replies.String()}
	var cms, pods, evs strings.Builder
	if list, err := s.a.kubeClient.CoreV1().ConfigMaps("").List(ctx, metav1.ListOptions{}); err == nil {
		for _, cm := range list.Items {
			for k, v := range cm.Data {
				fmt.Fprintf(&cms, "%s/%s/%s=%s\n", cm.Namespace, cm.Name, k, v)
			}
			fmt.Fprintf(&cms, "%v\n", cm.Annotations)
		}
	} else {
		t.Fatal(err)
	}
	if list, err := s.a.kubeClient.CoreV1().Pods("").List(ctx, metav1.ListOptions{}); err == nil {
		for _, p := range list.Items {
			fmt.Fprintf(&pods, "%s %v %v\n", p.Name, p.Annotations, p.Labels)
			for _, c := range p.Status.Conditions {
				fmt.Fprintf(&pods, "%s %s\n", c.Reason, c.Message)
			}
		}
	}
	if list, err := s.a.kubeClient.CoreV1().Events("").List(ctx, metav1.ListOptions{}); err == nil {
		for _, e := range list.Items {
			if !strings.HasPrefix(e.Name, "planted-") {
				fmt.Fprintf(&evs, "%s %s\n", e.Reason, e.Message)
			}
		}
	}
	out["configmaps"], out["pods"], out["created events"] = cms.String(), pods.String(), evs.String()
	for k, v := range s.extra {
		out[k] = v
	}
	return out
}

// check fails on a canary in any sink or in any file under a served
// directory (servedDirs and the checkpoints' host path: what the rails
// serve exports, L2 copies off the node or pods mount), and unless the
// tool log directory holds it.
func (s *canarySinks) check() {
	t := s.t
	t.Helper()
	s.sweepRoutes()
	for sink, text := range s.all() {
		for _, n := range canaryNeedles() {
			if i := strings.Index(text, n); i >= 0 {
				t.Errorf("%s holds the canary: …%q…", sink, text[max(0, i-120):min(len(text), i+len(n)+40)])
				break
			}
		}
	}
	for _, d := range append(s.a.config.servedDirs(), s.a.config.CheckpointHostDir) {
		if d != "" && canaryInToolLog(t, d) {
			t.Errorf("a file under the served directory %s holds the canary: it leaves the node or reaches a pod", d)
		}
	}
	if !canaryInToolLog(t, s.a.config.ToolLogDir) {
		t.Errorf("no tool log under %s holds the canary: the raw output is lost to the operator", s.a.config.ToolLogDir)
	}
}

// canaryInToolLog reports whether a file under dir holds the canary.
func canaryInToolLog(t *testing.T, dir string) bool {
	t.Helper()
	found := false
	_ = filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		b, rerr := os.ReadFile(p) //nolint:gosec // the test's own temp dir
		if rerr == nil && bytes.Contains(b, []byte(canaryToken)) {
			found = true
		}
		return nil
	})
	return found
}

// stubGPUShareTool makes the gpushare tool a shell script under the real
// runner (runTool): "gpus" answers a GPU, every other verb fails with the
// canary output.
func stubGPUShareTool(t *testing.T, code int) {
	t.Helper()
	script := canaryScript(t, code)
	prev := gpushareToolRun
	t.Cleanup(func() { gpushareToolRun = prev })
	gpushareToolRun = func(ctx context.Context, _ gpuToolTarget, _ []string, _ time.Duration, args ...string) (string, error) {
		if toolVerb(args) == "gpus" {
			return canaryRunTool(ctx, `echo GPU-0`, args)
		}
		return canaryRunTool(ctx, script, args)
	}
}

// failingThrough sends err through every typed sink a failure reaches:
// a failed capture's record and event, a failed group restore's record,
// event and evidence, the blocked list, and a restore's event.
func (s *canarySinks) failingThrough(err error) {
	ctx := context.Background()
	a := s.a
	c := a.criuRestorer()
	log := logrus.NewEntry(a.log)
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	if _, cerr := a.kubeClient.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); cerr != nil && !strings.Contains(cerr.Error(), "exists") {
		s.t.Fatal(cerr)
	}
	data := map[string]string{"state": criuGroupStateCapturing}
	c.captureFailed(ctx, data, []*corev1.Pod{pod}, err, log)
	s.extra["capture record data"] = fmt.Sprint(data)
	c.observeGroupCapture(ctx, "k1", pod, 2, 2, err, time.Second, log)
	c.observeRestore("k1", pod, "H100", 2, "failed", err, time.Second, log)
	if merr := c.markFailed(ctx, "ckpt-1", err); merr != nil {
		s.t.Fatal(merr)
	}
	c.failGroup(ctx, pod, "k1", true, err, log)
	d := map[string]string{"state": criuGroupStateComplete}
	recordFailure(d, "c0", true, err)
	recordFailure(d, "c0", false, err)
	s.extra["restore record data"] = fmt.Sprint(d)
	log.WithError(err).Error("the failure as the agent logs it")
}

func TestCanary_GPUShareSuspend(t *testing.T) {
	s := newCanarySinks(t)
	stubGPUShareTool(t, 3)
	_, _, err := gpushareSuspend(context.Background(), 1, []int{7}, "", 0, logrus.NewEntry(s.a.log))
	if err == nil {
		t.Fatal("the suspend did not fail")
	}
	s.failingThrough(err)
	s.check()
}

func TestCanary_GPUShareResume(t *testing.T) {
	s := newCanarySinks(t)
	stubGPUShareTool(t, 4)
	err := gpushareResume(context.Background(), 1, []int{7}, "", "", 0, logrus.NewEntry(s.a.log))
	if err == nil {
		t.Fatal("the resume did not fail")
	}
	s.failingThrough(err)
	s.check()
}

func TestCanary_GPUShareOpen(t *testing.T) {
	s := newCanarySinks(t)
	script := canaryScript(t, 5)
	err := openHeldGPUOnUnlock("s1", fabricVerdictUnlock, nil, func() error {
		_, err := canaryRunTool(context.Background(), script, []string{"open", "7"})
		return err
	})
	if err == nil {
		t.Fatal("the open did not fail")
	}
	s.failingThrough(err)
	s.check()
}

// A member's restore fails on its node's agent (its /v1/restore, the
// production handler) and the leader reads its reply (postRestore), then
// records the group's failure with every member's (memberFailure).
func TestCanary_GPUShareRestoreMemberOverHTTP(t *testing.T) {
	s := newCanarySinks(t)
	stubGPUShareTool(t, 6)
	prev := restoreForRequest
	t.Cleanup(func() { restoreForRequest = prev })
	restoreForRequest = func(a *Agent, ctx context.Context, _ RestoreRequest) (*RestoreResult, error) {
		return nil, gpushareResume(ctx, 1, []int{7}, "", "", 0, logrus.NewEntry(a.log))
	}
	srv := httptest.NewServer(canaryRecording(s, canaryServerHandler(http.HandlerFunc(s.a.restoreHandler))))
	t.Cleanup(srv.Close)
	_, err := postRestore(context.Background(), srv.Client(), srv.URL, RestoreRequest{CheckpointID: "c0"})
	if err == nil {
		t.Fatal("the member's restore did not fail")
	}
	s.failingThrough(canaryMembersFailed("group restore", "s1", 2, "fn/kimi-1", err))
	s.check()
}

// canaryRecording keeps every reply h writes in s.
func canaryRecording(s *canarySinks, h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, r)
		s.reply(rec)
		for k, v := range rec.Header() {
			w.Header()[k] = v
		}
		w.WriteHeader(rec.Code)
		_, _ = w.Write(rec.Body.Bytes())
	})
}

func TestCanary_CRIUDump(t *testing.T) {
	s := newCanarySinks(t)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "dump.log"), []byte(canaryOutput()), 0o600); err != nil {
		t.Fatal(err)
	}
	err := canaryDumpFailure(context.Background(), dir, canaryScript(t, 1))
	if err == nil {
		t.Fatal("the dump did not fail")
	}
	s.failingThrough(err)
	s.check()
}

func TestCanary_CRIURestore(t *testing.T) {
	s := newCanarySinks(t)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "restore.log"), []byte(canaryOutput()), 0o600); err != nil {
		t.Fatal(err)
	}
	err := canaryRestoreFailure(context.Background(), dir, canaryScript(t, 1))
	if err == nil {
		t.Fatal("the restore did not fail")
	}
	s.failingThrough(err)
	s.check()
}

// The GPU probe's tool answers with a step of its own words: a faulty
// GPU's node event and the log must not quote it, nor its stderr.
func TestCanary_GPUProbe(t *testing.T) {
	s := newCanarySinks(t)
	tool := filepath.Join(t.TempDir(), "probe")
	f := filepath.Join(t.TempDir(), "out.txt")
	if err := os.WriteFile(f, []byte(canaryOutput()), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tool, []byte(fmt.Sprintf("#!/bin/sh\necho %s CUDA_ERROR_ECC_UNCORRECTABLE\ncat %q >&2\nexit 2\n", canaryToken, f)), 0o700); err != nil { //nolint:gosec // an executable script
		t.Fatal(err)
	}
	unknown := filepath.Join(t.TempDir(), "probe-unknown")
	if err := os.WriteFile(unknown, []byte(fmt.Sprintf("#!/bin/sh\ncat %q\ncat %q >&2\nexit 9\n", f, f)), 0o700); err != nil { //nolint:gosec // an executable script
		t.Fatal(err)
	}
	prev := gpuProbeRun
	t.Cleanup(func() { gpuProbeRun = prev })
	gpuProbeRun = func(ctx context.Context, uuid string) (string, error) {
		if uuid == "GPU-unknown" {
			return runGPUProbe(ctx, unknown, "/lib/libcuda.so.1", uuid)
		}
		return runGPUProbe(ctx, tool, "/lib/libcuda.so.1", uuid)
	}
	faults := s.a.probeGPUs(context.Background(), []string{"GPU-0", "GPU-unknown"}, logrus.NewEntry(s.a.log))
	if len(faults) != 1 {
		t.Fatalf("faults = %v, want the one faulty GPU", faults)
	}
	// A failed restore on it answers its leader with the faults.
	rec := httptest.NewRecorder()
	writeRestoreFailure(rec, &gpuFaultError{Faults: faults, cause: errors.New("restore failed")})
	s.reply(rec)
	s.check()
}

// A pod that never started under the library: its termination message
// and the kubelet's events carry the canary; the mark on its record, the
// pod's evidence and its replacement must not.
func TestCanary_TerminationMessageAndEvents(t *testing.T) {
	s := newCanarySinks(t)
	ctx := context.Background()
	now := time.Now()
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	term := pod.Status.ContainerStatuses[0].LastTerminationState.Terminated
	term.Message = canaryOutput()
	term.StartedAt, term.FinishedAt = metav1.NewTime(now.Add(-time.Minute)), metav1.NewTime(now)
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := s.a.kubeClient.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	for i, reason := range []string{"Unhealthy", "Killing"} {
		ev := &corev1.Event{ObjectMeta: metav1.ObjectMeta{Name: fmt.Sprintf("planted-%d", i), Namespace: "fn"},
			InvolvedObject: corev1.ObjectReference{Kind: "Pod", Namespace: "fn", Name: pod.Name, UID: pod.UID, FieldPath: "spec.containers{engine}"},
			Reason:         reason, Message: "Liveness probe failed: " + canaryOutput(), Type: corev1.EventTypeWarning,
			FirstTimestamp: metav1.NewTime(now.Add(-time.Second)), LastTimestamp: metav1.NewTime(now.Add(-time.Second)), Count: 1}
		if _, err := s.a.kubeClient.CoreV1().Events("fn").Create(ctx, ev, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	s.a.kubeClient = plantedLogs{Interface: s.a.kubeClient, body: canaryOutput(), previous: canaryOutput()}
	c := s.a.criuRestorer()
	first := pod.DeepCopy()
	first.Status.ContainerStatuses[0].RestartCount = 1
	c.logFirstFailedRun(ctx, first)
	c.considerFallback(ctx, pod)
	s.extra["kubelet kill"] = s.a.kubeletKill(ctx, pod, "engine", term).String()
	s.extra["failed start"] = failedStart(pod).String()
	// Tenant text is not a tool's: no tool log is asked of it.
	for sink, text := range s.all() {
		for _, n := range canaryNeedles() {
			if strings.Contains(text, n) {
				t.Errorf("%s holds the canary", sink)
				break
			}
		}
	}
}

// The data filesystem guard reads mount options and paths from the
// kernel's mount table: its event and its blocked reply carry none.
func TestCanary_DataFSGuard(t *testing.T) {
	s := newCanarySinks(t)
	v := DataFSVerdict{Result: "on-image", Reason: "mount options " + canaryOutput(),
		OnImage: []DataDir{{Name: canaryToken, Path: "/data/" + canaryToken}}, ImageStorage: "/var/lib/" + canaryToken}
	if err := canaryDataFSEvent(context.Background(), s.a, v); err != nil {
		t.Fatal(err)
	}
	h := canaryDataFSHandler(s.a, v)
	s.serve(h, http.MethodGet, "/health", "")
	s.serve(h, http.MethodGet, "/v1/anything", "")
	s.check()
}

// Go's own errors quote their input: strconv's quotes a tenant's env
// value, which flows into an error the agent wraps. Through every typed
// sink, none of it may show.
func TestCanary_GoErrorQuotesTenantValue(t *testing.T) {
	s := newCanarySinks(t)
	_, perr := strconv.Atoi(canaryOutput())
	err := fmt.Errorf("the pod's NVSNAP_GPU_COUNT: %w", perr)
	s.failingThrough(err)
	rec := httptest.NewRecorder()
	canaryWriteFailure(rec, err)
	s.reply(rec)
	// Agent stderr is not a typed sink: only the typed sinks are checked.
	all := s.all()
	delete(all, "agent log")
	delete(all, "standard logger")
	for sink, text := range all {
		for _, n := range canaryNeedles() {
			if strings.Contains(text, n) {
				t.Errorf("%s holds the canary quoted by a Go error", sink)
				break
			}
		}
	}
}
