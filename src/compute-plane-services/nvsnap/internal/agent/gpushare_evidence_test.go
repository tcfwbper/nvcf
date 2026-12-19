// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace/noop"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// A pod replaced after failing under the library leaves on its record
// what tells a probe's kill from another: the last termination, its probes'
// shapes and grace period, and the pod's events. Of its workload's log,
// the agent's log keeps where it is and its signatures; the record, none.
func TestConsiderGPUShareFailure_KeepsTheEvidence(t *testing.T) {
	a, cs := fallbackAgent(t)
	var agentLog bytes.Buffer
	l := logrus.New()
	l.SetOutput(&agentLog)
	a.log = l
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	now := time.Now()
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	term := pod.Status.ContainerStatuses[0].LastTerminationState.Terminated
	term.StartedAt, term.FinishedAt = metav1.NewTime(now.Add(-time.Minute)), metav1.NewTime(now)
	grace := int64(30)
	pod.Spec.TerminationGracePeriodSeconds = &grace
	pod.Spec.Containers[0].LivenessProbe = &corev1.Probe{
		ProbeHandler:  corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Path: "/health", Port: intstr.FromInt32(8000)}},
		PeriodSeconds: 10, TimeoutSeconds: 1, FailureThreshold: 3,
	}
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, err := cs.CoreV1().Events("fn").Create(ctx, &corev1.Event{
		ObjectMeta:     metav1.ObjectMeta{Name: "k", Namespace: "fn"},
		InvolvedObject: corev1.ObjectReference{Kind: "Pod", Namespace: "fn", Name: "engine-0", UID: "uid-0", FieldPath: "spec.containers{engine}"},
		Reason:         "Killing", Message: "Container engine failed liveness probe, will be restarted", LastTimestamp: metav1.NewTime(now),
	}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.considerFallback(ctx, pod)

	raw := getRecord(t, a, criuGroupConfigMapName(fnKey(t, a)))[groupGPUShareEvidenceKey]
	var e gpushareEvidence
	if err := decodeReport([]byte(raw), &e); err != nil {
		t.Fatalf("evidence %q: %v", raw, err)
	}
	if e.Namespace.String() != "fn" || e.Pod.String() != "engine-0" || e.UID.String() != "uid-0" || e.Container.String() != "engine" || e.RestartCount != 2 {
		t.Errorf("evidence names %s/%s %s %s restarts %d", e.Namespace, e.Pod, e.UID, e.Container, e.RestartCount)
	}
	if e.LastState == nil || e.LastState.Reason.String() != "Error" || e.LastState.ExitCode != 137 || !e.LastState.FinishedAt.Equal(term.FinishedAt.Time) {
		t.Errorf("lastState %+v", e.LastState)
	}
	if len(e.Probes) != 1 || e.Probes[0].String() != "liveness http :8000 initialDelay=0s period=10s timeout=1s failureThreshold=3" {
		t.Errorf("probes %v", e.Probes)
	}
	if e.GracePeriodS == nil || *e.GracePeriodS != 30 {
		t.Errorf("grace period %v", e.GracePeriodS)
	}
	if len(e.Events) != 1 || e.Events[0].Reason.String() != "Killing" || e.Events[0].Container.String() != "engine" ||
		strings.Contains(raw, "will be restarted") {
		t.Errorf("events %+v, or the record keeps an event's message", e.Events)
	}
	// The fake clientset answers every log read with "fake logs".
	if strings.Contains(raw, "fake logs") {
		t.Error("the record keeps the workload's log")
	}
	if !strings.Contains(agentLog.String(), "the failed run's log, before the pod is replaced") || !strings.Contains(agentLog.String(), "logSignatures") ||
		strings.Contains(agentLog.String(), "fake logs") {
		t.Errorf("the agent's log lacks the failed run's pointer, or keeps its text:\n%s", agentLog.String())
	}
}

// A replaced pod's failed run whose log read a stream reset cuts after
// the startup banner is read again before the pod goes: the OOM past the
// cut is logged, once.
func TestConsiderGPUShareFailure_RereadsALogCutShort(t *testing.T) {
	a, cs := fallbackAgent(t)
	reads := 0
	a.kubeClient = plantedLogs{Interface: cs,
		read: func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
			reads++
			if reads == 1 {
				return []byte("INFO starting engine\n"), nil
			}
			return []byte("INFO starting engine\n" + oomLine + "\n"), nil
		},
		failAfter: func(*corev1.PodLogOptions) error {
			if reads == 1 {
				return errors.New("stream error: stream ID 3; INTERNAL_ERROR")
			}
			return nil
		}}
	var agentLog bytes.Buffer
	l := logrus.New()
	l.SetOutput(&agentLog)
	a.log = l
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	(&criuAutoRestorer{a: a}).considerFallback(ctx, pod)
	out := agentLog.String()
	if n := strings.Count(out, "before the pod is replaced"); n != 1 || !strings.Contains(out, "cuda.oom") || strings.Contains(out, "part of it") {
		t.Errorf("want the whole run's OOM logged once (%d logged, %d reads):\n%s", n, reads, out)
	}
}

// A pod nothing would recreate is left as it is, its logs with it: the
// agent does not copy them.
func TestConsiderGPUShareFailure_NoLogTailForAPodItKeeps(t *testing.T) {
	a, cs := fallbackAgent(t)
	var agentLog bytes.Buffer
	l := logrus.New()
	l.SetOutput(&agentLog)
	a.log = l
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.considerFallback(ctx, pod)
	if getRecord(t, a, criuGroupConfigMapName(fnKey(t, a)))[groupGPUShareEvidenceKey] == "" {
		t.Error("no evidence on the record")
	}
	if strings.Contains(agentLog.String(), "before the pod is replaced") {
		t.Error("the agent read the log of a pod it leaves in place")
	}
}

// The record keeps the last gpushareEvidenceEvents events, oldest dropped
// first, and the whole within gpushareEvidenceMax.
func TestGPUShareEvidence_Bounded(t *testing.T) {
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	base := time.Date(2026, 11, 13, 0, 0, 0, 0, time.UTC)
	var evs []corev1.Event
	for i := 49; i >= 0; i-- { // newest first: the order must not matter
		evs = append(evs, corev1.Event{Reason: fmt.Sprintf("R%c", 'A'+i%26), Message: strings.Repeat("m", 4096),
			LastTimestamp: metav1.NewTime(base.Add(time.Duration(i) * time.Second))})
	}
	e := newGPUShareEvidence(pod, "engine", pod.Status.ContainerStatuses[0].LastTerminationState.Terminated, evs)
	if len(e.Events) != gpushareEvidenceEvents || e.EventsDropped != 50-gpushareEvidenceEvents {
		t.Fatalf("kept %d events, dropped %d", len(e.Events), e.EventsDropped)
	}
	if !e.Events[0].At.Equal(base.Add(30*time.Second)) || !e.Events[len(e.Events)-1].At.Equal(base.Add(49*time.Second)) {
		t.Errorf("kept %v … %v, want the last 20", e.Events[0].At, e.Events[len(e.Events)-1].At)
	}

	// Past the byte bound, the oldest events go first.
	big := gpushareEvidence{Pod: report.Name("p"), Container: report.Name("c")}
	for i := range 400 {
		big.Events = append(big.Events, eventShape{At: base.Add(time.Duration(i) * time.Second), Reason: report.Reason("Unhealthy"), Type: report.Reason("Warning"),
			Container: report.Name("engine"), Signatures: []signature{{sig("probe.liveness_failed"), 1}, {sig("py.RuntimeError"), 3}}})
	}
	s := big.encode().String()
	if s == "" || len(s) > gpushareEvidenceMax {
		t.Fatalf("encoded %d bytes, max %d", len(s), gpushareEvidenceMax)
	}
	var back gpushareEvidence
	if err := decodeReport([]byte(s), &back); err != nil {
		t.Fatal(err)
	}
	if back.EventsDropped == 0 || !back.Events[len(back.Events)-1].At.Equal(base.Add(399*time.Second)) {
		t.Errorf("dropped %d, last %v", back.EventsDropped, back.Events[len(back.Events)-1].At)
	}
}

// A probe keeps its shape: never its path, command or headers.
func TestProbeShape(t *testing.T) {
	for want, p := range map[string]*corev1.Probe{
		"startup tcp :8000 initialDelay=5s period=2s timeout=1s failureThreshold=600": {
			ProbeHandler: corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{Port: intstr.FromInt32(8000)}}, InitialDelaySeconds: 5, PeriodSeconds: 2, TimeoutSeconds: 1, FailureThreshold: 600},
		"startup grpc :9000 initialDelay=0s period=0s timeout=0s failureThreshold=0": {
			ProbeHandler: corev1.ProbeHandler{GRPC: &corev1.GRPCAction{Port: 9000}}},
		"startup exec initialDelay=0s period=0s timeout=0s failureThreshold=0": {
			ProbeHandler: corev1.ProbeHandler{Exec: &corev1.ExecAction{Command: []string{"secret-token"}}}},
		"startup http :8000 initialDelay=0s period=0s timeout=0s failureThreshold=0": {
			ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Path: "/health?token=t0k&sig=s1g#frag", Port: intstr.FromInt32(8000),
				HTTPHeaders: []corev1.HTTPHeader{{Name: "Authorization", Value: "Bearer t0k"}}}}},
		"startup http :http-api initialDelay=0s period=0s timeout=0s failureThreshold=0": {
			ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Path: "/" + strings.Repeat("<&>", 20000), Port: intstr.FromString("http-api")}}},
	} {
		if got := probeShapeOf(probeStartup, p).String(); got != want {
			t.Errorf("probe shape = %q, want %q", got, want)
		}
	}
}

// The log read is of the run lastFailure chose: the current run when it
// has terminated with a failure, else the previous one.
func TestFailedRunLog(t *testing.T) {
	status := func(cur *corev1.ContainerStateTerminated) *corev1.Pod {
		return &corev1.Pod{Status: corev1.PodStatus{ContainerStatuses: []corev1.ContainerStatus{{
			Name: "inference", RestartCount: 1,
			State:                corev1.ContainerState{Terminated: cur},
			LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1}},
		}}}}
	}
	for name, tc := range map[string]struct {
		cur          *corev1.ContainerStateTerminated
		wantPrevious bool
	}{
		"current run failed":      {&corev1.ContainerStateTerminated{ExitCode: 137}, false},
		"current run running":     {nil, true},
		"current run exited zero": {&corev1.ContainerStateTerminated{ExitCode: 0}, true},
	} {
		if got := failedRunLog(status(tc.cur), "inference"); (got == runPrevious) != tc.wantPrevious {
			t.Errorf("%s: run %s, want previous %v", name, got, tc.wantPrevious)
		}
	}
}

// The first failed run under the library is the one that says why: by the
// time the pod is replaced the kubelet keeps only the last run's log, and
// in a gang that run often fails only because a peer restarted. Its log
// tail goes to the agent's log at the first failure, once per pod.
func TestConsiderGPUShareFailure_LogsTheFirstFailedRun(t *testing.T) {
	a, cs := fallbackAgent(t)
	var agentLog bytes.Buffer
	l := logrus.New()
	l.SetOutput(&agentLog)
	a.log = l
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.considerFallback(ctx, pod)
	c.considerFallback(ctx, pod) // the pod's next event: not logged again
	if n := strings.Count(agentLog.String(), "the first failed run's log under the library"); n != 1 {
		t.Fatalf("first failed run logged %d times, want 1:\n%s", n, agentLog.String())
	}
	if !strings.Contains(agentLog.String(), "logSignatures") || strings.Contains(agentLog.String(), "fake logs") {
		t.Errorf("no log pointer, or the log's text:\n%s", agentLog.String())
	}
	if cm, err := cs.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(fnKey(t, a)), metav1.GetOptions{}); err == nil && cm.Data[groupGPUShareEvidenceKey] != "" {
		t.Error("one failure marked the configuration")
	}
	if _, err := cs.CoreV1().Pods("fn").Get(ctx, pod.Name, metav1.GetOptions{}); err != nil {
		t.Errorf("one failure replaced the pod: %v", err)
	}
}

// A pod without the library is not the library's: its first failure is
// not logged.
func TestConsiderGPUShareFailure_NoFirstRunLogWithoutTheLibrary(t *testing.T) {
	a, cs := fallbackAgent(t)
	var agentLog bytes.Buffer
	l := logrus.New()
	l.SetOutput(&agentLog)
	a.log = l
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	pod := crashing(enginePod(0), 1, 1)
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.considerFallback(ctx, pod)
	if strings.Contains(agentLog.String(), "first failed run") {
		t.Errorf("logged a pod without the library:\n%s", agentLog.String())
	}
}

// The first failed run is the first run that failed, not the first
// restart: a run that failed after one that exited zero is still the first
// failure. Any second failure is not.
func TestFirstFailedRun(t *testing.T) {
	failed := &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error"}
	exitedZero := &corev1.ContainerStateTerminated{ExitCode: 0, Reason: "Completed"}
	waiting := corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "CrashLoopBackOff"}}
	for name, tc := range map[string]struct {
		restarts  int32
		last, cur *corev1.ContainerStateTerminated
		want      bool
	}{
		"failed once, restarted":              {1, failed, nil, true},
		"failed once, not restarted":          {0, nil, failed, true},
		"failed after a run that exited zero": {1, exitedZero, failed, true},
		"failed twice":                        {1, failed, failed, false},
		"failed after two restarts":           {2, failed, nil, false},
		"failed after an unknown earlier run": {1, nil, failed, false},
		"failed third run after a zero exit":  {2, exitedZero, failed, false},
		"only exited zero":                    {1, exitedZero, nil, false},
	} {
		pod := enginePod(0)
		st := corev1.ContainerStatus{Name: "engine", RestartCount: tc.restarts, State: waiting}
		if tc.last != nil {
			st.LastTerminationState = corev1.ContainerState{Terminated: tc.last}
		}
		if tc.cur != nil {
			st.State = corev1.ContainerState{Terminated: tc.cur}
		}
		pod.Status.ContainerStatuses = []corev1.ContainerStatus{st}
		if _, _, got := firstFailedRun(pod); got != tc.want {
			t.Errorf("%s: firstFailedRun = %v, want %v", name, got, tc.want)
		}
	}
}

// logReads records the options of every log read on cs and, on the first
// one, sets the engine container's restart count to restartTo (when >= 0):
// the kubelet restarting it while the agent reads.
func logReads(t *testing.T, cs *fake.Clientset, restartTo int32) *[]corev1.PodLogOptions {
	t.Helper()
	var reads []corev1.PodLogOptions
	cs.PrependReactor("get", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		ga, ok := action.(k8stesting.GenericAction)
		if !ok || action.GetSubresource() != "log" {
			return false, nil, nil
		}
		reads = append(reads, *ga.GetValue().(*corev1.PodLogOptions))
		if len(reads) == 1 && restartTo >= 0 {
			gvr := corev1.SchemeGroupVersion.WithResource("pods")
			obj, err := cs.Tracker().Get(gvr, "fn", "engine-0")
			if err != nil {
				t.Fatal(err)
			}
			p := obj.(*corev1.Pod).DeepCopy()
			p.Status.ContainerStatuses[0].RestartCount = restartTo
			p.Status.ContainerStatuses[0].LastTerminationState = p.Status.ContainerStatuses[0].State
			p.Status.ContainerStatuses[0].State = corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}
			if err := cs.Tracker().Update(gvr, p, "fn"); err != nil {
				t.Fatal(err)
			}
		}
		return false, nil, nil
	})
	return &reads
}

// A log read names no run. When the failed run was the current one and the
// container restarts during the read, that run is now the previous one: it
// is read again, so the tail logged is the run's the pod showed.
func TestLogFailedRunSignatures_RereadsAfterARestart(t *testing.T) {
	a, cs := fallbackAgent(t)
	var agentLog bytes.Buffer
	l := logrus.New()
	l.SetOutput(&agentLog)
	a.log = l
	ctx := context.Background()
	pod := enginePod(0)
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine",
		State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error", ContainerID: "containerd://failed"}}}}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	reads := logReads(t, cs, 1)
	// Each run's log is its own: the signatures logged must be the reread's.
	a.kubeClient = plantedLogs{Interface: cs, body: "Segmentation fault\n", previous: oomLine + "\n"}
	a.logFailedRunSignatures(ctx, pod, "engine", logrus.NewEntry(l), "tail", &runLogReads{}, false)
	if len(*reads) != 2 || (*reads)[0].Previous || !(*reads)[1].Previous {
		t.Fatalf("reads %+v, want current then previous", *reads)
	}
	if strings.Contains(agentLog.String(), "Unverified") || !strings.Contains(agentLog.String(), "cuda.oom") ||
		strings.Contains(agentLog.String(), "proc.segfault") || !strings.Contains(agentLog.String(), "logRun=previous") {
		t.Errorf("want the previous run's signatures only; agent log:\n%s", agentLog.String())
	}
}

// When the run read cannot be the one the pod showed (it was the previous
// run and the container restarted again), the tail says so.
func TestLogFailedRunSignatures_FlagsALaterRun(t *testing.T) {
	a, cs := fallbackAgent(t)
	var agentLog bytes.Buffer
	l := logrus.New()
	l.SetOutput(&agentLog)
	a.log = l
	ctx := context.Background()
	pod := crashing(enginePod(0), 1, 1)
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	reads := logReads(t, cs, 2)
	a.logFailedRunSignatures(ctx, pod, "engine", logrus.NewEntry(l), "tail", &runLogReads{}, false)
	if len(*reads) != 1 || !(*reads)[0].Previous {
		t.Fatalf("reads %+v, want one of the previous run", *reads)
	}
	if !strings.Contains(agentLog.String(), "may be another than the failure") {
		t.Errorf("a later run's tail not flagged:\n%s", agentLog.String())
	}
}

// With no restart during the read, the tail is logged once and unflagged.
func TestLogFailedRunSignatures_NoRestartReadsOnce(t *testing.T) {
	a, cs := fallbackAgent(t)
	var agentLog bytes.Buffer
	l := logrus.New()
	l.SetOutput(&agentLog)
	a.log = l
	ctx := context.Background()
	pod := crashing(enginePod(0), 1, 1)
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	reads := logReads(t, cs, -1)
	a.logFailedRunSignatures(ctx, pod, "engine", logrus.NewEntry(l), "tail", &runLogReads{}, false)
	if len(*reads) != 1 || strings.Contains(agentLog.String(), "Unverified") {
		t.Errorf("reads %+v, agent log:\n%s", *reads, agentLog.String())
	}
}

// failedPod is a pod of configuration cache://cfg whose GPU container
// failed under the library twice, with more failed containers: sidecars
// named in failedSidecars.
func failedPod(t *testing.T, a *Agent, failedSidecars ...string) *corev1.Pod {
	t.Helper()
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	for _, n := range failedSidecars {
		pod.Spec.Containers = append(pod.Spec.Containers, corev1.Container{Name: n})
		pod.Status.ContainerStatuses = append(pod.Status.ContainerStatuses, corev1.ContainerStatus{Name: n, RestartCount: 1,
			LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error"}}})
	}
	// A container that has not failed is not read.
	pod.Spec.Containers = append(pod.Spec.Containers, corev1.Container{Name: "healthy"})
	pod.Status.ContainerStatuses = append(pod.Status.ContainerStatuses, corev1.ContainerStatus{Name: "healthy",
		State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}})
	if _, err := a.kubeClient.CoreV1().Pods("fn").Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	return pod
}

// scanPod is a pod whose GPU container failed once, created in cs.
func scanPod(t *testing.T, cs *fake.Clientset) *corev1.Pod {
	t.Helper()
	pod := enginePod(0)
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine",
		State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error"}}}}
	if _, err := cs.CoreV1().Pods("fn").Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	return pod
}

// recordEvidence is the evidence on configuration cache://cfg's record.
func recordEvidence(t *testing.T, a *Agent) (gpushareEvidence, string) {
	t.Helper()
	d := getRecord(t, a, criuGroupConfigMapName(fnKey(t, a)))
	if d["state"] != criuGroupStateGPUShareFailed {
		t.Errorf("record state %q, want %q", d["state"], criuGroupStateGPUShareFailed)
	}
	raw := d[groupGPUShareEvidenceKey]
	var e gpushareEvidence
	if err := decodeReport([]byte(raw), &e); err != nil {
		t.Fatalf("evidence %q: %v", raw, err)
	}
	return e, raw
}

// withLogs answers a's log reads with read.
func withLogs(a *Agent, read func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error)) {
	a.kubeClient = plantedLogs{Interface: a.kubeClient, read: read}
}

// The record keeps a scan of each failed container's failed run's log,
// the GPU container's first: at most gpushareLogScanContainers
// containers, each its signatures and where its log is, never a line.
func TestConsiderGPUShareFailure_ScansTheFailedContainersLogs(t *testing.T) {
	a, _ := fallbackAgent(t)
	var (
		mu    sync.Mutex // the reads run in parallel
		reads []string
	)
	withLogs(a, func(_ context.Context, ns, pod string, o *corev1.PodLogOptions) ([]byte, error) {
		mu.Lock()
		reads = append(reads, o.Container)
		mu.Unlock()
		if o.TailLines == nil || *o.TailLines != tenantLogLines || o.LimitBytes != nil || !o.Previous {
			t.Errorf("read %s: options %+v", o.Container, o)
		}
		var b strings.Builder
		for i := 0; i < 500; i++ {
			fmt.Fprintf(&b, "%s line %03d QzLogLine%03d\n", o.Container, i, i)
		}
		b.WriteString(oomLine + "\n")
		return []byte(b.String()), nil
	})
	pod := failedPod(t, a, "sidecar-a", "sidecar-b", "sidecar-c")
	(&criuAutoRestorer{a: a}).considerFallback(context.Background(), pod)

	e, raw := recordEvidence(t, a)
	if len(raw) > gpushareEvidenceMax {
		t.Errorf("evidence of %d bytes, max %d", len(raw), gpushareEvidenceMax)
	}
	if strings.Contains(raw, "QzLogLine") || strings.Contains(raw, "line 499") {
		t.Errorf("the record keeps a log line: %s", raw)
	}
	var names []string
	for _, s := range e.LogScans {
		names = append(names, s.Pointer.Container.String())
		if s.Pointer.Pod.String() != "engine-0" || s.Pointer.UID.String() != "uid-0" || s.Pointer.Run != runPrevious || s.Lines != 501 || !s.Err.IsZero() {
			t.Errorf("%s: scan %+v", s.Pointer.Container, s)
		}
		if formatSignatures(s.Signatures) != "cuda.oom x1, py.torch.OutOfMemoryError x1" {
			t.Errorf("%s: signatures %s", s.Pointer.Container, formatSignatures(s.Signatures))
		}
	}
	if strings.Join(names, ",") != "engine,sidecar-a,sidecar-b" {
		t.Errorf("log scans of %v, want engine,sidecar-a,sidecar-b", names)
	}
	for _, c := range reads {
		if c == "healthy" || c == "sidecar-c" {
			t.Errorf("read the log of %s", c)
		}
	}
}

// A previous run with an empty log falls back to the current run's.
func TestRecordLogScan_EmptyPreviousReadsCurrent(t *testing.T) {
	a, cs := fallbackAgent(t)
	withLogs(a, func(_ context.Context, _, _ string, o *corev1.PodLogOptions) ([]byte, error) {
		if o.Previous {
			return nil, nil
		}
		return []byte("current run: " + oomLine + "\n"), nil
	})
	s := a.recordLogScan(context.Background(), createdPod(t, cs, withLibrary(crashing(enginePod(0), 2, 137))), "engine")
	if s.Pointer.Run != runCurrent || s.Lines != 1 || !s.Err.IsZero() || !strings.HasPrefix(formatSignatures(s.Signatures), "cuda.oom x1") {
		t.Errorf("scan %+v", s)
	}
}

// A log that cannot be read leaves its error, and the record is written
// with the rest of the evidence.
func TestConsiderGPUShareFailure_LogReadFailureStillWritesRecord(t *testing.T) {
	a, _ := fallbackAgent(t)
	withLogs(a, func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
		return nil, errors.New("namespaces \"fn\" not found")
	})
	pod := failedPod(t, a)
	(&criuAutoRestorer{a: a}).considerFallback(context.Background(), pod)

	e, _ := recordEvidence(t, a)
	if e.Container.String() != "engine" || e.LastState == nil || e.LastState.ExitCode != 137 {
		t.Errorf("evidence %+v", e)
	}
	if len(e.LogScans) != 1 || e.LogScans[0].Lines != 0 || !strings.Contains(e.LogScans[0].Err.String(), "not found") {
		t.Errorf("log scans %+v", e.LogScans)
	}
}

// The log's text reaches neither the record nor the agent's log: only
// its signatures do.
func TestConsiderGPUShareFailure_KeepsNoLogText(t *testing.T) {
	a, _ := fallbackAgent(t)
	var agentLog bytes.Buffer
	a.log = sinkLogger(&agentLog)
	token := fakeSecret("Qz", "abcdefghijklmnopqrstuvwxyz0123")
	withLogs(a, func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
		return []byte("env: HF_TOKEN=" + token + "\nRuntimeError: CUDA error " + token + "\n"), nil
	})
	pod := failedPod(t, a)
	(&criuAutoRestorer{a: a}).considerFallback(context.Background(), pod)

	e, raw := recordEvidence(t, a)
	for sink, text := range map[string]string{"record": raw, "agent log": agentLog.String()} {
		if strings.Contains(text, token) || strings.Contains(text, "HF_TOKEN") || strings.Contains(text, "CUDA error") {
			t.Errorf("the %s keeps the log's text:\n%s", sink, text)
		}
	}
	if len(e.LogScans) != 1 || formatSignatures(e.LogScans[0].Signatures) != "py.RuntimeError x1" {
		t.Errorf("log scans %+v", e.LogScans)
	}
	if !strings.Contains(agentLog.String(), "py.RuntimeError x1") {
		t.Errorf("the agent's log lacks the signatures:\n%s", agentLog.String())
	}
}

// The termination message (the end of the workload's log, under
// FallbackToLogsOnError) and an event's message keep their signatures
// only.
func TestGPUShareEvidence_KeepsNoTerminationOrEventText(t *testing.T) {
	secret := fakeSecret("Qz", "terminationsecretterminat03")
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.Status.ContainerStatuses[0].LastTerminationState.Terminated.Message = "HF_TOKEN=" + secret + "\nRuntimeError: CUDA error"
	evs := []corev1.Event{{Reason: "Failed", Message: "exec failed: HF_TOKEN=" + secret}}
	e := newGPUShareEvidence(pod, "engine", pod.Status.ContainerStatuses[0].LastTerminationState.Terminated, evs)
	raw := e.encode().String()
	if strings.Contains(raw, secret) || strings.Contains(raw, "HF_TOKEN") || strings.Contains(raw, "exec failed") {
		t.Errorf("the evidence keeps tenant text: %s", raw)
	}
	if e.LastState == nil || formatSignatures(e.LastState.Signatures) != "py.RuntimeError x1" {
		t.Errorf("last state %+v", e.LastState)
	}
	if len(e.Events) != 1 || e.Events[0].Reason.String() != "Failed" {
		t.Errorf("events %+v", e.Events)
	}
}

// Policy engine events do not count against the event cap: the kubelet's
// and the scheduler's are kept however many there are.
func TestGPUShareEvidence_DropsPolicyEvents(t *testing.T) {
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	base := time.Date(2026, 12, 3, 0, 0, 0, 0, time.UTC)
	evs := []corev1.Event{
		{Reason: "Scheduled", Message: "Successfully assigned fn/engine-0 to node-a", LastTimestamp: metav1.NewTime(base)},
		{Reason: "Unhealthy", Message: "Startup probe failed", LastTimestamp: metav1.NewTime(base.Add(time.Minute))},
		{Reason: "BackOff", Message: "Back-off restarting failed container", LastTimestamp: metav1.NewTime(base.Add(2 * time.Minute))},
	}
	for i := 0; i < 100; i++ {
		evs = append(evs, corev1.Event{Reason: gpusharePolicyEventReason, Message: "policy require-labels fail",
			LastTimestamp: metav1.NewTime(base.Add(time.Hour + time.Duration(i)*time.Second))})
	}
	e := newGPUShareEvidence(pod, "engine", pod.Status.ContainerStatuses[0].LastTerminationState.Terminated, evs)
	if e.PolicyEventsDropped != 100 || e.EventsDropped != 0 {
		t.Errorf("dropped %d policy events and %d others, want 100 and 0", e.PolicyEventsDropped, e.EventsDropped)
	}
	if len(e.Events) != 3 || e.Events[0].Reason.String() != "Scheduled" || e.Events[2].Reason.String() != "BackOff" {
		t.Errorf("events %+v", e.Events)
	}
}

// Evidence over its bound drops the oldest events, then the probes, then
// the log scans, the GPU container's last; the JSON stays valid and the
// caller's evidence is not cut.
func TestGPUShareEvidence_LogScansStayBounded(t *testing.T) {
	var sigs []signature
	for _, r := range failureCatalogue {
		sigs = append(sigs, signature{r.id, 1 << 20})
	}
	e := gpushareEvidence{Namespace: report.Name("fn"), Pod: report.Name("p"), Container: report.Name("engine")}
	for i := 0; i < 40; i++ {
		e.LogScans = append(e.LogScans, logScan{Pointer: logPointer{Namespace: report.Name("fn"), Pod: report.Name("p"), Container: kubeNameOf(fmt.Sprintf("c%d", i)), Run: runPrevious}, Signatures: sigs})
	}
	e.LogScans[0].Pointer.Container = report.Name("engine")
	enc := e.encode().String()
	if enc == "" || len(enc) > gpushareEvidenceMax {
		t.Fatalf("encoded %d bytes, want 1..%d", len(enc), gpushareEvidenceMax)
	}
	var back gpushareEvidence
	if err := decodeReport([]byte(enc), &back); err != nil {
		t.Fatalf("not valid JSON: %v", err)
	}
	if len(back.LogScans) == 0 || back.LogScans[0].Pointer.Container.String() != "engine" || back.LogScansDropped != 40-len(back.LogScans) {
		t.Errorf("kept %d scans (first %v), %d dropped", len(back.LogScans), back.LogScans[0].Pointer.Container, back.LogScansDropped)
	}
	if len(e.LogScans) != 40 {
		t.Error("encode cut the caller's log scans")
	}
}

// checkEvidence decodes evidence raw and checks what every failure path
// keeps: the lead pod's kubelet event, none of the policy noise, and the
// log scans of wantScans ("pod/container"), each with the signature the
// log shows and none of its text.
func checkEvidence(t *testing.T, what, raw, secret string, wantScans ...string) {
	t.Helper()
	if raw == "" {
		t.Fatalf("%s: no evidence on the record", what)
	}
	if len(raw) > gpushareEvidenceMax {
		t.Errorf("%s: evidence of %d bytes, max %d", what, len(raw), gpushareEvidenceMax)
	}
	if strings.Contains(raw, secret) || strings.Contains(raw, "HF_TOKEN") || strings.Contains(raw, " ran") {
		t.Errorf("%s: the evidence keeps the log's text: %s", what, raw)
	}
	var e gpushareEvidence
	if err := decodeReport([]byte(raw), &e); err != nil {
		t.Fatalf("%s: evidence %q: %v", what, raw, err)
	}
	if e.PolicyEventsDropped != 30 || len(e.Events) == 0 || e.Events[0].Reason.String() != "BackOff" || strings.Contains(raw, gpusharePolicyEventReason) {
		t.Errorf("%s: events %+v, %d policy events dropped; want the BackOff first, no policy event, 30 dropped", what, e.Events, e.PolicyEventsDropped)
	}
	var got []string
	for _, s := range e.LogScans {
		got = append(got, s.Pointer.Pod.String()+"/"+s.Pointer.Container.String())
		if formatSignatures(s.Signatures) != "py.RuntimeError x1" || s.Lines != 3 {
			t.Errorf("%s: scan of %s/%s: %+v", what, s.Pointer.Pod, s.Pointer.Container, s)
		}
	}
	if strings.Join(got, ",") != strings.Join(wantScans, ",") {
		t.Errorf("%s: log scans of %v, want %v", what, got, wantScans)
	}
}

// A previous run with an empty log and a current run whose read fails
// leave the current run's error; both failing leave both.
func TestRecordLogScan_KeepsTheCurrentRunsError(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := createdPod(t, cs, withLibrary(crashing(enginePod(0), 2, 137)))
	kc := a.kubeClient
	withLogs(a, func(_ context.Context, _, _ string, o *corev1.PodLogOptions) ([]byte, error) {
		if o.Previous {
			return nil, nil
		}
		return nil, errors.New("container not found")
	})
	s := a.recordLogScan(context.Background(), pod, "engine")
	if s.Pointer.Run != runCurrent || s.Err.String() != "API_NOT_FOUND not found" {
		t.Errorf("scan %+v", s)
	}
	a.kubeClient = kc
	withLogs(a, func(_ context.Context, _, _ string, o *corev1.PodLogOptions) ([]byte, error) {
		if o.Previous {
			return nil, errors.New("previous terminated container not found")
		}
		return nil, errors.New("container not found")
	})
	s = a.recordLogScan(context.Background(), pod, "engine")
	if s.Err.String() != "previous run: API_NOT_FOUND not found; current run: API_NOT_FOUND not found" {
		t.Errorf("scan %+v", s)
	}
}

// createdPod is pod, created in cs: a log is read only of a pod the API
// server still has (scanTenantLog checks its UID).
func createdPod(t *testing.T, cs *fake.Clientset, pod *corev1.Pod) *corev1.Pod {
	t.Helper()
	if _, err := cs.CoreV1().Pods(pod.Namespace).Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	return pod
}

// fakeSecret joins parts into a fake secret at run time, so that no
// secret scanner takes the test's source for a leaked one.
func fakeSecret(parts ...string) string { return strings.Join(parts, "") }

// logsWithSecret answers every log read with the pod's and container's
// name and a secret, and records what it read. The reads run in
// parallel; reads is safe to look at once they have returned.
func logsWithSecret(secret string, reads *[]string) func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
	var mu sync.Mutex
	return func(_ context.Context, _, pod string, o *corev1.PodLogOptions) ([]byte, error) {
		mu.Lock()
		*reads = append(*reads, pod+"/"+o.Container)
		mu.Unlock()
		return []byte(pod + "/" + o.Container + " ran\nHF_TOKEN=" + secret + "\nRuntimeError: CUDA error\n"), nil
	}
}

// policyNoise creates n PolicyViolation events and one kubelet event on
// pod ns/name.
func policyNoise(t *testing.T, a *Agent, ns, name string, uid types.UID, n int) {
	t.Helper()
	base := time.Now()
	for i := 0; i <= n; i++ {
		ev := &corev1.Event{ObjectMeta: metav1.ObjectMeta{Name: fmt.Sprintf("%s-%d", name, i), Namespace: ns},
			InvolvedObject: corev1.ObjectReference{Kind: "Pod", Namespace: ns, Name: name, UID: uid},
			Reason:         gpusharePolicyEventReason, Message: "policy require-labels fail", LastTimestamp: metav1.NewTime(base.Add(time.Duration(i) * time.Second))}
		if i == 0 {
			ev.Reason, ev.Message, ev.LastTimestamp = "BackOff", "Back-off restarting failed container", metav1.NewTime(base.Add(-time.Minute))
		}
		if _, err := a.kubeClient.CoreV1().Events(ns).Create(context.Background(), ev, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
}

// Every way a group restore ends on the record keeps the instance's
// evidence: a failure counted against a verified capture
// (lastRestoreFailure), one that fails it (restore-failed), a restore that
// did not run (a stall), and one on a faulty GPU.
func TestFailGroup_KeepsRestoreEvidence(t *testing.T) {
	secret := fakeSecret("hf_", "restoresecretrestoresecret01")
	for _, tc := range []struct {
		name          string
		fields        map[string]string
		restoreFailed bool
		cause         error
		wantField     string
	}{
		{"failure counted", nil, true, errors.New("criu restore: exit status 1"), groupLastRestoreFailureKey},
		{"capture failed", map[string]string{groupRestoreFailuresKey: strconv.Itoa(criuGroupMaxRestoreFailures - 1)}, true, errors.New("criu restore: exit status 1"), "reason"},
		{"did not run", nil, false, errors.New("placeholders not running"), "lastStall"},
		{"faulty GPU", nil, true, &gpuFaultError{Faults: []gpuFault{{UUID: "GPU-a", Step: "context", Error: "Xid 79"}}, cause: errors.New("criu restore")}, "gpuFaults"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, kc, leader := groupFixture(t)
			ctx := context.Background()
			if tc.fields != nil {
				setRecord(t, kc, tc.fields)
			}
			var reads []string
			withLogs(c.a, logsWithSecret(secret, &reads))
			policyNoise(t, c.a, "fn", leader.Name, leader.UID, 30)
			c.failGroup(ctx, leader, "k1", tc.restoreFailed, tc.cause, logrus.NewEntry(logrus.New()))
			cm, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
			if cm.Data[tc.wantField] == "" {
				t.Fatalf("record %v: no %s; the failure was not recorded", cm.Data, tc.wantField)
			}
			checkEvidence(t, tc.name, cm.Data[groupRestoreEvidenceKey], secret, "kimi-0/engine", "kimi-1/engine")
		})
	}
}

// A pod admitted without the library that fails as it did with it clears
// the mark, and the record keeps that pod's evidence too.
func TestConsiderGPUShareFailure_WithoutLibraryKeepsFallbackEvidence(t *testing.T) {
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 2, 1))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.considerFallback(ctx, pod)

	secret := fakeSecret("hf_", "fallbacksecretfallbacksecret")
	var reads []string
	withLogs(a, logsWithSecret(secret, &reads))
	next := crashing(enginePod(0), 2, 1)
	next.Name, next.UID = "engine-next", "uid-next"
	next.Annotations[webhook.FallbackReasonAnnotation] = webhook.FallbackGPUShareFailed
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, next, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	policyNoise(t, a, "fn", next.Name, next.UID, 30)
	c.considerFallback(ctx, next)
	d := getRecord(t, a, criuGroupConfigMapName(fnKey(t, a)))
	if d["state"] != criuGroupStateFailed || !strings.Contains(d[groupGPUShareFailureKey], "without the library too") {
		t.Fatalf("not cleared: %v", d)
	}
	checkEvidence(t, "without the library", d[groupFallbackEvidenceKey], secret, "engine-next/engine")
	if d[groupGPUShareEvidenceKey] == "" || strings.Contains(d[groupGPUShareEvidenceKey], "engine-next") {
		t.Error("the evidence of the pod under the library is gone or overwritten")
	}
}

// A capture that fails keeps its instance's evidence: the ranks' log
// scans, the leader's first.
func TestCaptureFailed_KeepsEvidence(t *testing.T) {
	c, _, leader := groupFixture(t)
	secret := fakeSecret("hf_", "capturesecretcapturesecret01")
	var reads []string
	withLogs(c.a, logsWithSecret(secret, &reads))
	policyNoise(t, c.a, "fn", leader.Name, leader.UID, 30)
	other, err := c.a.kubeClient.CoreV1().Pods("fn").Get(context.Background(), "kimi-1", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	data := map[string]string{"state": criuGroupStateCapturing}
	c.captureFailed(context.Background(), data, []*corev1.Pod{leader, other}, errors.New("checkpoint kimi-1: criu dump: exit status 1"), logrus.NewEntry(logrus.New()))
	if data["state"] != criuGroupStateFailed || data["reason"] == "" || strings.Contains(data["reason"], "criu dump") {
		t.Errorf("record %v", data)
	}
	checkEvidence(t, "capture", data[groupCaptureEvidenceKey], secret, "kimi-0/engine", "kimi-1/engine")
}

// A capture whose leader's GPU container exits during the checkpoint
// keeps that exit, read when the capture fails, not the leader as it was
// (Ready) when the capture chose it.
func TestCaptureFailed_ReadsTheLeadersCurrentStatus(t *testing.T) {
	c, _, leader := groupFixture(t)
	var reads []string
	withLogs(c.a, logsWithSecret(fakeSecret("hf_", "capturesecretcapturesecret02"), &reads))
	ctx := context.Background()
	cur := leader.DeepCopy()
	gpu := gpuContainer(cur)
	if gpu == "" {
		t.Fatal("the leader has no GPU container")
	}
	cur.Status.Conditions = nil
	cur.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: gpu, RestartCount: 1,
		LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 137, Reason: "Error"}},
		State:                corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "CrashLoopBackOff"}}}}
	if _, err := c.a.kubeClient.CoreV1().Pods("fn").UpdateStatus(ctx, cur, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	data := map[string]string{"state": criuGroupStateCapturing}
	c.captureFailed(ctx, data, []*corev1.Pod{leader}, errors.New("checkpoint kimi-0: criu dump: exit status 1"), logrus.NewEntry(logrus.New()))
	var e gpushareEvidence
	if err := decodeReport([]byte(data[groupCaptureEvidenceKey]), &e); err != nil {
		t.Fatalf("evidence %q: %v", data[groupCaptureEvidenceKey], err)
	}
	if e.RestartCount != 1 || e.LastState == nil || e.LastState.ExitCode != 137 {
		t.Errorf("restarts %d, last state %+v: want the exit during the checkpoint", e.RestartCount, e.LastState)
	}
	if len(e.LogScans) != 1 || e.LogScans[0].Pointer.Run != runPrevious {
		t.Errorf("log scans %+v, want the failed run's", e.LogScans)
	}
}

// A failed pod that is Ready again when its evidence is read (the
// kubelet restarted it and it came up) keeps the failed run's
// termination: the Ready guard of lastFailure is for startup failures, not
// for evidence.
func TestCaptureFailed_RefreshedReadyPodKeepsTheFailure(t *testing.T) {
	c, _, leader := groupFixture(t)
	var reads []string
	withLogs(c.a, logsWithSecret(fakeSecret("hf_", "capturesecretcapturesecret04"), &reads))
	ctx := context.Background()
	gpu := gpuContainer(leader)
	cur := leader.DeepCopy()
	cur.Status.Phase = corev1.PodRunning
	cur.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}
	cur.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: gpu, RestartCount: 1, Ready: true,
		LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 137, Reason: "Error"}},
		State:                corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}}}
	if _, err := c.a.kubeClient.CoreV1().Pods("fn").UpdateStatus(ctx, cur, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	data := map[string]string{"state": criuGroupStateCapturing}
	c.captureFailed(ctx, data, []*corev1.Pod{leader}, errors.New("checkpoint kimi-0: criu dump: exit status 1"), logrus.NewEntry(logrus.New()))
	var e gpushareEvidence
	if err := decodeReport([]byte(data[groupCaptureEvidenceKey]), &e); err != nil {
		t.Fatalf("evidence %q: %v", data[groupCaptureEvidenceKey], err)
	}
	if e.RestartCount != 1 || e.LastState == nil || e.LastState.ExitCode != 137 {
		t.Errorf("restarts %d, last state %+v: want the failed run's termination", e.RestartCount, e.LastState)
	}
}

// Many failed members keep at most gpushareLogScanContainers scans: the
// lead's GPU container, then members whose GPU container failed, before
// members that did not.
func TestLogTargets_FailedMembersFirst(t *testing.T) {
	lead := withLibrary(enginePod(0))
	var pods []*corev1.Pod
	pods = append(pods, lead)
	for i := 1; i <= 4; i++ {
		p := enginePod(i)
		if i == 3 || i == 4 {
			p = crashing(p, 1, 1)
		}
		pods = append(pods, p)
	}
	var got []string
	for _, tg := range logTargets(pods) {
		got = append(got, tg.pod.Name+"/"+tg.container)
	}
	if want := "engine-0/engine,engine-3/engine,engine-4/engine"; strings.Join(got, ",") != want {
		t.Errorf("targets %v, want %s", got, want)
	}
}

// loneRestoreFixture is a placeholder of a lone restore of checkpoint id
// under group record k1, with an agent whose log reads carry secret.
func loneRestoreFixture(t *testing.T, secret string) (*criuAutoRestorer, *fake.Clientset, *corev1.Pod, string) {
	t.Helper()
	pod := placeholderPod(ownedBy("ReplicaSet", true))
	pod.Annotations[webhook.CRIUGroupAnnotation] = "k1"
	id := pod.Annotations[webhook.CRIURestoreAnnotation]
	rec := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"},
		Data: map[string]string{"state": "complete", "size": "1", "captures": "1", "checkpoint.0": id}}
	kc := fake.NewSimpleClientset(pod, rec)
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{CheckpointDir: t.TempDir()}}
	var reads []string
	withLogs(a, logsWithSecret(secret, &reads))
	policyNoise(t, a, pod.Namespace, pod.Name, pod.UID, 30)
	return a.criuRestorer(), kc, pod, id
}

// A lone restore that fails keeps its pod's evidence on its group record.
func TestCRIUAutoRestore_LoneFailureKeepsRestoreEvidence(t *testing.T) {
	secret := fakeSecret("hf_", "lonerestoresecretlonerestore")
	c, kc, pod, id := loneRestoreFixture(t, secret)
	prev := restoreForRequest
	restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) {
		return nil, errors.New("criu restore: exit status 1")
	}
	t.Cleanup(func() { restoreForRequest = prev })
	ctx := context.Background()
	c.restore(ctx, pod.Namespace, pod.Name, pod.UID, id, "inference", "k1", false)
	cm, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if cm.Data[groupLastRestoreFailureKey] == "" {
		t.Fatalf("record %v: the failure was not recorded", cm.Data)
	}
	checkEvidence(t, "lone restore", cm.Data[groupRestoreEvidenceKey], secret, pod.Name+"/inference")
}

// A lone restored pod whose engine died keeps its evidence on its group
// record.
func TestFailRestored_LoneKeepsRestoreEvidence(t *testing.T) {
	secret := fakeSecret("hf_", "restoredsecretrestoredsecret")
	c, kc, pod, id := loneRestoreFixture(t, secret)
	ctx := context.Background()
	if err := c.recordRestore(pod.UID, restoreRecord{Checkpoint: id, Container: "inference", Namespace: pod.Namespace, Pod: pod.Name}); err != nil {
		t.Fatal(err)
	}
	pod.Annotations[webhook.CRIURestoredAnnotation] = time.Now().UTC().Format(time.RFC3339)
	ref, ok, err := c.restoredBy(ctx, pod)
	if err != nil || !ok {
		t.Fatalf("restoredBy = %v, %v", ok, err)
	}
	c.failRestored(ctx, pod, ref, errors.New("the restored engine is gone"))
	cm, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if cm.Data[groupLastRestoreFailureKey] == "" {
		t.Fatalf("record %v: the failure was not recorded", cm.Data)
	}
	checkEvidence(t, "restored pod", cm.Data[groupRestoreEvidenceKey], secret, pod.Name+"/inference")
}

// withBudget sets failureEvidenceBudget for a test.
func withBudget(t *testing.T, d time.Duration) {
	t.Helper()
	saved := failureEvidenceBudget
	failureEvidenceBudget = d
	t.Cleanup(func() { failureEvidenceBudget = saved })
}

// failedMembers marks the GPU container of every pod of the group fixture
// failed, so each has a log to read.
func failedMembers(t *testing.T, kc *fake.Clientset) *corev1.Pod {
	t.Helper()
	ctx := context.Background()
	var leader *corev1.Pod
	for _, name := range []string{"kimi-0", "kimi-1"} {
		p, err := kc.CoreV1().Pods("fn").Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		p.Status.ContainerStatuses = []corev1.ContainerStatus{
			{Name: "engine", RestartCount: 1, LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1}}},
			{Name: "utils", RestartCount: 1, LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 2}}},
		}
		if p, err = kc.CoreV1().Pods("fn").Update(ctx, p, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		if name == "kimi-0" {
			leader = p
		}
	}
	return leader
}

// Log reads that hang do not hold a failed restore past
// failureEvidenceBudget: it is recorded with the reads' errors and its
// pods replaced, so their cold start is not delayed.
func TestFailGroup_EvidenceBudgetHoldsWhenLogReadsHang(t *testing.T) {
	withBudget(t, 300*time.Millisecond)
	c, kc, _ := groupFixture(t)
	leader := failedMembers(t, kc)
	withLogs(c.a, func(ctx context.Context, _, _ string, _ *corev1.PodLogOptions) ([]byte, error) {
		// The watchdog ends a read the budget never cancels, with an error
		// the asserts below do not take for the budget's.
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(30 * time.Second):
			return nil, errors.New("watchdog: the read was never cancelled")
		}
	})
	t0 := time.Now()
	c.failGroup(context.Background(), leader, "k1", true, errors.New("criu restore: exit status 1"), logrus.NewEntry(logrus.New()))
	if took := time.Since(t0); took > failureEvidenceBudget+time.Second {
		t.Errorf("the failed restore took %s, budget %s", took, failureEvidenceBudget)
	}
	cm, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(context.Background(), criuGroupConfigMapName("k1"), metav1.GetOptions{})
	var e gpushareEvidence
	if err := decodeReport([]byte(cm.Data[groupRestoreEvidenceKey]), &e); err != nil {
		t.Fatalf("evidence %q: %v", cm.Data[groupRestoreEvidenceKey], err)
	}
	if len(e.LogScans) != gpushareLogScanContainers {
		t.Fatalf("log scans %+v", e.LogScans)
	}
	// A read that started ends at the budget's deadline; one that waited
	// for a scan slot (tenantLogScans) all the budget is skipped as busy.
	busy := 0
	for _, s := range e.LogScans {
		switch {
		case strings.Contains(s.Err.String(), "deadline exceeded"):
		case strings.Contains(s.Err.String(), "scan skipped: busy"):
			busy++
		default:
			t.Errorf("scan %+v, want the budget's deadline or skipped as busy", s)
		}
	}
	if busy > gpushareLogScanContainers-tenantLogScans {
		t.Errorf("%d scans skipped as busy, want at most %d: the cap's reads run", busy, gpushareLogScanContainers-tenantLogScans)
	}
	if left := remainingPods(t, kc); len(left) != 1 {
		t.Errorf("pods left %v, want the instance's replaced", left)
	}
}

// The containers' logs are read in parallel, as many at once as the
// agent's scan cap (tenantLogScans): three slow reads that each fit the
// budget all fit it together.
func TestFailGroup_EvidenceReadsContainersInParallel(t *testing.T) {
	// No timing assumption on the reads themselves: each waits at a barrier
	// that opens once the cap's reads have started. A serial reader
	// never opens it; the watchdog then fails its reads (and releases them).
	withBudget(t, 30*time.Second)
	c, kc, _ := groupFixture(t)
	leader := failedMembers(t, kc)
	var mu sync.Mutex
	started := map[string]bool{}
	open := make(chan struct{})
	watchdog := make(chan struct{}) // closed: every blocked read sees it
	timer := time.AfterFunc(10*time.Second, func() { close(watchdog) })
	t.Cleanup(func() { timer.Stop() })
	withLogs(c.a, func(ctx context.Context, _, pod string, o *corev1.PodLogOptions) ([]byte, error) {
		mu.Lock()
		started[pod+"/"+o.Container] = true
		if len(started) == min(tenantLogScans, gpushareLogScanContainers) {
			select {
			case <-open:
			default:
				close(open)
			}
		}
		mu.Unlock()
		select {
		case <-open:
			return []byte(pod + "/" + o.Container + " ran\n"), nil
		case <-watchdog:
			return nil, errors.New("the reads did not run in parallel")
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	})
	c.failGroup(context.Background(), leader, "k1", true, errors.New("criu restore: exit status 1"), logrus.NewEntry(logrus.New()))
	cm, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(context.Background(), criuGroupConfigMapName("k1"), metav1.GetOptions{})
	var e gpushareEvidence
	if err := decodeReport([]byte(cm.Data[groupRestoreEvidenceKey]), &e); err != nil {
		t.Fatalf("evidence %q: %v", cm.Data[groupRestoreEvidenceKey], err)
	}
	if len(e.LogScans) != gpushareLogScanContainers {
		t.Fatalf("log scans %+v", e.LogScans)
	}
	for _, s := range e.LogScans {
		if !s.Err.IsZero() || s.Lines != 1 {
			t.Errorf("scan %+v, want every log read within the budget", s)
		}
	}
}

func TestFailureEvidenceBudget(t *testing.T) {
	if failureEvidenceBudget != 5*time.Second {
		t.Errorf("budget %s, want 5s", failureEvidenceBudget)
	}
}

// An events read that fails is named in the evidence, redacted: without
// it a record with no events reads as a pod that had none.
func TestFailureEvidence_KeepsTheEventsReadError(t *testing.T) {
	a, cs := fallbackAgent(t)
	secret := fakeSecret("hf_", "eventsreaderrorsecretev04")
	cs.PrependReactor("list", "events", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, errors.New("events is forbidden: HF_TOKEN=" + secret)
	})
	withLogs(a, func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
		return []byte("CUDA error\n"), nil
	})
	pod := createdPod(t, cs, withLibrary(crashing(enginePod(0), 2, 137)))
	rec := a.failureEvidence(context.Background(), []*corev1.Pod{pod}, logrus.NewEntry(logrus.New()))
	if strings.Contains(rec.String(), secret) {
		t.Fatalf("the evidence keeps the secret: %s", rec.String())
	}
	var e gpushareEvidence
	if err := decodeReport([]byte(rec.String()), &e); err != nil {
		t.Fatalf("evidence %q: %v", rec.String(), err)
	}
	if e.EventsError.String() != "EVENTS_UNREAD API_FORBIDDEN forbidden" || len(e.Events) != 0 {
		t.Errorf("events %q, events error %q", e.Events, e.EventsError.String())
	}
}

// An events read error, however long, is kept as its kind: the record
// keeps the failure's evidence beside it, not the API server's text.
func TestFailureEvidence_BoundsTheEventsReadError(t *testing.T) {
	a, cs := fallbackAgent(t)
	cs.PrependReactor("list", "events", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, errors.New("events is forbidden: " + strings.Repeat("denied ", 4000))
	})
	withLogs(a, func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
		return []byte(oomLine + "\n"), nil
	})
	pod := createdPod(t, cs, withLibrary(crashing(enginePod(0), 2, 137)))
	rec := a.failureEvidence(context.Background(), []*corev1.Pod{pod}, logrus.NewEntry(logrus.New()))
	var e gpushareEvidence
	if err := decodeReport([]byte(rec.String()), &e); err != nil {
		t.Fatalf("evidence %q: %v", rec.String(), err)
	}
	if e.LastState == nil || len(e.EventsError.String()) > evidenceErrorMax ||
		e.EventsError.String() != "EVENTS_UNREAD API_FORBIDDEN forbidden" {
		t.Errorf("last state %+v, events error of %d bytes; want the evidence kept and the error cut", e.LastState, len(e.EventsError.String()))
	}
}

// A previous run's scan that read lines and then failed keeps its
// signatures and its error: the current run is read only when the previous
// one gave no lines.
func TestRecordLogScan_KeepsAPartlyReadPreviousRun(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := createdPod(t, cs, withLibrary(crashing(enginePod(0), 2, 137)))
	a.kubeClient = plantedLogs{Interface: a.kubeClient, body: "current run: fine\n", previous: oomLine + "\npartial",
		failAfter: func(o *corev1.PodLogOptions) error {
			if o.Previous {
				return errors.New("synthetic stream reset")
			}
			return nil
		}}
	s := a.recordLogScan(context.Background(), pod, "engine")
	if s.Pointer.Run != runPrevious || !strings.HasPrefix(formatSignatures(s.Signatures), "cuda.oom") || s.Err.IsZero() {
		t.Errorf("scan %+v, want the previous run's signatures and its read error", s)
	}
}

// A previous run's log read that a stream reset cuts after the startup
// banner is read again for the record: the OOM past the cut is kept, with
// no error. One that every read cuts is read gpushareFirstLogTries times.
func TestRecordLogScan_RereadsAReadCutShort(t *testing.T) {
	for _, always := range []bool{false, true} {
		a, cs := fallbackAgent(t)
		pod := createdPod(t, cs, withLibrary(crashing(enginePod(0), 2, 137)))
		prev := 0
		a.kubeClient = plantedLogs{Interface: a.kubeClient, body: "current run: fine\n",
			read: func(_ context.Context, _, _ string, o *corev1.PodLogOptions) ([]byte, error) {
				if !o.Previous {
					return []byte("current run: fine\n"), nil
				}
				prev++
				if prev == 1 || always {
					return []byte("INFO starting engine\n"), nil
				}
				return []byte("INFO starting engine\n" + oomLine + "\n"), nil
			},
			failAfter: func(o *corev1.PodLogOptions) error {
				if o.Previous && (prev == 1 || always) {
					return errors.New("stream error: stream ID 3; INTERNAL_ERROR")
				}
				return nil
			}}
		s := a.recordLogScan(context.Background(), pod, "engine")
		switch {
		case !always && (prev != 2 || !s.Err.IsZero() || !strings.HasPrefix(formatSignatures(s.Signatures), "cuda.oom")):
			t.Errorf("%d previous reads, scan %+v; want the OOM from a second, whole read", prev, s)
		case always && (prev != gpushareFirstLogTries || s.Err.IsZero() || s.Pointer.Run != runPrevious):
			t.Errorf("%d previous reads, scan %+v; want %d reads, the part read, and its error", prev, s, gpushareFirstLogTries)
		}
	}
}

// A container that restarts while its log is read may have had its run
// replaced under the read: the scan says its run is unverified. One that
// does not keeps its run plain.
func TestRecordLogScan_MarksARunThatRestartedDuringTheRead(t *testing.T) {
	for _, restart := range []bool{false, true} {
		a, cs := fallbackAgent(t)
		pod := createdPod(t, cs, withLibrary(crashing(enginePod(0), 2, 137)))
		withLogs(a, func(ctx context.Context, ns, name string, _ *corev1.PodLogOptions) ([]byte, error) {
			if restart {
				live, err := cs.CoreV1().Pods(ns).Get(ctx, name, metav1.GetOptions{})
				if err != nil {
					return nil, err
				}
				live.Status.ContainerStatuses[0].RestartCount++
				if _, err := cs.CoreV1().Pods(ns).Update(ctx, live, metav1.UpdateOptions{}); err != nil {
					return nil, err
				}
			}
			return []byte("CUDA error\n"), nil
		})
		s := a.recordLogScan(context.Background(), pod, "engine")
		if s.Pointer.Run != runPrevious || s.Pointer.Unverified != restart || s.Lines != 1 {
			t.Errorf("restart %v: scan %+v, want the previous run, unverified %v", restart, s, restart)
		}
	}
}

// The reviewer's case: the event showed restart count 2, the reads of
// the pod during the scan showed 3 (the same pod: its UID is stable), the
// log read is the later run's, and the GET after the scan failed. A final
// read that did not resolve leaves the run unverified, with the counts
// the scan saw stable too; and a mismatch the scan saw, before the log
// read or after it, is kept when the final read shows the event's count
// again (a stale read). Neither
// attaches the later run's crash to record 2 as verified.
func TestRecordLogScan_FinalReadFailedKeepsTheRunUnverified(t *testing.T) {
	for name, c := range map[string]struct {
		live   int32
		during bool // the container restarts during the log read
		stale  bool // the final GET answers with the event's count, else fails
	}{
		"restarted before the scan, final GET failed": {3, false, false},
		"no restart seen, final GET failed":           {2, false, false},
		"restarted before the scan, final GET stale":  {3, false, true},
		"restarted during the read, final GET stale":  {2, true, true},
	} {
		for _, path := range []string{"recordLogScan", "scanFailedRun"} {
			a, cs := fallbackAgent(t)
			pod := createdPod(t, cs, withLibrary(crashing(enginePod(0), 2, 137)))
			gvr := corev1.SchemeGroupVersion.WithResource("pods")
			obj, err := cs.Tracker().Get(gvr, pod.Namespace, pod.Name)
			if err != nil {
				t.Fatal(err)
			}
			p := obj.(*corev1.Pod).DeepCopy()
			p.Status.ContainerStatuses[0].RestartCount = c.live
			if err := cs.Tracker().Update(gvr, p, pod.Namespace); err != nil {
				t.Fatal(err)
			}
			var gets int
			cs.PrependReactor("get", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
				if action.GetSubresource() != "" {
					return false, nil, nil
				}
				if gets++; gets <= 2 { // the scan's two reads
					return false, nil, nil
				}
				if c.stale {
					return true, pod.DeepCopy(), nil // the same UID, the event's count
				}
				return true, nil, errors.New("etcdserver: request timed out")
			})
			withLogs(a, func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
				if c.during {
					obj, err := cs.Tracker().Get(gvr, pod.Namespace, pod.Name)
					if err != nil {
						return nil, err
					}
					p := obj.(*corev1.Pod).DeepCopy()
					p.Status.ContainerStatuses[0].RestartCount = 3
					if err := cs.Tracker().Update(gvr, p, pod.Namespace); err != nil {
						return nil, err
					}
				}
				return []byte(oomLine + "\n"), nil
			})
			var s logScan
			if path == "recordLogScan" {
				s = a.recordLogScan(context.Background(), pod, "engine")
			} else {
				s = a.scanFailedRun(context.Background(), pod, "engine")
			}
			if gets < 3 {
				t.Fatalf("%s, %s: %d pod reads, want a final one after the scan's", name, path, gets)
			}
			if !s.Pointer.Unverified || s.Pointer.RestartCount != 2 || len(s.Signatures) == 0 {
				t.Errorf("%s, %s: scan %+v, want record 2's run unverified with the read's signatures", name, path, s)
			}
		}
	}
}

// A pod read with no status for the container gives no restart count to
// check the run read against: the live pod may show any count by the
// scan (here 3, or 0), so the run is unverified, in recordLogScan and in
// scanFailedRun alike.
func TestRecordLogScan_UnknownInitialCountUnverified(t *testing.T) {
	for _, live := range []int32{3, 0} {
		for _, path := range []string{"recordLogScan", "scanFailedRun"} {
			a, cs := fallbackAgent(t)
			createdPod(t, cs, withLibrary(crashing(enginePod(0), live, 137)))
			event := withLibrary(enginePod(0)) // the same pod (UID), read before it had a status
			withLogs(a, func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
				return []byte(oomLine + "\n"), nil
			})
			var s logScan
			if path == "recordLogScan" {
				s = a.recordLogScan(context.Background(), event, "engine")
			} else {
				s = a.scanFailedRun(context.Background(), event, "engine")
			}
			if len(s.Signatures) == 0 || !s.Pointer.Unverified {
				t.Errorf("live count %d, %s: scan %+v, want its signatures unverified", live, path, s)
			}
		}
	}
}

// A failure's evidence is read under one span, so every read of it (the
// pods' status, their events, their logs) is traced, under the caller's.
func TestFailureEvidence_OneSpanCoversItsReads(t *testing.T) {
	rec := tracetest.NewSpanRecorder()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(rec)))
	defer otel.SetTracerProvider(noop.NewTracerProvider())
	a, cs := fallbackAgent(t)
	withLogs(a, func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
		return []byte("CUDA error\n"), nil
	})
	pod := createdPod(t, cs, withLibrary(crashing(enginePod(0), 2, 137)))
	log := logrus.NewEntry(logrus.New())
	for name, read := range map[string]func(context.Context){
		"podsFailureEvidence": func(ctx context.Context) { a.podsFailureEvidence(ctx, []*corev1.Pod{pod}, log) },
		"podEvidence":         func(ctx context.Context) { a.podEvidence(ctx, pod.Namespace, pod.Name, pod.UID, log) },
	} {
		ctx, caller := otel.Tracer("test").Start(context.Background(), "caller")
		before := len(rec.Ended())
		read(ctx)
		caller.End()
		spans := rec.Ended()[before:]
		var evidence sdktrace.ReadOnlySpan
		for _, s := range spans {
			if s.Name() == "gpushare.evidence" {
				evidence = s
			}
		}
		if evidence == nil || evidence.Parent().SpanID() != caller.SpanContext().SpanID() {
			t.Errorf("%s: no evidence span under the caller's in %d spans", name, len(spans))
			continue
		}
		for _, s := range spans {
			if strings.HasPrefix(s.Name(), "gpushare.evidence.") && s.Parent().SpanID() != evidence.SpanContext().SpanID() {
				t.Errorf("%s: span %s is not under the evidence span", name, s.Name())
			}
		}
	}
}

// prevScanPod is a pod whose GPU container failed once and waits to
// restart: its failed run is its previous one. Created in cs.
func prevScanPod(t *testing.T, cs *fake.Clientset) *corev1.Pod {
	t.Helper()
	pod := enginePod(0)
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine", RestartCount: 1,
		State:                corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "CrashLoopBackOff"}},
		LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error", ContainerID: "containerd://c0"}}}}
	if _, err := cs.CoreV1().Pods("fn").Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	return pod
}

// waitStarts waits for n reads to start, failing the test after 10 s: a
// regression that runs fewer at once must not hang it.
func (h *heldReads) waitStarts(t *testing.T, n int) {
	t.Helper()
	for range n {
		select {
		case <-h.started:
		case <-time.After(10 * time.Second):
			t.Fatalf("only some of %d reads started in 10 s", n)
		}
	}
}

// heldReads answers each log read only once release is closed, and counts
// the reads in flight and their most.
type heldReads struct {
	mu            sync.Mutex
	inFlight, max int
	started       chan struct{}
	release       chan struct{}
	once          sync.Once
}

// done answers every read held, and every later one at once.
func (h *heldReads) done() { h.once.Do(func() { close(h.release) }) }

func newHeldReads() *heldReads {
	return &heldReads{started: make(chan struct{}, 64), release: make(chan struct{})}
}

func (h *heldReads) read(ctx context.Context, _, _ string, _ *corev1.PodLogOptions) ([]byte, error) {
	h.mu.Lock()
	h.inFlight++
	h.max = max(h.max, h.inFlight)
	h.mu.Unlock()
	h.started <- struct{}{}
	defer func() {
		h.mu.Lock()
		h.inFlight--
		h.mu.Unlock()
	}()
	select {
	case <-h.release:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	return []byte(oomLine + "\n"), nil
}

// An agent scans at most tenantLogScans tenant logs at once: a burst of
// failures queues behind them instead of scanning all at once.
func TestScanTenantLog_AtMostTwoAtOnce(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := scanPod(t, cs)
	h := newHeldReads()
	defer h.done()
	a.kubeClient = plantedLogs{Interface: cs, read: h.read}
	const n = 5
	var wg sync.WaitGroup
	defer func() { h.done(); wg.Wait() }() // on every exit: no read left held
	scans := make([]logScan, n)
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			scans[i] = a.scanTenantLog(context.Background(), pod, "engine", runCurrent)
		}()
	}
	h.waitStarts(t, tenantLogScans)
	select {
	case <-h.started:
		t.Fatalf("a read past the cap of %d started", tenantLogScans)
	case <-time.After(100 * time.Millisecond):
	}
	h.done()
	wg.Wait()
	if h.max != tenantLogScans || tenantLogScans != 2 {
		t.Errorf("at most %d reads at once, want 2", h.max)
	}
	for i, s := range scans {
		if !s.Err.IsZero() || len(s.Signatures) == 0 {
			t.Errorf("scan %d: %+v, want the log scanned once a slot was free", i, s)
		}
	}
}

// A scan that waits for a slot past its deadline reads nothing and says
// why.
func TestScanTenantLog_SkippedWhenBusy(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := scanPod(t, cs)
	h := newHeldReads()
	defer h.done()
	a.kubeClient = plantedLogs{Interface: cs, read: h.read}
	var wg sync.WaitGroup
	defer func() { h.done(); wg.Wait() }() // on every exit: no read left held
	for range tenantLogScans {
		wg.Add(1)
		go func() { defer wg.Done(); a.scanTenantLog(context.Background(), pod, "engine", runCurrent) }()
	}
	h.waitStarts(t, tenantLogScans)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	s := a.scanTenantLog(ctx, pod, "engine", runCurrent)
	h.done()
	wg.Wait()
	if s.Err.String() != "SCAN_BUSY scan skipped: busy" || s.Lines != 0 || h.max != tenantLogScans {
		t.Errorf("scan %+v, %d reads at once; want it skipped as busy, unread", s, h.max)
	}
}

// The first-failure log and the evidence of the same failed run share one
// scan of its log: the second asks for it and reads nothing.
func TestLogFailedRunSignatures_OneScanPerRun(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := prevScanPod(t, cs)
	reads := 0
	a.kubeClient = plantedLogs{Interface: cs, body: oomLine + "\n", onRead: func() { reads++ }}
	var agentLog bytes.Buffer
	l := logrus.New()
	l.SetOutput(&agentLog)
	for range 2 {
		if !a.logFailedRunSignatures(context.Background(), pod, "engine", logrus.NewEntry(l), "tail", &runLogReads{}, false) {
			t.Fatal("not logged")
		}
	}
	if reads != 1 || strings.Count(agentLog.String(), "cuda.oom") != 2 {
		t.Errorf("%d reads, want 1; agent log:\n%s", reads, agentLog.String())
	}
	// A later run of the container is another run: it is read.
	pod.Status.ContainerStatuses[0].RestartCount = 2
	if _, err := cs.CoreV1().Pods("fn").Update(context.Background(), pod, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	a.logFailedRunSignatures(context.Background(), pod, "engine", logrus.NewEntry(l), "tail", &runLogReads{}, false)
	if reads < 2 {
		t.Errorf("%d reads, want a later run read again", reads)
	}
}

// A current run's scan is not kept: a running run's log grows, and the
// kubelet picks the current run's log by its own status, which a restart
// can change before the API shows it.
func TestScanTenantLog_CurrentRunNotKept(t *testing.T) {
	for name, state := range map[string]corev1.ContainerState{
		"running":    {Running: &corev1.ContainerStateRunning{}},
		"terminated": {Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error", ContainerID: "containerd://c1"}},
	} {
		t.Run(name, func(t *testing.T) {
			a, cs := fallbackAgent(t)
			pod := enginePod(0)
			pod.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine", State: state}}
			if _, err := cs.CoreV1().Pods("fn").Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			reads := 0
			a.kubeClient = plantedLogs{Interface: cs, body: oomLine + "\n", onRead: func() { reads++ }}
			for range 2 {
				if s := a.scanTenantLog(context.Background(), pod, "engine", runCurrent); !s.Err.IsZero() || len(s.Signatures) == 0 {
					t.Fatalf("scan %+v", s)
				}
			}
			if reads != 2 {
				t.Errorf("%d reads of a current run, want each read", reads)
			}
		})
	}
}

// A current run that ended with no container ID: the kubelet can serve an
// earlier run's log for it, so the scan says the run is unverified.
func TestScanTenantLog_CurrentRunWithoutContainerIDUnverified(t *testing.T) {
	for id, want := range map[string]bool{"": true, "containerd://c1": false} {
		a, cs := fallbackAgent(t)
		pod := enginePod(0)
		pod.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine",
			State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error", ContainerID: id}}}}
		if _, err := cs.CoreV1().Pods("fn").Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		a.kubeClient = plantedLogs{Interface: cs, body: oomLine + "\n"}
		if s := a.scanTenantLog(context.Background(), pod, "engine", runCurrent); s.Pointer.Unverified != want {
			t.Errorf("container ID %q: unverified %v, want %v", id, s.Pointer.Unverified, want)
		}
	}
}

// An empty log is not kept: the kubelet may not have it yet, and the next
// reader reads it again.
func TestScanTenantLog_EmptyLogNotKept(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := prevScanPod(t, cs)
	reads := 0
	a.kubeClient = plantedLogs{Interface: cs, read: func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
		reads++
		if reads == 1 {
			return nil, nil
		}
		return []byte(oomLine + "\n"), nil
	}}
	first := a.scanTenantLog(context.Background(), pod, "engine", runPrevious)
	second := a.scanTenantLog(context.Background(), pod, "engine", runPrevious)
	if first.Lines != 0 || second.Lines != 1 || reads != 2 {
		t.Errorf("scans %d then %d lines after %d reads; want an empty log read again", first.Lines, second.Lines, reads)
	}
}

// A scan that failed is not kept: the next one reads again.
func TestLogFailedRunSignatures_FailedScanNotKept(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := prevScanPod(t, cs)
	reads := 0
	a.kubeClient = plantedLogs{Interface: cs, read: func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
		reads++
		if reads == 1 {
			return nil, fmt.Errorf("synthetic read failure")
		}
		return []byte(oomLine + "\n"), nil
	}}
	l := logrus.New()
	l.SetOutput(&bytes.Buffer{})
	first := a.logFailedRunSignatures(context.Background(), pod, "engine", logrus.NewEntry(l), "tail", &runLogReads{}, false)
	second := a.logFailedRunSignatures(context.Background(), pod, "engine", logrus.NewEntry(l), "tail", &runLogReads{}, false)
	if first || !second || reads != 2 {
		t.Errorf("logged %v then %v after %d reads; want a failed read retried", first, second, reads)
	}
}

// A failed start under the library reads its GPU container's failed run
// once: the record's evidence and the agent's log share the scan.
func TestConsiderGPUShareFailure_ScansTheFailedRunOnce(t *testing.T) {
	a, _ := fallbackAgent(t)
	var (
		mu    sync.Mutex
		reads = map[string]int{}
	)
	withLogs(a, func(_ context.Context, _, _ string, o *corev1.PodLogOptions) ([]byte, error) {
		mu.Lock()
		reads[fmt.Sprintf("%s previous=%v", o.Container, o.Previous)]++
		mu.Unlock()
		return []byte(oomLine + "\n"), nil
	})
	var agentLog bytes.Buffer
	l := logrus.New()
	l.SetOutput(&agentLog)
	a.log = l
	pod := failedPod(t, a)
	(&criuAutoRestorer{a: a}).considerFallback(context.Background(), pod)
	if e, _ := recordEvidence(t, a); len(e.LogScans) != 1 || formatSignatures(e.LogScans[0].Signatures) == "" {
		t.Errorf("evidence scans %+v", e.LogScans)
	}
	if !strings.Contains(agentLog.String(), "the failed run's log, before the pod is replaced") {
		t.Errorf("the agent did not log the failed run's scan:\n%s", agentLog.String())
	}
	if reads["engine previous=true"] != 1 || len(reads) != 1 {
		t.Errorf("reads %v, want the failed run's log read once", reads)
	}
}

// recordLogTestPod is a pod whose GPU container's current run failed.
func recordLogTestPod(t *testing.T, cs *fake.Clientset) *corev1.Pod {
	t.Helper()
	pod := enginePod(0)
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine",
		State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error"}}}}
	if _, err := cs.CoreV1().Pods("fn").Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	return pod
}

// Short of a whole read, a record keeps the read with the most lines: a
// later read that got less, or failed, does not replace it.
func TestRecordLogScanKeepsTheMostLines(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := recordLogTestPod(t, cs)
	reads := 0
	a.kubeClient = plantedLogs{Interface: cs,
		read: func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
			reads++
			switch reads {
			case 1:
				return []byte("INFO starting engine\n"), nil
			case 2:
				return []byte("INFO starting engine\n" + oomLine + "\n"), nil
			}
			return nil, errors.New("connection refused")
		},
		failAfter: func(*corev1.PodLogOptions) error { return errors.New("stream error: INTERNAL_ERROR") }}
	s := a.recordLogScan(context.Background(), pod, "engine")
	if reads != gpushareFirstLogTries || s.Lines != 2 || !strings.Contains(fmt.Sprint(s.Signatures), "cuda.oom") || s.Err.IsZero() {
		t.Errorf("reads %d, scan %+v; want %d reads and the 2-line read with the OOM and its error", reads, s, gpushareFirstLogTries)
	}
}

// A record's rereads stop once its budget is spent. A reread tried after
// it fails at the scan slot or at the pod read, which one at random (a
// select): 20 rounds make a reread's pod read all but certain to show.
func TestRecordLogScanStopsWithItsBudget(t *testing.T) {
	for round := 0; round < 20; round++ {
		a, cs := fallbackAgent(t)
		pod := recordLogTestPod(t, cs)
		ctx, cancel := context.WithCancel(context.Background())
		reads, late := 0, 0
		a.kubeClient = plantedLogs{Interface: cs,
			read: func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
				reads++
				cancel()
				return []byte("INFO starting engine\n"), nil
			},
			failAfter: func(*corev1.PodLogOptions) error { return errors.New("stream error: INTERNAL_ERROR") },
			get: func(ctx context.Context) error {
				if ctx.Err() != nil {
					late++
				}
				return ctx.Err()
			}}
		a.recordLogScan(ctx, pod, "engine")
		// After the budget: only the first read's own UID check after it
		// and the live restart count's read (both fail); no reread.
		if reads != 1 || late > 2 {
			t.Fatalf("round %d: read the log %d times, the pod %d times after the budget was spent; want 1 and at most 2", round, reads, late)
		}
	}
}

// A whole read replaces a failed one that read as many lines (none): an
// empty log, read whole, carries no error.
func TestRecordLogScanTakesAWholeReadOfAsManyLines(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := recordLogTestPod(t, cs)
	reads := 0
	a.kubeClient = plantedLogs{Interface: cs,
		read: func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
			reads++
			if reads == 1 {
				return nil, errors.New("connection refused")
			}
			return nil, nil
		}}
	if s := a.recordLogScan(context.Background(), pod, "engine"); !s.Err.IsZero() || reads != 2 {
		t.Errorf("reads %d, error %q; want the second, whole read, with no error", reads, s.Err)
	}
}

// A record's log scan cut at its byte bound, the crash's line past the
// cut, stays marked partial in the record: "cut" is in its JSON, and the
// signatures past the cut are not claimed.
func TestRecordLogScanCutStaysPartial(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := recordLogTestPod(t, cs)
	line := strings.Repeat("y", tenantLineMax-1) + "\n"
	body := strings.Repeat(line, tenantLogBytes/len(line)+2) + oomLine + "\n"
	a.kubeClient = plantedLogs{Interface: cs, body: body, previous: body}
	s := a.recordLogScan(context.Background(), pod, "engine")
	if !s.Cut || strings.Contains(fmt.Sprint(s.Signatures), "cuda.oom") {
		t.Fatalf("scan cut %v, signatures %v: want cut, without the line past the cut", s.Cut, s.Signatures)
	}
	j, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(j), `"cut":true`) {
		t.Errorf("the record's scan %s does not say it was cut", j)
	}
}

// A previous run is kept by the terminated container's ID: after a restart
// count reset (a node restart) the count can come back to a kept value,
// and that other run is read, not served the earlier one's scan. A
// previous run with no container ID is read every time.
func TestScanTenantLog_PreviousRunKeptByContainerID(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := prevScanPod(t, cs)
	reads := 0
	body := oomLine + "\n"
	a.kubeClient = plantedLogs{Interface: cs, read: func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
		reads++
		return []byte(body), nil
	}}
	if s := a.scanTenantLog(context.Background(), pod, "engine", runPrevious); s.Lines != 1 || reads != 1 {
		t.Fatalf("first scan %+v after %d reads", s, reads)
	}
	// The same restart count, another terminated container.
	pod.Status.ContainerStatuses[0].LastTerminationState.Terminated.ContainerID = "containerd://c9"
	if _, err := cs.CoreV1().Pods("fn").Update(context.Background(), pod, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	body = "line one\nline two\n"
	if s := a.scanTenantLog(context.Background(), pod, "engine", runPrevious); s.Lines != 2 || len(s.Signatures) != 0 || reads != 2 {
		t.Errorf("another run at the same restart count: scan %+v after %d reads; want it read", s, reads)
	}
	// No container ID: nothing names the run, so it is not kept.
	pod.Status.ContainerStatuses[0].LastTerminationState.Terminated.ContainerID = ""
	if _, err := cs.CoreV1().Pods("fn").Update(context.Background(), pod, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		a.scanTenantLog(context.Background(), pod, "engine", runPrevious)
	}
	if reads != 4 {
		t.Errorf("%d reads, want a previous run with no container ID read each time", reads)
	}
}

// A scan for an event names its run by the pod the event came with: when
// the live pod's run there is another container (a reset restart count
// brought the count back, c0 replaced by c9), what is read is that other
// run's, and the scan says unverified, whether read or kept.
func TestScanTenantLog_StaleEventRunIsUnverified(t *testing.T) {
	for _, run := range []word{runPrevious, runCurrent} {
		a, cs := fallbackAgent(t)
		old := prevScanPod(t, cs)
		old.Status.ContainerStatuses[0].ContainerID = "containerd://r0"
		if _, err := cs.CoreV1().Pods("fn").Update(context.Background(), old, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		a.kubeClient = plantedLogs{Interface: cs, body: oomLine + "\n", previous: oomLine + "\n"}
		if s := a.scanTenantLog(context.Background(), old, "engine", run); s.Pointer.Unverified {
			t.Fatalf("%s: the event's own run is unverified: %+v", run, s)
		}
		live := old.DeepCopy()
		live.Status.ContainerStatuses[0].LastTerminationState.Terminated.ContainerID = "containerd://c9"
		live.Status.ContainerStatuses[0].ContainerID = "containerd://r9"
		if _, err := cs.CoreV1().Pods("fn").Update(context.Background(), live, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		a.scanTenantLog(context.Background(), live, "engine", run) // kept for the live run
		for i := range 2 {
			if s := a.scanTenantLog(context.Background(), old, "engine", run); !s.Pointer.Unverified {
				t.Errorf("%s, scan %d: the old event's scan of another run is verified: %+v", run, i, s)
			}
		}
	}
}

// On one restart the failure moves from current to previous. The event's
// old previous container (if any) must play no part in verifying the reread.
func TestScanFailedRun_RestartKeepsTheFailedContainerID(t *testing.T) {
	const failed = "containerd://c1"
	for _, tc := range []struct {
		name, earlier, current, previous string
		wantUnverified                   bool
	}{
		{"correct reread", "containerd://c0", failed, failed, false},
		{"stale previous", "containerd://c0", failed, "containerd://c0", true},
		{"first failure", "", failed, failed, false},
		{"another container", "", failed, "containerd://c9", true},
		{"ID missing after restart", "", failed, "", true},
		{"ID missing before restart", "containerd://c0", "", "containerd://c0", true},
		{"neither ID named", "", "", "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, cs := fallbackAgent(t)
			event := enginePod(0)
			status := corev1.ContainerStatus{Name: "engine", ContainerID: tc.current, State: corev1.ContainerState{
				Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, ContainerID: tc.current},
			}}
			if tc.earlier != "" {
				status.RestartCount = 1
				status.LastTerminationState.Terminated = &corev1.ContainerStateTerminated{ContainerID: tc.earlier}
			}
			event.Status.ContainerStatuses = []corev1.ContainerStatus{status}
			live := event.DeepCopy()
			live.Status.ContainerStatuses[0] = corev1.ContainerStatus{
				Name: "engine", RestartCount: status.RestartCount + 1, ContainerID: "containerd://c2",
				State:                corev1.ContainerState{Running: &corev1.ContainerStateRunning{}},
				LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, ContainerID: tc.previous}},
			}
			createdPod(t, cs, live)
			a.kubeClient = plantedLogs{Interface: cs, body: "Segmentation fault\n", previous: oomLine + "\n"}
			for range 2 { // read, then use any cached result
				s := a.scanFailedRun(context.Background(), event, "engine")
				if s.Pointer.Unverified != tc.wantUnverified || s.Pointer.Run != runPrevious ||
					s.Pointer.RestartCount != status.RestartCount+1 || !strings.HasPrefix(formatSignatures(s.Signatures), "cuda.oom x1") {
					t.Errorf("scan %+v, want previous run with unverified=%v", s, tc.wantUnverified)
				}
			}
		})
	}
}

func TestRecordLogScan_CurrentTerminatedIDChanged(t *testing.T) {
	a, cs := fallbackAgent(t)
	event := enginePod(0)
	event.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine", State: corev1.ContainerState{
		Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, ContainerID: "containerd://c1"},
	}}}
	live := event.DeepCopy()
	live.Status.ContainerStatuses[0].State.Terminated.ContainerID = "containerd://c2"
	createdPod(t, cs, live)
	a.kubeClient = plantedLogs{Interface: cs, body: oomLine + "\n"}
	if s := a.recordLogScan(context.Background(), event, "engine"); !s.Pointer.Unverified || s.Lines != 1 {
		t.Errorf("another terminated container's log should be unverified, got %+v", s)
	}
}

// A restart count can reset. Even a cached previous log with the same
// count cannot identify a run the event did not name.
func TestRecordLogScan_PreviousRunMissingFromEvent(t *testing.T) {
	a, cs := fallbackAgent(t)
	live := prevScanPod(t, cs)
	event := live.DeepCopy()
	event.Status.ContainerStatuses[0].LastTerminationState.Terminated.ContainerID = ""
	a.kubeClient = plantedLogs{Interface: cs, previous: oomLine + "\n"}
	for _, pod := range []*corev1.Pod{event, live, event} {
		s := a.recordLogScan(context.Background(), pod, "engine")
		if s.Pointer.Run != runPrevious || s.Lines != 1 || s.Pointer.Unverified != (pod == event) {
			t.Errorf("event ID %q: wrong attribution of previous log: %+v", lastTerminatedID(pod, "engine"), s)
		}
	}
}

// A lone restore without an identity keeper can also outlive the pod
// while waiting for bytes. Check the actual runtime lookup in Restore.
func TestLoneRestoreRefusesReplacement(t *testing.T) {
	for _, key := range []string{"", "k1"} {
		t.Run("group="+key, func(t *testing.T) {
			c, _, p, id := loneRestoreFixture(t, "")
			c.a.runtime = uidRuntime{uid: "replacement"}
			dir := filepath.Join(c.a.config.CheckpointDir, id)
			if err := os.MkdirAll(dir, 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "metadata.json"), []byte("{}"), 0o600); err != nil {
				t.Fatal(err)
			}
			t.Setenv("PATH", t.TempDir()) // never run a real nsenter
			prev := restoreForRequest
			t.Cleanup(func() { restoreForRequest = prev })
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			called := false
			restoreForRequest = func(a *Agent, ctx context.Context, req RestoreRequest) (*RestoreResult, error) {
				called = true
				defer cancel()
				res, err := a.Restore(ctx, req)
				if req.PlaceholderPodUID != string(p.UID) || !errors.Is(err, errPlaceholderReplaced) {
					t.Errorf("request UID %q, restore returned %v", req.PlaceholderPodUID, err)
				}
				return res, err
			}
			c.restore(ctx, p.Namespace, p.Name, p.UID, id, "inference", key, false)
			if !called {
				t.Fatal("restore not reached")
			}
		})
	}
}
