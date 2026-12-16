// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Hostile tests of every sink a failure's evidence reaches: the group
// record (a ConfigMap), the agent's log and Kubernetes events. Each plants
// synthetic secrets where a workload or a probe would put real ones (its
// log, its termination message, its events, a probe's URL), runs the real
// code path, and greps every sink for them. Each also checks that the
// sink did receive the planted text's harmless part, so a path that did
// not run cannot pass. Each secret is planted alone, in a run of its own,
// so a cut that drops some of a message cannot hide a leak of another.

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/scheme"
	typedcorev1 "k8s.io/client-go/kubernetes/typed/core/v1"
	"k8s.io/client-go/rest"
	fakerest "k8s.io/client-go/rest/fake"
	k8stesting "k8s.io/client-go/testing"
	k8sevents "k8s.io/client-go/tools/record"
)

// synth joins parts: a synthetic secret, built from parts so that secret
// scanners do not flag the test.
func synth(parts ...string) string { return strings.Join(parts, "") }

// plantedSecret is a synthetic secret as a workload would print it, and
// the part of it that must not reach any sink.
type plantedSecret struct {
	name, text, marker string
}

// plantedSecrets are one of each kind the redactor must remove.
func plantedSecrets() []plantedSecret {
	return []plantedSecret{
		{"azure SAS URL", synth("https://acct.blob.core.windows.net/ckpt/b.tar?sv=2022-11-02&se=2026-12-31T00%3A00%3A00Z&sr=b&sp=r&sig=", "AZSIGsynth0123456789abcdef", "%2B%3D"), "AZSIGsynth0123456789"},
		{"AWS presigned URL", synth("https://bkt.s3.amazonaws.com/k?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=", "AKIDSYNTHCRED", "%2F20261211%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Signature=", "AWSSIGsynth0123456789abcdef"), "AWSSIGsynth0123456789"},
		{"AWS presigned credential", synth("https://bkt.s3.amazonaws.com/k?X-Amz-Credential=", "AKIDSYNTHCRED", "%2F20261211"), "AKIDSYNTHCRED"},
		{"GCS signed URL", synth("https://storage.googleapis.com/b/o?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Signature=", "GCSSIGsynth0123456789abcdef"), "GCSSIGsynth0123456789"},
		{"URL userinfo password", synth("https://deploy:", "USERINFOsynth99", "@registry.example.com/v2/"), "USERINFOsynth99"},
		{"URL userinfo token", synth("https://", "TOKENUSERsynth77", "@git.example.com/org/repo.git"), "TOKENUSERsynth77"},
		{"bearer header", synth("Authorization: Bearer ", "BEARERsynth0123456789"), "BEARERsynth0123456789"},
		{"basic header", synth("authorization: Basic ", "QkFTSUNzeW50aDpwYXNz"), "QkFTSUNzeW50aDpwYXNz"},
		{"token header", synth("Authorization: token ", "TOKHDRsynth0123456789"), "TOKHDRsynth0123456789"},
		{"HF_TOKEN", synth("HF_TOKEN=", "HFTOKsynth0123"), "HFTOKsynth0123"},
		{"password", synth("password: ", "PWDsynth0123"), "PWDsynth0123"},
		{"client secret", synth("client_secret=", "CSECsynth0123"), "CSECsynth0123"},
		{"api key", synth("api_key=", "APIKEYsynth0123"), "APIKEYsynth0123"},
		{"CLI token flag", synth("--token ", "FLAGTOKsynth0123"), "FLAGTOKsynth0123"},
		{"JWT", synth("eyJ", "hbGciOiJIUzI1NiJ9", ".eyJ", "zdWIiOiJzeW50aCJ9", ".", "JWTSIGsynth0123456789"), "JWTSIGsynth0123456789"},
		{"bare query sig", synth("GET /ckpt/b.tar?sp=r&sig=", "BARESIGsynth0123456789", " 403"), "BARESIGsynth0123456789"},
		{"JSON array under a key", synth(`{"keys":["`, "KEYSARRsynth0123", `"],"n":1}`), "KEYSARRsynth0123"},
		{"JSON object under a key", synth(`{"api_keys":{"primary":"`, "OBJKEYsynth0123", `"}}`), "OBJKEYsynth0123"},
		{"bearer in a JSON array", synth(`["Bearer `, "BEARERARRsynth0123", `"]`), "BEARERARRsynth0123"},
	}
}

// probeToken is a token in an HTTP probe's URL.
var probeToken = synth("PROBETOKsynth", "0123456789")

// Harmless markers, one per source, planted beside the secrets: each sink
// must keep the markers of the sources it is fed from, so that a path
// that did not run, or a source no longer read, cannot pass.
const (
	markLog         = "nvsnap-marker-pod-log"
	markTermination = "nvsnap-marker-termination"
	markEvent       = "nvsnap-marker-pod-event"
	markCaller      = "nvsnap-marker-caller-text"
)

// planted is one planted secret's line, after marker.
func planted(marker string, s plantedSecret) string {
	return marker + "\nworker: " + s.text + "\n"
}

// eachSecret runs f for each planted secret, alone.
func eachSecret(t *testing.T, f func(t *testing.T, s plantedSecret)) {
	for _, s := range plantedSecrets() {
		t.Run(s.name, func(t *testing.T) { f(t, s) })
	}
}

// assertNoSecret fails t when sink's output holds any planted secret, or
// lacks any of markers, the sources it must have been fed from.
func assertNoSecret(t *testing.T, sink, out string, markers ...string) {
	t.Helper()
	for _, m := range markers {
		if !strings.Contains(out, m) {
			t.Errorf("%s: %s never reached this sink (path did not run, or the source is no longer read)", sink, m)
		}
	}
	for _, s := range plantedSecrets() {
		if strings.Contains(out, s.marker) {
			t.Errorf("%s leaks the %s (%s)", sink, s.name, s.marker)
		}
	}
	if strings.Contains(out, probeToken) {
		t.Errorf("%s leaks the probe URL's token", sink)
	}
}

// assertNoTenantText fails when out, a sink the workload's text reaches
// no more (tenant_text.go), is empty (its path did not run) or holds any
// of markers, a planted secret or the probe URL's token.
func assertNoTenantText(t *testing.T, sink, out string, markers ...string) {
	t.Helper()
	if out == "" {
		t.Errorf("%s: empty (its path did not run)", sink)
	}
	for _, m := range markers {
		if strings.Contains(out, m) {
			t.Errorf("%s keeps tenant text (%s)", sink, m)
		}
	}
	for _, s := range plantedSecrets() {
		if strings.Contains(out, s.marker) {
			t.Errorf("%s leaks the %s (%s)", sink, s.name, s.marker)
		}
	}
	if strings.Contains(out, probeToken) {
		t.Errorf("%s leaks the probe URL's token", sink)
	}
}

// plantedLogs is a kube client whose every pod log read returns body, or
// previous when it is set and the read is of the previous run.
type plantedLogs struct {
	kubernetes.Interface
	body, previous string
	onRead         func() // when set, called as a log read starts
	// read, when set, answers each read in place of body and previous,
	// under the read's context.
	read func(ctx context.Context, ns, pod string, opts *corev1.PodLogOptions) ([]byte, error)
	// failAfter, when set, is the error a read's stream returns once its
	// body is read: a read cut midway.
	failAfter func(opts *corev1.PodLogOptions) error
	// get, when set, runs before each pod read, under the read's context;
	// its error is the read's.
	get func(ctx context.Context) error
}

// failingReader returns err on every read.
type failingReader struct{ err error }

func (r failingReader) Read([]byte) (int, error) { return 0, r.err }

func (p plantedLogs) CoreV1() typedcorev1.CoreV1Interface {
	return plantedCore{p.Interface.CoreV1(), p}
}

type plantedCore struct {
	typedcorev1.CoreV1Interface
	p plantedLogs
}

func (c plantedCore) Pods(ns string) typedcorev1.PodInterface {
	return plantedPods{c.CoreV1Interface.Pods(ns), ns, c.p}
}

type plantedPods struct {
	typedcorev1.PodInterface
	ns string
	p  plantedLogs
}

func (p plantedPods) Get(ctx context.Context, name string, opts metav1.GetOptions) (*corev1.Pod, error) {
	if p.p.get != nil {
		if err := p.p.get(ctx); err != nil {
			return nil, err
		}
	}
	return p.PodInterface.Get(ctx, name, opts)
}

func (p plantedPods) GetLogs(name string, opts *corev1.PodLogOptions) *rest.Request {
	_ = p.PodInterface.GetLogs(name, opts) // the fake's reactors still see the read
	if p.p.onRead != nil {
		p.p.onRead()
	}
	body := p.p.body
	if opts.Previous && p.p.previous != "" {
		body = p.p.previous
	}
	c := &fakerest.RESTClient{
		Client: fakerest.CreateHTTPClient(func(req *http.Request) (*http.Response, error) {
			if p.p.read != nil {
				b, err := p.p.read(req.Context(), p.ns, name, opts)
				if err != nil {
					return nil, err
				}
				body = string(b)
			}
			var r io.Reader = strings.NewReader(body)
			if p.p.failAfter != nil {
				if err := p.p.failAfter(opts); err != nil {
					r = io.MultiReader(r, failingReader{err})
				}
			}
			return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(r)}, nil
		}),
		NegotiatedSerializer: scheme.Codecs.WithoutConversion(),
		GroupVersion:         corev1.SchemeGroupVersion,
		VersionedAPIPath:     "/api/v1/namespaces/" + p.ns + "/pods/" + name + "/log",
	}
	return c.Request()
}

// sinkAgent is a fallback agent whose log reads return logBody, whose log
// is the agent's own logger writing to the returned buffer, and whose
// events go to the returned recorder.
func sinkAgent(t *testing.T, logBody string) (*Agent, *bytes.Buffer, *k8sevents.FakeRecorder) {
	t.Helper()
	a, _ := fallbackAgent(t)
	a.kubeClient = plantedLogs{Interface: a.kubeClient, body: logBody}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	rec := k8sevents.NewFakeRecorder(64)
	a.events = rec
	return a, &buf, rec
}

// recorded is every event rec holds.
func recorded(rec *k8sevents.FakeRecorder) string {
	var b strings.Builder
	for {
		select {
		case e := <-rec.Events:
			b.WriteString(e + "\n")
		default:
			return b.String()
		}
	}
}

// allRecords is every ConfigMap value in the agent's record namespace.
func allRecords(t *testing.T, a *Agent) string {
	t.Helper()
	list, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).List(context.Background(), metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	for _, cm := range list.Items {
		for k, v := range cm.Data {
			b.WriteString(cm.Name + "/" + k + "=" + v + "\n")
		}
	}
	return b.String()
}

// A log is read by its pod's name. A pod replaced under that name (a
// StatefulSet's, a restore's), before the read or during it, has another
// UID: its log is the replacement's, a healthy run's output, and is not
// taken for the failed pod's.
func TestFailedRunLogIsThePodsOwn(t *testing.T) {
	for _, during := range []bool{false, true} {
		t.Run(map[bool]string{false: "replaced before the read", true: "replaced during the read"}[during], func(t *testing.T) {
			a, cs := fallbackAgent(t)
			// During: the pod is replaced once its log read has started, so a
			// check moved before the read would let the read pass.
			read := false
			a.kubeClient = plantedLogs{Interface: cs, body: oomLine + "\n", onRead: func() { read = true }}
			var buf bytes.Buffer
			a.log = sinkLogger(&buf)
			ctx := context.Background()
			pod := withLibrary(crashing(enginePod(0), 1, 1))
			pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
			if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			newer := pod.DeepCopy()
			newer.UID = "uid-replacement"
			gets := 0
			cs.PrependReactor("get", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
				if gets++; during && !read {
					return true, pod.DeepCopy(), nil
				}
				return true, newer.DeepCopy(), nil
			})
			(&criuAutoRestorer{a: a}).considerFallback(ctx, pod)
			if gets == 0 {
				t.Fatal("the pod was never read back: its UID was not checked")
			}
			if during && !read {
				t.Fatal("the log was never read: this case does not replace the pod during a read")
			}
			if strings.Contains(buf.String(), "cuda.oom") {
				t.Errorf("the replacement's log was taken for the failed pod's:\n%s", buf.String())
			}
			if !strings.Contains(buf.String(), "replaced") {
				t.Errorf("the agent log does not say why the failed run's log is missing:\n%s", buf.String())
			}
		})
	}
}

// #3982 P2: a failed pod's evidence on the record held its healthy
// replacement's log once the pod was replaced under the same name. Its
// logs are scanned only while the pod is the same pod (its UID): the
// record keeps why the scan is missing instead.
func TestFailureEvidenceIsThePodsOwn(t *testing.T) {
	for _, during := range []bool{false, true} {
		t.Run(map[bool]string{false: "replaced before collection", true: "replaced during the read"}[during], func(t *testing.T) {
			a, cs := fallbackAgent(t)
			replacement := oomLine // its signature, cuda.oom, must not reach the failed pod's evidence
			// During: the pod is replaced once a log read has started, so a
			// check moved before the read would let the read pass.
			read := false
			a.kubeClient = plantedLogs{Interface: cs, body: replacement + "\n", onRead: func() { read = true }}
			var buf bytes.Buffer
			a.log = sinkLogger(&buf)
			ctx := context.Background()
			now := time.Now()
			pod := withLibrary(crashing(enginePod(0), 2, 137))
			term := pod.Status.ContainerStatuses[0].LastTerminationState.Terminated
			term.StartedAt, term.FinishedAt = metav1.NewTime(now.Add(-time.Minute)), metav1.NewTime(now)
			pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
			if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			newer := pod.DeepCopy()
			newer.UID = "uid-replacement"
			gets := 0
			cs.PrependReactor("get", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
				if gets++; during && !read {
					return true, pod.DeepCopy(), nil
				}
				return true, newer.DeepCopy(), nil
			})
			(&criuAutoRestorer{a: a}).considerFallback(ctx, pod)
			if during && !read {
				t.Fatal("no log was read: this case does not replace the pod during a read")
			}
			records := allRecords(t, a)
			if !strings.Contains(records, groupGPUShareEvidenceKey) {
				t.Fatalf("no evidence on the record:\n%s", records)
			}
			if strings.Contains(records, "cuda.oom") || strings.Contains(buf.String(), "cuda.oom") {
				t.Errorf("the replacement's log was taken for the failed pod's:\nrecords: %s\nlog: %s", records, buf.String())
			}
			if !strings.Contains(records, "replaced") {
				t.Errorf("the record does not say why the log scan is missing:\n%s", records)
			}
		})
	}
}

// A first failed run's log that could not be read is tried again on the
// pod's next event: it is logged once per pod once it is read.
func TestFirstFailedRunLogRetriedAfterAFailedRead(t *testing.T) {
	a, cs := fallbackAgent(t)
	a.kubeClient = plantedLogs{Interface: cs, body: oomLine + "\n"}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	fail := true
	cs.PrependReactor("get", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		if fail {
			return true, nil, errors.New("apiserver unavailable")
		}
		return false, nil, nil
	})
	c := &criuAutoRestorer{a: a}
	c.considerFallback(ctx, pod)
	if strings.Contains(buf.String(), "cuda.oom") {
		t.Fatalf("logged signatures of a log it could not read:\n%s", buf.String())
	}
	fail = false
	c.considerFallback(ctx, pod)
	c.considerFallback(ctx, pod)
	if n := strings.Count(buf.String(), "cuda.oom"); n != 1 {
		t.Errorf("the first failed run was logged %d times after a failed read, want 1:\n%s", n, buf.String())
	}
}

// A first failed run's log the kubelet answered empty (it does not have it
// yet) is tried again on the pod's next event, like one it could not read.
func TestFirstFailedRunLogRetriedAfterAnEmptyRead(t *testing.T) {
	a, cs := fallbackAgent(t)
	reads := 0
	a.kubeClient = plantedLogs{Interface: cs, read: func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
		reads++
		if reads == 1 {
			return nil, nil
		}
		return []byte(oomLine + "\n"), nil
	}}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c := &criuAutoRestorer{a: a}
	c.considerFallback(ctx, pod)
	if strings.Contains(buf.String(), "cuda.oom") {
		t.Fatalf("logged signatures before the log had any:\n%s", buf.String())
	}
	c.considerFallback(ctx, pod)
	c.considerFallback(ctx, pod)
	if n := strings.Count(buf.String(), "cuda.oom"); n != 1 {
		t.Errorf("the first failed run was logged %d times after an empty read, want 1:\n%s", n, buf.String())
	}
}

// A first failed run's log read that a stream reset cuts after the
// startup banner is not done: the pod's next notification reads it again,
// whole, and logs the OOM it shows, once.
func TestFirstFailedRunLogRetriedAfterAResetRead(t *testing.T) {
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
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c := &criuAutoRestorer{a: a}
	c.considerFallback(ctx, pod)
	if strings.Contains(buf.String(), "first failed run's log under the library") {
		t.Fatalf("logged the first failed run after a reset read:\n%s", buf.String())
	}
	c.considerFallback(ctx, pod)
	c.considerFallback(ctx, pod)
	if n := strings.Count(buf.String(), "cuda.oom"); n != 1 {
		t.Errorf("the OOM was logged %d times, want 1:\n%s", n, buf.String())
	}
	if n := strings.Count(buf.String(), "first failed run's log under the library"); n != 1 {
		t.Errorf("the first failed run was logged %d times, want 1:\n%s", n, buf.String())
	}
}

// A first failed run whose log read was cut short stays pending when the
// container fails again before the next notification: that run is now the
// previous one, and it is read there, not the second run's log.
func TestFirstFailedRunLogRetriedAfterASecondFailure(t *testing.T) {
	a, cs := fallbackAgent(t)
	current := 0
	a.kubeClient = plantedLogs{Interface: cs,
		read: func(_ context.Context, _, _ string, o *corev1.PodLogOptions) ([]byte, error) {
			if o.Previous {
				return []byte("INFO starting engine\n" + oomLine + "\n"), nil
			}
			current++
			if current == 1 {
				return []byte("INFO starting engine\n"), nil
			}
			return []byte("Segmentation fault\n"), nil
		},
		failAfter: func(o *corev1.PodLogOptions) error {
			if !o.Previous && current == 1 {
				return errors.New("stream error: stream ID 3; INTERNAL_ERROR")
			}
			return nil
		}}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	// The first run failed and is the current one.
	pod := withLibrary(enginePod(0))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine",
		State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error", ContainerID: "containerd://first"}}}}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c := &criuAutoRestorer{a: a}
	c.considerFallback(ctx, pod)
	// The second run failed too before the next notification.
	second := pod.DeepCopy()
	second.Status.ContainerStatuses[0].RestartCount = 1
	second.Status.ContainerStatuses[0].LastTerminationState = second.Status.ContainerStatuses[0].State
	second.Status.ContainerStatuses[0].State = corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 139, Reason: "Error"}}
	if _, err := cs.CoreV1().Pods("fn").UpdateStatus(ctx, second, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.considerFallback(ctx, second)
	var first []string
	for _, line := range strings.Split(buf.String(), "\n") {
		if strings.Contains(line, "first failed run's log under the library") {
			first = append(first, line)
		}
	}
	if len(first) != 1 || !strings.Contains(first[0], "cuda.oom") || !strings.Contains(first[0], "logRun=previous") ||
		strings.Contains(first[0], "Unverified") {
		t.Errorf("want the first run's OOM, read as the previous run, logged once; got %q in:\n%s", first, buf.String())
	}
}

// A pending first failed run that was the previous run is gone once the
// container restarts again: it is not read again, and no other run's log
// is logged as its; only the part read of it is.
func TestFirstFailedRunLogGivesUpOnceItsLogIsGone(t *testing.T) {
	a, cs := fallbackAgent(t)
	a.kubeClient = plantedLogs{Interface: cs, body: "INFO starting engine\n",
		failAfter: func(*corev1.PodLogOptions) error { return errors.New("stream error: stream ID 3; INTERNAL_ERROR") }}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c := &criuAutoRestorer{a: a}
	c.considerFallback(ctx, pod)
	later := pod.DeepCopy()
	later.Status.ContainerStatuses[0].RestartCount = 2
	if _, err := cs.CoreV1().Pods("fn").UpdateStatus(ctx, later, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.considerFallback(ctx, later)
	c.considerFallback(ctx, later)
	out := buf.String()
	if fl := firstRunLines(out); len(fl) > 1 || !strings.Contains(out, "the first failed run's log is gone") {
		t.Errorf("want the first run given up, not another run's log logged as its:\n%s", out)
	}
	for _, l := range firstRunLines(out) {
		if !strings.Contains(l, "part of it") || strings.Contains(l, "logRestartCount=2") {
			t.Errorf("want only the part read of the first run logged: %s", l)
		}
	}
	if n := strings.Count(out, "the first failed run's log is gone"); n != 1 {
		t.Errorf("given up %d times, want 1:\n%s", n, out)
	}
}

// Whether a pending first run's log is gone is read within the evidence
// budget: a pod read that stalls does not hold the pod informer's handler,
// and an unknown count is not gone.
func TestFirstRunReadGoneIsBounded(t *testing.T) {
	a, cs := fallbackAgent(t)
	withBudget(t, 200*time.Millisecond)
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	if _, err := cs.CoreV1().Pods("fn").Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	a.kubeClient = plantedLogs{Interface: cs, get: func(ctx context.Context) error {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(30 * failureEvidenceBudget):
			return errors.New("stalled read answered late")
		}
	}}
	r := &firstRunRead{pod: pod, container: "engine"}
	start := time.Now()
	gone := r.gone(context.Background(), a)
	if took := time.Since(start); gone || took > failureEvidenceBudget+2*time.Second {
		t.Errorf("gone %v after %s; want false within %s", gone, took, failureEvidenceBudget)
	}
}

// A first failed run's log that every read cuts short is read at most
// gpushareFirstLogTries times; the last read's part is logged, once,
// with its error.
func TestFirstFailedRunLogTriesAreBounded(t *testing.T) {
	a, cs := fallbackAgent(t)
	reads := 0
	a.kubeClient = plantedLogs{Interface: cs, body: "INFO starting engine\n",
		onRead:    func() { reads++ },
		failAfter: func(*corev1.PodLogOptions) error { return errors.New("stream error: stream ID 3; INTERNAL_ERROR") }}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c := &criuAutoRestorer{a: a}
	for i := 0; i < gpushareFirstLogTries+3; i++ {
		c.considerFallback(ctx, pod)
	}
	if reads != gpushareFirstLogTries {
		t.Errorf("read the log %d times, want %d", reads, gpushareFirstLogTries)
	}
	if n := strings.Count(buf.String(), "first failed run's log under the library"); n != 1 {
		t.Errorf("the first failed run was logged %d times, want 1:\n%s", n, buf.String())
	}
}

// firstRunLines are the agent's lines that log a first failed run's log.
func firstRunLines(out string) []string {
	var lines []string
	for _, l := range strings.Split(out, "\n") {
		if strings.Contains(l, "first failed run's log under the library") {
			lines = append(lines, l)
		}
	}
	return lines
}

// A pending first failed run whose container has since restarted and runs
// again is the previous run: a read that cannot tell it from the running
// one (its reread failed, so it is unverified) is not done, and the
// running one's log is never logged as the first failed run's.
func TestFirstFailedRunLogNotTakenFromALaterRun(t *testing.T) {
	a, cs := fallbackAgent(t)
	event := 0
	a.kubeClient = plantedLogs{Interface: cs,
		read: func(_ context.Context, _, _ string, o *corev1.PodLogOptions) ([]byte, error) {
			if event == 1 || o.Previous {
				return []byte("INFO starting engine\n"), nil
			}
			return []byte("Segmentation fault\n"), nil // the running second run's
		},
		failAfter: func(o *corev1.PodLogOptions) error {
			if event == 1 || o.Previous {
				return errors.New("stream error: stream ID 3; INTERNAL_ERROR")
			}
			return nil
		}}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(enginePod(0))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine",
		State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error"}}}}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c := &criuAutoRestorer{a: a}
	event = 1
	c.considerFallback(ctx, pod)
	running := pod.DeepCopy()
	running.Status.ContainerStatuses[0].RestartCount = 1
	running.Status.ContainerStatuses[0].LastTerminationState = pod.Status.ContainerStatuses[0].State
	running.Status.ContainerStatuses[0].State = corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}
	if _, err := cs.CoreV1().Pods("fn").UpdateStatus(ctx, running, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	for event = 2; event <= 1+gpushareFirstLogTries; event++ {
		c.considerFallback(ctx, running)
	}
	for _, l := range firstRunLines(buf.String()) {
		if strings.Contains(l, "sigsegv") || strings.Contains(l, "Unverified") {
			t.Errorf("logged another run's log as the first failed run's: %s", l)
		}
	}
	if _, pending := c.attempted.Load("gpushare-first-tries/" + string(pod.UID)); pending {
		t.Errorf("the read is still pending after %d tries", gpushareFirstLogTries)
	}
}

// When no read of a first failed run's log is whole, the last try logs the
// best part read, the one with the most lines, at Warn: its OOM is not
// lost to a last read that failed or got less.
func TestFirstFailedRunLogKeepsTheBestPart(t *testing.T) {
	a, cs := fallbackAgent(t)
	reads := 0
	a.kubeClient = plantedLogs{Interface: cs,
		read: func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
			reads++
			switch reads {
			case 1:
				return []byte("INFO starting engine\n" + oomLine + "\n"), nil
			case 2:
				return []byte("INFO starting engine\n"), nil
			}
			return nil, errors.New("connection refused")
		},
		failAfter: func(*corev1.PodLogOptions) error { return errors.New("stream error: INTERNAL_ERROR") }}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c := &criuAutoRestorer{a: a}
	for i := 0; i < gpushareFirstLogTries+2; i++ {
		c.considerFallback(ctx, pod)
	}
	fl := firstRunLines(buf.String())
	if len(fl) != 1 || !strings.Contains(fl[0], "level=warning") || !strings.Contains(fl[0], "cuda.oom") ||
		!strings.Contains(fl[0], "part of it") {
		t.Errorf("want the part with the OOM logged once at Warn; got %q in:\n%s", fl, buf.String())
	}
}

// A pending first failed run's log that is gone before any read was whole
// is given up, and the best part read is logged at Warn.
func TestFirstFailedRunLogKeepsItsPartOnceGone(t *testing.T) {
	a, cs := fallbackAgent(t)
	a.kubeClient = plantedLogs{Interface: cs, body: "INFO starting engine\n" + oomLine + "\n",
		failAfter: func(*corev1.PodLogOptions) error { return errors.New("stream error: INTERNAL_ERROR") }}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c := &criuAutoRestorer{a: a}
	c.considerFallback(ctx, pod)
	later := pod.DeepCopy()
	later.Status.ContainerStatuses[0].RestartCount = 2
	if _, err := cs.CoreV1().Pods("fn").UpdateStatus(ctx, later, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.considerFallback(ctx, later)
	fl := firstRunLines(buf.String())
	if len(fl) != 1 || !strings.Contains(fl[0], "level=warning") || !strings.Contains(fl[0], "cuda.oom") ||
		!strings.Contains(fl[0], "logReadEarlier=true") {
		t.Errorf("want the part read with the OOM logged once at Warn, marked read earlier; got %q in:\n%s", fl, buf.String())
	}
}

// A first failed run's pending read is forgotten once it is done: read
// whole, on its last try, once its log is gone, and with its pod.
func TestFirstFailedRunPendingReadIsForgotten(t *testing.T) {
	for _, end := range []string{"whole", "last try", "gone", "pod deleted"} {
		t.Run(end, func(t *testing.T) {
			a, cs := fallbackAgent(t)
			a.kubeClient = plantedLogs{Interface: cs, body: "INFO starting engine\n",
				failAfter: func(*corev1.PodLogOptions) error {
					if end == "whole" {
						return nil
					}
					return errors.New("stream error")
				}}
			a.log = sinkLogger(&bytes.Buffer{})
			ctx := context.Background()
			pod := withLibrary(crashing(enginePod(0), 1, 1))
			pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
			if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			c := &criuAutoRestorer{a: a}
			pending := "gpushare-first-tries/" + string(pod.UID)
			c.considerFallback(ctx, pod)
			if _, ok := c.attempted.Load(pending); ok == (end == "whole") {
				t.Fatalf("after one read: pending %v", ok)
			}
			switch end {
			case "last try":
				for i := 1; i < gpushareFirstLogTries; i++ {
					c.considerFallback(ctx, pod)
				}
			case "gone":
				later := pod.DeepCopy()
				later.Status.ContainerStatuses[0].RestartCount = 2
				if _, err := cs.CoreV1().Pods("fn").UpdateStatus(ctx, later, metav1.UpdateOptions{}); err != nil {
					t.Fatal(err)
				}
				c.considerFallback(ctx, later)
			case "pod deleted":
				c.forgetPod(pod)
			}
			if _, ok := c.attempted.Load(pending); ok {
				t.Errorf("the pending read is left")
			}
		})
	}
}

// A failed run's log read before its pod is replaced is tried
// gpushareFirstLogTries times, waiting gpushareFirstLogDelay between
// tries (an empty log may be the kubelet's lag), and the part read is
// logged at Warn.
func TestFailedRunLogBeforeReplaceTriesAreBounded(t *testing.T) {
	defer func(d time.Duration) { gpushareFirstLogDelay = d }(gpushareFirstLogDelay)
	gpushareFirstLogDelay = 200 * time.Millisecond
	a, cs := fallbackAgent(t)
	var at []time.Time
	a.kubeClient = plantedLogs{Interface: cs, body: "INFO starting engine\n" + oomLine + "\n",
		onRead:    func() { at = append(at, time.Now()) },
		failAfter: func(*corev1.PodLogOptions) error { return errors.New("stream error: INTERNAL_ERROR") }}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	(&criuAutoRestorer{a: a}).considerFallback(ctx, pod)
	// The record's evidence reads it first (recordLogScan, its own tries),
	// then the agent's own scan.
	if len(at) != 2*gpushareFirstLogTries {
		t.Fatalf("read the log %d times, want %d:\n%s", len(at), 2*gpushareFirstLogTries, buf.String())
	}
	for i := gpushareFirstLogTries + 1; i < len(at); i++ {
		if d := at[i].Sub(at[i-1]); d < gpushareFirstLogDelay {
			t.Errorf("read %d came %s after the one before; want at least %s", i+1, d, gpushareFirstLogDelay)
		}
	}
	var warned int
	for _, l := range strings.Split(buf.String(), "\n") {
		if strings.Contains(l, "before the pod is replaced") && strings.Contains(l, "level=warning") && strings.Contains(l, "cuda.oom") {
			warned++
		}
	}
	if warned != 1 {
		t.Errorf("the part read was logged at Warn %d times, want 1:\n%s", warned, buf.String())
	}
}

// All the reads of a failed run's log before its pod is replaced share one
// evidence budget: a stalled log endpoint holds the pod informer's handler
// for failureEvidenceBudget, not that once per try, and the agent's own
// reads are not tried once the record's evidence spent it.
func TestFailedRunLogBeforeReplaceSharesOneBudget(t *testing.T) {
	a, cs := fallbackAgent(t)
	reads := 0
	a.kubeClient = plantedLogs{Interface: cs,
		read: func(ctx context.Context, _, _ string, _ *corev1.PodLogOptions) ([]byte, error) {
			reads++
			<-ctx.Done()
			return nil, ctx.Err()
		}}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	(&criuAutoRestorer{a: a}).considerFallback(ctx, pod)
	if took := time.Since(start); took > failureEvidenceBudget+2*time.Second {
		t.Errorf("considerFallback held the handler %s; want at most about %s", took, failureEvidenceBudget)
	}
	if n := strings.Count(buf.String(), "the failed run's log, before the pod is replaced") +
		strings.Count(buf.String(), "cannot read the failed run's log"); reads != 1 || n != 0 {
		t.Errorf("read the log %d times, the agent's own scan logged %d times; want 1 and 0:\n%s", reads, n, buf.String())
	}
	if _, err := cs.CoreV1().Pods("fn").Get(ctx, pod.Name, metav1.GetOptions{}); err == nil {
		t.Errorf("the pod was not replaced after its log reads ran out of budget")
	}
}
