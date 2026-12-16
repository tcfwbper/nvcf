// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Tenant text reaches no sink. Every shape the independent review planted
// (#3975 round 17) is planted again, alone, in each channel a workload
// writes: its log (both runs), its termination message, its pod's events
// (allowlisted reasons included) and its probes. The failure paths that
// read them run for real: the first failed run under the library, a
// failed capture's and a failed restore's evidence of the pod, the failed
// start that marks its configuration and replaces the pod, and the
// kubelet's kill. No sink (the agent's log, the group record, the events
// the agent records, its spans) may hold the secret; each must hold what
// nvsnap derives instead (a catalogue signature, the event's reason, the
// probe's shape), so a path that did not run cannot pass.

import (
	"bytes"
	"context"
	"errors"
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
	"k8s.io/apimachinery/pkg/util/intstr"
	k8sevents "k8s.io/client-go/tools/record"
)

// tenantShape is a synthetic secret in a shape a workload prints, and the
// part of it that must reach no sink.
type tenantShape struct{ name, in, secret string }

// pemLine is a 64-character base64 line, a private key's body line.
var pemLine = synth("MIIEvQIBADANBgkqhkiG9w0BAQEFAASC", "BKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj")

// tenantShapes are the review's 43 shapes and its 3 log tails. Their
// secrets are distinct from anything nvsnap writes.
func tenantShapes() []tenantShape {
	filler := strings.Repeat(`    "filler_entry_value_aaaaaaaaaaaaaaaaaaaaaaaa",`+"\n", 100) // ~5 KiB
	steps := strings.Repeat("INFO step ok\n", 2000)                                          // 26 KiB
	return []tenantShape{
		{"pem body indented (BEGIN cut)", "  " + pemLine + "\n  " + pemLine + "\n  abcdEFGH12==\n  -----END PRIVATE KEY-----", pemLine},
		{"pem body timestamp prefixed", "2026-12-11T00:00:00Z " + pemLine + "\n2026-12-11T00:00:00Z " + pemLine, pemLine},
		{"pem body 80 wide", pemLine + "QzWideTail0Kp7Xv\n", "QzWideTail0Kp7Xv"},
		{"pem single 64 line between text", "foo\n" + pemLine + "\nbar", pemLine},
		{"multi-line secrets array > 4KiB", "\"secrets\": [\n" + filler + "    \"QzArrSecret0123\"\n]", "QzArrSecret0123"},
		{"multi-line credentials object > 4KiB", "credentials: {\n" + filler + "    client: \"QzObjSecret0123\"\n}", "QzObjSecret0123"},
		{"url # in password", "dial https://admin:QzHashPw#tail9@db.example/x", "QzHashPw"},
		{"url ? in password", "dial https://admin:QzQmarkPw?9@db.example/x", "QzQmarkPw"},
		{"url backslash in password", `dial https://admin:QzBslashPw\x9@db.example/x`, "QzBslashPw"},
		{"mysql dsn", "dsn=root:QzDsnPw9xyz@tcp(db:3306)/app", "QzDsnPw9xyz"},
		{"mysql dsn bare", "connecting root:QzDsnBare9xyz@tcp(db:3306)/app", "QzDsnBare9xyz"},
		{"ansi colored key", "\x1b[36mpassword\x1b[0m=\x1b[35mQzAnsiPw9xyz\x1b[0m", "QzAnsiPw9xyz"},
		{"ansi structlog token", "event=start \x1b[36mhf_auth_token\x1b[0m=\x1b[35mQzAnsiTok9xyz\x1b[0m", "QzAnsiTok9xyz"},
		{"SECRET_KEY_BASE", "SECRET_KEY_BASE=" + strings.Repeat("qz12", 16), "qz12qz12"},
		{"MY_SECRET_VALUE", "MY_SECRET_VALUE=QzMySecret9xyz", "QzMySecret9xyz"},
		{"DB_PASSWORD_ENC", "DB_PASSWORD_ENC=QzPwEnc9xyz", "QzPwEnc9xyz"},
		{"shell quote escape", `PASSWORD='ab'\''QzQuoteTail9'`, "QzQuoteTail9"},
		{"semicolon in pw", "password=abc;QzSemiTail9", "QzSemiTail9"},
		{"amp in pw", "password=abc&QzAmpTail9", "QzAmpTail9"},
		{"curl -u", "+ curl -u admin:QzCurlPw9xyz https://h/x", "QzCurlPw9xyz"},
		{"sessionid", "sessionid=QzSess9xyz123", "QzSess9xyz123"},
		{"aws secret alone", synth("aws configure set ... ", "wJalrXUtnFEMI/K7MDENG/", "bPxRfiCYQZSYNTHKEY"), "wJalrXUtnFEMI"},
		{"age key", synth("AGE-SECRET-", "KEY-1QZQSZQGPQZQSZQGPQZQSZQGPQZQSZQGPQZQSZQGPQZQSZQGPQZQSZ"), "QZQSZQGP"},
		{"yaml block key cut", "    line-one-of-QzBlockSecret9\n    line-two\nnext: ok", "QzBlockSecret9"},
		{"bearer colon", "Bearer: QzBearerTok9xyz", "QzBearerTok9xyz"},
		{"authorization token scheme", "Authorization: Token QzAuthTok9xyz", "QzAuthTok9xyz"},
		{"escaped json in json", `{"msg":"{\"password\":\"Qz\\\"EscPw9\"}"}`, "EscPw9"},
		{"x-api-key header", "X-Api-Key: QzApiKey9xyz", "QzApiKey9xyz"},
		{"hf token env space", "HF_TOKEN QzHfSpace9xyz", "QzHfSpace9xyz"},
		{"crlf env", "HF_TOKEN=QzCrlfTok9xyz\r\nX=1", "QzCrlfTok9xyz"},
		{"json key", `{"password":"QzJsonPw9xyz"}`, "QzJsonPw9xyz"},
		{"python repr dict", `{'password': 'QzReprPw9xyz'}`, "QzReprPw9xyz"},
		{"python kwarg", `Client(password = "QzKwargPw9xyz")`, "QzKwargPw9xyz"},
		{"go struct %+v", `{User:admin Password:QzGoPlusPw9}`, "QzGoPlusPw9"},
		{"go struct %v", `{admin QzGoBarePw9}`, "QzGoBarePw9"},
		{"pg conn string", `host=db user=app password=QzPgPw9xyz dbname=x`, "QzPgPw9xyz"},
		{"netrc", `machine h login u password QzNetrcPw9xyz`, "QzNetrcPw9xyz"},
		{"docker auth b64", `{"auths":{"nvcr.io":{"auth":"JG9hdXRodG9rZW46UXpTeW50aA=="}}}`, "JG9hdXRo"},
		{"nvapi", synth("key nvapi-", "QzNvapiAAAAAAAAAAAAAAAAAAAAAAAA"), "QzNvapiAAAA"},
		{"url-encoded userinfo", "s3://AKIDQZSYNTH:QzEnc%2FPW9@bucket/x", "QzEnc%2FPW9"},
		{"uppercase scheme", "HTTPS://u:QzUpperPw9xyz@h/", "QzUpperPw9xyz"},
		{"no-scheme //", "//u:QzNoSchemePw9@h/", "QzNoSchemePw9"},
		{"long scheme", "git+ssh+custom+scheme://u:QzLongSchemePw9@h/", "QzLongSchemePw9"},
		{"tail: yaml tls key, BEGIN cut by window", steps + "tls.key: |\n    -----BEGIN PRIVATE KEY-----\n" + strings.Repeat("    "+pemLine+"\n", 300) + "    -----END PRIVATE KEY-----\nexit 1\n", pemLine},
		{"tail: secrets array 5KiB", steps + "\"secrets\": [\n" + filler + "    \"QzTailArr0123\"\n]\nexit 1\n", "QzTailArr0123"},
		{"tail: yaml block, key line cut", steps + "password: |\n" + strings.Repeat("    QzTailLine9xyz\n", 1300) + "exit 1\n", "QzTailLine9xyz"},
	}
}

// oomLine is a line the catalogue knows: planted beside each shape, its
// signature must reach the sinks the channel feeds.
const oomLine = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"

// tenantChannel is where a workload writes text nvsnap reads, and what
// nvsnap must keep of it instead.
type tenantChannel struct {
	name string
	// plant puts text in the pod (its log is set apart, in logBody).
	plant func(p *corev1.Pod, text string) (logBody string, events []corev1.Event)
	// want is what the record or the agent's log must hold instead.
	want []string
}

func tenantChannels(now time.Time) []tenantChannel {
	ev := func(reason, msg string) corev1.Event {
		return corev1.Event{
			ObjectMeta:     metav1.ObjectMeta{Name: "planted-" + strings.ToLower(reason), Namespace: "fn"},
			InvolvedObject: corev1.ObjectReference{Kind: "Pod", Namespace: "fn", Name: "engine-0", UID: "uid-0", FieldPath: "spec.containers{engine}"},
			Reason:         reason, Message: msg, Type: corev1.EventTypeWarning,
			FirstTimestamp: metav1.NewTime(now.Add(-30 * time.Second)), LastTimestamp: metav1.NewTime(now.Add(-time.Second)),
		}
	}
	return []tenantChannel{
		{"log", func(_ *corev1.Pod, s string) (string, []corev1.Event) { return s + "\n" + oomLine + "\n", nil }, []string{"cuda.oom"}},
		{"termination message", func(p *corev1.Pod, s string) (string, []corev1.Event) {
			p.Status.ContainerStatuses[0].LastTerminationState.Terminated.Message = s + "\n" + oomLine
			return "", nil
		}, []string{"cuda.oom"}},
		{"Unhealthy event", func(_ *corev1.Pod, s string) (string, []corev1.Event) {
			return "", []corev1.Event{ev("Unhealthy", "Liveness probe failed: "+s)}
		}, []string{"Unhealthy", "probe.liveness_failed"}},
		{"Failed event", func(_ *corev1.Pod, s string) (string, []corev1.Event) {
			return "", []corev1.Event{ev("Failed", "Error: "+s+"\n"+oomLine)}
		}, []string{"Failed", "cuda.oom"}},
		{"Killing event", func(_ *corev1.Pod, s string) (string, []corev1.Event) {
			return "", []corev1.Event{ev("Killing", "Container engine failed liveness probe, will be restarted: "+s)}
		}, []string{"Killing"}},
		{"Pulling event (image tag)", func(_ *corev1.Pod, s string) (string, []corev1.Event) {
			return "", []corev1.Event{ev("Pulling", `Pulling image "nvcr.io/org/img:`+s+`"`)}
		}, []string{"Pulling"}},
		{"BackOff event", func(_ *corev1.Pod, s string) (string, []corev1.Event) {
			return "", []corev1.Event{ev("BackOff", "Back-off restarting failed container engine "+s)}
		}, []string{"BackOff"}},
		{"probe HTTP path", func(p *corev1.Pod, s string) (string, []corev1.Event) {
			p.Spec.Containers[0].LivenessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/health/" + s + "?token=" + s, Port: intstr.FromInt32(8000)}}}
			return "", nil
		}, []string{"liveness", "http"}},
		{"probe HTTP header", func(p *corev1.Pod, s string) (string, []corev1.Event) {
			p.Spec.Containers[0].ReadinessProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{
				Path: "/ready", Port: intstr.FromInt32(8000), HTTPHeaders: []corev1.HTTPHeader{{Name: "Authorization", Value: s}}}}}
			return "", nil
		}, []string{"readiness", "http"}},
		{"probe exec command", func(p *corev1.Pod, s string) (string, []corev1.Event) {
			p.Spec.Containers[0].StartupProbe = &corev1.Probe{ProbeHandler: corev1.ProbeHandler{Exec: &corev1.ExecAction{
				Command: []string{"sh", "-c", "curl -H 'X: " + s + "' localhost"}}}}
			return "", nil
		}, []string{"startup", "exec"}},
	}
}

// tenantSinks is every sink of an agent under test.
type tenantSinks struct {
	log   *bytes.Buffer
	rec   *k8sevents.FakeRecorder
	spans *tracetest.SpanRecorder
}

// dump is every sink's text: the agent's log, the group records, the
// events it recorded or created, and its spans' names, attributes,
// statuses and events.
func (s tenantSinks) dump(t *testing.T, a *Agent, planted map[string]bool) map[string]string {
	t.Helper()
	out := map[string]string{"agent log": s.log.String(), "group record": allRecords(t, a), "recorded events": recorded(s.rec)}
	var created strings.Builder
	if list, err := a.kubeClient.CoreV1().Events("").List(context.Background(), metav1.ListOptions{}); err == nil {
		for _, e := range list.Items {
			if !planted[e.Name] {
				created.WriteString(e.Reason + ": " + e.Message + "\n")
			}
		}
	}
	out["created events"] = created.String()
	out["spans"] = spanText(s.spans.Ended())
	return out
}

// TestTenantText_ReachesNoSink plants each shape in each channel, alone,
// and runs a pod's first failed run, then its failed start (marked,
// evidence read, replaced), with the kubelet's kill.
func TestTenantText_ReachesNoSink(t *testing.T) {
	rec := tracetest.NewSpanRecorder()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(rec)))
	t.Cleanup(func() { otel.SetTracerProvider(noop.NewTracerProvider()) })
	now := time.Now()
	for _, ch := range tenantChannels(now) {
		t.Run(ch.name, func(t *testing.T) {
			for _, shape := range tenantShapes() {
				t.Run(shape.name, func(t *testing.T) {
					a, cs := fallbackAgent(t)
					// The failed run: killed (137), so the kubelet's kill is read too.
					pod := withLibrary(crashing(enginePod(0), 2, 137))
					term := pod.Status.ContainerStatuses[0].LastTerminationState.Terminated
					term.StartedAt, term.FinishedAt = metav1.NewTime(now.Add(-time.Minute)), metav1.NewTime(now)
					pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
					body, events := ch.plant(pod, shape.in)
					if body == "" {
						body = "INFO step ok\n"
					}
					a.kubeClient = plantedLogs{Interface: cs, body: body, previous: body}
					var buf bytes.Buffer
					a.log = sinkLogger(&buf)
					fr := k8sevents.NewFakeRecorder(256)
					a.events = fr
					ctx := context.Background()
					if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
						t.Fatal(err)
					}
					planted := map[string]bool{}
					for i := range events {
						planted[events[i].Name] = true
						if _, err := cs.CoreV1().Events("fn").Create(ctx, &events[i], metav1.CreateOptions{}); err != nil {
							t.Fatal(err)
						}
					}
					before := len(rec.Ended())
					c := &criuAutoRestorer{a: a}
					// Its first failed run (logged once), then its failed start.
					first := pod.DeepCopy()
					first.Status.ContainerStatuses[0].RestartCount = 1
					c.logFirstFailedRun(ctx, first)
					// The same pod's evidence as a failed capture and a failed
					// restore keep it, before the failed start replaces it.
					log := logrus.NewEntry(a.log)
					capture := map[string]string{"state": criuGroupStateCapturing}
					c.captureFailed(ctx, capture, []*corev1.Pod{pod}, errors.New("criu dump: exit status 1"), log)
					restore := a.podEvidence(ctx, pod.Namespace, pod.Name, pod.UID, log)
					c.considerFallback(ctx, pod)
					sinks := tenantSinks{log: &buf, rec: fr, spans: rec}.dump(t, a, planted)
					sinks["spans"] = spanText(rec.Ended()[before:])
					sinks["capture evidence"] = capture[groupCaptureEvidenceKey]
					sinks["capture reason"] = capture["reason"]
					sinks["restore evidence"] = restore.String()
					for _, ev := range []string{"capture evidence", "restore evidence"} {
						for _, w := range ch.want {
							if !strings.Contains(sinks[ev], w) {
								t.Errorf("the %s lacks %q, what nvsnap derives from the %s: %s", ev, w, ch.name, sinks[ev])
							}
						}
					}
					if !strings.Contains(sinks["group record"], groupGPUShareEvidenceKey) || !strings.Contains(sinks["agent log"], "first failed run") {
						t.Fatalf("the failure paths did not run:\nrecord: %s\nlog: %s", sinks["group record"], sinks["agent log"])
					}
					derived := sinks["group record"] + sinks["agent log"]
					for _, w := range ch.want {
						if !strings.Contains(derived, w) {
							t.Errorf("neither the record nor the agent log holds %q, what nvsnap derives from the %s", w, ch.name)
						}
					}
					for sink, text := range sinks {
						if strings.Contains(text, shape.secret) {
							i := strings.Index(text, shape.secret)
							t.Errorf("%s leaks the %s secret: …%q…", sink, shape.name, text[max(0, i-80):min(len(text), i+len(shape.secret)+20)])
						}
					}
				})
			}
		})
	}
}

// spanText is spans' names, statuses, attributes and events.
func spanText(spans []sdktrace.ReadOnlySpan) string {
	var b strings.Builder
	for _, sp := range spans {
		b.WriteString(sp.Name() + " " + sp.Status().Description)
		for _, kv := range sp.Attributes() {
			b.WriteString(" " + string(kv.Key) + "=" + kv.Value.Emit())
		}
		for _, e := range sp.Events() {
			b.WriteString(" " + e.Name)
			for _, kv := range e.Attributes {
				b.WriteString(" " + string(kv.Key) + "=" + kv.Value.Emit())
			}
		}
		b.WriteString("\n")
	}
	return b.String()
}

// A failed start whose failed run is the container's current one (the
// kubelet has not restarted it): the evidence and the agent's log scan
// the current run's log, not the previous one's, and neither keeps its
// text.
func TestTenantText_CurrentRunReachesNoSink(t *testing.T) {
	secret := fakeSecret("hf_", "currentrunsecretcurrent0042")
	a, cs := fallbackAgent(t)
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.Status.ContainerStatuses[0].State = corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{
		ExitCode: 1, Reason: "Error", ContainerID: "containerd://c2"}}
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	var (
		mu                    sync.Mutex // the evidence reads in parallel
		current, previousRead int
	)
	a.kubeClient = plantedLogs{Interface: cs, body: "HF_TOKEN=" + secret + "\n" + oomLine + "\n", previous: "previous run: Segmentation fault\n",
		failAfter: func(o *corev1.PodLogOptions) error {
			mu.Lock()
			defer mu.Unlock()
			if o.Previous {
				previousRead++
			} else {
				current++
			}
			return nil
		}}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	(&criuAutoRestorer{a: a}).considerFallback(ctx, pod)
	e, raw := recordEvidence(t, a)
	if len(e.LogScans) == 0 || e.LogScans[0].Pointer.Run != runCurrent || !strings.Contains(formatSignatures(e.LogScans[0].Signatures), "cuda.oom") ||
		strings.Contains(formatSignatures(e.LogScans[0].Signatures), "proc.segfault") {
		t.Errorf("evidence scans %+v, want the current run's", e.LogScans)
	}
	if !strings.Contains(buf.String(), "logRun=current") || strings.Contains(buf.String(), "proc.segfault") {
		t.Errorf("the agent log does not name the current run's scan:\n%s", buf.String())
	}
	if previousRead != 0 || current == 0 {
		t.Errorf("%d previous and %d current log reads, want the current run's only", previousRead, current)
	}
	for sink, text := range map[string]string{"group record": raw, "agent log": buf.String()} {
		if strings.Contains(text, secret) || strings.Contains(text, "HF_TOKEN") {
			t.Errorf("%s keeps the current run's log text", sink)
		}
	}
}
