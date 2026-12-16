// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The typed sinks: every place a failure leaves the node (an event, an
// HTTP failure reply, a record's failure field, a span's status) takes
// only report values, so only what the agent itself wrote can reach it
// (docs/design/FAILURE-VISIBILITY.md, I2). Each sink has one writer here;
// sink_guard_test.go fails on another.

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"

	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8sruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/scheme"
	typedcorev1 "k8s.io/client-go/kubernetes/typed/core/v1"
	k8sevents "k8s.io/client-go/tools/record"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

// eventMessageMax bounds an event's message (the API caps it at 1 KiB).
const eventMessageMax = 1000

// podEvent records an event on pod; nothing without a kube client.
func (a *Agent) podEvent(pod *corev1.Pod, warning bool, reason report.Code, msg ...report.Safe) {
	if pod == nil {
		return
	}
	a.event(pod, warning, reason, msg...)
}

// nodeEvent records an event on this agent's node.
func (a *Agent) nodeEvent(warning bool, reason report.Code, msg ...report.Safe) {
	if a.config.NodeName == "" {
		return
	}
	// A node's events name it by name for its UID, as the kubelet's do.
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: a.config.NodeName, UID: types.UID(a.config.NodeName)}}
	a.event(node, warning, reason, msg...)
}

// event records an event on obj; nothing without a kube client. The one
// writer of the agent's events.
func (a *Agent) event(obj k8sruntime.Object, warning bool, reason report.Code, msg ...report.Safe) {
	if a.kubeClient == nil {
		return
	}
	a.eventsOnce.Do(func() {
		if a.events != nil {
			return // a test's
		}
		b := k8sevents.NewBroadcaster()
		b.StartRecordingToSink(&typedcorev1.EventSinkImpl{Interface: a.kubeClient.CoreV1().Events("")})
		a.events = b.NewRecorder(scheme.Scheme, corev1.EventSource{Component: "nvsnap-agent", Host: a.config.NodeName})
	})
	kind := corev1.EventTypeNormal
	if warning {
		kind = corev1.EventTypeWarning
	}
	a.events.Event(obj, kind, reason.String(), report.Join(msg...).Cut(eventMessageMax).String())
}

// writeFailure answers a request that failed with f, as JSON
// ({"code", "logRefs", "detail"}): the one writer of the agent's HTTP
// failure replies.
func writeFailure(w http.ResponseWriter, status int, f report.Failure) {
	writeJSONStatus(w, status, f)
}

// writeResult replies with a group operation's result under status (a
// failure's when a member failed): each member's failure in it is a
// report.Failure, and its other fields are the names, addresses and
// checkpoints the request gave and the agent found.
func writeResult[T GroupCheckpointResult | GroupRestoreResult](w http.ResponseWriter, status int, res *T) {
	writeJSONStatus(w, status, res)
}

// writeJSONStatus replies with v as JSON under status.
func writeJSONStatus(w http.ResponseWriter, status int, v any) {
	if f, ok := v.(report.Failure); ok && f.IsZero() {
		v = report.Fail(codeInternal)
	}
	b, err := json.Marshal(v)
	if err != nil {
		b = []byte(`{"code":"INTERNAL"}`)
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	_, _ = w.Write(append(b, '\n'))
}

// rootfsRedirect is the 422 reply telling the caller to capture the pod
// by the rootfs path ({"redirect":"rootfs"}, internal/server): not a
// failure. Its backend is one of the agent's BackendKind values.
type rootfsRedirect struct {
	Redirect string      `json:"redirect"`
	Backend  BackendKind `json:"backend"`
	Reason   report.Safe `json:"reason"`
}

// writeRedirect replies that backend's pod is captured by the rootfs path.
func writeRedirect(w http.ResponseWriter, backend BackendKind) {
	switch backend {
	case BackendRiva, BackendTriton, BackendVLLM:
	default:
		backend = BackendUnknown
	}
	writeJSONStatus(w, http.StatusUnprocessableEntity, rootfsRedirect{Redirect: "rootfs", Backend: backend,
		Reason: report.Msg("the backend requires the rootfs capture path (cuda-checkpoint does not serialize host-pinned memory)")})
}

// fail answers a request with a Failure of code and detail.
func fail(w http.ResponseWriter, status int, code report.Code, detail ...report.Safe) {
	writeFailure(w, status, report.Fail(code, detail...))
}

// checkpointFailure keeps the local replacement decision in the one
// code the group driver reads. The initial failure can precede a failed
// rollback in errors.Join. Its safe detail and log references stay intact.
func checkpointFailure(err error) report.Failure {
	f := report.FailureOf(err, codeCheckpointFailed)
	if code := sourceReplacementCode(err); !code.IsZero() {
		f.Code = code
	}
	return f
}

// failErr answers a request that failed with err (fallback when err names
// no Code).
func failErr(w http.ResponseWriter, status int, err error, fallback report.Code) {
	writeFailure(w, status, report.FailureOf(err, fallback))
}

// setFailure writes s, cut to groupReasonMax, to record field key: the
// one writer of a record's failure fields.
func setFailure(d map[string]string, key string, s report.Safe) {
	d[key] = s.Cut(groupReasonMax).String()
}

// spanFailed marks span failed with s: the one writer of a span's status.
func spanFailed(span trace.Span, s report.Safe) {
	span.RecordError(safeError{s})
	span.SetStatus(codes.Error, s.String())
}

// safeError is a Safe as an error, for a span's event.
type safeError struct{ s report.Safe }

func (e safeError) Error() string { return e.s.String() }

// metricReason is the bounded metric label of err (metrics.Reason of its
// Safe text), with the catalogue's Codes that name a workload's own doing
// ahead of the rest.
func metricReason(err error, fallback report.Code) string {
	r := metrics.Reason(report.SafeOf(err, fallback).String())
	switch r {
	case "bundle_unavailable", "gpu_xid", "workload_exited", "no_gpu_process":
		return r
	}
	switch {
	case report.HasCode(err, codeBundleUnavailable):
		return "bundle_unavailable"
	case errorHasToolCode(err, codeMXVersion):
		return "modelexpress_version"
	case errorHasToolCode(err, codeHostMemory):
		return "host_memory"
	case r == "other" && errors.Is(err, context.DeadlineExceeded):
		return "timeout"
	}
	return r
}

// startMethod is a pod's start method as Safe text.
func startMethod(m string) report.Safe {
	switch m {
	case metrics.MethodCRIU:
		return report.Msg(metrics.MethodCRIU)
	case metrics.MethodCachedir:
		return report.Msg(metrics.MethodCachedir)
	case metrics.MethodCold:
		return report.Msg(metrics.MethodCold)
	}
	return report.Msg("other")
}

// recordedCode is what a record's failure field read back (s) may be said
// again as: its leading Code, UNKNOWN when it has none. Its text is not
// this agent's to repeat.
func recordedCode(s string) report.Safe {
	if c, ok := report.LeadingCode(s); ok {
		return c.Safe()
	}
	if strings.HasPrefix(s, preflightRefusalPrefix) {
		return codeCapturePreflight.Safe()
	}
	return report.Unknown.Safe()
}

// spanNoted records s on span as an error event, its status left as it
// is: a failure the span's work went on past.
func spanNoted(span trace.Span, s report.Safe) {
	span.RecordError(safeError{s})
}

// podNames is names ("namespace/name" each) as a list of Names.
func podNames(names []string) report.Safe {
	parts := make([]report.Safe, len(names))
	for i, n := range names {
		ns, name, ok := strings.Cut(n, "/")
		if !ok {
			parts[i] = report.Name(n)
			continue
		}
		parts[i] = report.NamespacedName(ns, name)
	}
	return report.Join(parts...)
}
