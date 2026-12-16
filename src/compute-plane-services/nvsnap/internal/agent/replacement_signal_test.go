// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/runtime"
)

// A peer's checkpoint failure says its source must be replaced by its
// Code: groupCheckpoint reads that (sourceMustBeReplaced), whatever else
// the failure carried.
func TestPostCheckpointKeepsTheReplacementSignal(t *testing.T) {
	exited := markWorkloadExited(errSourceLeftSuspended)
	for name, cause := range map[string]error{
		"suspended": errSourceLeftSuspended,
		"locked":    errSourceLeftLocked,
		"exited":    exited,
		"wrapped":   errors.Join(errors.New("criu-v2 pid-namespace dump"), errSourceLeftLocked),
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			writeFailure(w, http.StatusInternalServerError, checkpointFailure(cause))
		}))
		_, err := postCheckpoint(context.Background(), srv.Client(), srv.URL, CheckpointRequest{})
		srv.Close()
		if err == nil || !sourceMustBeReplaced(err) {
			t.Errorf("%s: the replacement signal is lost from the peer's failure: %v", name, err)
		}
	}
}

// A reply that is no Failure (text a proxy, or anything but an agent,
// wrote) is a PEER_FAILED: its text, whatever it says, is no signal, and
// it stays in the tool log.
func TestReplacementSignalNotForged(t *testing.T) {
	body := "capture: " + strings.Repeat("diag\n", 100) + errSourceLeftSuspended.Error() + "\n" + errSourceLeftLocked.Error()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	_, err := postCheckpoint(context.Background(), srv.Client(), srv.URL, CheckpointRequest{})
	if err == nil || sourceMustBeReplaced(err) {
		t.Errorf("a text reply made a replacement signal: %v", err)
	}
	if !report.HasCode(err, codePeerFailed) {
		t.Errorf("a text reply is %v, want %s", err, codePeerFailed)
	}
	if strings.Contains(err.Error(), "diag") {
		t.Errorf("the peer's text reached the error: %v", err)
	}
	// A Failure of a code no agent has is UNKNOWN, no signal.
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"code":"SOURCE_LEFT_SUSPENDED_NOT","detail":"` + errSourceLeftSuspended.Error() + `"}`))
	}))
	defer srv2.Close()
	if _, err := postCheckpoint(context.Background(), srv2.Client(), srv2.URL, CheckpointRequest{}); err == nil || sourceMustBeReplaced(err) {
		t.Errorf("an unknown code made a replacement signal: %v", err)
	}
}

// replacedAcrossTheWire is sourceMustBeReplaced of err as a peer reads
// it: the Failure the agent replies with.
func replacedAcrossTheWire(err error) bool {
	return sourceMustBeReplaced(checkpointFailure(err).Err())
}

// Inject a real member error at the runtime seam, so the checkpoint
// handler serializes the failure exactly as it would for a failed dump.
type failCheckpointLookup struct {
	runtime.Runtime
	cause error
}

func (rt failCheckpointLookup) FindContainerByPod(_ context.Context, _, name, _ string) (*runtime.ContainerInfo, error) {
	if name == "a" {
		return nil, rt.cause
	}
	return nil, errors.New("companion capture aborted")
}

// The member can retire its own UID. Only the group driver can
// replace the other members after a failure before the fabric vote.
func TestGroupCheckpoint_JoinedRollbackFailure(t *testing.T) {
	for _, tc := range []struct {
		name     string
		failed   bool
		wantPods int
	}{
		{"connector resumed", false, 2},
		{"connector left paused", true, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fakeNIXL(t, nil, map[string]bool{"nixl-pause": true, "nixl-resume": tc.failed})
			_, cause := new(Agent).pauseNIXLFor(t.Context(), true, "", t.TempDir(), 42, "one-node", 1, nixlToolText, 42, []int{7}, testLog())
			if !errors.Is(cause, errNIXLPauseRefused) || sourceMustBeReplaced(cause) != tc.failed {
				t.Fatalf("fixture returned %v", cause)
			}
			peer := &Agent{runtime: failCheckpointLookup{cause: cause}, log: guardLog().Logger}
			mux := http.NewServeMux()
			mux.HandleFunc("/v1/checkpoint", peer.checkpointHandler)
			mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
			srv := httptest.NewServer(mux)
			defer srv.Close()
			u, err := url.Parse(srv.URL)
			if err != nil {
				t.Fatal(err)
			}
			node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1"}, Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: "InternalIP", Address: u.Hostname()}}}}
			a, b := memberPod("a", true, 0), memberPod("b", true, 0)
			a.Spec.NodeName, b.Spec.NodeName = "n1", "n1"
			cs := fake.NewClientset(node, a, b)
			ag := &Agent{kubeClient: cs, config: Config{ListenAddr: ":" + u.Port()}}
			ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
			defer cancel()
			res, err := ag.groupCheckpoint(ctx, GroupCheckpointRequest{Members: []CheckpointRequest{{Namespace: "ns", PodName: "a"}, {Namespace: "ns", PodName: "b", Companion: true}}}, guardLog())
			if err == nil || res == nil || res.Fabric.Went {
				t.Fatalf("expected failure before the vote, got %+v, %v", res, err)
			}
			if sourceMustBeReplaced(err) != tc.failed {
				t.Errorf("group error lost replacement signal %v", err)
			}
			left, err := cs.CoreV1().Pods("ns").List(ctx, metav1.ListOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if got := sourceMustBeReplaced(res.Members[0].Failure.Err()); got != tc.failed || len(left.Items) != tc.wantPods {
				t.Errorf("member failure %s, replace locally %v, driver %v, %d pods left", res.Members[0].Failure.Code, tc.failed, got, len(left.Items))
			}
		})
	}
}

func TestCheckpointSourceDispositionAcrossWire(t *testing.T) {
	ref, ok := report.NewLogRef("node", "record", "suspend")
	if !ok {
		t.Fatal("invalid test log reference")
	}
	cause := report.New(codeToolExit).WithRefs(ref)
	var guard suspendGuard
	guard.arm(func() error { return report.New(codeToolTimeout) }, nil)
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{"joined_resume", errors.Join(cause, settleSource(true, true, true, func() error { return report.New(codeToolKilled) })), true},
		{"joined_stop", guard.settle(cause), true},
		{"joined_lock", errors.Join(cause, errSourceLeftLocked), true},
		{"joined_exit", errors.Join(cause, markWorkloadExited(errSourceLeftSuspended)), true},
		{"joined_resume_stalled", errors.Join(cause, resumeFailure("resume", errResumeStalled)), false},
		{"workload_exited", markWorkloadExited(cause), false},
		{"rollback_done", cause, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if sourceMustBeReplaced(tc.err) != tc.want {
				t.Fatal("bad fixture")
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				writeFailure(w, http.StatusInternalServerError, checkpointFailure(tc.err))
			}))
			defer srv.Close()
			_, err := postCheckpoint(t.Context(), srv.Client(), srv.URL, CheckpointRequest{})
			f := report.FailureOf(err, codeCaptureFailed)
			if len(f.Refs) != 1 || f.Refs[0] != ref {
				t.Errorf("lost the original tool log, got %v", f.Refs)
			}
			if err == nil || sourceMustBeReplaced(f.Err()) != tc.want {
				t.Errorf("driver got %v from %v", f.Code, tc.err)
			}
		})
	}
}

// The driver must send the UID it will use for cleanup. If the pod is
// replaced before the member discovers its container, abort before any
// attempt to checkpoint the new container.
func TestCheckpointRejectsReplacementContainer(t *testing.T) {
	for _, uid := range []string{otherMarkerUID, ""} {
		var req CheckpointRequest
		if err := json.Unmarshal([]byte(`{"namespace":"ns","podName":"rank","sourcePodUid":"`+markerUID+`"}`), &req); err != nil {
			t.Fatal(err)
		}
		a := &Agent{runtime: uidRuntime{uid: uid}, log: guardLog().Logger}
		// If the UID check is missing, stop at the capture reservation.
		a.capturing.Store("0123456789abcdef", struct{}{})
		if _, err := a.Checkpoint(t.Context(), req); err == nil || !strings.Contains(err.Error(), "source pod UID") {
			t.Fatalf("runtime uid %q, want source identity refusal before capture, got %v", uid, err)
		}
	}
}

// The API may already return a replacement by the time the driver
// re-reads the pod selected for automatic capture.
func TestGroupCheckpointRefusesChangedUID(t *testing.T) {
	pod := memberPod("a", true, 0)
	ag := &Agent{kubeClient: fake.NewClientset(pod)}
	_, err := ag.groupCheckpoint(t.Context(), GroupCheckpointRequest{Members: []CheckpointRequest{
		{Namespace: "ns", PodName: "a", SourcePodUID: "old"},
		{Namespace: "ns", PodName: "b"},
	}}, guardLog())
	if err == nil || !strings.Contains(err.Error(), "source pod UID") {
		t.Fatalf("want refusal before contacting either agent, got %v", err)
	}
}
