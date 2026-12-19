// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// heldWorkers gives every GPU pod of the bed the worker sidecar, held
// until the bed's now plus HoldLease: its own containers ready, the worker
// NotReady (it reports NotReady while held), so the pod is not
// ContainersReady. Returns the GPU pods' names.
func heldWorkers(b *captureBed) []string {
	var names []string
	for i := range b.eng.pods {
		p := &b.eng.pods[i]
		if !IsGPUPod(p) {
			continue
		}
		withWorker()(p)
		stamped()(p)
		warmSince(t0.Add(5*time.Minute), false)(p)
		w := len(p.Status.ContainerStatuses) - 1
		p.Status.ContainerStatuses[w].Ready = false
		p.Status.Conditions[0].Status = corev1.ConditionFalse
		p.Annotations[HoldAnnotation] = FormatHold(b.now.Add(HoldLease))
		names = append(names, p.Name)
	}
	return names
}

func ack(b *captureBed, names []string, since time.Time) {
	for _, n := range names {
		b.eng.workers[n] = WorkerState{Held: true, Since: since}
	}
}

// Every worker held: the namespace is captured in worker mode. Warm runs
// from the held workers' report (their pods are not ContainersReady while
// held), inbound traffic is not sampled (no worker pulls), the mode is on
// the record, and the holds are cleared once decided.
func TestCaptureWorkerMode(t *testing.T) {
	for _, sh := range shapes {
		t.Run(sh.name, func(t *testing.T) {
			b := newCaptureBed(t, sh, "sr-a")
			names := heldWorkers(b)
			ack(b, names, b.now.Add(-2*time.Minute))
			for _, p := range b.eng.pods {
				b.eng.inbound[p.Name] = [][]Conn{{{Local: p.Status.PodIP + ":80", Remote: "10.9.9.9:1", Inbound: true, BytesReceived: 1}}, {{Local: p.Status.PodIP + ":80", Remote: "10.9.9.9:1", Inbound: true, BytesReceived: 99}}}
			}
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureCaptured || res.HoldMode != HoldModeWorker {
				t.Fatalf("%+v", res)
			}
			if rec := b.eng.records[res.Key]; rec.HoldMode != HoldModeWorker {
				t.Fatalf("record hold mode %q", rec.HoldMode)
			}
			if len(b.eng.sampled) != 0 {
				t.Fatalf("inbound sampled in worker mode: %v", b.eng.sampled)
			}
			if len(b.eng.releasedWorkers) != 1 {
				t.Fatalf("worker holds released %v", b.eng.releasedWorkers)
			}
		})
	}
}

// Warm counts from the latest worker's report, not from its pod's start.
func TestCaptureWorkerModeWarmsFromTheReport(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	names := heldWorkers(b)
	ack(b, names, b.now.Add(-10*time.Second))
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureWait || res.HoldMode != HoldModeWorker || !res.RetryAt.Equal(b.now.Add(50*time.Second)) {
		t.Fatalf("%+v", res)
	}
	if len(b.eng.releasedWorkers) != 0 || len(b.eng.checkpoints) != 0 {
		t.Fatalf("released %v checkpoints %v", b.eng.releasedWorkers, b.eng.checkpoints)
	}
}

// A worker not held yet within WorkerAckWait of its inference being ready
// is waited for; nothing is released meanwhile.
func TestCaptureWaitsForEveryWorker(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	names := heldWorkers(b)
	ack(b, names[:1], b.now.Add(-2*time.Minute))
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureWait || len(b.eng.releasedWorkers) != 0 || len(b.eng.checkpoints) != 0 {
		t.Fatalf("%+v released %v", res, b.eng.releasedWorkers)
	}
	// Acked within the wait: captured in worker mode.
	b.now = b.now.Add(30 * time.Second)
	ack(b, names, b.now.Add(-2*time.Minute))
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured || res.HoldMode != HoldModeWorker {
		t.Fatalf("%+v", res)
	}
}

// The fallback: the worker holds are cleared at once and the namespace is
// captured as rev 9 did, behind the edge hold with the edge-not-held check.
func TestCaptureWorkerFallbacks(t *testing.T) {
	for name, set := range map[string]func(b *captureBed, names []string){
		"no worker held within the ack wait": func(b *captureBed, names []string) {
			ack(b, names[:1], b.now)
			b.cap.Attempt(context.Background(), "sr-a") // first seen
			b.now = b.now.Add(WorkerAckWait)
		},
		"no state file at all": func(b *captureBed, names []string) {
			b.cap.Attempt(context.Background(), "sr-a")
			b.now = b.now.Add(WorkerAckWait + time.Second)
		},
		"a worker Ready while held": func(b *captureBed, names []string) {
			ack(b, names[1:], b.now)
			p := &b.eng.pods[0]
			p.Status.ContainerStatuses[len(p.Status.ContainerStatuses)-1].Ready = true
		},
		"the state unreadable": func(b *captureBed, names []string) { b.eng.workerErr = errors.New("peer agent unreachable") },
		"a worker without the hold": func(b *captureBed, names []string) {
			ack(b, names, b.now)
			delete(b.eng.pods[0].Annotations, HoldAnnotation)
		},
		"a hold past its deadline": func(b *captureBed, names []string) {
			ack(b, names, b.now)
			b.eng.pods[0].Annotations[HoldAnnotation] = FormatHold(b.now.Add(-time.Second))
		},
	} {
		t.Run(name, func(t *testing.T) {
			b := newCaptureBed(t, shapes[0], "sr-a")
			names := heldWorkers(b)
			set(b, names)
			b.eng.releasedWorkers = nil
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.HoldMode != HoldModeEdge || len(b.eng.releasedWorkers) == 0 {
				t.Fatalf("%+v released %v", res, b.eng.releasedWorkers)
			}
			// Held workers are not ContainersReady: the edge path waits
			// for them to start once released.
			if res.Outcome != CaptureWait || len(b.eng.checkpoints) != 0 {
				t.Fatalf("%+v", res)
			}
		})
	}
}

// No worker container in the namespace: the edge path, as before.
func TestCaptureNoWorkersIsEdgeMode(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureCaptured || res.HoldMode != HoldModeEdge || b.eng.records[res.Key].HoldMode != HoldModeEdge {
		t.Fatalf("%+v", res)
	}
	if len(b.eng.sampled) == 0 {
		t.Fatal("the edge path samples inbound traffic")
	}
}

// A Helm function's worker runs in the utils pod (excluded, no GPU): it is
// expected too, and held the same way.
func TestCaptureUtilsWorkerIsExpected(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	utils := newPod("sr-a", "utils", warmSince(t0, false))
	utils.Spec.Containers[0].Name = "utils"
	utils.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i"}}
	warmSince(t0, false)(utils)
	utils.Status.ContainerStatuses[0].Ready = false
	utils.Annotations[HoldAnnotation] = FormatHold(b.now.Add(HoldLease))
	b.eng.pods = append(b.eng.pods, *utils)
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureWait || res.HoldMode != HoldModeWorker {
		t.Fatalf("not waited for: %+v", res)
	}
	ack(b, []string{"utils"}, b.now.Add(-2*time.Minute))
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured || res.HoldMode != HoldModeWorker {
		t.Fatalf("%+v", res)
	}
}

// Every decision clears the holds; waiting and other nodes' plans do not.
func TestCaptureDecisionsReleaseWorkers(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	names := heldWorkers(b)
	ack(b, names, b.now.Add(-2*time.Minute))
	b.eng.preflight = refuse(ReasonTransport, "rdma")
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureRefused || len(b.eng.releasedWorkers) != 1 {
		t.Fatalf("refused: %+v released %v", res, b.eng.releasedWorkers)
	}
	b = newCaptureBed(t, shapes[0], "sr-a")
	heldWorkers(b)
	b.eng.blocks = "a capture exists"
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureSkipped || len(b.eng.releasedWorkers) != 1 {
		t.Fatalf("skipped: %+v released %v", res, b.eng.releasedWorkers)
	}
	b = newCaptureBed(t, shapes[0], "sr-a")
	names = heldWorkers(b)
	ack(b, names, b.now.Add(-2*time.Minute))
	b.eng.ckErr = errors.New("dump failed")
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureFailed || len(b.eng.releasedWorkers) != 1 {
		t.Fatalf("failed: %+v released %v", res, b.eng.releasedWorkers)
	}
	b = newCaptureBed(t, shapes[0], "sr-a")
	heldWorkers(b)
	b.cap.Node = "node-z"
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureNotLeader || len(b.eng.releasedWorkers) != 0 {
		t.Fatalf("not leader: %+v released %v", res, b.eng.releasedWorkers)
	}
	b.eng.nsLabels = map[string]string{}
	b.cap.Node = "node-a"
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureNotApplicable || len(b.eng.releasedWorkers) != 1 {
		t.Fatalf("not applicable: %+v released %v", res, b.eng.releasedWorkers)
	}
}

// helmComingUp is a Helm function's namespace while it comes up: its utils
// pod (the worker, held, owned by a ReplicaSet) admitted before its GPU
// pods, which the engine StatefulSet wants but has not created yet.
func helmComingUp(t *testing.T) *captureBed {
	t.Helper()
	b := newCaptureBed(t, shapes[0], "sr-a")
	utils := newPod("sr-a", "utils-5d8f-x", ownedBy("apps/v1", "ReplicaSet", "utils-5d8f"), warmSince(t0, false), created(b.now.Add(-time.Minute)))
	utils.Spec.Containers[0].Name = "utils"
	utils.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i"}}
	warmSince(t0, false)(utils)
	utils.Status.ContainerStatuses[0].Ready = false
	utils.Annotations[HoldAnnotation] = FormatHold(b.now.Add(HoldLease))
	b.eng.pods = []corev1.Pod{*utils}
	b.scale.ctrls = []Controller{
		{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: "utils-5d8f", UID: "ReplicaSet/utils-5d8f", Replicas: 1},
		{APIVersion: "apps/v1", Kind: "StatefulSet", Name: "worker", UID: "StatefulSet/worker", Replicas: 2},
	}
	return b
}

// Q6: a function namespace with no GPU pod yet is not decided while its
// controllers still want pods that do not exist: its worker stays held.
// Once they exist, the capture goes on as usual.
func TestCaptureWaitsWhileTheNamespaceComesUp(t *testing.T) {
	b := helmComingUp(t)
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureWait || len(b.eng.releasedWorkers) != 0 {
		t.Fatalf("utils only: %+v released %v", res, b.eng.releasedWorkers)
	}
	// One of two GPU pods created: still coming up.
	gpuPods := shapes[0].pods("sr-a", "1")
	b.eng.pods = append(b.eng.pods, gpuPods[0])
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureWait || len(b.eng.releasedWorkers) != 0 {
		t.Fatalf("one GPU pod: %+v released %v", res, b.eng.releasedWorkers)
	}
}

// Every desired pod exists and none has a GPU (a CPU function): not
// applicable, and the worker is released.
func TestCaptureNotApplicableOnceEveryPodExists(t *testing.T) {
	b := helmComingUp(t)
	cpu := newPod("sr-a", "cpu-0", ownedBy("apps/v1", "StatefulSet", "worker"), warmSince(t0, true))
	cpu1 := newPod("sr-a", "cpu-1", ownedBy("apps/v1", "StatefulSet", "worker"), warmSince(t0, true))
	b.eng.pods = append(b.eng.pods, *cpu, *cpu1)
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureNotApplicable || len(b.eng.releasedWorkers) != 1 {
		t.Fatalf("%+v released %v", res, b.eng.releasedWorkers)
	}
}

// At the hold limit a namespace still coming up is decided not
// applicable, and its worker released.
func TestCaptureComingUpDecidedAtTheLimit(t *testing.T) {
	b := helmComingUp(t)
	b.eng.pods[0].CreationTimestamp = metav1.NewTime(b.now.Add(-HoldLimit - time.Second))
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureNotApplicable || len(b.eng.releasedWorkers) != 1 {
		t.Fatalf("%+v released %v", res, b.eng.releasedWorkers)
	}
}

func TestMissingPods(t *testing.T) {
	yes := true
	pods := []corev1.Pod{*newPod("ns", "a-0", ownedBy("apps/v1", "ReplicaSet", "a"))}
	dep := Controller{Kind: "Deployment", Name: "d", UID: "Deployment/d", Replicas: 2}
	rs := Controller{Kind: "ReplicaSet", Name: "a", UID: "ReplicaSet/a", Replicas: 1,
		Owners: []metav1.OwnerReference{{Kind: "Deployment", Name: "d", UID: "Deployment/d", Controller: &yes}}}
	if c, missing := missingPods([]Controller{dep, rs}, pods); missing {
		t.Errorf("%s: a Deployment is counted through its ReplicaSet", c.Name)
	}
	rs.Replicas = 2
	if c, missing := missingPods([]Controller{dep, rs}, pods); !missing || c.Name != "a" {
		t.Errorf("a ReplicaSet short of a pod: %v %v", c.Name, missing)
	}
	idle := Controller{Kind: "StatefulSet", Name: "z", UID: "StatefulSet/z"}
	if _, missing := missingPods([]Controller{idle}, nil); missing {
		t.Error("a controller at zero wants nothing")
	}
}

// A worker can start pulling while the preflight or claim calls are
// blocked. Never use a stale acknowledgement to stop its engine.
func TestCaptureRechecksWorkersBeforeCheckpoint(t *testing.T) {
	for _, drift := range []string{"expired", "serving", "lost-ack", "renewed-ack", "replaced", "late"} {
		t.Run(drift, func(t *testing.T) {
			b := newCaptureBed(t, shapes[0], "sr-a")
			names := heldWorkers(b)
			ack(b, names, b.now.Add(-2*time.Minute))
			b.eng.onRead = func(n int, pods []corev1.Pod) {
				if n != 2 && drift != "late" || n != 3 && drift == "late" {
					return
				}
				for i := range pods {
					p := &pods[i]
					if p.Name != names[0] {
						continue
					}
					switch drift {
					case "expired", "late":
						b.now = b.now.Add(HoldLease + time.Second)
					case "serving":
						p.Status.ContainerStatuses[len(p.Status.ContainerStatuses)-1].Ready = true
						p.Status.Conditions[0].Status = corev1.ConditionTrue
						b.eng.serving = p.Name
						b.eng.inbound[p.Name] = [][]Conn{{{Inbound: true, BytesReceived: 1}}}
					case "lost-ack":
						b.eng.workers[p.Name] = WorkerState{}
					case "renewed-ack":
						ack(b, names[:1], b.now)
					case "replaced":
						p.UID += "-other"
					}
					b.eng.pods[i] = *p.DeepCopy()
				}
			}
			res := b.cap.Attempt(t.Context(), "sr-a")
			if len(b.eng.checkpoints) != 0 || res.Outcome == CaptureCaptured {
				t.Fatalf("stale worker hold allowed a checkpoint: %+v", res)
			}
			if drift != "replaced" && (len(b.eng.releasedWorkers) != 1 || b.eng.marks != b.eng.unmarks) {
				t.Fatalf("holds left behind: %+v", res)
			}
		})
	}
}
