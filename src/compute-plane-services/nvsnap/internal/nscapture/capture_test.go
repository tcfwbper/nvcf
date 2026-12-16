// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"strconv"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// Every shape is captured by the same steps: one checkpoint per member,
// a record being verified in its namespace, the session opened before
// the members are deleted, and the namespace marked only during the
// attempt.
func TestCaptureEveryShape(t *testing.T) {
	for _, sh := range shapes {
		t.Run(sh.name, func(t *testing.T) {
			b := newCaptureBed(t, sh, "sr-a")
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureCaptured {
				t.Fatalf("%+v", res)
			}
			rec := b.eng.records[res.Key]
			if rec.State != StateVerifying || rec.SourceNamespace != "sr-a" || len(rec.Checkpoints) != sh.members {
				t.Fatalf("record %+v", rec)
			}
			if rec.Edge != "edge-unknown" {
				t.Fatalf("no edge Services: %q", rec.Edge)
			}
			if len(b.eng.checkpoints) != 1 || len(b.eng.deleted) != sh.members {
				t.Fatalf("checkpoints %v deleted %v", b.eng.checkpoints, b.eng.deleted)
			}
			if len(b.eng.resets) != 1 || b.eng.resets[0] != "sr-a" {
				t.Fatalf("session resets %v", b.eng.resets)
			}
			if s, _ := b.sessions.Get(context.Background(), "sr-a"); s == nil || s.State != SessionPending || s.Record != res.Key {
				t.Fatalf("session %+v", s)
			}
			// The members' addresses are kept; everything else is closed.
			keep := map[string]bool{}
			for _, a := range b.eng.keepPeers[0] {
				keep[a] = true
			}
			for _, p := range sh.pods("sr-a", "1") {
				if !keep[p.Status.PodIP] {
					t.Fatalf("member %s (%s) not kept: %v", p.Name, p.Status.PodIP, b.eng.keepPeers[0])
				}
			}
		})
	}
}

func TestCaptureOnlyOnTheLeadersNode(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.cap.Node = "node-b"
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureNotLeader || len(b.eng.checkpoints) != 0 {
		t.Fatalf("%+v", res)
	}
}

func TestCaptureNotAFunctionNamespace(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.nsLabels = map[string]string{}
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureNotApplicable {
		t.Fatalf("%+v", res)
	}
}

func TestCaptureWaitsUntilWarm(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.now = t0.Add(5*time.Minute + 30*time.Second) // ready 30s ago
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureWait || res.RetryAt.IsZero() || len(b.eng.checkpoints) != 0 || len(b.eng.released) != 0 {
		t.Fatalf("%+v released %v", res, b.eng.released)
	}
}

func TestCaptureNoControllerIsRefusedForGood(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.pods[0].OwnerReferences = nil
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNoController {
		t.Fatalf("%+v", res)
	}
	if len(b.eng.refusals) != 1 || len(b.eng.released) != 1 || len(b.eng.checkpoints) != 0 {
		t.Fatalf("refusals %v released %v", b.eng.refusals, b.eng.released)
	}
}

// Traffic reaching the edge from outside the namespace aborts before
// anything stops: the routing gate did not keep it out.
func TestCaptureEdgeInboundAborts(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	edge := b.eng.pods[0].Name
	b.eng.inbound[edge] = [][]Conn{
		{{Local: "10.0.0.2:8000", Remote: "10.9.9.9:5555", Inbound: true, BytesReceived: 100}},
		{{Local: "10.0.0.2:8000", Remote: "10.9.9.9:5555", Inbound: true, BytesReceived: 400}},
	}
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonEdgeNotHeld || !strings.Contains(res.Detail, "10.9.9.9") {
		t.Fatalf("%+v", res)
	}
	if len(b.eng.checkpoints) != 0 || len(b.eng.deleted) != 0 || len(b.eng.released) != 1 {
		t.Fatalf("checkpoints %v deleted %v released %v", b.eng.checkpoints, b.eng.deleted, b.eng.released)
	}
	if len(b.eng.refusals) != 0 {
		t.Fatal("edge-not-held is transient: not recorded for the configuration")
	}
}

// Traffic between members is the namespace's own.
func TestCaptureMemberTrafficIsNotEdgeTraffic(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	peer := b.eng.pods[1].Status.PodIP
	b.eng.inbound[b.eng.pods[0].Name] = [][]Conn{
		{{Local: "10.0.0.2:8000", Remote: peer + ":5555", Inbound: true, BytesReceived: 100}},
		{{Local: "10.0.0.2:8000", Remote: peer + ":5555", Inbound: true, BytesReceived: 900}},
	}
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureCaptured {
		t.Fatalf("%+v", res)
	}
}

// A member restarted during the attempt is another namespace: abort and
// let the edge serve.
func TestCaptureMemberRestartMidAttemptAborts(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.onRead = func(n int, pods []corev1.Pod) {
		if n >= 2 {
			pods[1].Status.ContainerStatuses[0].RestartCount = 1
		}
	}
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonMemberChanged {
		t.Fatalf("%+v", res)
	}
	if len(b.eng.checkpoints) != 0 || len(b.eng.released) != 1 || len(b.eng.deleted) != 0 {
		t.Fatalf("checkpoints %v released %v deleted %v", b.eng.checkpoints, b.eng.released, b.eng.deleted)
	}
}

func TestCaptureScaleMismatchAborts(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.scale.replicas["worker"] = 3 // a pod not yet created
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonMemberChanged || len(b.eng.checkpoints) != 0 {
		t.Fatalf("%+v", res)
	}
}

func TestCaptureUnknownControllerKindHasNoScale(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	delete(b.cap.Config.ScaleResources, "apps/StatefulSet")
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonNoScale || len(b.eng.refusals) != 1 {
		t.Fatalf("%+v", res)
	}
}

// recreate puts back the shape's pods as their controllers recreate them
// after nvsnap deleted them at at: etcd (a Deployment's pod would be the
// same) at once and Ready 5s later; the StatefulSet's workers only once
// their old pods have terminated, 15s on, after etcd became Ready.
func recreate(b *captureBed, sh shape, ns string, at time.Time) {
	pods := onNode(sh.pods(ns, "1"), "node-a")
	for i := range pods {
		p := &pods[i]
		p.UID = p.UID + "-2"
		if p.Name == "etcd-0" {
			created(at.Add(time.Second))(p)
			warmSince(at.Add(5*time.Second), true)(p)
			continue
		}
		created(at.Add(15 * time.Second))(p)
		warmSince(at.Add(3*time.Minute), true)(p)
	}
	b.eng.mu.Lock()
	b.eng.pods = pods
	b.eng.mu.Unlock()
}

// A test cluster, an SGLang disaggregated instance: its StatefulSet members, deleted
// by nvsnap, came back seconds after its etcd and NATS were Ready. Members
// recreated late are no ordered start, whoever deleted their predecessors:
// the next capture is offered for restore.
func TestCaptureAfterOwnDeletionIsNoOrderedStart(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureCaptured || b.eng.records[res.Key].State != StateVerifying {
		t.Fatalf("first capture %+v", res)
	}
	deletedAt := b.now
	recreate(b, shapes[0], "sr-a", deletedAt)
	b.now = deletedAt.Add(time.Hour)
	res = b.cap.Attempt(context.Background(), "sr-a")
	rec := b.eng.records[res.Key]
	if res.Outcome != CaptureCaptured || rec.State != StateVerifying {
		t.Fatalf("second capture %+v record %+v", res, rec)
	}
	if len(b.eng.resets) != 2 {
		t.Fatalf("resets %v", b.eng.resets)
	}

	// The same pod set with no deletion by nvsnap before it (an operator
	// or an eviction replaced the pods) is no ordered start either.
	n := newCaptureBed(t, shapes[0], "sr-a")
	recreate(n, shapes[0], "sr-a", t0)
	n.now = t0.Add(time.Hour)
	res = n.cap.Attempt(context.Background(), "sr-a")
	if rec = n.eng.records[res.Key]; res.Outcome != CaptureCaptured || rec.State != StateVerifying {
		t.Fatalf("no deletion: %+v record %+v", res, rec)
	}
}

func TestCaptureFailedCheckpoint(t *testing.T) {
	t.Run("before the stop", func(t *testing.T) {
		b := newCaptureBed(t, shapes[0], "sr-a")
		b.eng.ckErr = errors.New("vote: member 1 refused")
		res := b.cap.Attempt(context.Background(), "sr-a")
		if res.Outcome != CaptureFailed || len(b.eng.deleted) != 0 || len(b.eng.released) != 1 || b.eng.records[res.Key].State != StateFailed {
			t.Fatalf("%+v deleted %v released %v", res, b.eng.deleted, b.eng.released)
		}
	})
	t.Run("after the stop", func(t *testing.T) {
		b := newCaptureBed(t, shapes[0], "sr-a")
		b.eng.ckErr, b.eng.ckStopped = errors.New("dump of member 2 failed"), true
		res := b.cap.Attempt(context.Background(), "sr-a")
		if res.Outcome != CaptureFailed || len(b.eng.deleted) != 3 || len(b.eng.released) != 0 || len(b.eng.resets) != 0 {
			t.Fatalf("%+v deleted %v released %v", res, b.eng.deleted, b.eng.released)
		}
	})
}

func TestCaptureSkippedWhenTheRecordBlocks(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.blocks = "a capture exists"
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureSkipped || len(b.eng.released) != 1 || len(b.eng.checkpoints) != 0 {
		t.Fatalf("%+v", res)
	}
	// Another capture holding the record past the bound (TransientWait
	// after warm): refused and released (TestCaptureWaitsOutABusyRecord).
	b = newCaptureBed(t, shapes[0], "sr-a")
	b.eng.notClaimed = true
	res = b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonRecordBusy || len(b.eng.checkpoints) != 0 || len(b.eng.released) != 1 {
		t.Fatalf("%+v", res)
	}
	if b.eng.marks != 1 || b.eng.unmarks != 1 {
		t.Fatalf("the edge's capturing mark: marks %d unmarks %d", b.eng.marks, b.eng.unmarks)
	}
}

func TestCapturePreflightRefusals(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.preflight = refuse(ReasonTransport, "process 7 holds RDMA devices")
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || len(b.eng.refusals) != 1 || len(b.eng.checkpoints) != 0 {
		t.Fatalf("%+v", res)
	}
	b = newCaptureBed(t, shapes[0], "sr-a")
	b.eng.preflight = refuse(ReasonPreflight, "an agent is not settled")
	if res := b.cap.Attempt(context.Background(), "sr-a"); res.Outcome != CaptureRefused || len(b.eng.refusals) != 0 {
		t.Fatalf("%+v refusals %v", res, b.eng.refusals)
	}
}

// A member that names its namespace (a leader address a decode worker
// looks up again after a restore) binds the capture to that namespace:
// Service aliases rewrite addresses, not names, and the old name does not
// resolve in another namespace. Names without the namespace go through
// the new pod's search path and are not bound. Only the restored container
// counts (a sidecar or init container starts again from the new
// namespace's spec), and RestoreNeutral env never does: a Dynamo/Grove
// worker carries its namespace in GROVE_HEADLESS_SERVICE and
// DYN_PARENT_DGD_K8S_NAMESPACE, and binding on them kept every such
// capture from restoring into the function's next deployment. A pod of a
// multi-pod Grove scaling group whose host names were not captured still
// binds: its peers reach it by name, which a restore elsewhere could not
// point at its new pod (TestCaptureDecidesEachMemberForAnotherNamespace
// has it restore with them).
func TestCaptureNamingItsNamespaceRestoresOnlyThere(t *testing.T) {
	always := corev1.ContainerRestartPolicyAlways
	for _, tc := range []struct {
		name  string
		set   func(c *corev1.Container)
		pod   func(p *corev1.Pod)
		bound bool
	}{
		{name: "Grove headless service", set: func(c *corev1.Container) {
			c.Env = append(c.Env, corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-pd-0.sr-a.svc.cluster.local"})
		}},
		{name: "Grove headless service of a multi-pod scaling group", set: func(c *corev1.Container) {
			c.Env = append(c.Env, corev1.EnvVar{Name: "GROVE_HEADLESS_SERVICE", Value: "dsv-pd-0.sr-a.svc.cluster.local"},
				corev1.EnvVar{Name: GroveScalingGroupSizeEnv, Value: "4"})
		}, bound: true},
		{name: "Dynamo parent namespace", set: func(c *corev1.Container) {
			c.Env = append(c.Env, corev1.EnvVar{Name: "DYN_PARENT_DGD_K8S_NAMESPACE", Value: "sr-a"})
		}},
		{name: "native sidecar names it", pod: func(p *corev1.Pod) {
			p.Spec.InitContainers = append(p.Spec.InitContainers, corev1.Container{Name: "runtime", RestartPolicy: &always,
				Env: []corev1.EnvVar{{Name: "DYN_NAMESPACE", Value: "sr-a-dsv-pd"}}})
		}},
		{name: "init container args name it", pod: func(p *corev1.Pod) {
			p.Spec.InitContainers = append(p.Spec.InitContainers, corev1.Container{Name: "wait", Command: []string{"sh", "-c", "wait-for etcd.sr-a.svc"}})
		}},
		{name: "restored container's DYN_NAMESPACE", set: func(c *corev1.Container) {
			c.Env = append(c.Env, corev1.EnvVar{Name: "DYN_NAMESPACE", Value: "sr-a-dsv-pd"})
		}, bound: true},
		{name: "env FQDN", set: func(c *corev1.Container) {
			c.Env = append(c.Env, corev1.EnvVar{Name: "LEADER_ADDR", Value: "worker-0.worker.sr-a.svc.cluster.local"})
		}, bound: true},
		{name: "args FQDN", set: func(c *corev1.Container) { c.Args = append(c.Args, "--leader=worker-0.worker.sr-a:29500") }, bound: true},
		{name: "short name", set: func(c *corev1.Container) {
			c.Env = append(c.Env, corev1.EnvVar{Name: "LEADER_ADDR", Value: "worker-0.worker"})
		}},
		// CRIU restores the env the downward API filled: the old
		// namespace. A GPU member whose registration is not kept for a
		// restore elsewhere binds (TestCaptureDecidesEachMemberForAnotherNamespace).
		{name: "downward API", set: func(c *corev1.Container) {
			c.Env = append(c.Env, corev1.EnvVar{Name: "NS", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.namespace"}}})
		}, bound: true},
		{name: "namespace as part of a word", set: func(c *corev1.Container) {
			c.Env = append(c.Env, corev1.EnvVar{Name: "X", Value: "usr-ab"})
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newCaptureBed(t, shapes[0], "sr-a")
			for i := range b.eng.pods {
				if tc.set != nil {
					tc.set(&b.eng.pods[i].Spec.Containers[0])
				}
				if tc.pod != nil {
					tc.pod(&b.eng.pods[i])
				}
				b.eng.pods[i].Annotations[FingerprintAnnotation] = Fingerprint(&b.eng.pods[i].Spec, b.eng.pods[i].Namespace)
			}
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureCaptured {
				t.Fatalf("%+v", res)
			}
			rec := b.eng.records[res.Key]
			if (rec.BoundNamespace == "sr-a") != tc.bound {
				t.Fatalf("bound %q, want bound %v", rec.BoundNamespace, tc.bound)
			}
			// Verified, the capture restores into its own namespace, and
			// elsewhere only when it is not bound.
			rec.State, rec.SourceNamespace = StateComplete, ""
			d := map[string]string{}
			rec.Encode(d)
			back, _, err := DecodeRecord(rec.Key, d)
			if err != nil || back.BoundNamespace != rec.BoundNamespace || back.BoundBy != rec.BoundBy || (tc.bound && rec.BoundBy == "") {
				t.Fatalf("round trip %+v %v", back, err)
			}
			if ok, why := back.Restorable("sr-a"); !ok {
				t.Fatalf("own namespace: %s", why)
			}
			if ok, why := back.Restorable("sr-b"); ok == tc.bound {
				t.Fatalf("another namespace: restorable %v (%s)", ok, why)
			}
		})
	}
}

func TestNamespaceDependenceOfTheRestoredContainerOnly(t *testing.T) {
	p := newPod("sr-a", "x")
	p.Spec.InitContainers = []corev1.Container{{Name: "init", Command: []string{"sh", "-c", "wait-for etcd.sr-a.svc"}}}
	if got := NamespaceDependence(p, "sr-a", "init", nil).Why; got != "init: args" {
		t.Fatalf("%q", got)
	}
	// Another container's names do not count.
	if got := NamespaceDependence(p, "sr-a", p.Spec.Containers[0].Name, nil).Why; got != "" {
		t.Fatalf("restored container names nothing: %q", got)
	}
	if got := NamespaceDependence(p, "", "init", nil).Why; got != "" {
		t.Fatalf("no namespace: %q", got)
	}
}

// A second role scaled up from zero whose pods do not exist yet is part of
// the namespace the capture would claim: before the attempt, the namespace
// is still coming up and waited for; scaled during the attempt (the warmup
// window), the attempt is refused.
func TestCaptureControllerWithoutPodsAborts(t *testing.T) {
	prefill := Controller{APIVersion: "apps/v1", Kind: "StatefulSet", Name: "prefill", UID: "StatefulSet/prefill"}
	t.Run("before the attempt", func(t *testing.T) {
		b := newCaptureBed(t, shapes[0], "sr-a")
		prefill := prefill
		prefill.Replicas = 1
		b.scale.ctrls = []Controller{prefill}
		// Its pods not created yet: the namespace is still coming up, and
		// waited for rather than refused.
		res := b.cap.Attempt(context.Background(), "sr-a")
		if res.Outcome != CaptureWait || len(b.eng.checkpoints) != 0 || len(b.eng.releasedWorkers) != 0 {
			t.Fatalf("%+v", res)
		}
	})
	t.Run("during the attempt", func(t *testing.T) {
		b := newCaptureBed(t, shapes[0], "sr-a")
		b.scale.ctrls = []Controller{prefill}
		b.eng.onRead = func(n int, _ []corev1.Pod) {
			if n >= 2 {
				b.scale.mu.Lock()
				b.scale.ctrls[0].Replicas = 1
				b.scale.mu.Unlock()
			}
		}
		res := b.cap.Attempt(context.Background(), "sr-a")
		if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonMemberChanged || len(b.eng.checkpoints) != 0 {
			t.Fatalf("%+v", res)
		}
	})
	t.Run("a member's controller scaled during the attempt", func(t *testing.T) {
		b := newCaptureBed(t, shapes[0], "sr-a")
		b.eng.onRead = func(n int, _ []corev1.Pod) {
			if n >= 2 {
				b.scale.mu.Lock()
				b.scale.replicas["worker"] = 3
				b.scale.mu.Unlock()
			}
		}
		res := b.cap.Attempt(context.Background(), "sr-a")
		if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonMemberChanged || len(b.eng.checkpoints) != 0 {
			t.Fatalf("%+v", res)
		}
	})
}

// A controller that runs its pods through another one (a Deployment
// through its ReplicaSet) rescaled during the attempt aborts it before its
// ReplicaSet follows.
func TestCaptureOwningControllerRescaledAborts(t *testing.T) {
	b := newCaptureBed(t, shapes[2], "sr-a")
	rs := metav1.GetControllerOf(&b.eng.pods[0])
	yes := true
	b.scale.ctrls = []Controller{
		{APIVersion: "apps/v1", Kind: "Deployment", Name: "frontend", UID: "Deployment/frontend", Replicas: 2},
		{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: rs.Name, UID: rs.UID, Replicas: 2,
			Owners: []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "Deployment", Name: "frontend", UID: "Deployment/frontend", Controller: &yes}}},
	}
	b.eng.onRead = func(n int, _ []corev1.Pod) {
		if n >= 2 {
			b.scale.mu.Lock()
			b.scale.ctrls[0].Replicas = 3
			b.scale.mu.Unlock()
		}
	}
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureRefused || res.Refusal.Reason != ReasonMemberChanged || len(b.eng.checkpoints) != 0 {
		t.Fatalf("%+v", res)
	}
}

// Controllers with nothing to run, or that run pods through another
// controller (a Deployment through its ReplicaSet), or that own only
// excluded pods, do not stop a capture.
func TestCaptureAccountedControllersDoNotAbort(t *testing.T) {
	b := newCaptureBed(t, shapes[2], "sr-a")
	rs := metav1.GetControllerOf(&b.eng.pods[0])
	yes := true
	b.scale.ctrls = []Controller{
		{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: "frontend-old", UID: "ReplicaSet/frontend-old"},
		{APIVersion: "apps/v1", Kind: "Deployment", Name: "frontend", UID: "Deployment/frontend", Replicas: 2},
		{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: rs.Name, UID: rs.UID, Replicas: 2,
			Owners: []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "Deployment", Name: "frontend", UID: "Deployment/frontend", Controller: &yes}}},
		{APIVersion: "apps/v1", Kind: "StatefulSet", Name: "smb", UID: "StatefulSet/smb", Replicas: 1},
	}
	smb := newPod("sr-a", "nvcf-smb-server", ownedBy("apps/v1", "StatefulSet", "smb"), warmSince(t0, true))
	b.eng.pods = append(b.eng.pods, *smb)
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureCaptured {
		t.Fatalf("%+v", res)
	}
}

func TestUnaccountedController(t *testing.T) {
	yes := true
	pods := []corev1.Pod{*newPod("ns", "a-0", ownedBy("apps/v1", "ReplicaSet", "a"))}
	done := newPod("ns", "b-0", ownedBy("apps/v1", "StatefulSet", "b"))
	done.Status.Phase = corev1.PodSucceeded
	pods = append(pods, *done)
	dep := Controller{Kind: "Deployment", Name: "d", UID: "Deployment/d", Replicas: 1}
	rs := Controller{Kind: "ReplicaSet", Name: "a", UID: "ReplicaSet/a", Replicas: 1,
		Owners: []metav1.OwnerReference{{Kind: "Deployment", Name: "d", UID: "Deployment/d", Controller: &yes}}}
	if c, bad := unaccountedController([]Controller{dep, rs}, pods); bad {
		t.Errorf("%s is accounted for through its ReplicaSet", c.Name)
	}
	b := Controller{Kind: "StatefulSet", Name: "b", UID: "StatefulSet/b", Replicas: 1}
	if c, bad := unaccountedController([]Controller{dep, rs, b}, pods); !bad || c.Name != "b" {
		t.Errorf("a controller whose only pod finished wants a pod nobody runs: got %v %v", c.Name, bad)
	}
	b.Replicas = 0
	if _, bad := unaccountedController([]Controller{b}, pods); bad {
		t.Error("a controller at zero needs no pod")
	}
}

// ruleEngine is the fake engine told of every refusal before the claim
// (RuleRecaptureRefusals), as the agent's is.
type ruleEngine struct {
	*fakeEngine
	refused    []*Refusal
	admissions []NamespaceAdmission
}

func (e *ruleEngine) RefusedBeforeClaim(_ context.Context, _ string, a NamespaceAdmission, r *Refusal) error {
	e.refused = append(e.refused, r)
	e.admissions = append(e.admissions, a)
	return nil
}

// Every refusal before the claim, structural or transient, reaches the
// engine that spends a due rule recapture, with the rule admission held
// the namespace for (HeldForRuleAnnotation on a live pod): none for a
// namespace serving without a hold or held with no stamp (for the
// capture the record is of), the stamp's rule otherwise.
func TestCaptureRefusalsReachTheRuleRecapture(t *testing.T) {
	stamp := func(rule string) func(b *captureBed) {
		return func(b *captureBed) {
			gateAll(b)
			b.eng.pods[0].Annotations[HeldForRuleAnnotation] = rule
		}
	}
	for _, tc := range []struct {
		name string
		r    *Refusal
		set  func(b *captureBed)
		rule string
	}{
		{"structural, serving unheld", refuse(ReasonTransport, "process 7 holds RDMA devices"), func(*captureBed) {}, ""},
		{"transient, serving unheld", refuse(ReasonPreflight, "an agent is not settled"), func(*captureBed) {}, ""},
		{"transient, held for the original capture", refuse(ReasonPreflight, "an agent is not settled"), gateAll, ""},
		{"transient, held for this rule", refuse(ReasonPreflight, "an agent is not settled"), stamp(RecordRule), RecordRule},
		{"transient, held for an older rule", refuse(ReasonPreflight, "an agent is not settled"), stamp("namespace"), "namespace"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newCaptureBed(t, shapes[0], "sr-a")
			tc.set(b)
			eng := &ruleEngine{fakeEngine: b.eng}
			b.cap.Engine = eng
			b.eng.preflight = tc.r
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureRefused || len(eng.refused) != 1 || eng.refused[0] != tc.r {
				t.Fatalf("%+v told %v", res, eng.refused)
			}
			a := eng.admissions[0]
			if a.Namespace != "sr-a" || a.HeldForRule != tc.rule || (a.Pod != nil) != (tc.rule != "") {
				t.Fatalf("admission %+v, want held for %q", a, tc.rule)
			}
		})
	}
	// A pod stamped for this rule wins over one stamped for an older one.
	pods := []corev1.Pod{*newPod("sr-a", "a"), *newPod("sr-a", "b"), *newPod("sr-a", "c")}
	pods[0].Annotations[HeldForRuleAnnotation] = "namespace"
	pods[1].Annotations[HeldForRuleAnnotation] = RecordRule
	if a := AdmissionOf("sr-a", pods); a.HeldForRule != RecordRule || a.Pod.Name != "b" {
		t.Fatalf("%+v", a)
	}
}

// Only a namespace admission held for a due rule recapture (stamped with
// the current RecordRule) counts toward spending it: never one serving
// without a hold, one held for the capture the record is of (no stamp),
// one stamped for an older rule, or an agents-unsettled or record-busy
// refusal. A held namespace counts once, however often it is refused; a
// structural refusal of one spends it at once, and
// MaxRuleRecaptureRefusals held namespaces spend it. A list of an earlier
// rule starts over; a record not due is left as it is.
func TestSpendRuleRecapture(t *testing.T) {
	due := func(extra ...string) map[string]string {
		d := map[string]string{SchemaVersionKey: SchemaVersion, "state": StateComplete, "namespace": "sr-a", "size": "1",
			"slot.0": "apps/StatefulSet/w/01b2b0956e538ebe/0"}
		for i := 0; i+1 < len(extra); i += 2 {
			d[extra[i]] = extra[i+1]
		}
		return d
	}
	held := func(ns string) NamespaceAdmission { return NamespaceAdmission{Namespace: ns, HeldForRule: RecordRule} }
	structural, transient := refuse(ReasonTransport, "rdma"), refuse(ReasonPreflight, "not settled")
	edgeServes := refuse(ReasonEdgeNotHeld, "edge pod e already serves")

	// Serving unheld, held for the original capture (no stamp), or held
	// for an older rule: never counted, however many and however often.
	d := due()
	for _, rule := range []string{"", "namespace", "namespace+n0"} {
		for i := 0; i < 2*MaxRuleRecaptureRefusals; i++ {
			for _, r := range []*Refusal{edgeServes, refuse(ReasonNotWarm, "member m restarted"), transient, structural} {
				if SpendRuleRecapture(d, NamespaceAdmission{Namespace: "sr-s" + strconv.Itoa(i), HeldForRule: rule}, r) {
					t.Fatalf("a namespace held for %q changed the record: %v", rule, d)
				}
			}
		}
	}
	// Nor an agents-unsettled or record-busy refusal.
	for i, r := range []*Refusal{refuse(ReasonAgentsUnsettled, "rollout"), refuse(ReasonRecordBusy, "claimed")} {
		for j := 0; j < MaxRuleRecaptureRefusals; j++ {
			if SpendRuleRecapture(d, held("sr-u"+strconv.Itoa(i)+strconv.Itoa(j)), r) {
				t.Fatalf("%s counted: %v", r.Reason, d)
			}
		}
	}
	if !RuleRecaptureDue(d) || len(d) != len(due()) {
		t.Fatalf("uncounted refusals changed the record: %v", d)
	}

	// One held namespace refused again and again counts once.
	d = due()
	for i := 0; i < MaxRuleRecaptureRefusals+1; i++ {
		SpendRuleRecapture(d, held("sr-h"), transient)
	}
	if !RuleRecaptureDue(d) || d[RuleRecaptureRefusalsKey] != RecordRule+"=sr-h" || !strings.Contains(d[RuleRecaptureRefusedKey], "sr-h: preflight") {
		t.Fatalf("one held namespace refused %d times: %v", MaxRuleRecaptureRefusals+1, d)
	}
	// MaxRuleRecaptureRefusals distinct held namespaces spend it, unheld
	// refusals between them changing nothing.
	for i := 1; i < MaxRuleRecaptureRefusals; i++ {
		if !RuleRecaptureDue(d) {
			t.Fatalf("spent after %d namespaces: %v", i, d)
		}
		SpendRuleRecapture(d, NamespaceAdmission{Namespace: "sr-s" + strconv.Itoa(i)}, edgeServes)
		if !SpendRuleRecapture(d, held("sr-h"+strconv.Itoa(i)), transient) {
			t.Fatalf("held namespace %d not counted: %v", i, d)
		}
	}
	if RuleRecaptureDue(d) {
		t.Fatalf("%d held namespaces did not spend it: %v", MaxRuleRecaptureRefusals, d)
	}

	// A structural refusal of a held namespace spends it at once.
	d = due()
	if !SpendRuleRecapture(d, held("sr-h"), structural) || RuleRecaptureDue(d) || !strings.Contains(d[RuleRecaptureRefusedKey], "rdma") {
		t.Fatalf("structural: %v", d)
	}

	// An earlier rule's list starts over.
	d = due(RuleRecaptureRefusalsKey, "namespace=sr-1,sr-2,sr-3")
	SpendRuleRecapture(d, held("sr-h"), transient)
	if !RuleRecaptureDue(d) || d[RuleRecaptureRefusalsKey] != RecordRule+"=sr-h" {
		t.Fatalf("an earlier rule's list spent this rule's recapture: %v", d)
	}

	d = due(RuleRecaptureKey, RecordRule)
	if SpendRuleRecapture(d, held("sr-h"), structural) {
		t.Fatalf("a record not due changed: %v", d)
	}
}
