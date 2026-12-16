// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"testing"
	"time"

	admissionv1 "k8s.io/api/admission/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
)

var nsFnLabels = map[string]string{"function-version-id": "fv-1"}

// nsShape is the pods one controller shape submits in a namespace, for a
// deploy (salt: what differs between deploys, random suffixes and
// template hashes). Pods made from a generateName have no name yet.
type nsShape struct {
	name string
	pods func(ns, salt string) []*corev1.Pod
}

func nsPod(ns, name, generateName string, owner metav1.OwnerReference, gpus int64, labels map[string]string) *corev1.Pod {
	yes := true
	owner.Controller = &yes
	owner.UID = types.UID(owner.Kind + "/" + owner.Name)
	p := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: name, GenerateName: generateName, Labels: labels,
			OwnerReferences: []metav1.OwnerReference{owner}},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "registry.example/engine:1.0", Command: []string{"serve"}}}},
	}
	if gpus > 0 {
		p.Spec.Containers[0].Resources.Limits = corev1.ResourceList{"nvidia.com/gpu": *resource.NewQuantity(gpus, resource.DecimalSI)}
	}
	return p
}

var nsShapes = []nsShape{
	{"StatefulSet", func(ns, salt string) []*corev1.Pod {
		w := func(i int) *corev1.Pod {
			return nsPod(ns, fmt.Sprintf("worker-%d", i), "", metav1.OwnerReference{APIVersion: "apps/v1", Kind: "StatefulSet", Name: "worker"}, 8,
				map[string]string{"app": "worker", "apps.kubernetes.io/pod-index": strconv.Itoa(i), "controller-revision-hash": "worker-" + salt})
		}
		etcd := nsPod(ns, "etcd-0", "", metav1.OwnerReference{APIVersion: "apps/v1", Kind: "StatefulSet", Name: "etcd"}, 0,
			map[string]string{"app": "etcd", "apps.kubernetes.io/pod-index": "0"})
		return []*corev1.Pod{w(0), w(1), etcd}
	}},
	{"Grove", func(ns, salt string) []*corev1.Pod {
		p := func(clique string, idx int, g int64) *corev1.Pod {
			return nsPod(ns, "", "dsv-0-"+clique+"-", metav1.OwnerReference{APIVersion: "grove.io/v1alpha1", Kind: "PodClique", Name: "dsv-0-" + clique}, g,
				map[string]string{"app": clique, "grove.io/podclique-pod-index": strconv.Itoa(idx)})
		}
		return []*corev1.Pod{p("frontend", 0, 0), p("prefill", 0, 4), p("decode", 0, 8), p("decode", 1, 8)}
	}},
	{"Deployment", func(ns, salt string) []*corev1.Pod {
		rs := func(name string, g int64, app string) *corev1.Pod {
			return nsPod(ns, "", name+"-5d8f"+salt+"-", metav1.OwnerReference{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: name + "-5d8f" + salt}, g,
				map[string]string{"app": app, "pod-template-hash": "5d8f" + salt})
		}
		return []*corev1.Pod{rs("frontend", 0, "frontend"), rs("frontend", 0, "frontend"), rs("engine", 8, "engine")}
	}},
}

type nsScale map[string]int32

func (s nsScale) Replicas(_ context.Context, _, _, res, name string) (int32, error) {
	n, ok := s[name]
	if !ok {
		return 0, apierrors.NewNotFound(schema.GroupResource{Resource: res}, name)
	}
	return n, nil
}

// Controllers: the shapes' controllers all own a pod.
func (s nsScale) Controllers(context.Context, string, string, string) ([]nscapture.Controller, error) {
	return nil, nil
}

// nsBed is a Mutator with namespace capture over an in-memory cluster:
// the namespace's live pods and Services, and v2 records by namespace.
type nsBed struct {
	mu      sync.Mutex
	m       *Mutator
	labels  map[string]map[string]string
	labErr  error
	records map[string]nscapture.Record
	live    map[string][]corev1.Pod
	svcs    map[string][]corev1.Service
	scale   nsScale
	blocked string
	// heldFor is the rule a namespace without a record is held for
	// (nscapture.Record.HeldForRule): its record is due its rule
	// recapture.
	heldFor string
}

func newNSBed(t *testing.T) *nsBed {
	t.Helper()
	b := &nsBed{labels: map[string]map[string]string{}, records: map[string]nscapture.Record{}, live: map[string][]corev1.Pod{},
		svcs: map[string][]corev1.Service{}, scale: nsScale{}}
	cfg := nscapture.DefaultConfig()
	cfg.EdgeServiceSelector = "nvsnap.io/edge=true"
	b.m = &Mutator{Backend: newBackend(t), Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610},
		CheckpointHostRoot: "/var/lib/containerd/nvsnap-checkpoints",
		CRIURestoreBlocked: func(_ context.Context, id string) bool { return id != "" && id == b.blocked },
		NamespaceCapture: &NamespaceCaptureAdmission{Config: cfg,
			NamespaceLabels: func(_ context.Context, ns string) (map[string]string, error) {
				b.mu.Lock()
				defer b.mu.Unlock()
				return b.labels[ns], b.labErr
			},
			Record: func(_ context.Context, ns string, l map[string]string) (nscapture.Record, bool, error) {
				b.mu.Lock()
				defer b.mu.Unlock()
				scope, _ := cfg.Scope(l)
				for _, r := range b.records {
					if r.Scope == scope {
						return r, true, nil
					}
				}
				return nscapture.Record{HeldForRule: b.heldFor}, false, nil
			},
			Sessions: &nscapture.Sessions{Client: fake.NewSimpleClientset(), Namespace: "nvsnap-system", Config: cfg, Scale: b.scale},
			Pods: func(_ context.Context, ns string) ([]corev1.Pod, error) {
				b.mu.Lock()
				defer b.mu.Unlock()
				return append([]corev1.Pod(nil), b.live[ns]...), nil
			},
			Services: func(_ context.Context, ns string) ([]corev1.Service, error) {
				b.mu.Lock()
				defer b.mu.Unlock()
				return b.svcs[ns], nil
			},
		}}
	return b
}

// admit runs pod through Mutate and adds the admitted pod to its
// namespace's live pods (named, as the API server names it).
func (b *nsBed) admit(t *testing.T, pod *corev1.Pod) *corev1.Pod {
	t.Helper()
	patches, err := b.m.Mutate(context.Background(), pod)
	if err != nil {
		t.Fatal(err)
	}
	got := applyPatches(t, pod, patches)
	b.mu.Lock()
	defer b.mu.Unlock()
	if got.Name == "" {
		got.Name = got.GenerateName + strconv.Itoa(len(b.live[got.Namespace]))
	}
	got.UID = types.UID(got.Namespace + "/" + got.Name)
	got.Status.Phase = corev1.PodPending
	b.live[got.Namespace] = append(b.live[got.Namespace], *got)
	return got
}

func edgeService(ns string, selector map[string]string) corev1.Service {
	return corev1.Service{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "edge", Labels: map[string]string{"nvsnap.io/edge": "true"}},
		Spec: corev1.ServiceSpec{Selector: selector, ClusterIP: "172.20.0.9"}}
}

func held(p *corev1.Pod) bool {
	n := 0
	for _, g := range p.Spec.ReadinessGates {
		if g.ConditionType == capturehold.Condition {
			n++
		}
	}
	return n > 0
}

func gates(p *corev1.Pod) int {
	n := 0
	for _, g := range p.Spec.ReadinessGates {
		if g.ConditionType == capturehold.Condition {
			n++
		}
	}
	return n
}

// Off, admission is v1's: no stamp, and the v1 group restore still runs.
func TestNSCaptureOffLeavesAdmissionAlone(t *testing.T) {
	b := newNSBed(t)
	b.m.NamespaceCapture = nil
	b.labels["sr-a"] = nsFnLabels
	for _, p := range nsShapes[0].pods("sr-a", "1") {
		if got := b.admit(t, p); got.Annotations[nscapture.FingerprintAnnotation] != "" || held(got) {
			t.Fatalf("%s: %v gates %v", p.Name, got.Annotations, got.Spec.ReadinessGates)
		}
	}
}

// Without a capture, every member is stamped, and only the edge pods are
// held: the pods the edge Services select.
func TestNSCaptureHoldsOnlyTheEdge(t *testing.T) {
	b := newNSBed(t)
	b.labels["sr-a"] = nsFnLabels
	b.svcs["sr-a"] = []corev1.Service{edgeService("sr-a", map[string]string{"app": "frontend"})}
	// The v1 hold is on, and does not add a gate of its own.
	b.m.CaptureHold, b.m.CaptureCandidate, b.m.GPUShareByDefault = true, func(context.Context, *corev1.Pod) bool { return true }, true
	for _, p := range nsShapes[1].pods("sr-a", "1") {
		got := b.admit(t, p)
		fp := got.Annotations[nscapture.FingerprintAnnotation]
		if fp == "" || fp != nscapture.Fingerprint(&p.Spec, p.Namespace) {
			t.Fatalf("%s: fingerprint %q, want the submitted spec's", got.GenerateName, fp)
		}
		edge := p.Labels["app"] == "frontend"
		if gates(got) != map[bool]int{true: 1, false: 0}[edge] {
			t.Fatalf("%s (edge %v): readiness gates %v", got.GenerateName, edge, got.Spec.ReadinessGates)
		}
	}
}

// No selector configured: a Helm function's edge is the Service its
// worker names in HELM_CHART_INFERENCE_SERVICE_NAME, whatever its labels.
// Members admitted before the worker are held (edge not known yet).
func TestNSCaptureEdgeFromWorkerService(t *testing.T) {
	b := newNSBed(t)
	b.m.NamespaceCapture.Config.EdgeServiceSelector = ""
	b.labels["sr-a"] = nsFnLabels
	b.svcs["sr-a"] = []corev1.Service{{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-a", Name: "dynamo-frontend",
		Labels: map[string]string{"FUNCTION_ID": "fn-1"}},
		Spec: corev1.ServiceSpec{Selector: map[string]string{"app": "frontend"}, ClusterIP: "172.20.0.9"}}}
	pods := nsShapes[1].pods("sr-a", "1")
	if early := b.admit(t, pods[len(pods)-1]); gates(early) != 1 {
		t.Fatalf("before the worker: %v", early.Spec.ReadinessGates)
	}
	u := utilsPod("sr-a")
	u.Spec.Containers[0].Env = append(u.Spec.Containers[0].Env, corev1.EnvVar{Name: "HELM_CHART_INFERENCE_SERVICE_NAME", Value: "dynamo-frontend"})
	b.admit(t, u)
	for _, p := range pods[:len(pods)-1] {
		got := b.admit(t, p)
		edge := p.Labels["app"] == "frontend"
		if gates(got) != map[bool]int{true: 1, false: 0}[edge] {
			t.Fatalf("%s (edge %v): readiness gates %v", got.GenerateName, edge, got.Spec.ReadinessGates)
		}
	}
}

// A container function: the worker names no Service, so the pod holding
// it is the edge and other members are not held.
func TestNSCaptureEdgeIsTheWorkerPod(t *testing.T) {
	b := newNSBed(t)
	b.m.NamespaceCapture.Config.EdgeServiceSelector = ""
	b.labels["sr-a"] = nsFnLabels
	var gpus []*corev1.Pod
	for _, p := range nsShapes[0].pods("sr-a", "1") {
		if nscapture.IsGPUPod(p) {
			gpus = append(gpus, p)
		}
	}
	if len(gpus) < 2 {
		t.Fatal("shape needs two GPU pods")
	}
	if got := b.admit(t, withNSWorker(gpus[0])); gates(got) != 1 {
		t.Fatalf("worker pod: %v", got.Spec.ReadinessGates)
	}
	if got := b.admit(t, gpus[1]); gates(got) != 0 {
		t.Fatalf("other member: %v", got.Spec.ReadinessGates)
	}
}

// No edge Service known: every member is held (edge-unknown).
func TestNSCaptureUnknownEdgeHoldsEveryMember(t *testing.T) {
	b := newNSBed(t)
	b.labels["sr-a"] = nsFnLabels
	for _, p := range nsShapes[0].pods("sr-a", "1") {
		if got := b.admit(t, p); gates(got) != 1 {
			t.Fatalf("%s: gates %v", p.Name, got.Spec.ReadinessGates)
		}
	}
}

// Excluded pods and the platform's own are not members: no stamp, no
// gate, and no v1 restore either.
func TestNSCaptureExcludedPods(t *testing.T) {
	b := newNSBed(t)
	b.labels["sr-a"] = nsFnLabels
	ex := nsShapes[0].pods("sr-a", "1")[2] // etcd: no GPU
	ex.Labels[nscapture.ExcludeLabel] = "true"
	utils := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-a", Name: "utils"},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "utils", Image: "x"}}}}
	for _, p := range []*corev1.Pod{ex, utils} {
		if got := b.admit(t, p); got.Annotations[nscapture.FingerprintAnnotation] != "" || held(got) {
			t.Fatalf("%s: %v %v", p.Name, got.Annotations, got.Spec.ReadinessGates)
		}
	}
}

// A namespace of no function is v1's.
func TestNSCaptureOtherNamespacesAreV1s(t *testing.T) {
	b := newNSBed(t)
	b.labels["plain"] = map[string]string{}
	if got := b.admit(t, nsShapes[0].pods("plain", "1")[0]); got.Annotations[nscapture.FingerprintAnnotation] != "" || held(got) {
		t.Fatalf("%v", got.Annotations)
	}
}

// The namespace's labels unreadable: nothing is decided, so the pod is
// neither held (no agent would release it) nor restored.
func TestNSCaptureUnreadableNamespaceAdmitsPlainly(t *testing.T) {
	b := newNSBed(t)
	b.labErr = errors.New("forbidden")
	b.m.CaptureHold, b.m.CaptureCandidate, b.m.GPUShareByDefault = true, func(context.Context, *corev1.Pod) bool { return true }, true
	got := b.admit(t, nsShapes[0].pods("sr-a", "1")[0])
	if held(got) || got.Annotations[CRIURestoreAnnotation] != "" {
		t.Fatalf("gates %v annotations %v", got.Spec.ReadinessGates, got.Annotations)
	}
}

// recordOf is a capture of shape sh deployed in ns: the record the agent
// writes, built from the stamped pods admission made.
func recordOf(t *testing.T, sh nsShape, ns string, scale nsScale, mod ...func(*corev1.Pod) *corev1.Pod) nscapture.Record {
	t.Helper()
	cfg := nscapture.DefaultConfig()
	var pods []corev1.Pod
	for i, p := range sh.pods(ns, "1") {
		for _, f := range mod {
			p = f(p)
		}
		q := p.DeepCopy()
		if q.Name == "" {
			q.Name = q.GenerateName + strconv.Itoa(i)
		}
		if q.Annotations == nil {
			q.Annotations = map[string]string{}
		}
		q.Annotations[nscapture.FingerprintAnnotation] = nscapture.Fingerprint(&p.Spec, p.Namespace)
		q.Status.Phase = corev1.PodRunning
		pods = append(pods, *q)
	}
	plan, err := cfg.Plan(ns, nsFnLabels, pods, nil)
	if err != nil {
		t.Fatal(err)
	}
	rec := nscapture.Record{Key: nscapture.RecordKey(plan.Scope, 0), State: nscapture.StateComplete, Scope: plan.Scope, ServicesRecorded: true, Namespace: ns,
		Slots: plan.Slots(), Controllers: plan.Controllers, GPUShare: true}
	for i, m := range plan.Members {
		rec.Checkpoints = append(rec.Checkpoints, fmt.Sprintf("ck-%d", i))
		rec.Nodes = append(rec.Nodes, "node-a")
		rec.Containers = append(rec.Containers, "main")
		rec.GPU = append(rec.GPU, m.GPU)
		scale[metav1.GetControllerOf(m.Pod).Name] = int32(plan.Controllers[m.Slot.ControllerKey()])
	}
	return rec
}

// With a capture, each member is admitted as the placeholder of its own
// slot, restoring that slot's checkpoint; none is held.
func TestNSCaptureAdmitsEveryShapeAsPlaceholders(t *testing.T) {
	for _, sh := range nsShapes {
		t.Run(sh.name, func(t *testing.T) {
			b := newNSBed(t)
			b.labels["sr-b"] = nsFnLabels
			rec := recordOf(t, sh, "sr-src", b.scale)
			b.records[rec.Key] = rec
			slots := map[string]bool{}
			for _, p := range sh.pods("sr-b", "2") {
				got := b.admit(t, p)
				a := got.Annotations
				slot, err := strconv.Atoi(a[nscapture.SlotAnnotation])
				if err != nil || a[nscapture.SessionAnnotation] != rec.Key || a[CRIUGroupAnnotation] != rec.Key {
					t.Fatalf("%s%s: annotations %v", got.Name, got.GenerateName, a)
				}
				if a[CRIURestoreAnnotation] != rec.Checkpoints[slot] || slots[a[nscapture.SlotAnnotation]] {
					t.Fatalf("slot %d restores %q (slots so far %v)", slot, a[CRIURestoreAnnotation], slots)
				}
				slots[a[nscapture.SlotAnnotation]] = true
				if a[nscapture.FingerprintAnnotation] != nscapture.Fingerprint(&p.Spec, p.Namespace) {
					t.Fatalf("placeholder not stamped: %v", a)
				}
				if got.Spec.Containers[0].Command[0] != IdleBin || held(got) {
					t.Fatalf("not idled or held: %v %v", got.Spec.Containers[0].Command, got.Spec.ReadinessGates)
				}
			}
			if len(slots) != len(rec.Slots) {
				t.Fatalf("slots %v of %d", slots, len(rec.Slots))
			}
		})
	}
}

// Into another namespace than the captured one, admission reads the
// capture as a restore there does (nscapture.Record.For): a member that
// depends on its namespace (here the frontend) is admitted to start cold,
// and every other member is the placeholder of its slot in that view,
// numbered as the agent's trust check and the restore driver number it.
func TestNSCaptureCrossNamespacePlaceholderUsesTheView(t *testing.T) {
	b := newNSBed(t)
	b.labels["sr-b"] = nsFnLabels
	rec := recordOf(t, nsShapes[1], "sr-src", b.scale)
	fe := -1
	for i, sl := range rec.Slots {
		if sl.Name == "dsv-0-frontend" {
			fe = i
		}
	}
	if fe < 0 {
		t.Fatalf("no frontend slot in %s", nscapture.DescribeSlots(rec.Slots))
	}
	rec.DependsOn = make([]string, len(rec.Slots))
	rec.DependsOn[fe] = "main: POD_NAMESPACE (downward API metadata.namespace)"
	rec.ColdElsewhere = []nscapture.LeftOutMember{{Pod: "dsv-0-frontend-0", Controller: rec.Slots[fe].ControllerKey(), Why: rec.DependsOn[fe]}}
	b.records[rec.Key] = rec
	view, ok, why := rec.For("sr-b")
	if !ok || len(view.Slots) != len(rec.Slots)-1 {
		t.Fatalf("view: %v %s %d slots", ok, why, len(view.Slots))
	}
	slots := map[int]bool{}
	for _, p := range nsShapes[1].pods("sr-b", "2") {
		got := b.admit(t, p)
		a := got.Annotations
		if p.GenerateName == "dsv-0-frontend-" {
			if a[CRIURestoreAnnotation] != "" || a[nscapture.SessionAnnotation] != "" || got.Spec.Containers[0].Command[0] == IdleBin {
				t.Fatalf("the frontend, which depends on its namespace, was admitted as a placeholder: %v", a)
			}
			continue
		}
		slot, err := strconv.Atoi(a[nscapture.SlotAnnotation])
		if err != nil || slot >= len(view.Slots) || a[CRIURestoreAnnotation] != view.Checkpoints[slot] || slots[slot] {
			t.Fatalf("%s: slot %q restores %q; the view's checkpoints %v", p.GenerateName, a[nscapture.SlotAnnotation], a[CRIURestoreAnnotation], view.Checkpoints)
		}
		slots[slot] = true
	}
	if len(slots) != len(view.Slots) {
		t.Fatalf("placeholders for slots %v of %d", slots, len(view.Slots))
	}
}

func TestNSCaptureColdCases(t *testing.T) {
	for name, set := range map[string]func(b *nsBed, rec *nscapture.Record){
		"a blocked checkpoint": func(b *nsBed, rec *nscapture.Record) { b.blocked = rec.Checkpoints[1] },
		"scale mismatch":       func(b *nsBed, rec *nscapture.Record) { b.scale["worker"] = 3 },
		"bound to its namespace": func(b *nsBed, rec *nscapture.Record) {
			rec.BoundNamespace = "sr-src"
		},
		"being verified elsewhere": func(b *nsBed, rec *nscapture.Record) {
			rec.State, rec.SourceNamespace = nscapture.StateVerifying, "sr-src"
		},
	} {
		t.Run(name, func(t *testing.T) {
			b := newNSBed(t)
			b.labels["sr-b"] = nsFnLabels
			rec := recordOf(t, nsShapes[0], "sr-src", b.scale)
			set(b, &rec)
			b.records[rec.Key] = rec
			for _, p := range nsShapes[0].pods("sr-b", "2") {
				got := b.admit(t, p)
				if got.Annotations[CRIURestoreAnnotation] != "" || got.Annotations[nscapture.SessionAnnotation] != "" {
					t.Fatalf("%s restored: %v", p.Name, got.Annotations)
				}
				// A capture exists: nothing is captured again, so nothing
				// is held either.
				if held(got) || got.Annotations[nscapture.FingerprintAnnotation] == "" {
					t.Fatalf("%s: gates %v annotations %v", p.Name, got.Spec.ReadinessGates, got.Annotations)
				}
			}
		})
	}
}

// The session decides once: after a scale mismatch flips it cold, later
// members start cold without asking /scale again.
func TestNSCaptureScaleMismatchIsCold(t *testing.T) {
	b := newNSBed(t)
	b.labels["sr-b"] = nsFnLabels
	rec := recordOf(t, nsShapes[0], "sr-src", b.scale)
	b.records[rec.Key] = rec
	b.scale["worker"] = 3
	for _, p := range nsShapes[0].pods("sr-b", "2") {
		b.admit(t, p)
	}
	s, err := b.m.NamespaceCapture.Sessions.Get(context.Background(), "sr-b")
	if err != nil || s == nil || s.State != nscapture.SessionCold {
		t.Fatalf("session %+v %v", s, err)
	}
}

// workerPod is a pod of shape p with the NVCF worker sidecar after its own
// containers.
func withNSWorker(p *corev1.Pod) *corev1.Pod {
	p = p.DeepCopy()
	p.Spec.Containers = append(p.Spec.Containers, corev1.Container{Name: "llm-worker", Image: "registry.example/worker:1",
		Env: []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i"}}})
	return p
}

// gpuWorker adds the worker sidecar to a GPU pod, as a container
// function's pod has it.
func gpuWorker(p *corev1.Pod) *corev1.Pod {
	if !nscapture.IsGPUPod(p) {
		return p
	}
	return withNSWorker(p)
}

// utilsPod is a Helm function's worker pod: the utils container with
// INSTANCE_ID, no GPU.
func utilsPod(ns string) *corev1.Pod {
	return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "utils"},
		Spec: corev1.PodSpec{Containers: []corev1.Container{
			{Name: "utils", Image: "registry.example/utils:1", Env: []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i"}}},
			{Name: "log-shipper", Image: "registry.example/ship:1"}}}}
}

// assertWorkerHold checks the hold on pod: the deadline annotation at want
// (zero: none), and the hold and state volumes mounted, without subPath,
// into the worker container (index w) only.
func assertWorkerHold(t *testing.T, pod *corev1.Pod, w int, want time.Time) {
	t.Helper()
	v, ok := pod.Annotations[nscapture.HoldAnnotation]
	if want.IsZero() {
		if ok {
			t.Fatalf("%s: hold %q, want none", pod.Name, v)
		}
		for _, vol := range pod.Spec.Volumes {
			if vol.Name == nscapture.HoldVolume || vol.Name == nscapture.WorkerStateVolume {
				t.Fatalf("%s: volume %s without a hold", pod.Name, vol.Name)
			}
		}
		return
	}
	if v != want.UTC().Format(time.RFC3339) {
		t.Fatalf("%s: hold %q, want %s", pod.Name, v, want.UTC().Format(time.RFC3339))
	}
	vols := map[string]corev1.Volume{}
	for _, vol := range pod.Spec.Volumes {
		vols[vol.Name] = vol
	}
	hv, sv := vols[nscapture.HoldVolume], vols[nscapture.WorkerStateVolume]
	if hv.DownwardAPI == nil || len(hv.DownwardAPI.Items) != 1 || hv.DownwardAPI.Items[0].Path != nscapture.HoldFile ||
		hv.DownwardAPI.Items[0].FieldRef == nil || hv.DownwardAPI.Items[0].FieldRef.FieldPath != "metadata.annotations['"+nscapture.HoldAnnotation+"']" {
		t.Fatalf("%s: hold volume %+v", pod.Name, hv)
	}
	if sv.EmptyDir == nil {
		t.Fatalf("%s: state volume %+v", pod.Name, sv)
	}
	for i, c := range pod.Spec.Containers {
		mounts := map[string]corev1.VolumeMount{}
		for _, m := range c.VolumeMounts {
			mounts[m.Name] = m
		}
		hm, hok := mounts[nscapture.HoldVolume]
		sm, sok := mounts[nscapture.WorkerStateVolume]
		if i != w {
			if hok || sok {
				t.Fatalf("%s: container %s mounts the hold", pod.Name, c.Name)
			}
			continue
		}
		if !hok || hm.MountPath != nscapture.HoldDir || hm.SubPath != "" || !hm.ReadOnly || !sok || sm.MountPath != nscapture.WorkerStateDir || sm.SubPath != "" {
			t.Fatalf("%s: worker mounts %+v", pod.Name, c.VolumeMounts)
		}
	}
}

// Without a capture, every pod with a worker container is held from
// admission for 10 minutes: a container function's GPU pod (a member, its
// sidecar) and a Helm function's utils pod (excluded, but its worker
// routes the namespace). Pods without a worker are not.
func TestNSWorkerHoldOnAdmission(t *testing.T) {
	b := newNSBed(t)
	at := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	b.m.NamespaceCapture.Now = func() time.Time { return at }
	b.labels["sr-a"] = nsFnLabels
	pods := nsShapes[0].pods("sr-a", "1")
	gpuPod := withNSWorker(pods[0])
	got := b.admit(t, gpuPod)
	if got.Annotations[nscapture.FingerprintAnnotation] == "" {
		t.Fatal("the GPU pod with the worker sidecar is not a member")
	}
	assertWorkerHold(t, got, len(gpuPod.Spec.Containers)-1, at.Add(10*time.Minute))
	assertWorkerHold(t, b.admit(t, utilsPod("sr-a")), 0, at.Add(10*time.Minute))
	assertWorkerHold(t, b.admit(t, pods[1]), 0, time.Time{})
	// Not a function namespace: nothing.
	assertWorkerHold(t, b.admit(t, utilsPod("other")), 0, time.Time{})
}

// A pod held because its namespace's record is due its rule recapture is
// stamped with the rule, in the same admission as its hold (the edge's
// readiness gate, a worker hold): only such a namespace's refusals spend
// the recapture. A pod not held is not stamped, nor is any pod held for a
// first capture (no record: nothing says why it is held).
func TestNSCaptureStampsHoldsForTheRuleRecapture(t *testing.T) {
	for _, heldFor := range []string{nscapture.RecordRule, ""} {
		t.Run("held for "+strconv.Quote(heldFor), func(t *testing.T) {
			b := newNSBed(t)
			b.heldFor = heldFor
			b.labels["sr-a"] = nsFnLabels
			b.svcs["sr-a"] = []corev1.Service{edgeService("sr-a", map[string]string{"app": "frontend"})}
			pods := nsShapes[1].pods("sr-a", "1")
			worker := withNSWorker(pods[len(pods)-1])
			pods[len(pods)-1] = worker
			seen := map[string]int{}
			for _, p := range append(pods, utilsPod("sr-a")) {
				got := b.admit(t, p)
				_, workerHeld := got.Annotations[nscapture.HoldAnnotation]
				isHeld := gates(got) > 0 || workerHeld
				seen[fmt.Sprintf("gate=%v worker=%v", gates(got) > 0, workerHeld)]++
				stamp, stamped := got.Annotations[nscapture.HeldForRuleAnnotation]
				if want := isHeld && heldFor != ""; stamped != want || (stamped && stamp != heldFor) {
					t.Fatalf("%s%s (held %v): stamp %q %v, want %v", got.GenerateName, got.Name, isHeld, stamp, stamped, want)
				}
			}
			// Every kind of pod: held at the edge, held as a worker only
			// (the utils pod, the worker sidecar's), and not held.
			for _, k := range []string{"gate=true worker=false", "gate=false worker=true", "gate=false worker=false"} {
				if seen[k] == 0 {
					t.Fatalf("no pod %s: %v", k, seen)
				}
			}
		})
	}
}

// A namespace with a usable capture is not captured again: placeholders,
// cold pods and the utils pod carry no hold, so a restored worker resumes
// and pulls at once.
func TestNSWorkerHoldNeverOnRestore(t *testing.T) {
	for _, sh := range nsShapes {
		t.Run(sh.name, func(t *testing.T) {
			b := newNSBed(t)
			b.m.NamespaceCapture.Now = func() time.Time { return time.Now() }
			b.labels["sr-b"] = nsFnLabels
			rec := recordOf(t, sh, "sr-src", b.scale, gpuWorker)
			b.records[rec.Key] = rec
			for _, p := range sh.pods("sr-b", "2") {
				got := b.admit(t, gpuWorker(p))
				if got.Annotations[nscapture.SessionAnnotation] == "" {
					t.Fatalf("%s: not a placeholder", got.Name)
				}
				assertWorkerHold(t, got, 0, time.Time{})
			}
			assertWorkerHold(t, b.admit(t, utilsPod("sr-b")), 0, time.Time{})
		})
	}
}

// withModelDownload gives p the setup of a pod that downloads its model
// into an emptyDir its main container reads: download-ngc-model fills only
// ngc-models; write-config fills config, which main reads, and, when
// alsoModels, drops a file into ngc-models too.
func withModelDownload(alsoModels bool) func(*corev1.Pod) *corev1.Pod {
	return func(p *corev1.Pod) *corev1.Pod {
		p = p.DeepCopy()
		p.Spec.Volumes = append(p.Spec.Volumes,
			corev1.Volume{Name: "ngc-models", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}},
			corev1.Volume{Name: "config", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}})
		cfg := corev1.Container{Name: "write-config", Image: "registry.example/ngc:1", Command: []string{"configure"},
			VolumeMounts: []corev1.VolumeMount{{Name: "config", MountPath: "/config/app"}}}
		if alsoModels {
			cfg.VolumeMounts = append(cfg.VolumeMounts, corev1.VolumeMount{Name: "ngc-models", MountPath: "/config/models"})
		}
		p.Spec.InitContainers = append(p.Spec.InitContainers,
			corev1.Container{Name: "download-ngc-model", Image: "registry.example/ngc:1", Command: []string{"download"},
				VolumeMounts: []corev1.VolumeMount{{Name: "ngc-models", MountPath: "/config/models"}}}, cfg)
		p.Spec.Containers[0].VolumeMounts = append(p.Spec.Containers[0].VolumeMounts,
			corev1.VolumeMount{Name: "ngc-models", MountPath: "/config/models", ReadOnly: true},
			corev1.VolumeMount{Name: "config", MountPath: "/config/app"})
		return p
	}
}

func initSkipped(p *corev1.Pod, name string) bool {
	for _, c := range p.Spec.InitContainers {
		if c.Name == name {
			return len(c.Command) > 1 && c.Command[0] == HelperBin && c.Command[1] == "skip"
		}
	}
	return false
}

// A dump shows only the files open at that instant. A worker that loaded
// its base model and closed the files had nothing open in the model
// volume, yet it reads the volume again later (a lazily loaded adapter, a
// tokenizer reload). So a namespace placeholder runs every init that
// writes a volume a container reads, the one downloading the model too,
// even for a record whose capture found the volume unused: a restored
// worker never finds its volume empty.
func TestNSPlaceholderRunsEveryInitEvenWithNoFileOpenAtDump(t *testing.T) {
	b := newNSBed(t)
	b.labels["sr-b"] = nsFnLabels
	setup := withModelDownload(false)
	rec := recordOf(t, nsShapes[1], "sr-src", b.scale, setup)
	d := map[string]string{}
	rec.Encode(d)
	d["unusedVolumes"] = "ngc-models" // what a capture that saw no open file in it wrote
	back, _, err := nscapture.DecodeRecord(rec.Key, d)
	if err != nil {
		t.Fatal(err)
	}
	b.records[back.Key] = back
	for _, p := range nsShapes[1].pods("sr-b", "2") {
		got := b.admit(t, setup(p))
		if got.Annotations[nscapture.SessionAnnotation] != back.Key {
			t.Fatalf("%s not a placeholder: %v", got.Name, got.Annotations)
		}
		if initSkipped(got, "download-ngc-model") {
			t.Errorf("%s skips its model download: a restored worker would find its model volume empty", got.Name)
		}
	}
}

// A dry-run admission (kubectl apply --dry-run=server, a policy engine's
// preview) of a pod never persists, so it has no side effect: it claims no
// slot and opens no restore session, and the real admission that follows
// restores every slot as if the dry run never happened.
func TestNSDryRunAdmissionHasNoSideEffects(t *testing.T) {
	b := newNSBed(t)
	b.labels["sr-b"] = nsFnLabels
	rec := recordOf(t, nsShapes[1], "sr-src", b.scale)
	b.records[rec.Key] = rec
	h := &Handler{Mutator: b.m}
	pods := nsShapes[1].pods("sr-b", "2")
	for _, p := range pods {
		body := admissionRequest(t, p)
		var review admissionv1.AdmissionReview
		if err := json.Unmarshal(body, &review); err != nil {
			t.Fatal(err)
		}
		dry := true
		review.Request.DryRun = &dry
		body, err := json.Marshal(review)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := h.Decide(context.Background(), body); err != nil {
			t.Fatal(err)
		}
	}
	sessions, err := b.m.NamespaceCapture.Sessions.Client.CoreV1().ConfigMaps("nvsnap-system").List(context.Background(), metav1.ListOptions{})
	if err != nil || len(sessions.Items) != 0 {
		t.Fatalf("a dry run wrote %d session objects (%v)", len(sessions.Items), err)
	}
	for _, p := range pods {
		got := b.admit(t, p)
		if got.Annotations[nscapture.SessionAnnotation] != rec.Key {
			t.Fatalf("%s%s starts cold after a dry run: %v", got.Name, got.GenerateName, got.Annotations)
		}
	}
}

// Admission stamps a member with the fingerprint of its namespace's
// deployment, not of the namespace: one whose init containers wait for
// services of its namespace by name has one stamp in any namespace.
func TestNSCaptureStampIsTheSameInEveryNamespace(t *testing.T) {
	b := newNSBed(t)
	stamps := map[string]string{}
	for _, ns := range []string{"sr-a", "sr-b"} {
		b.labels[ns] = nsFnLabels
		p := nsShapes[0].pods(ns, "1")[0].DeepCopy()
		p.Spec.InitContainers = append(p.Spec.InitContainers, corev1.Container{Name: "wait-for-nats", Image: "registry.example/busybox:1.36",
			Command: []string{"sh", "-c"}, Args: []string{"until nc -z mini-service-nats." + ns + ".svc.cluster.local 4222; do sleep 1; done"}})
		stamps[ns] = b.admit(t, p).Annotations[nscapture.FingerprintAnnotation]
	}
	if stamps["sr-a"] == "" || stamps["sr-a"] != stamps["sr-b"] {
		t.Fatalf("stamps %v: the namespace changed the fingerprint", stamps)
	}
}
