// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	ktest "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// driverGateBed is an agent of a function namespace ns on a cluster whose
// agents report driver major 580, below the CRIU minimum.
func driverGateBed(t *testing.T, ns string) (*Agent, *fake.Clientset) {
	t.Helper()
	noServiceAccount(t)
	t.Setenv("NVSNAP_DEFAULT_CAPTURE_PATH", "criu")
	kc := fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: ns, UID: "ns-uid",
		Labels: map[string]string{"function-version-id": "version"}}})
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{CheckpointDir: t.TempDir(), NodeName: "node-1"}}
	driverAgentPod(t, kc, a.criuFailedNamespace(), "node-1", 580)
	if a.driverGate(context.Background()) == "" {
		t.Fatal("the bed needs a driver below the CRIU minimum")
	}
	return a, kc
}

func gatedPod(ns, name string, containers ...corev1.Container) *corev1.Pod {
	yes := true
	return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: name,
		OwnerReferences: []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: name, UID: "rs-" + types.UID(name), Controller: &yes}}},
		Spec: corev1.PodSpec{Containers: containers}}
}

func gateGPUContainer() corev1.Container {
	return corev1.Container{Name: "main", Image: "registry.example/engine:1.0", Command: []string{"serve"},
		Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}}}
}

// Under drivers CRIU cannot serve, admission holds nothing: a GPU pod
// falls back to the cachedir without a capture hold, and a worker pod
// gets no worker hold. Before, both were held until the hold limit
// (review F38).
func TestDriverGateAdmissionHoldsNothing(t *testing.T) {
	ctx := context.Background()
	const ns = "sr-driver-admit"
	a, kc := driverGateBed(t, ns)
	local, err := checkpointstore.NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	mut := webhook.Mutator{Backend: local, Kube: kc, Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 580}, CRIUCapture: true,
		NamespaceCapture: a.namespaceCaptureAdmission(), CacheDir: "/opt/nvsnap", GPUShareByDefault: true, GPUShareHostRoot: "/test/gpushare",
		CaptureCandidate: a.captureCandidate}
	a.wireCRIUAdmission(&mut)

	// admit returns the pod's admission patches, each as JSON: what they
	// add is read from them (readiness gates, annotations).
	admit := func(p *corev1.Pod) string {
		t.Helper()
		ops, err := mut.Mutate(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(ops)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	annotation := func(key string) string { return strings.ReplaceAll(key, "/", "~1") }
	has := func(ops, s string) bool { return strings.Contains(ops, s) }

	engine := admit(gatedPod(ns, "engine", gateGPUContainer()))
	if has(engine, `"conditionType":"`+string(capturehold.Condition)+`"`) {
		t.Errorf("a GPU pod under an ineligible driver got the capture hold's readiness gate: %s", engine)
	}
	if !has(engine, `"`+webhook.FallbackDriver+`"`) || !(has(engine, annotation(webhook.FallbackReasonAnnotation)) || has(engine, `"`+webhook.FallbackReasonAnnotation+`"`)) {
		t.Errorf("no driver fallback reason on the GPU pod: %s", engine)
	}
	if !has(engine, annotation(nscapture.FingerprintAnnotation)) && !has(engine, `"`+nscapture.FingerprintAnnotation+`"`) {
		t.Errorf("the pod lost its fingerprint stamp: %s", engine)
	}

	worker := admit(gatedPod(ns, "worker", corev1.Container{Name: "utils", Image: "registry.example/utils:1.0",
		Env: []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i-1"}}}))
	if has(worker, annotation(nscapture.HoldAnnotation)) || has(worker, `"`+nscapture.HoldAnnotation+`"`) {
		t.Errorf("a worker pod under an ineligible driver got the worker hold: %s", worker)
	}
	if has(worker, `"conditionType":"`+string(capturehold.Condition)+`"`) {
		t.Errorf("a worker pod under an ineligible driver got the capture hold's readiness gate: %s", worker)
	}

	// A different admission can refresh the shared view between the
	// namespace gate and fallback. Keep this admission's refusal.
	gate := mut.NamespaceCapture.DriverGate
	mut.NamespaceCapture.DriverGate = func(ctx context.Context) string {
		why := gate(ctx)
		a.seedDrivers(610)
		return why
	}
	refreshed := admit(gatedPod(ns, "refreshed", gateGPUContainer()))
	if !has(refreshed, `"`+webhook.FallbackDriver+`"`) || !has(refreshed, `"`+webhook.CacheDirVolumeName+`"`) {
		t.Error("driver refusal lost when the view changed during admission")
	}
}

// A pod is held for its capture only when every agent's driver is known
// and eligible. A failed read of the agents, the first or one after a
// good read, and an agent that has not reported yet leave the view
// incomplete: a node it misses may run 580 and never capture, so the pod
// starts cold, unheld (review of #4276, F38). A node without GPUs reports
// DriverNoGPU and does not count against holding.
func TestDriverHoldNeedsEveryAgentKnown(t *testing.T) {
	cases := []struct {
		name string
		// peer is the other agent's stamp, "-" before its report, "" in a rollout gap.
		peer string
		// failLists fails that many agent LISTs, -1 every one.
		failLists int
		// stale seeds a good read of 610 older than the view's TTL.
		stale bool
		// pending leaves the peer's pod Pending (a new node, a rollout).
		pending bool
		// restart replaces the absent or terminating agent with a 580
		// report after an admission has populated the driver cache.
		restart   bool
		tainted   bool
		cpu       bool
		failNodes bool
		placement string
		held      bool
		gated     bool // at least one incompatible driver was reported
	}{
		{name: "every agent 610", peer: "610", held: true},
		{name: "peer without GPUs", peer: DriverNoGPU, cpu: true, held: true},
		{name: "GPU still stamped none", peer: DriverNoGPU},
		{name: "taint lifted", restart: true, tainted: true, placement: `{"nodeSelector":{"pool":"gpu"}}`},
		{name: "agent absent", restart: true},
		{name: "agent terminating", peer: "580", restart: true},
		{name: "cannot list nodes", peer: "610", failNodes: true},
		{name: "missing agent in placement", placement: `{"nodeSelector":{"pool":"gpu"}}`},
		{name: "GPU outside placement", placement: `{"nodeSelector":{"primary":"true"}}`, held: true},
		{name: "peer not reported yet", peer: "-"},
		{name: "peer reports garbage", peer: "x"},
		{name: "first read fails", peer: "610", failLists: 1},
		{name: "good read then failures", peer: "610", failLists: -1, stale: true},
		{name: "peer pending", peer: "-", pending: true},
		{name: "peer 580", peer: "580", gated: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			ns := "sr-driver-hold-" + strings.ReplaceAll(tc.name, " ", "-")
			noServiceAccount(t)
			t.Setenv("NVSNAP_DEFAULT_CAPTURE_PATH", "criu")
			first := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-1",
				Labels: map[string]string{"pool": "gpu", "primary": "true", "nvidia.com/gpu.present": "true"}}}
			second := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-2"}}
			if !tc.cpu {
				second.Labels = map[string]string{"pool": "gpu", "nvidia.com/gpu.present": "true"}
			}
			if tc.tainted {
				second.Spec.Taints = []corev1.Taint{{Key: "maintenance", Effect: corev1.TaintEffectNoSchedule}}
			}
			kc := fake.NewSimpleClientset(first, second, &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: ns, UID: "ns-uid",
				Labels: map[string]string{"function-version-id": "version"}}})
			a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{CheckpointDir: t.TempDir(), NodeName: "node-1"}}
			a.ownDriver.Store(610)
			a.config.Webhook.AgentPlacement = tc.placement
			nodeReads := 0
			kc.PrependReactor("list", "nodes", func(ktest.Action) (bool, runtime.Object, error) {
				nodeReads++
				if tc.failNodes && nodeReads == 1 {
					return true, nil, errors.New("synthetic node LIST failure")
				}
				return false, nil, nil
			})
			sys := a.criuFailedNamespace()
			driverAgentPod(t, kc, sys, "node-1", 610)
			peer := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "nvsnap-agent-node-2", Namespace: sys,
				Labels: map[string]string{"app": "nvsnap-agent"}}, Spec: corev1.PodSpec{NodeName: "node-2"}}
			if tc.peer != "-" {
				peer.Annotations = map[string]string{DriverMajorAnnotation: tc.peer}
			}
			if tc.pending {
				peer.Status.Phase = corev1.PodPending
			}
			if tc.restart {
				peer.Name += "-old"
				now := metav1.Now()
				peer.DeletionTimestamp = &now
				peer.Finalizers = []string{"example.com/terminating"}
			}
			if tc.peer != "" {
				if _, err := kc.CoreV1().Pods(sys).Create(ctx, peer, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
			}
			if tc.stale {
				a.seedDrivers(610)
				a.drivers.at = time.Now().Add(-2 * driverViewTTL)
			}
			failed := 0
			kc.PrependReactor("list", "pods", func(action ktest.Action) (bool, runtime.Object, error) {
				if action.GetNamespace() != sys || (tc.failLists >= 0 && failed >= tc.failLists) {
					return false, nil, nil
				}
				failed++
				return true, nil, errors.New("synthetic agent LIST failure")
			})
			local, err := checkpointstore.NewLocal(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			mut := webhook.Mutator{Backend: local, Kube: kc, Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 610}, CRIUCapture: true,
				NamespaceCapture: a.namespaceCaptureAdmission(), CacheDir: "/opt/nvsnap", GPUShareByDefault: true, GPUShareHostRoot: "/test/gpushare",
				CaptureCandidate: a.captureCandidate}
			a.wireCRIUAdmission(&mut)
			admit := func(p *corev1.Pod) string {
				t.Helper()
				ops, err := mut.Mutate(ctx, p)
				if err != nil {
					t.Fatal(err)
				}
				b, err := json.Marshal(ops)
				if err != nil {
					t.Fatal(err)
				}
				return string(b)
			}
			if tc.restart {
				// The node and its driver stay put. Another admission can
				// reuse the view even after the new agent has reported.
				initial := admit(gatedPod(ns, "first", gateGPUContainer()))
				// A pending pod can land on the peer when the taint is
				// lifted without being admitted a second time.
				if strings.Contains(initial, string(capturehold.Condition)) {
					t.Error("held a pod during an agent restart")
				}
				if tc.tainted {
					second.Spec.Taints = nil
					if _, err := kc.CoreV1().Nodes().Update(ctx, second, metav1.UpdateOptions{}); err != nil {
						t.Fatal(err)
					}
				}
				driverAgentPod(t, kc, sys, "node-2", 580)
			}
			engine := admit(gatedPod(ns, "engine", gateGPUContainer()))
			worker := admit(gatedPod(ns, "worker", corev1.Container{Name: "utils", Image: "registry.example/utils:1.0",
				Env: []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i-1"}}}))
			if tc.failLists != 0 && failed == 0 {
				t.Fatal("no agent LIST failed")
			}
			edgeHeld := strings.Contains(engine, `"conditionType":"`+string(capturehold.Condition)+`"`)
			workerHeld := strings.Contains(worker, strings.ReplaceAll(nscapture.HoldAnnotation, "/", "~1")) ||
				strings.Contains(worker, `"`+nscapture.HoldAnnotation+`"`)
			if edgeHeld != tc.held || workerHeld != tc.held {
				t.Fatalf("edge held %v, worker held %v; want %v\nengine: %s\nworker: %s", edgeHeld, workerHeld, tc.held, engine, worker)
			}

			if nodeReads > 1 {
				t.Errorf("one driver view listed nodes %d times", nodeReads)
			}
			if tc.failNodes {
				a.drivers.at = time.Now().Add(-2 * driverViewTTL)
				retry := admit(gatedPod(ns, "retry", gateGPUContainer()))
				if nodeReads != 2 || !strings.Contains(retry, string(capturehold.Condition)) {
					t.Errorf("did not recover on the next view: %d node reads, patches %s", nodeReads, retry)
				}
			}
			// A missing report cannot prove an incompatible driver.
			// Only a confirmed incompatibility changes model paths.
			if got := strings.Contains(engine, `"`+webhook.FallbackDriver+`"`); got != tc.gated {
				t.Errorf("driver fallback %v, want %v", got, tc.gated)
			}
			compileOnly := !tc.held && !tc.gated
			if got := strings.Contains(engine, `"`+webhook.FallbackNSCold+`"`); got != compileOnly {
				t.Errorf("compile cache fallback %v, want %v", got, compileOnly)
			}
			if compileOnly && (!strings.Contains(engine, `"`+webhook.NSColdVolumeName+`"`) ||
				!strings.Contains(engine, `"mountPath":"`+webhook.NSColdRoot+`"`) ||
				strings.Contains(engine, `"HF_HOME"`) || strings.Contains(engine, `"NIM_CACHE_PATH"`)) {
				t.Error("an incomplete driver view must give the engine only the compile cache")
			}
			if !strings.Contains(engine, strings.ReplaceAll(nscapture.FingerprintAnnotation, "/", "~1")) &&
				!strings.Contains(engine, `"`+nscapture.FingerprintAnnotation+`"`) {
				t.Errorf("the pod lost its fingerprint stamp: %s", engine)
			}
		})
	}
}

// A warm scope lookup must never substitute for a live check when a
// cachedir could be mounted or published under a reused namespace name.
func TestFallbackChecksLiveNamespace(t *testing.T) {
	const ns = "driver-fallback-scope"
	a, kc := driverGateBed(t, ns)
	ctx := t.Context()
	if _, err := a.criuGroupScope(ctx, ns); err != nil {
		t.Fatal(err)
	}
	kc.PrependReactor("get", "namespaces", func(ktest.Action) (bool, runtime.Object, error) {
		return true, nil, errors.New("namespace unavailable")
	})
	if fb, _ := a.criuFallbackFor(ctx, ns, "cache://cfg", 0, ""); fb.Reason == webhook.FallbackDriver || fb.Capture != "" {
		t.Error("computed a driver fallback from a stale scope")
	}
	if _, ok := a.cachedirSeedFor(ctx, ns, "cache://cfg", 0); ok {
		t.Error("looked up a compile cache from a stale scope")
	}
	pod := enginePod(1)
	pod.Namespace = ns
	if _, _, err := a.podFallbackKey(ctx, pod); err == nil {
		t.Error("accepted a publish key from a stale scope")
	}
}

// A node list for a proposed hold must neither run on the normal driver
// path nor block a restore using the same driver view.
func TestDriverCoverageSharedByHoldsOnly(t *testing.T) {
	noServiceAccount(t)
	ctx := t.Context()
	kc := fake.NewSimpleClientset()
	a := &Agent{kubeClient: kc, log: logrus.New()}
	driverAgentPod(t, kc, a.agentNamespace(), "node-1", 610)
	if why := a.driverGate(ctx); why != "" {
		t.Fatal(why)
	}
	for _, act := range kc.Actions() {
		if act.Matches("list", "nodes") {
			t.Fatal("driver gate listed nodes before a hold was proposed")
		}
	}
	started, release := make(chan struct{}, 1), make(chan struct{})
	reads := 0
	kc.PrependReactor("list", "nodes", func(ktest.Action) (bool, runtime.Object, error) {
		reads++
		if reads == 1 {
			started <- struct{}{}
			<-release
		}
		return false, nil, nil
	})
	const ranks = 8
	holds := make(chan string, ranks)
	for range ranks {
		go func() { holds <- a.driverHoldable(ctx) }()
	}
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		close(release)
		t.Fatal("no node read")
	}
	restore := make(chan string, 1)
	go func() { restore <- a.driverGate(ctx) }()
	select {
	case why := <-restore:
		if why != "" {
			t.Error(why)
		}
	case <-time.After(2 * time.Second):
		t.Error("a pending hold blocked the restore gate")
	}
	close(release)
	for range ranks {
		if why := <-holds; why != "" {
			t.Error(why)
		}
	}
	if reads != 1 {
		t.Errorf("concurrent holds listed nodes %d times, want once", reads)
	}
}

// One admission must see one namespace lifetime. Reusing the caller's
// context on the next pod must never reuse the previous pod's identity.
func TestAdmissionNamespaceSnapshot(t *testing.T) {
	const ns = "scope-snapshot"
	ctx := t.Context()
	a, kc := driverGateBed(t, ns)
	local, err := checkpointstore.NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	mut := webhook.Mutator{Backend: local, Kube: kc, Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 580},
		CRIUCapture: true, NamespaceCapture: a.namespaceCaptureAdmission(), CacheDir: "/opt/nvsnap"}
	a.wireCRIUAdmission(&mut)
	reads, failures := 0, 0
	kc.PrependReactor("get", "namespaces", func(ktest.Action) (bool, runtime.Object, error) {
		reads++
		if failures > 0 {
			failures--
			return true, nil, apierrors.NewServiceUnavailable("temporary failure")
		}
		return false, nil, nil
	})
	admit := func(name string, wantReads int, wantReason string, wantFingerprint bool) {
		t.Helper()
		reads = 0
		ops, err := mut.Mutate(ctx, gatedPod(ns, name, gateGPUContainer()))
		if err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(ops)
		if err != nil {
			t.Fatal(err)
		}
		patched := strings.ReplaceAll(string(b), "~1", "/")
		if reads != wantReads || !strings.Contains(patched, `"`+wantReason+`"`) ||
			strings.Contains(patched, nscapture.FingerprintAnnotation) != wantFingerprint {
			t.Errorf("%s: %d reads, driver=%v scope-unavailable=%v fingerprint=%v, want %d reads, %s, fingerprint=%v",
				name, reads, strings.Contains(patched, `"driver"`), strings.Contains(patched, webhook.FallbackScope),
				strings.Contains(patched, nscapture.FingerprintAnnotation), wantReads, wantReason, wantFingerprint)
		}
		if wantReason == webhook.FallbackScope && strings.Contains(patched, webhook.FallbackCaptureAnnotation) {
			t.Error("unverified namespace received a seed")
		}
	}
	admit("first", 1, webhook.FallbackDriver, true)
	failures = 1
	admit("retry", 2, webhook.FallbackDriver, true)
	failures = 5
	admit("outage", 2, webhook.FallbackScope, false)
	failures = 0
	if err := kc.CoreV1().Namespaces().Delete(ctx, ns, metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, err := kc.CoreV1().Namespaces().Create(ctx, &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{
		Name: ns, UID: "replacement"}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	admit("replacement", 1, webhook.FallbackDriver, false)

	// A v1-only admission reaches the fallback lookup first.
	mut.NamespaceCapture = nil
	failures = 1
	admit("v1", 2, webhook.FallbackDriver, false)
}

func TestAdmissionNamespaceRetryLimits(t *testing.T) {
	for _, tc := range []struct {
		name    string
		failure error
		cancel  bool
	}{
		{name: "throttled", failure: apierrors.NewTooManyRequests("busy", 0)},
		{name: "server requested backoff", failure: apierrors.NewServerTimeout(corev1.Resource("namespaces"), "get", 30)},
		{name: "missing", failure: apierrors.NewNotFound(corev1.Resource("namespaces"), "fn")},
		{name: "forbidden", failure: apierrors.NewForbidden(corev1.Resource("namespaces"), "fn", errors.New("denied"))},
		{name: "canceled", failure: apierrors.NewServiceUnavailable("busy"), cancel: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kc := fake.NewSimpleClientset()
			a := &Agent{kubeClient: kc}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			reads := 0
			kc.PrependReactor("get", "namespaces", func(ktest.Action) (bool, runtime.Object, error) {
				reads++
				if tc.cancel {
					cancel()
				}
				return true, nil, tc.failure
			})
			ctx = a.withAdmissionNamespace(ctx, "fn")
			if _, err := a.namespaceLabels(ctx, "fn"); !errors.Is(err, tc.failure) {
				t.Fatalf("labels: %v", err)
			}
			if _, err := a.criuGroupScope(ctx, "fn"); !errors.Is(err, tc.failure) || reads != 1 {
				t.Fatalf("scope: %v, %d reads", err, reads)
			}
		})
	}
}

// A node may already have the marker that lets the init container seed
// without another agent lookup. Relabel during admission, after the
// initial namespace read and before either kind of seed is selected.
func TestAdmissionRechecksSeedOwner(t *testing.T) {
	for _, kind := range []string{"driver", "compile"} {
		for _, change := range []string{"same", "retry", "function", "uid", "tenant", "deleting", "unavailable"} {
			t.Run(kind+"/"+change, func(t *testing.T) {
				const ns = "check-seed"
				ctx := t.Context()
				a, kc := driverGateBed(t, ns)
				a.config.TenantLabel = "account"
				if kind == "compile" {
					a.seedDrivers(610)
				}
				local, err := checkpointstore.NewLocal(t.TempDir())
				if err != nil {
					t.Fatal(err)
				}
				mut := webhook.Mutator{Backend: local, Kube: kc, Composer: &rootfsonly.HashInputComposer{CUDADriverMajor: 580},
					CRIUCapture: true, NamespaceCapture: a.namespaceCaptureAdmission(), CacheDir: "/opt/nvsnap", CheckpointHostRoot: "/test/checkpoints",
					GPUShareByDefault: true, GPUShareHostRoot: "/test/gpushare", CaptureCandidate: a.captureCandidate}
				a.wireCRIUAdmission(&mut)
				if kind == "compile" {
					mut.NamespaceCapture.HoldGate = func(context.Context) string { return "missing report" }
				}
				c := gateGPUContainer()
				uid := int64(2000)
				c.SecurityContext = &corev1.SecurityContext{RunAsUser: &uid}
				pod := gatedPod(ns, "check", c)
				uri, ok := mut.SpecCacheURI(pod)
				if !ok {
					t.Fatal("no cache URI")
				}
				key := criuGroupKeyDriver(webhook.CRIUURI(uri, pod), "function-version/version", a.keyDriver(ctx))
				gen := strings.Repeat("a", 64)
				id := webhook.FallbackCaptureID(key, 0)
				cm := record(cachedirRecordName(key), map[string]string{"rank.0": cachedirComplete, "format.0": cachedirFormat, "gen.0": gen})
				if kind == "compile" {
					src, srcErr := json.Marshal(webhook.NSColdSource{Spec: webhook.NSColdSpecOf(pod, 0), Engine: webhook.NSColdEngine{UID: 2000}})
					if srcErr != nil {
						t.Fatal(srcErr)
					}
					gen = gen[:32]
					id = webhook.NSColdCaptureID(key, 0, gen)
					cm = record(nsColdRecordName(key), map[string]string{"rank.0": cachedirComplete, "bytes.0": "7", "gen.0": gen, "source.0": string(src)})
				}
				cm.Namespace = a.criuFailedNamespace()
				if _, createErr := kc.CoreV1().ConfigMaps(cm.Namespace).Create(ctx, &cm, metav1.CreateOptions{}); createErr != nil {
					t.Fatal(createErr)
				}
				gate := mut.NamespaceCapture.DriverGate
				mut.NamespaceCapture.DriverGate = func(ctx context.Context) string {
					why := gate(ctx)
					first := true
					kc.PrependReactor("get", "namespaces", func(ktest.Action) (bool, runtime.Object, error) {
						n := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: ns, UID: "ns-uid", Labels: map[string]string{"function-version-id": "version"}}}
						switch change {
						case "function":
							n.Labels["function-version-id"] = "other"
						case "uid":
							n.UID = "replacement"
						case "tenant":
							n.Labels["account"] = "other"
						case "deleting":
							now := metav1.Now()
							n.DeletionTimestamp = &now
						case "retry":
							if first {
								first = false
								return true, nil, apierrors.NewServiceUnavailable("brief outage")
							}
						case "unavailable":
							return true, nil, apierrors.NewServiceUnavailable("outage")
						}
						return true, n, nil
					})
					return why
				}
				ops, err := mut.Mutate(ctx, pod)
				if err != nil {
					t.Fatal(err)
				}
				b, err := json.Marshal(ops)
				if err != nil {
					t.Fatal(err)
				}
				patch := string(b)
				want := change == "same" || change == "retry"
				if seeded := strings.Contains(patch, id); seeded != want {
					t.Errorf("seeded=%v after %s, want %v", seeded, change, want)
				}
				if kind == "driver" && (!strings.Contains(patch, `"driver"`) || strings.Contains(patch, "nvsnap-gpushare-lib") || strings.Contains(patch, string(capturehold.Condition))) {
					t.Error("a seed lookup lost the driver refusal or enabled gpushare or a hold")
				}
			})
		}
	}
}

func TestAdmissionRechecksRestoreScope(t *testing.T) {
	const ns, uri = "owner", "cache://rank"
	a, kc := driverGateBed(t, ns)
	a.seedDrivers(610)
	mut := &webhook.Mutator{}
	a.wireCRIUAdmission(mut)
	ctx := a.withAdmissionNamespace(t.Context(), ns)
	scope, err := a.criuGroupScope(ctx, ns)
	if err != nil {
		t.Fatal(err)
	}
	key := criuGroupKeyDriver(uri, scope, a.keyDriver(ctx))
	cm := record(criuGroupConfigMapName(key), map[string]string{"state": "complete", "size": "1", "checkpoint.0": "c0"})
	cm.Namespace = a.criuFailedNamespace()
	if _, err = kc.CoreV1().ConfigMaps(cm.Namespace).Create(ctx, &cm, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, ok := mut.CRIUGroups(ctx, ns, uri, ""); !ok {
		t.Fatal("matching group missing")
	}
	n, err := kc.CoreV1().Namespaces().Get(ctx, ns, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	n.Labels["function-version-id"] = "other"
	if _, err = kc.CoreV1().Namespaces().Update(ctx, n, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, ok := mut.CRIUGroups(ctx, ns, uri, ""); ok {
		t.Error("selected the previous owner's group")
	}
	if got, lookupErr := mut.CRIUScope(ctx, ns); lookupErr == nil && got == scope {
		t.Error("selected the previous owner's explicit restore scope")
	}
}

func TestAdmissionRechecksRefusalOwner(t *testing.T) {
	a, kc := fallbackAgent(t)
	ctx := a.withAdmissionNamespace(t.Context(), "fn")
	if _, err := a.criuGroupScope(ctx, "fn"); err != nil {
		t.Fatal(err)
	}
	member := func(value string) *corev1.Pod {
		return stamped(stsRank("eng-0", "0", "1", "sts-c", true), "", corev1.EnvVar{Name: "DYN_NAMESPACE_WORKER_SUFFIX", Value: value})
	}
	reconfigFallbackRecord(t, a, criuGroupStateFailed, member("a1"))
	name := criuGroupConfigMapName(fnKey(t, a))
	n, err := kc.CoreV1().Namespaces().Get(ctx, "fn", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	n.Labels = map[string]string{"function-version-id": "other"}
	if _, err = kc.CoreV1().Namespaces().Update(ctx, n, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if fb, ok := a.criuFallbackFor(ctx, "fn", "cache://cfg", 0, webhook.ProcessConfig(member("b7"))); !ok || fb.Capture != "" {
		t.Errorf("expected unseeded fallback after namespace changed, got %+v, %v", fb, ok)
	}
	if getRecord(t, a, name)[groupReconfiguredKey] != "" {
		t.Error("a different owner marked the previous owner's record reconfigured")
	}
}
