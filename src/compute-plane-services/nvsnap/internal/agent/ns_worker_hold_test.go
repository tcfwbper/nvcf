// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

func heldPod(name, node string, deadline time.Time, age time.Duration) *corev1.Pod {
	return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-a", Name: name, CreationTimestamp: metav1.NewTime(time.Now().Add(-age)),
		Annotations: map[string]string{nscapture.HoldAnnotation: nscapture.FormatHold(deadline)}},
		Spec: corev1.PodSpec{NodeName: node}}
}

func holdOf(t *testing.T, kc *fake.Clientset, name string) (time.Time, bool) {
	t.Helper()
	p, err := kc.CoreV1().Pods("sr-a").Get(context.Background(), name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	return nscapture.HoldDeadline(p)
}

// The agent renews a pod's hold to HoldLease ahead once a minute has passed
// since the last renewal, and stops renewing a pod held longer than any
// capture takes; a decided namespace's pods carry no hold, so nothing is
// renewed there.
func TestWorkerHoldRenewal(t *testing.T) {
	now := time.Now()
	due := heldPod("due", "node-a", now.Add(time.Minute), time.Minute)
	fresh := heldPod("fresh", "node-a", now.Add(nscapture.HoldLease-30*time.Second), time.Minute)
	old := heldPod("old", "node-a", now.Add(time.Minute), nsWorkerHoldLimit+time.Minute)
	none := heldPod("none", "node-a", now, time.Minute)
	delete(none.Annotations, nscapture.HoldAnnotation)
	kc := fake.NewSimpleClientset(due, fresh, old, none)
	n := &nsCapture{a: &Agent{kubeClient: kc, log: logrus.New()}}
	for _, p := range []*corev1.Pod{due, fresh, old, none} {
		n.renewWorkerHold(context.Background(), p)
	}
	if d, _ := holdOf(t, kc, "due"); d.Before(now.Add(nscapture.HoldLease-5*time.Second)) || d.After(now.Add(nscapture.HoldLease+5*time.Second)) {
		t.Errorf("due: renewed to %s, want now+%s", d, nscapture.HoldLease)
	}
	if d, _ := holdOf(t, kc, "fresh"); !d.Equal(now.Add(nscapture.HoldLease - 30*time.Second).Truncate(time.Second)) {
		t.Errorf("fresh: changed to %s", d)
	}
	if d, _ := holdOf(t, kc, "old"); !d.Equal(now.Add(time.Minute).Truncate(time.Second)) {
		t.Errorf("old: renewed past the limit to %s", d)
	}
	if _, ok := holdOf(t, kc, "none"); ok {
		t.Error("none: a hold was added")
	}
}

// A renewal never brings back a hold the decision cleared meanwhile: it
// applies only while the hold it read is still there.
func TestWorkerHoldRenewalLosesToRelease(t *testing.T) {
	p := heldPod("w", "node-a", time.Now().Add(time.Minute), time.Minute)
	kc := fake.NewSimpleClientset(p)
	n := &nsCapture{a: &Agent{kubeClient: kc, log: logrus.New()}}
	e := &nsEngine{n: n, log: logrus.NewEntry(logrus.New())}
	if err := e.ReleaseWorkers(context.Background(), "sr-a"); err != nil {
		t.Fatal(err)
	}
	n.renewWorkerHold(context.Background(), p) // p as read before the release
	if _, ok := holdOf(t, kc, "w"); ok {
		t.Fatal("the renewal brought the hold back")
	}
}

// Release clears the hold on every pod of the namespace that has one, on
// any node, and leaves other annotations.
func TestReleaseWorkers(t *testing.T) {
	a := heldPod("a", "node-a", time.Now().Add(time.Minute), time.Minute)
	a.Annotations["keep"] = "1"
	b := heldPod("b", "node-b", time.Now().Add(time.Minute), time.Minute)
	other := heldPod("x", "node-a", time.Now().Add(time.Minute), time.Minute)
	other.Namespace = "sr-b"
	kc := fake.NewSimpleClientset(a, b, other)
	e := &nsEngine{n: &nsCapture{a: &Agent{kubeClient: kc, log: logrus.New()}}, log: logrus.NewEntry(logrus.New())}
	if err := e.ReleaseWorkers(context.Background(), "sr-a"); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a", "b"} {
		if _, ok := holdOf(t, kc, name); ok {
			t.Errorf("%s still held", name)
		}
	}
	got, _ := kc.CoreV1().Pods("sr-a").Get(context.Background(), "a", metav1.GetOptions{})
	if got.Annotations["keep"] != "1" {
		t.Error("other annotations were dropped")
	}
	x, _ := kc.CoreV1().Pods("sr-b").Get(context.Background(), "x", metav1.GetOptions{})
	if _, ok := nscapture.HoldDeadline(x); !ok {
		t.Error("another namespace's hold was cleared")
	}
}

// The worker's state is read through /proc/<pid>/root on its node; no file
// is "not present", not an error.
func TestWorkerStateFile(t *testing.T) {
	proc := t.TempDir()
	if _, present, err := workerStateAt(proc, 42); present || err != nil {
		t.Fatalf("no file: present %v err %v", present, err)
	}
	dir := filepath.Join(proc, strconv.Itoa(42), "root", nscapture.WorkerStateDir)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, nscapture.WorkerStateFile), []byte(`{"held":true,"since":"2026-12-06T12:00:00Z"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	st, present, err := workerStateAt(proc, 42)
	if err != nil || !present || !st.Held || !st.Since.Equal(time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)) {
		t.Fatalf("%+v %v %v", st, present, err)
	}
	if err := os.WriteFile(filepath.Join(dir, nscapture.WorkerStateFile), []byte(`{not json`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := workerStateAt(proc, 42); err == nil {
		t.Fatal("a malformed state is an error (the namespace falls back)")
	}
}

// A worker on another node is read through its node's agent.
func TestWorkerStatePeer(t *testing.T) {
	proc := t.TempDir()
	dir := filepath.Join(proc, "7", "root", nscapture.WorkerStateDir)
	_ = os.MkdirAll(dir, 0o755)
	_ = os.WriteFile(filepath.Join(dir, nscapture.WorkerStateFile), []byte(`{"held":true,"since":"2026-12-06T12:00:00Z"}`), 0o644)
	a := &Agent{log: logrus.New(), runtime: pidRuntime{pid: 7}}
	old := workerProcBase
	workerProcBase = func() string { return proc }
	defer func() { workerProcBase = old }()
	r := mux.NewRouter()
	r.HandleFunc("/v1/pods/{namespace}/{pod}/worker-state", a.workerStateHandler).Methods("GET")
	srv := httptest.NewServer(r)
	defer srv.Close()
	st, present, err := fetchWorkerState(context.Background(), srv.URL, "sr-a", "utils", "utils")
	if err != nil || !present || !st.Held {
		t.Fatalf("%+v %v %v", st, present, err)
	}
	_ = os.Remove(filepath.Join(dir, nscapture.WorkerStateFile))
	if _, present, err := fetchWorkerState(context.Background(), srv.URL, "sr-a", "utils", "utils"); present || err != nil {
		t.Fatalf("no file: present %v err %v", present, err)
	}
	// Through nsEngine: a pod on another node is asked of its agent.
	host, port, _ := strings.Cut(strings.TrimPrefix(srv.URL, "http://"), ":")
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-b"},
		Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: host}}}}
	_ = os.WriteFile(filepath.Join(dir, nscapture.WorkerStateFile), []byte(`{"held":true,"since":"2026-12-06T12:00:00Z"}`), 0o644)
	local := &Agent{log: logrus.New(), kubeClient: fake.NewSimpleClientset(node), config: Config{NodeName: "node-a", ListenAddr: ":" + port},
		runtime: pidRuntime{pid: 999999}}
	e := &nsEngine{n: &nsCapture{a: local}, log: logrus.NewEntry(logrus.New())}
	remote := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-a", Name: "utils"}, Spec: corev1.PodSpec{NodeName: "node-b"}}
	if st, present, err := e.WorkerState(context.Background(), remote, "utils"); err != nil || !present || !st.Held {
		t.Fatalf("through the peer: %+v %v %v", st, present, err)
	}
	srv.Config.Handler = http.NotFoundHandler()
	if _, _, err := fetchWorkerState(context.Background(), srv.URL, "sr-a", "utils", "utils"); err == nil {
		t.Fatal("an agent that cannot answer is an error (the namespace falls back)")
	}
}

// The excluded utils pod of a Helm function is renewed by its node's agent
// like any held worker, and its pod events drive attempts of its namespace.
func TestConsiderNamespaceRenewsTheUtilsWorker(t *testing.T) {
	utils := heldPod("utils", "node-a", time.Now().Add(30*time.Second), time.Minute)
	utils.Namespace = "sr-hold"
	utils.Spec.Containers = []corev1.Container{{Name: "utils", Env: []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i"}}}}
	kc := fake.NewSimpleClientset(utils,
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-hold", Labels: map[string]string{"function-version-id": "fv-1"}}})
	a := newTestAgent(t, t.TempDir())
	a.kubeClient = kc
	a.config.NodeName = "node-a"
	n := a.namespaceCapture()
	n.next.Store("sr-hold", time.Now().Add(time.Hour)) // no attempt runs here
	if !a.criuRestorer().considerNamespace(context.Background(), utils) {
		t.Fatal("not namespace capture's")
	}
	got, _ := kc.CoreV1().Pods("sr-hold").Get(context.Background(), "utils", metav1.GetOptions{})
	if d, ok := nscapture.HoldDeadline(got); !ok || time.Until(d) < nscapture.HoldLease-10*time.Second {
		t.Fatalf("not renewed: %v %v", d, ok)
	}
}

// A structural refusal holds for the configuration under the flags and
// the agent build that found it: turning nixl-pause or gpushareIBV on, or
// an agent whose preflight changed, tries it again; nothing changed, it
// stays refused.
func TestNSStructuralRefusalTriedAgainWhenWhatDecidedItChanges(t *testing.T) {
	old := agentBuildID
	t.Cleanup(func() { agentBuildID = old })
	build := "agent-1"
	agentBuildID = func() string { return build }

	const key = "ns2-glm"
	a := &Agent{config: Config{}, log: logrus.New()}
	e := &nsEngine{n: &nsCapture{a: a}, log: logrus.NewEntry(logrus.New())}
	refused := e.Sticky(key)
	a.kubeClient = fake.NewSimpleClientset(&corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: a.criuFailedNamespace()},
		Data: map[string]string{nsRefusalClassKey: string(nscapture.Structural), nsRefusedStickyKey: refused,
			"reason": "transport: rdma"},
	})
	blocks := func() string {
		t.Helper()
		why, _, err := e.RecordBlocks(context.Background(), key, e.Sticky(key))
		if err != nil {
			t.Fatal(err)
		}
		return why
	}
	if blocks() == "" {
		t.Fatal("nothing changed, and the structural refusal did not hold")
	}
	for name, change := range map[string]func(){
		"nixlPause on":  func() { a.config.Webhook.NIXLPause = true },
		"another agent": func() { build = "agent-2" },
	} {
		a.config.Webhook.NIXLPause, build = false, "agent-1"
		change()
		if why := blocks(); why != "" {
			t.Errorf("%s: still refused: %s", name, why)
		}
	}
}

// The Helm utils worker is deliberately outside the captured members.
// It can be replaced without changing the GPU snapshot of a refusal.
func TestCaptureDecisionReleasesReplacementWorker(t *testing.T) {
	ctx := t.Context()
	const ns = "sr-a"
	ctrl := true
	gpu := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "engine", UID: "same-engine",
			OwnerReferences: []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: "engine", UID: "rs", Controller: &ctrl}}},
		Spec: corev1.PodSpec{NodeName: "n1", Containers: []corev1.Container{{Name: "main", Image: "example/engine", Command: []string{"serve"},
			Resources: corev1.ResourceRequirements{Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}}}}},
		Status: corev1.PodStatus{Phase: corev1.PodRunning},
	}
	kc := fake.NewSimpleClientset(gpu, &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: ns, UID: "ns-uid", Labels: map[string]string{"function-version-id": "version"}}})
	a := &Agent{kubeClient: kc, log: quietLog(), config: Config{CheckpointDir: t.TempDir(), NodeName: "n1"}}
	n := a.namespaceCapture()
	pods := kc.CoreV1().Pods(ns)
	for i := range 2 {
		p := heldPod("utils", "n1", time.Now().Add(time.Minute), time.Minute)
		p.UID = types.UID("utils-" + strconv.Itoa(i))
		p.Spec.Containers = []corev1.Container{{Name: "utils", Env: []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i"}}}}
		if _, err := pods.Create(ctx, p, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		n.attempt(ctx, ns)
		if _, ok := n.decided.Load(ns); !ok {
			t.Fatal("GPU without fingerprint did not produce a decision")
		}
		n.renewWorkerHold(ctx, p)
		if _, held := holdOf(t, kc, p.Name); held {
			t.Fatalf("worker %d remained held after the refusal", i)
		}
		if err := pods.Delete(ctx, p.Name, metav1.DeleteOptions{}); err != nil {
			t.Fatal(err)
		}
	}
}
