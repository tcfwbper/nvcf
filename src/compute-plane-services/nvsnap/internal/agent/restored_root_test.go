// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"os/exec"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

func startProc(t *testing.T, args ...string) *exec.Cmd {
	t.Helper()
	cmd := exec.Command(args[0], args[1:]...)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill(); _, _ = cmd.Process.Wait() })
	return cmd
}

// The restored engine is the restored process tree. A CUDA sidecar sharing
// the pod's pid namespace that outlives a dead restored root does not keep
// the engine "running": the watch checks the recorded root (pid and start
// time) and reports it gone at once.
func TestRestoredEngineGoneSidecarDoesNotMask(t *testing.T) {
	ph := startProc(t, "sh", "-c", "exec sleep 30") // the placeholder's shell
	sidecar := startProc(t, "sleep", "30")          // a CUDA sidecar: a GPU process of the pod
	root := startProc(t, "sleep", "30")             // the restored tree's root
	start, err := procStartTime("/proc", root.Process.Pid)
	if err != nil {
		t.Fatal(err)
	}
	a := &Agent{log: logrus.New(), runtime: pidRuntime{pid: procPID(ph), id: "ctr-1"},
		findGPUProcesses: func(context.Context) ([]int, error) { return []int{sidecar.Process.Pid}, nil }}
	a.config.CheckpointDir = t.TempDir()
	c := a.criuRestorer()
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-a", Name: "p0", UID: "u0",
		Annotations: map[string]string{webhook.CRIURestoredAnnotation: time.Now().Add(-time.Minute).UTC().Format(time.RFC3339)}},
		Status: corev1.PodStatus{Phase: corev1.PodRunning}}
	ctx := context.Background()
	if err := c.recordRestoredRoot("ctr-1", restoredRoot{PID: root.Process.Pid, Start: start, Namespace: "sr-a", Pod: "p0"}); err != nil {
		t.Fatal(err)
	}
	if reason, _ := c.restoredEngineGone(ctx, pod, "main"); reason != "" {
		t.Fatalf("a live restored root read as gone: %s", reason)
	}
	_ = root.Process.Kill()
	_, _ = root.Process.Wait()
	reason, sure := c.restoredEngineGone(ctx, pod, "main")
	if reason == "" || !sure {
		t.Fatalf("dead restored root with a GPU sidecar alive: reason %q sure %v; want gone at once", reason, sure)
	}
	// Another restore into a later container of the pod has its own record.
	c.dropRestoredRoot("ctr-1")
	if _, ok := c.restoredRootOf("ctr-1"); ok {
		t.Fatal("the record was not dropped")
	}
}

// Records of containers whose pods left the node are swept.
func TestSweepRestoredRoots(t *testing.T) {
	a := &Agent{log: logrus.New()}
	a.config.CheckpointDir = t.TempDir()
	c := a.criuRestorer()
	_ = c.recordRestoredRoot("here", restoredRoot{PID: 1, Start: 1, Namespace: "sr-a", Pod: "p0"})
	_ = c.recordRestoredRoot("gone", restoredRoot{PID: 1, Start: 1, Namespace: "sr-a", Pod: "p1"})
	c.sweepRestoredRoots(map[string]bool{"sr-a/p0": true})
	if _, ok := c.restoredRootOf("here"); !ok {
		t.Error("a record of a pod on the node was swept")
	}
	if _, ok := c.restoredRootOf("gone"); ok {
		t.Error("a record of a pod gone from the node was kept")
	}
	if err := c.recordRestoredRoot("../x", restoredRoot{PID: 1, Start: 1}); err == nil {
		t.Error("a container ID that is not a file name was accepted")
	}
}

// A namespace restore that never serves within its window ends the
// session: the failure is recorded and every pod of the session deleted,
// so its controllers recreate them cold.
func TestNamespaceRestoreNeverServedEndsTheSession(t *testing.T) {
	key := nscapture.RecordKeyPrefix + "never"
	restored := time.Now().Add(-restoredServeDeadline - time.Minute)
	pod := func(name string) *corev1.Pod {
		r := restoredPod(name, restored, time.Time{})
		r.Namespace = "fn"
		r.Annotations[nscapture.SessionAnnotation] = key
		r.Annotations[webhook.CRIUGroupAnnotation] = key
		r.Annotations[webhook.CRIURestoreAnnotation] = "ck-" + name
		r.Status.Phase = corev1.PodRunning
		return &r
	}
	p0, p1 := pod("p0"), pod("p1")
	other := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "x"}}
	rec := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: "nvsnap-system"},
		Data: map[string]string{"state": nscapture.StateVerifying, "sourceNamespace": "fn", groupRestoredPodsKey: "p0/main,p1/main"}}
	kc := fake.NewSimpleClientset(p0, p1, other, rec)
	a := &Agent{kubeClient: kc, log: logrus.New()}
	a.config.CheckpointDir = t.TempDir()
	c := a.criuRestorer()
	c.considerVerify(context.Background(), p0, restoredRef{container: "main", group: key})
	if left := remainingPods(t, kc); len(left) != 1 || left[0] != "x" {
		t.Fatalf("pods left = %v; the session's pods must all go", left)
	}
}

// A namespace restore from a verified capture (a later deploy) that never
// serves within the window ends its session too: a namespace must not sit
// NotReady behind a hung restore. The capture keeps its failure budget
// (endNamespaceRestore).
func TestNamespaceRestoreOfAVerifiedCaptureNeverServedEndsTheSession(t *testing.T) {
	key := nscapture.RecordKeyPrefix + "verified"
	restored := time.Now().Add(-restoredServeDeadline - time.Minute)
	r := restoredPod("p0", restored, time.Time{})
	r.Namespace = "fn"
	r.Annotations[nscapture.SessionAnnotation] = key
	r.Annotations[webhook.CRIUGroupAnnotation] = key
	r.Status.Phase = corev1.PodRunning
	rec := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: "nvsnap-system"},
		Data: map[string]string{"state": nscapture.StateComplete, groupRestoredPodsKey: "p0/main"}}
	kc := fake.NewSimpleClientset(&r, rec)
	a := &Agent{kubeClient: kc, log: logrus.New()}
	a.config.CheckpointDir = t.TempDir()
	a.criuRestorer().considerVerify(context.Background(), &r, restoredRef{container: "main", group: key, instance: "p0/main"})
	if left := remainingPods(t, kc); len(left) != 0 {
		t.Fatalf("pods left = %v; the hung session must end", left)
	}
	// Still within the window: nothing happens.
	r2 := restoredPod("p1", time.Now().Add(-time.Minute), time.Time{})
	r2.Namespace = "fn"
	r2.Annotations[nscapture.SessionAnnotation] = key
	r2.Status.Phase = corev1.PodRunning
	rec2 := rec.DeepCopy()
	rec2.Data[groupRestoredPodsKey] = "p1/main"
	kc2 := fake.NewSimpleClientset(&r2, rec2)
	b := &Agent{kubeClient: kc2, log: logrus.New()}
	b.config.CheckpointDir = t.TempDir()
	b.criuRestorer().considerVerify(context.Background(), &r2, restoredRef{container: "main", group: key, instance: "p1/main"})
	if left := remainingPods(t, kc2); len(left) != 1 {
		t.Fatalf("pods left = %v; a restore within its window is left alone", left)
	}
}
