// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The independent review's hostile tests of the restored-pod watch entries
// (#3989, pass 16), kept as regression tests.

package agent

import (
	"context"
	"strconv"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	kruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

func rev3989KillEngine(t *testing.T, b *crossBed, ns string, worker *corev1.Pod) {
	t.Helper()
	shell := startProc(t, "sh", "-c", "exec sleep 30")
	root := startProc(t, "sleep", "30")
	start, err := procStartTime("/proc", root.Process.Pid)
	if err != nil {
		t.Fatal(err)
	}
	b.a.runtime = pidRuntime{pid: procPID(shell), id: "ctr-" + ns}
	b.a.config.CheckpointDir = t.TempDir()
	if err := b.c.recordRestoredRoot("ctr-"+ns, restoredRoot{PID: root.Process.Pid, Start: start, Namespace: ns, Pod: worker.Name}); err != nil {
		t.Fatal(err)
	}
	_ = root.Process.Kill()
	_, _ = root.Process.Wait()
}

// H1: the capture's record is retired (deleted) after a and b restored
// from it. a's engine dies: a must still be probed and its route removed.
func TestRev3989p16_RetiredRecordInstanceStillWatched(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	e := &nsRestoreEngine{n: &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}, log: quietEntry()}
	phA := restoreCaptureInto(t, b, e, "a")
	_ = restoreCaptureInto(t, b, e, "b")
	if err := b.kc.CoreV1().ConfigMaps(b.a.criuFailedNamespace()).Delete(ctx, criuGroupConfigMapName(b.rec.Key), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	workerA, err := b.kc.CoreV1().Pods("a").Get(ctx, phA[len(phA)-1].Name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	rev3989KillEngine(t, b, "a", workerA)
	b.c.considerRestored(ctx, workerA)
	deadline := time.Now().Add(5 * time.Second)
	for registrations(t, b, "a") != 0 {
		if time.Now().After(deadline) {
			t.Fatal("record retired: a's dead engine keeps its route")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if n := registrations(t, b, "b"); n != 1 {
		t.Errorf("b registrations %d, want 1", n)
	}
}

// H2: a recapture rewrites the record (new restoredPods, verifying):
// a's pods still resolve to their own entry.
func TestRev3989p16_RecaptureKeepsInstanceWatched(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	e := &nsRestoreEngine{n: &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}, log: quietEntry()}
	phA := restoreCaptureInto(t, b, e, "a")
	if err := b.c.updateGroupRecord(ctx, b.rec.Key, func(d map[string]string) bool {
		d["state"], d[groupRestoredPodsKey] = criuGroupStateVerifying, ""
		return true
	}); err != nil {
		t.Fatal(err)
	}
	for _, p := range phA {
		cur, _ := b.kc.CoreV1().Pods("a").Get(ctx, p.Name, metav1.GetOptions{})
		if _, ok, err := b.c.restoredBy(ctx, cur); err != nil || !ok {
			t.Errorf("%s unwatched after recapture: ok=%v err=%v", p.Name, ok, err)
		}
	}
}

// H3: the v2 Complete whose watch entries cannot be written publishes no
// route and marks no pod restored (fail-safe, invariant 4).
func TestRev3989p16_CompleteUnwatchedPublishesNothing(t *testing.T) {
	old := groupRecordRetry
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Millisecond, time.Millisecond, 20*time.Millisecond
	t.Cleanup(func() { groupRecordRetry = old })
	b := newCrossBed(t)
	ctx := context.Background()
	e := &nsRestoreEngine{n: &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}, log: quietEntry()}
	n := 0
	b.kc.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, kruntime.Object, error) {
		if cm, ok := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap); ok && strings.HasPrefix(cm.Name, restoredWatchPrefix) {
			n++
			if n >= 2 { // the first pod's entry lands, the second fails: a partial write
				return true, nil, apierrors.NewServiceUnavailable("down")
			}
		}
		return false, nil, nil
	})
	view, _, _ := b.rec.For("a")
	var ph []*corev1.Pod
	for i, id := range view.Checkpoints {
		p := b.placeholder("a", "ph-"+id, strconv.Itoa(i), id, id == "ck-w")
		p.Spec.NodeName = "n"
		if _, err := b.kc.CoreV1().Pods("a").Create(ctx, p, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		ph = append(ph, p)
	}
	err := e.Complete(ctx, view, ph, time.Now(), func(context.Context) (bool, error) { return true, nil })
	if err == nil {
		t.Fatal("Complete succeeded with its watch entries unwritten")
	}
	if r := registrations(t, b, "a"); r != 0 {
		t.Errorf("%d routes published for an unwatched restore", r)
	}
	pods, _ := b.kc.CoreV1().Pods("a").List(ctx, metav1.ListOptions{})
	for _, p := range pods.Items {
		if p.Annotations[webhook.CRIURestoredAnnotation] != "" {
			t.Errorf("%s marked restored while unwatched", p.Name)
		}
	}
}

// H4: an entry whose name is taken by another pod's entry (a hash
// collision, or any stale/foreign object with that name) is overwritten
// unconditionally: the AlreadyExists branch never checks data["uid"].
func TestRev3989p16_AlreadyExistsOverwritesAnotherPodsEntry(t *testing.T) {
	ctx := context.Background()
	uid := types.UID("u-mine")
	other := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: restoredWatchName(uid), Namespace: "nvsnap-system",
		Labels: map[string]string{"app.kubernetes.io/component": restoredWatchComponent}},
		Data: map[string]string{"uid": "u-other", "record": "k-other", "container": "main", "node": "n9"}}
	kc := fake.NewSimpleClientset(other)
	a := &Agent{kubeClient: kc, log: quietLog()}
	c := a.criuRestorer()
	p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "p", UID: uid,
		Annotations: map[string]string{webhook.CRIURestoreContainerAnnotation: "main"}}, Spec: corev1.PodSpec{NodeName: "n1"}}
	err := c.recordRestoredWatches(ctx, "k1", []*corev1.Pod{p})
	got, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, other.Name, metav1.GetOptions{})
	if err == nil && got.Data["uid"] != "u-other" {
		t.Errorf("another pod's entry (uid u-other) was overwritten by u-mine's: %v", got.Data)
	}
}

// H5: API cost of one agent's sweep: one Node GET per distinct foreign
// node, every sweep, on every agent (O(nodes^2) cluster-wide).
func TestRev3989p16_SweepNodeGetsPerForeignNode(t *testing.T) {
	ctx := context.Background()
	kc := fake.NewSimpleClientset()
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.NodeName = "n0"
	c := a.criuRestorer()
	const nodes = 50
	for i := 1; i <= nodes; i++ {
		name := "n" + strconv.Itoa(i)
		if _, err := kc.CoreV1().Nodes().Create(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: name}}, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "p" + name, UID: types.UID("u" + name),
			Annotations: map[string]string{webhook.CRIURestoreContainerAnnotation: "main"}}, Spec: corev1.PodSpec{NodeName: name}}
		if err := c.recordRestoredWatches(ctx, "k1", []*corev1.Pod{p}); err != nil {
			t.Fatal(err)
		}
	}
	gets := 0
	kc.PrependReactor("get", "nodes", func(k8stesting.Action) (bool, kruntime.Object, error) { gets++; return false, nil, nil })
	c.sweepRestoredWatches(ctx, nil, time.Now())
	t.Logf("one sweep by one agent: %d node GETs for %d foreign nodes", gets, nodes)
	if gets > 1 {
		t.Errorf("one sweep issued %d node GETs (one per foreign node); a cluster of N agents issues ~N^2 per sweep interval", gets)
	}
}

// H6: the foreign-node branch deletes on node NotFound without checking
// the pod: a live pod whose Node object is briefly absent (deleted and
// re-registered) loses its watch entry for good.
func TestRev3989p16_NodeNotFoundButPodLiveLosesWatch(t *testing.T) {
	ctx := context.Background()
	live := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "live", UID: "u-live",
		Annotations: map[string]string{webhook.CRIURestoreContainerAnnotation: "main"}}, Spec: corev1.PodSpec{NodeName: "n2"}}
	kc := fake.NewSimpleClientset(live) // no Node n2 object (re-registering)
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.NodeName = "n1"
	c := a.criuRestorer()
	if err := c.recordRestoredWatches(ctx, "k1", []*corev1.Pod{live}); err != nil {
		t.Fatal(err)
	}
	c.sweepRestoredWatches(ctx, nil, time.Now())
	if _, ok, _ := c.restoredWatchOf(ctx, live.UID); !ok {
		t.Error("the entry of a live pod (Get finds it, same UID) was removed because its Node object was NotFound")
	}
}

// H7: the own-node grace is measured against the writer's clock: an
// entry written by a driver agent whose clock is 11 min behind, for a pod
// admitted after this node's pod list, is deleted at once.
func TestRev3989p16_SkewedWriterClockDeletesFreshEntry(t *testing.T) {
	ctx := context.Background()
	kc := fake.NewSimpleClientset()
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.NodeName = "n1"
	c := a.criuRestorer()
	p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "fresh", UID: "u-fresh",
		Annotations: map[string]string{webhook.CRIURestoreContainerAnnotation: "main"}}, Spec: corev1.PodSpec{NodeName: "n1"}}
	if err := c.recordRestoredWatches(ctx, "k1", []*corev1.Pod{p}); err != nil {
		t.Fatal(err)
	}
	cms := kc.CoreV1().ConfigMaps("nvsnap-system")
	cm, _ := cms.Get(ctx, restoredWatchName(p.UID), metav1.GetOptions{})
	cm.Data["at"] = time.Now().Add(-11 * time.Minute).UTC().Format(time.RFC3339)
	_, _ = cms.Update(ctx, cm, metav1.UpdateOptions{})
	c.sweepRestoredWatches(ctx, nil /* listed before the pod existed */, time.Now())
	if _, ok, _ := c.restoredWatchOf(ctx, p.UID); !ok {
		t.Log("entry deleted: grace relies on cross-node clock agreement (writer vs sweeper)")
		t.Fail()
	}
}

// H8: single-namespace regression check. A verified capture with failed
// restores, restored into one namespace whose pods served in a completed
// session: the count is cleared (instance == last).
func TestRev3989p16_SingleNamespaceServedClearsFailures(t *testing.T) {
	key := nscapture.RecordKeyPrefix + "single"
	rec := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: "nvsnap-system"},
		Data: map[string]string{"state": nscapture.StateComplete, groupRestoredPodsKey: "u-a0/main,u-a1/main", groupRestoreFailuresKey: "1"}}
	kc := fake.NewSimpleClientset(rec)
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.CheckpointDir = t.TempDir()
	sess := restoredSession(t, a.namespaceCapture(), "a", key, true)
	r := restoredPod("a0", time.Now().Add(-time.Hour), time.Now().Add(-30*time.Minute))
	r.Namespace, r.UID = "a", "u-a0"
	r.Annotations[nscapture.SessionAnnotation] = key
	r.Annotations[nscapture.SessionIDAnnotation] = nscapture.SessionID(sess)
	r.Status.Phase = corev1.PodRunning
	r1 := restoredPod("a1", time.Now().Add(-time.Hour), time.Now().Add(-30*time.Minute))
	r1.Namespace, r1.UID = "a", "u-a1"
	r1.Status.Phase = corev1.PodRunning
	for _, p := range []*corev1.Pod{&r, &r1} {
		if _, err := kc.CoreV1().Pods("a").Create(context.Background(), p, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	c := a.criuRestorer()
	c.considerVerify(context.Background(), &r, restoredRef{container: "main", group: key, instance: "u-a0/main,u-a1/main"})
	got, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(context.Background(), rec.Name, metav1.GetOptions{})
	if got.Data[groupRestoreFailuresKey] != "" {
		t.Errorf("single-namespace restore served; failures %q not cleared", got.Data[groupRestoreFailuresKey])
	}
}

// H9: single-namespace deadline still fires for a verified capture.
func TestRev3989p16_SingleNamespaceDeadlineFires(t *testing.T) {
	key := nscapture.RecordKeyPrefix + "single2"
	r := restoredPod("a0", time.Now().Add(-restoredServeDeadline-time.Minute), time.Time{})
	r.Namespace, r.UID = "a", "u-a0"
	r.Annotations[nscapture.SessionAnnotation] = key
	r.Status.Phase = corev1.PodRunning
	rec := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: "nvsnap-system"},
		Data: map[string]string{"state": nscapture.StateComplete, groupRestoredPodsKey: "u-a0/main"}}
	kc := fake.NewSimpleClientset(&r, rec)
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.CheckpointDir = t.TempDir()
	c := a.criuRestorer()
	c.considerVerify(context.Background(), &r, restoredRef{container: "main", group: key, instance: "u-a0/main"})
	if _, err := kc.CoreV1().Pods("a").Get(context.Background(), "a0", metav1.GetOptions{}); err == nil {
		t.Error("single-namespace restore past its deadline was left")
	}
}

var _ = schema.GroupVersionResource{}
