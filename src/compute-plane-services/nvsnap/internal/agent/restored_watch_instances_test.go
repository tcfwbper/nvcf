// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"maps"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	kruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// restoreCaptureInto restores bed b's capture into namespace ns through
// the namespace restore engine's own writes (Complete, RecordRestored), as
// a driver does once the restore ran: placeholders Running and Ready on
// node "n", their routes written, marked restored, recorded.
func restoreCaptureInto(t *testing.T, b *crossBed, e *nsRestoreEngine, ns string) []*corev1.Pod {
	t.Helper()
	ctx := context.Background()
	view, ok, why := b.rec.For(ns)
	if !ok {
		t.Fatal(why)
	}
	ready := metav1.NewTime(time.Now().Add(-time.Minute))
	var ph []*corev1.Pod
	for i, id := range view.Checkpoints {
		p := b.placeholder(ns, "ph-"+id, strconv.Itoa(i), id, id == "ck-w")
		p.Spec.NodeName, p.Status.PodIP = "n", "10.2."+strconv.Itoa(len(ns))+"."+strconv.Itoa(i+4)
		p.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue, LastTransitionTime: ready}}
		p.Status.ContainerStatuses[0].Ready = true
		if _, err := b.kc.CoreV1().Pods(ns).Create(ctx, p, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		ph = append(ph, p)
	}
	yes := func(context.Context) (bool, error) { return true, nil }
	if err := e.Complete(ctx, view, ph, time.Now().Add(-time.Minute), yes); err != nil {
		t.Fatalf("complete the restore into %s: %v", ns, err)
	}
	if err := e.RecordRestored(ctx, view, ph, yes); err != nil {
		t.Fatalf("record the restore into %s: %v", ns, err)
	}
	return ph
}

// registrations returns how many DynamoWorkerMetadata objects ns has.
func registrations(t *testing.T, b *crossBed, ns string) int {
	t.Helper()
	l, err := b.a.dynClient.Resource(dynamoWorkerMetadata).Namespace(ns).List(context.Background(), metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	return len(l.Items)
}

// Pass-16 review P1. One capture restored into namespaces a and then b:
// a's engine dies while its container stays Ready. The agent probes a's
// restored engine, removes a's route and ends a's restore; b stays
// registered and watched. Before the fix the watch read the capture's
// record, whose restored pods b's restore had replaced, so a was never
// probed and kept its route.
func TestSecondRestoreOfACaptureKeepsTheFirstInstanceWatched(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	e := &nsRestoreEngine{n: &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}, log: quietEntry()}
	phA := restoreCaptureInto(t, b, e, "a")
	phB := restoreCaptureInto(t, b, e, "b")
	if registrations(t, b, "a") != 1 || registrations(t, b, "b") != 1 {
		t.Fatalf("registrations a=%d b=%d; want one worker route each", registrations(t, b, "a"), registrations(t, b, "b"))
	}
	workerA, err := b.kc.CoreV1().Pods("a").Get(ctx, phA[len(phA)-1].Name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	workerB, err := b.kc.CoreV1().Pods("b").Get(ctx, phB[len(phB)-1].Name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	// a's restored engine: its tree's root, recorded, then killed. The
	// container's shell lives on and the pod stays Ready.
	shell := startProc(t, "sh", "-c", "exec sleep 30")
	root := startProc(t, "sleep", "30")
	start, err := procStartTime("/proc", root.Process.Pid)
	if err != nil {
		t.Fatal(err)
	}
	b.a.runtime = pidRuntime{pid: procPID(shell), id: "ctr-a"}
	b.a.config.CheckpointDir = t.TempDir()
	if err := b.c.recordRestoredRoot("ctr-a", restoredRoot{PID: root.Process.Pid, Start: start, Namespace: "a", Pod: workerA.Name}); err != nil {
		t.Fatal(err)
	}
	_ = root.Process.Kill()
	_, _ = root.Process.Wait()

	b.c.considerRestored(ctx, workerA)
	deadline := time.Now().Add(5 * time.Second)
	for registrations(t, b, "a") != 0 {
		if time.Now().After(deadline) {
			t.Fatal("a's engine died and its route is still registered: the agent never probed a's restored engine")
		}
		time.Sleep(10 * time.Millisecond)
	}
	for time.Now().Before(deadline) {
		if _, busy := b.c.attempted.Load("watch/" + string(workerA.UID)); !busy {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if pods, _ := b.kc.CoreV1().Pods("a").List(ctx, metav1.ListOptions{}); len(pods.Items) != 0 {
		t.Errorf("%d pods left in a; its failed restore's pods must go", len(pods.Items))
	}
	if n := registrations(t, b, "b"); n != 1 {
		t.Errorf("b has %d registrations; b's route must stay", n)
	}
	if pods, _ := b.kc.CoreV1().Pods("b").List(ctx, metav1.ListOptions{}); len(pods.Items) != len(phB) {
		t.Errorf("%d pods left in b, want %d", len(pods.Items), len(phB))
	}
	if ref, ok, err := b.c.restoredBy(ctx, workerB); err != nil || !ok || ref.group != b.rec.Key {
		t.Errorf("b is no longer watched: %+v ok=%v err=%v", ref, ok, err)
	}
}

// A restore of the capture into b leaves a's watch entries as they are:
// each restore writes only its own pods' entries, and a rerun of b's
// completion (another driver) rewrites only b's. The capture's record
// names its last restore, which verification reads.
func TestRestoreLeavesAnotherInstancesWatchEntriesIntact(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	e := &nsRestoreEngine{n: &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}, log: quietEntry()}
	cms := b.kc.CoreV1().ConfigMaps(b.a.criuFailedNamespace())
	phA := restoreCaptureInto(t, b, e, "a")
	instanceA := ""
	for i, p := range phA {
		if i > 0 {
			instanceA += ","
		}
		instanceA += string(p.UID) + "/main"
	}
	versions := map[string]string{}
	for _, p := range phA {
		cm, err := cms.Get(ctx, restoredWatchName(p.UID), metav1.GetOptions{})
		if err != nil {
			t.Fatalf("a's pod %s has no watch entry: %v", p.Name, err)
		}
		versions[cm.Name] = cm.ResourceVersion
	}
	phB := restoreCaptureInto(t, b, e, "b")
	view, _, _ := b.rec.For("b")
	if err := e.Complete(ctx, view, phB, time.Time{}, func(context.Context) (bool, error) { return true, nil }); err != nil {
		t.Fatal(err)
	}
	for _, p := range phA {
		cm, err := cms.Get(ctx, restoredWatchName(p.UID), metav1.GetOptions{})
		if err != nil {
			t.Fatalf("b's restore removed a's entry for %s: %v", p.Name, err)
		}
		if cm.ResourceVersion != versions[cm.Name] {
			t.Errorf("b's restore rewrote a's entry for %s", p.Name)
		}
		w, ok, err := b.c.restoredWatchOf(ctx, p.UID)
		if err != nil || !ok || w.record != b.rec.Key || w.instance != instanceA || w.namespace != "a" || w.node != "n" {
			t.Errorf("a's entry for %s: %+v ok=%v err=%v", p.Name, w, ok, err)
		}
	}
	for _, p := range phB {
		if w, ok, _ := b.c.restoredWatchOf(ctx, p.UID); !ok || w.namespace != "b" {
			t.Errorf("b's pod %s: entry %+v ok=%v", p.Name, w, ok)
		}
	}
	rec, err := cms.Get(ctx, criuGroupConfigMapName(b.rec.Key), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got := rec.Data[groupRestoredPodsKey]; !strings.HasPrefix(got, string(phB[0].UID)+"/main,") || strings.Count(got, ",") != len(phB)-1 {
		t.Errorf("the record's restored pods %q; want b's, the last restore (verification)", rec.Data[groupRestoredPodsKey])
	}
}

// A namespace restore of a verified capture is held to its own deadline
// by its own pods, whichever restore of the capture came last: a's
// restore that never served ends though b restored after it. a serving
// while b is the record's last restore does not clear the capture's
// failed restores (those are b's to clear).
func TestNamespaceRestoreDeadlineIsPerInstance(t *testing.T) {
	key := nscapture.RecordKeyPrefix + "verified"
	pod := func(ns, name string, restored, readyAt time.Time) *corev1.Pod {
		r := restoredPod(name, restored, readyAt)
		r.Namespace, r.UID = ns, "u-"+r.UID
		r.Annotations[nscapture.SessionAnnotation] = key
		r.Status.Phase = corev1.PodRunning
		return &r
	}
	late := time.Now().Add(-restoredServeDeadline - time.Minute)
	a0 := pod("a", "a0", late, time.Time{})                         // never Ready
	b0 := pod("b", "b0", time.Now().Add(-time.Minute), time.Time{}) // within its window
	rec := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: "nvsnap-system"},
		Data: map[string]string{"state": nscapture.StateComplete, groupRestoredPodsKey: "u-b0/main"}}
	kc := fake.NewSimpleClientset(a0, b0, rec)
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.CheckpointDir = t.TempDir()
	c := a.criuRestorer()
	ctx := context.Background()
	c.considerVerify(ctx, b0, restoredRef{container: "main", group: key, instance: "u-b0/main"})
	c.considerVerify(ctx, a0, restoredRef{container: "main", group: key, instance: "u-a0/main"})
	if _, err := kc.CoreV1().Pods("a").Get(ctx, "a0", metav1.GetOptions{}); err == nil {
		t.Error("a's restore never served past its deadline and was left: b's restore is the record's last")
	}
	if _, err := kc.CoreV1().Pods("b").Get(ctx, "b0", metav1.GetOptions{}); err != nil {
		t.Errorf("b's restore within its window was ended: %v", err)
	}

	// a served; b is the record's last restore and has not: the capture's
	// failed restores stay.
	served := pod("a", "a1", time.Now().Add(-time.Hour), time.Now().Add(-30*time.Minute))
	rec2 := rec.DeepCopy()
	rec2.Data[groupRestoreFailuresKey] = "1"
	kc2 := fake.NewSimpleClientset(served, rec2)
	a2 := &Agent{kubeClient: kc2, log: quietLog()}
	a2.config.CheckpointDir = t.TempDir()
	c2 := a2.criuRestorer()
	c2.considerVerify(ctx, served, restoredRef{container: "main", group: key, instance: "u-a1/main"})
	got, _ := kc2.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if got.Data[groupRestoreFailuresKey] != "1" {
		t.Errorf("failed restores %q; another instance serving must not clear the last restore's", got.Data[groupRestoreFailuresKey])
	}
}

// v1GroupBed is groupFixture's two-rank instance with its restore stubbed
// to succeed: ranks Running on their nodes, restoring container "engine",
// registering in container discovery mode (routed only once the restore
// is done, from the record's registrations; c.a.dynClient holds them).
func v1GroupBed(t *testing.T) (*criuAutoRestorer, *fake.Clientset, *corev1.Pod, []*corev1.Pod) {
	t.Helper()
	noServiceAccount(t)
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	dynEnv := []corev1.EnvVar{{Name: "DYN_NAMESPACE", Value: "qwen"}, {Name: "DYN_DISCOVERY_BACKEND", Value: "kubernetes"}, {Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"}}
	srcDyn := fakeDyn()
	var sources []*corev1.Pod
	var ranks []*corev1.Pod
	for i, name := range []string{"kimi-0", "kimi-1"} {
		p, err := kc.CoreV1().Pods("fn").Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		p.Spec.Containers[1].Env = dynEnv
		p.Annotations[webhook.CRIURestoreContainerAnnotation] = "engine"
		p.Annotations[webhook.CRIUGroupOrdinalAnnotation] = strconv.Itoa(i)
		p.Annotations[webhook.CRIUGroupSizeAnnotation] = "2"
		p.Spec.NodeName = "node-" + name
		p.Status.Phase, p.Status.PodIP = corev1.PodRunning, "10.0.1."+strconv.Itoa(5+i)
		p.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine", State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}}}
		if p, err = kc.CoreV1().Pods("fn").Update(ctx, p, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			leader = p
		}
		ranks = append(ranks, p)
		src := p.DeepCopy()
		src.Namespace, src.UID, src.Status.PodIP = "src", types.UID("src-"+name), "10.0.0."+strconv.Itoa(i+5)
		sources = append(sources, src)
		if _, err := srcDyn.Resource(dynamoWorkerMetadata).Namespace("src").Create(ctx,
			workerCR("src", name, name, string(src.UID), true, workerSpecID(src.Status.PodIP, int64(1000+i))), metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	data, err := (&Agent{kubeClient: noServices(), dynClient: srcDyn}).recordRegistrations(ctx, sources)
	if err != nil {
		t.Fatal(err)
	}
	setRecord(t, kc, data)
	c.a.dynClient = fakeDyn()
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		return &GroupRestoreResult{}, nil
	}
	return c, kc, leader, ranks
}

// A v1 group restore writes each rank's watch entry before any rank is
// marked restored, and a later restore of the same group record by
// another instance (which rewrites the record's restored pods) leaves
// both ranks watched.
func TestRestoreGroup_WatchesItsRanksAcrossLaterRestores(t *testing.T) {
	c, kc, leader, ranks := v1GroupBed(t)
	ctx := context.Background()
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	watchedAtMark := map[string]bool{}
	kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, kruntime.Object, error) {
		pa := act.(k8stesting.PatchAction)
		if act.GetSubresource() != "" || !strings.Contains(string(pa.GetPatch()), webhook.CRIURestoredAnnotation) {
			return false, nil, nil
		}
		all := true
		for _, r := range ranks {
			if _, err := kc.Tracker().Get(gvr, "nvsnap-system", restoredWatchName(r.UID)); err != nil {
				all = false
			}
		}
		watchedAtMark[pa.GetName()] = all
		return false, nil, nil
	})
	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	c.restoreGroup(rctx, leader, "k1", 2)
	if l, _ := c.a.dynClient.Resource(dynamoWorkerMetadata).Namespace("fn").List(ctx, metav1.ListOptions{}); len(l.Items) != 2 {
		t.Errorf("%d routes after the restore, want both ranks'", len(l.Items))
	}
	for _, r := range ranks {
		if at, marked := watchedAtMark[r.Name]; !marked || !at {
			t.Errorf("%s: marked %v, every rank watched when marked %v", r.Name, marked, at)
		}
	}
	// Another instance's restore of k1 names its own pods on the record.
	if err := c.updateGroupRecord(ctx, "k1", func(d map[string]string) bool { return recordRestored(d, "c0", "x0/engine,x1/engine") }); err != nil {
		t.Fatal(err)
	}
	want := string(ranks[0].UID) + "/engine," + string(ranks[1].UID) + "/engine"
	for _, r := range ranks {
		p, err := kc.CoreV1().Pods("fn").Get(ctx, r.Name, metav1.GetOptions{})
		if err != nil {
			t.Fatalf("%s: %v", r.Name, err)
		}
		ref, ok, err := c.restoredBy(ctx, p)
		if err != nil || !ok || ref.group != "k1" || ref.container != "engine" || ref.instance != want {
			t.Errorf("%s after another instance's restore: %+v ok=%v err=%v", r.Name, ref, ok, err)
		}
	}
}

// A v1 group restore whose watch entries cannot be written is ended as
// not run: no rank is marked restored or left running unwatched.
func TestRestoreGroup_UnwatchedRestoreIsEnded(t *testing.T) {
	old := groupRecordRetry
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Millisecond, time.Millisecond, 20*time.Millisecond
	t.Cleanup(func() { groupRecordRetry = old })
	c, kc, leader, ranks := v1GroupBed(t)
	ctx := context.Background()
	kc.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, kruntime.Object, error) {
		if cm, ok := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap); ok && strings.HasPrefix(cm.Name, restoredWatchPrefix) {
			return true, nil, errWriteRefused()
		}
		return false, nil, nil
	})
	var marked []string
	kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, kruntime.Object, error) {
		if strings.Contains(string(act.(k8stesting.PatchAction).GetPatch()), webhook.CRIURestoredAnnotation) {
			marked = append(marked, act.(k8stesting.PatchAction).GetName())
		}
		return false, nil, nil
	})
	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	c.restoreGroup(rctx, leader, "k1", 2)
	if len(marked) != 0 {
		t.Errorf("marked %v with no watch entries", marked)
	}
	if l, _ := c.a.dynClient.Resource(dynamoWorkerMetadata).Namespace("fn").List(ctx, metav1.ListOptions{}); len(l.Items) != 0 {
		t.Errorf("%d routes published for a restore with no watch entries", len(l.Items))
	}
	left := remainingPods(t, kc)
	for _, r := range ranks {
		if slices.Contains(left, r.Name) {
			t.Errorf("pods left %v: rank %s runs its restore unwatched", left, r.Name)
		}
	}
}

// createdAt sets the creationTimestamp of pod uid's watch entry, as the
// API server would have (the fake leaves it zero).
func createdAt(t *testing.T, kc *fake.Clientset, uid types.UID, at time.Time) {
	t.Helper()
	cms := kc.CoreV1().ConfigMaps("nvsnap-system")
	cm, err := cms.Get(context.Background(), restoredWatchName(uid), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	cm.CreationTimestamp = metav1.NewTime(at)
	if _, err := cms.Update(context.Background(), cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
}

// The sweep removes an entry only once its pod is proven gone (a Get
// finds none, or another UID), whatever its node's state, and only past
// the grace by the entry's creation time: of this node's pods not
// listed, and of nodes that no longer exist (or no node). Another live
// node's entries are that node's to sweep. Nothing but entries is
// touched.
func TestSweepRestoredWatches(t *testing.T) {
	ctx := context.Background()
	kc := fake.NewSimpleClientset(&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1"}}, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n2"}},
		&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system",
			Labels: map[string]string{"app.kubernetes.io/component": restoredWatchComponent}}, Data: map[string]string{"state": "complete", "node": "n3"}})
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.NodeName = "n1"
	c := a.criuRestorer()
	mk := func(name, node string) *corev1.Pod {
		return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: name, UID: types.UID("u-" + name),
			Annotations: map[string]string{webhook.CRIURestoreContainerAnnotation: "main"}}, Spec: corev1.PodSpec{NodeName: node}}
	}
	here, goneOld, goneYoung, unlisted := mk("here", "n1"), mk("gone-old", "n1"), mk("gone-young", "n1"), mk("unlisted", "n1")
	other, deadNode, deadNodeLive := mk("other", "n2"), mk("dead", "n3"), mk("dead-node-live", "n3")
	noNodeLive, noNodeGone, noNodeReplaced := mk("nn-live", ""), mk("nn-gone", ""), mk("nn-replaced", "")
	for _, p := range []*corev1.Pod{here, unlisted, deadNodeLive, noNodeLive, noNodeReplaced} {
		live := p.DeepCopy()
		if p == noNodeReplaced {
			live.UID = "a-newer-pod"
		}
		if _, err := kc.CoreV1().Pods("fn").Create(ctx, live, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	now := time.Now()
	all := []*corev1.Pod{here, goneOld, goneYoung, unlisted, other, deadNode, deadNodeLive, noNodeLive, noNodeGone, noNodeReplaced}
	for _, p := range all {
		if err := c.recordRestoredWatches(ctx, "k1", []*corev1.Pod{p}); err != nil {
			t.Fatal(err)
		}
		at := now.Add(-restoredWatchGrace - time.Minute)
		if p == goneYoung {
			at = now.Add(-time.Minute)
		}
		createdAt(t, kc, p.UID, at)
	}
	c.sweepRestoredWatches(ctx, []corev1.Pod{*here}, now)
	want := map[*corev1.Pod]bool{here: true, goneOld: false, goneYoung: true, unlisted: true, other: true, deadNode: false,
		deadNodeLive: true, noNodeLive: true, noNodeGone: false, noNodeReplaced: false}
	for p, keep := range want {
		if _, ok, _ := c.restoredWatchOf(ctx, p.UID); ok != keep {
			t.Errorf("%s: entry kept %v, want %v", p.Name, ok, keep)
		}
	}
	if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{}); err != nil {
		t.Errorf("the sweep removed a record: %v", err)
	}
}

// One sweep's API calls are bounded whatever the cluster's size: one list
// of the entries and one of the nodes, no node reads, and at most
// restoredWatchSweepGets pod reads and deletes; the rest goes next time.
// Each delete is bound to the entry as listed (UID and resourceVersion).
func TestSweepRestoredWatchesIsBounded(t *testing.T) {
	ctx := context.Background()
	kc := fake.NewSimpleClientset()
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.NodeName = "n1"
	c := a.criuRestorer()
	const gone = restoredWatchSweepGets + 8
	listed := map[string][2]string{}
	for i := 0; i < gone; i++ {
		p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "g" + strconv.Itoa(i), UID: types.UID("u-g" + strconv.Itoa(i)),
			Annotations: map[string]string{webhook.CRIURestoreContainerAnnotation: "main"}}, Spec: corev1.PodSpec{NodeName: "dead-" + strconv.Itoa(i)}}
		if err := c.recordRestoredWatches(ctx, "k1", []*corev1.Pod{p}); err != nil {
			t.Fatal(err)
		}
		createdAt(t, kc, p.UID, time.Now().Add(-time.Hour))
		cm, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, restoredWatchName(p.UID), metav1.GetOptions{})
		listed[cm.Name] = [2]string{string(cm.UID), cm.ResourceVersion}
	}
	calls := map[string]int{}
	var unbound []string
	kc.PrependReactor("*", "*", func(act k8stesting.Action) (bool, kruntime.Object, error) {
		calls[act.GetVerb()+" "+act.GetResource().Resource]++
		if d, ok := act.(k8stesting.DeleteActionImpl); ok {
			want := listed[d.GetName()]
			pre := d.GetDeleteOptions().Preconditions
			if pre == nil || pre.UID == nil || pre.ResourceVersion == nil || string(*pre.UID) != want[0] || *pre.ResourceVersion != want[1] {
				unbound = append(unbound, d.GetName())
			}
		}
		return false, nil, nil
	})
	c.sweepRestoredWatches(ctx, nil, time.Now())
	if calls["get nodes"] != 0 || calls["list nodes"] != 1 || calls["list configmaps"] != 1 {
		t.Errorf("calls %v: want one list of entries, one of nodes, no node reads", calls)
	}
	if calls["get pods"] != restoredWatchSweepGets || calls["delete configmaps"] != restoredWatchSweepGets {
		t.Errorf("calls %v: want %d pod reads and deletes", calls, restoredWatchSweepGets)
	}
	if len(unbound) != 0 {
		t.Errorf("deletes not bound to the entry listed: %v", unbound)
	}
	c.sweepRestoredWatches(ctx, nil, time.Now())
	l, _ := kc.CoreV1().ConfigMaps("nvsnap-system").List(ctx, metav1.ListOptions{})
	if len(l.Items) != 0 {
		t.Errorf("%d entries left after a second sweep", len(l.Items))
	}
}

// The node reaper's periodic pass runs the sweep, after its pod list.
func TestReapNodeSweepsRestoredWatches(t *testing.T) {
	t.Setenv("NVSNAP_DEFAULT_CAPTURE_PATH", "criu")
	ctx := context.Background()
	gone := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "gone", UID: "u-gone",
		Annotations: map[string]string{webhook.CRIURestoreContainerAnnotation: "main"}}, Spec: corev1.PodSpec{NodeName: "n1"}}
	kc := fake.NewSimpleClientset(&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1"}})
	a := &Agent{kubeClient: kc, log: quietLog(), config: Config{NodeName: "n1", CheckpointDir: t.TempDir()}}
	c := a.criuRestorer()
	if err := c.recordRestoredWatches(ctx, "k1", []*corev1.Pod{gone}); err != nil {
		t.Fatal(err)
	}
	createdAt(t, kc, gone.UID, time.Now().Add(-restoredWatchGrace-time.Minute))
	a.reapNode(ctx, time.Now())
	if _, ok, _ := c.restoredWatchOf(ctx, gone.UID); ok {
		t.Error("the reaper kept the watch entry of a pod gone from its node")
	}
}

// A restore whose pod's entry name is held by another pod's entry is
// refused, and that entry is left as it is.
func TestRecordRestoredWatchesRefusesAnotherPodsEntry(t *testing.T) {
	ctx := context.Background()
	uid := types.UID("u-mine")
	theirs := map[string]string{"uid": "u-theirs", "record": "k-theirs", "container": "main", "node": "n9"}
	kc := fake.NewSimpleClientset(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: restoredWatchName(uid), Namespace: "nvsnap-system"}, Data: maps.Clone(theirs)})
	c := (&Agent{kubeClient: kc, log: quietLog()}).criuRestorer()
	p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "p", UID: uid,
		Annotations: map[string]string{webhook.CRIURestoreContainerAnnotation: "main"}}}
	if err := c.recordRestoredWatches(ctx, "k1", []*corev1.Pod{p}); !errors.Is(err, errWatchNameTaken) {
		t.Errorf("err %v, want errWatchNameTaken", err)
	}
	got, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, restoredWatchName(uid), metav1.GetOptions{})
	if !maps.Equal(got.Data, theirs) {
		t.Errorf("another pod's entry was rewritten: %v", got.Data)
	}
}

// An entry of a pod this node lists costs no pod read: only the pods the
// node no longer lists are read.
func TestSweepRestoredWatchesReadsOnlyUnlistedPods(t *testing.T) {
	ctx := context.Background()
	p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "here", UID: "u-here",
		Annotations: map[string]string{webhook.CRIURestoreContainerAnnotation: "main"}}, Spec: corev1.PodSpec{NodeName: "n1"}}
	kc := fake.NewSimpleClientset(p.DeepCopy())
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.NodeName = "n1"
	c := a.criuRestorer()
	if err := c.recordRestoredWatches(ctx, "k1", []*corev1.Pod{p}); err != nil {
		t.Fatal(err)
	}
	createdAt(t, kc, p.UID, time.Now().Add(-time.Hour))
	reads := 0
	kc.PrependReactor("get", "pods", func(k8stesting.Action) (bool, kruntime.Object, error) { reads++; return false, nil, nil })
	c.sweepRestoredWatches(ctx, []corev1.Pod{*p}, time.Now())
	if reads != 0 {
		t.Errorf("%d pod reads for an entry of a listed pod", reads)
	}
}

// Entries whose pods live do not take every sweep's reads: with more
// such entries than one sweep reads, ahead of an entry of a pod gone (by
// name), the gone pod's entry is removed by the next sweep. CodeRabbit,
// da6685f21.
func TestSweepRestoredWatchesRotates(t *testing.T) {
	ctx := context.Background()
	kc := fake.NewSimpleClientset()
	a := &Agent{kubeClient: kc, log: quietLog()}
	a.config.NodeName = "n1"
	c := a.criuRestorer()
	var gone *corev1.Pod
	for i := 0; i <= restoredWatchSweepGets+1; i++ {
		p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: "p" + strconv.Itoa(i), UID: types.UID("u" + strconv.Itoa(i)),
			Annotations: map[string]string{webhook.CRIURestoreContainerAnnotation: "main"}}, Spec: corev1.PodSpec{NodeName: "dead"}}
		if err := c.recordRestoredWatches(ctx, "k1", []*corev1.Pod{p}); err != nil {
			t.Fatal(err)
		}
		createdAt(t, kc, p.UID, time.Now().Add(-time.Hour))
		if gone == nil || restoredWatchName(p.UID) > restoredWatchName(gone.UID) {
			gone = p
		}
	}
	// Every pod lives but the one whose entry sorts last.
	l, _ := kc.CoreV1().ConfigMaps("nvsnap-system").List(ctx, metav1.ListOptions{})
	for _, cm := range l.Items {
		if cm.Data["uid"] == string(gone.UID) {
			continue
		}
		live := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "fn", Name: cm.Data["pod"], UID: types.UID(cm.Data["uid"])}}
		if _, err := kc.CoreV1().Pods("fn").Create(ctx, live, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	c.sweepRestoredWatches(ctx, nil, time.Now())
	c.sweepRestoredWatches(ctx, nil, time.Now())
	if _, ok, _ := c.restoredWatchOf(ctx, gone.UID); ok {
		t.Error("the gone pod's entry outlived two sweeps behind entries of live pods")
	}
	if l, _ := kc.CoreV1().ConfigMaps("nvsnap-system").List(ctx, metav1.ListOptions{}); len(l.Items) != restoredWatchSweepGets+1 {
		t.Errorf("%d entries left, want the %d of live pods", len(l.Items), restoredWatchSweepGets+1)
	}
}
