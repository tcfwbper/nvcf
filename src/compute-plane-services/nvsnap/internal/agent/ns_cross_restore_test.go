// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// crossBed is an agent over two namespaces of one function version, "a"
// (captured) and "b", with a capture of a: a frontend that depends on its
// namespace (slot 0, cold elsewhere), etcd (slot 1) and a worker that
// registers through Kubernetes (slot 2, its registration kept). Into b
// the view (nscapture.Record.For) leaves the frontend out: etcd is slot 0
// and the worker slot 1 there.
type crossBed struct {
	kc  *fake.Clientset
	a   *Agent
	c   *criuAutoRestorer
	rec nscapture.Record
}

func newCrossBed(t *testing.T) *crossBed {
	t.Helper()
	ctx := context.Background()
	fv := map[string]string{"function-version-id": "fv-x"}
	kc := fake.NewSimpleClientset(
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "a", Labels: fv}},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "b", Labels: fv}})
	src := &Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.1")))}
	regs, err := src.registrationsOf(ctx, kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes"), nil)
	if err != nil {
		t.Fatal(err)
	}
	rb, _ := json.Marshal(regs)
	scope := "function-version/fv-x"
	rec := nscapture.Record{Key: nscapture.RecordKey(scope, 0), State: nscapture.StateComplete, Scope: scope, Namespace: "a", ServicesRecorded: true,
		Slots: []nscapture.Slot{
			{Group: "apps", Kind: "ReplicaSet", Name: "fe", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"},
			{Group: "apps", Kind: "StatefulSet", Name: "etcd", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"},
			{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"}},
		Controllers:   map[string]int{"apps/ReplicaSet/fe": 1, "apps/StatefulSet/etcd": 1, "apps/StatefulSet/w": 1},
		Checkpoints:   []string{"ck-fe", "ck-etcd", "ck-w"},
		Nodes:         []string{"n", "n", "n"},
		Containers:    []string{"main", "main", "main"},
		GPU:           []bool{false, false, true},
		DependsOn:     []string{"main: POD_NAMESPACE (downward API metadata.namespace)", "", ""},
		Registrations: []string{"", "", string(rb)},
		ColdElsewhere: []nscapture.LeftOutMember{{Pod: "fe-0", Controller: "apps/ReplicaSet/fe", Why: "main: POD_NAMESPACE (downward API metadata.namespace)"}},
	}
	a := &Agent{kubeClient: kc, dynClient: fakeDyn(), log: logrus.New()}
	b := &crossBed{kc: kc, a: a, c: a.criuRestorer(), rec: rec}
	b.put(t, rec)
	vouchScope(t, b.c, scope, "ck-w")
	return b
}

// put writes rec as the record the agents read.
func (b *crossBed) put(t *testing.T, rec nscapture.Record) {
	t.Helper()
	d := map[string]string{}
	rec.Encode(d)
	ctx := context.Background()
	cms := b.kc.CoreV1().ConfigMaps(b.a.criuFailedNamespace())
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(rec.Key)}, Data: d}
	if _, err := cms.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		if _, err := cms.Create(ctx, cm, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	b.rec = rec
}

// placeholder is the running placeholder pod of slot in ns, restoring id.
func (b *crossBed) placeholder(ns, name string, slot, id string, kube bool) *corev1.Pod {
	p := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: name, UID: types.UID(ns + "/" + name), Annotations: map[string]string{
			webhook.CRIURestoreAnnotation:          id,
			webhook.CRIURestoreContainerAnnotation: "main",
			webhook.CRIUGroupAnnotation:            b.rec.Key,
			nscapture.SessionAnnotation:            b.rec.Key,
			nscapture.SlotAnnotation:               slot,
		}},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main"}}},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: "10.0.0.2",
			ContainerStatuses: []corev1.ContainerStatus{{Name: "main", State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}}}},
	}
	if kube {
		p.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "DYN_NAMESPACE", Value: "qwen"}, {Name: "DYN_DISCOVERY_BACKEND", Value: "kubernetes"}}
	}
	return p
}

// holdInstance makes a live pod of ns hold the worker's captured instance
// ID, as another replica restored from the same capture would.
func (b *crossBed) holdInstance(t *testing.T, ns string) {
	t.Helper()
	ctx := context.Background()
	holder := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "w-other", UID: "u-other"}}
	if _, err := b.kc.CoreV1().Pods(ns).Create(ctx, holder, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := b.a.claimInstanceID(ctx, "attempt-1", holder, "7965170713353809"); err != nil {
		t.Fatal(err)
	}
}

// The agent's trust check reads the capture as the restore into the
// placeholder's namespace does: into b the slots are renumbered, and a
// placeholder is trusted for the checkpoint its slot has in that view.
func TestNSRestoreTrustUsesTheRenumberedSlot(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	for _, tc := range []struct {
		ns, slot, id string
		trusted      bool
	}{
		{"b", "0", "ck-etcd", true},
		{"b", "1", "ck-w", true},
		{"b", "1", "ck-etcd", false}, // the full record's slot number
		{"b", "0", "ck-fe", false},   // left out in b
		{"a", "1", "ck-etcd", true},  // the captured namespace: every slot
		{"a", "0", "ck-fe", true},
	} {
		p := b.placeholder(tc.ns, "p-"+tc.slot+"-"+tc.id, tc.slot, tc.id, false)
		why, err := b.c.nsRestoreRefusal(ctx, p, b.rec.Key, tc.id)
		if err != nil {
			t.Fatal(err)
		}
		if (why == "") != tc.trusted {
			t.Errorf("%s slot %s %s: refusal %q, trusted want %v", tc.ns, tc.slot, tc.id, why, tc.trusted)
		}
	}
}

// A restore writes its workers' registrations before it restores
// anything; when that write fails (here the worker's captured instance is
// held by another live pod), the restore fails, and nothing is restored.
// It holds in the captured namespace too: the verify restore's worker
// keeps its instance and never registers again, and the registration its
// captured pod had went with that pod, so the restore writes it there as
// a restore elsewhere does.
func TestNSRestoreFailsWhenTheRegistrationWriteFails(t *testing.T) {
	for _, ns := range []string{"b", "a"} {
		t.Run(ns, func(t *testing.T) {
			b := newCrossBed(t)
			ctx := context.Background()
			rec := b.rec
			if ns == "a" {
				rec.State, rec.SourceNamespace = nscapture.StateVerifying, "a"
				b.put(t, rec)
			}
			view, ok, why := rec.For(ns)
			if !ok {
				t.Fatal(why)
			}
			var ph []*corev1.Pod
			for i, id := range view.Checkpoints {
				ph = append(ph, b.placeholder(ns, "ph-"+id, strconv.Itoa(i), id, id == "ck-w"))
			}
			b.holdInstance(t, ns)
			cfg := nscapture.DefaultConfig()
			n := &nsCapture{a: b.a, c: b.c, cfg: cfg}
			err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(ctx, view, ph)
			if err == nil || !strings.Contains(err.Error(), "registrations:") || !strings.Contains(err.Error(), "held by pod w-other") {
				t.Fatalf("restore: %v", err)
			}
		})
	}
}

// The restore driver drives the capture as admission admitted it into
// the namespace (nscapture.Record.For): into b it waits only for the
// view's slots, and restores (here, fails at the registration write and
// ends cold) without waiting for the frontend's, which never comes.
func TestNSDriveUsesTheView(t *testing.T) {
	b := newCrossBed(t)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	view, _, _ := b.rec.For("b")
	scale := viewScale{}
	cfg := nscapture.DefaultConfig()
	n := &nsCapture{a: b.a, c: b.c, cfg: cfg, sessions: &nscapture.Sessions{Client: b.kc, Namespace: b.a.criuFailedNamespace(), Config: cfg, Scale: scale}}
	if err := n.sessions.Reset(ctx, "b", b.rec.Key, "claim-1"); err != nil {
		t.Fatal(err)
	}
	sess, err := n.sessions.Get(ctx, "b")
	if err != nil {
		t.Fatal(err)
	}
	for i, id := range view.Checkpoints {
		p := b.placeholder("b", "ph-"+id, strconv.Itoa(i), id, id == "ck-w")
		p.Annotations[nscapture.SessionIDAnnotation] = nscapture.SessionID(sess)
		// Its controller, as admission found it: the driver reads its
		// /scale again before the restore.
		s := view.Slots[i]
		ctrl := true
		p.OwnerReferences = []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: s.Kind, Name: s.Name, Controller: &ctrl}}
		scale[s.Name] = int32(view.Controllers[s.ControllerKey()])
		if _, err := b.kc.CoreV1().Pods("b").Create(ctx, p, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	b.holdInstance(t, "b")
	n.drive(ctx, &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "ph-ck-etcd"}}, b.rec.Key)
	s, err := n.sessions.Get(context.Background(), "b")
	if err != nil || s == nil || s.State != nscapture.SessionCold || !strings.Contains(s.Reason, "held by pod w-other") {
		t.Fatalf("session %+v %v: the driver did not restore the view's placeholders", s, err)
	}
}

// The verify restore, into the captured namespace, writes the worker's
// kept registration for its placeholder once the restore succeeded: the
// restored worker keeps its instance and does not register again.
func TestNSVerifyRestoreWritesTheRegistration(t *testing.T) {
	b := newCrossBed(t)
	rec := b.rec
	rec.State, rec.SourceNamespace = nscapture.StateVerifying, "a"
	b.put(t, rec)
	view, ok, why := rec.For("a")
	if !ok {
		t.Fatal(why)
	}
	var ph []*corev1.Pod
	for i, id := range view.Checkpoints {
		ph = append(ph, b.placeholder("a", "ph-"+id, strconv.Itoa(i), id, id == "ck-w"))
	}
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	got := verifyRestoreRegistration(t, b, n, view, ph)
	if refs := got.GetOwnerReferences(); len(refs) != 1 || refs[0].UID != "a/ph-ck-w" {
		t.Fatalf("owner %+v", refs)
	}
}

// vouchScope makes checkpoints ids captures of tenant scope, as the
// capture records them (rankRefusal).
func vouchScope(t *testing.T, c *criuAutoRestorer, scope string, ids ...string) {
	t.Helper()
	if c.a.config.CheckpointDir == "" {
		c.a.config.CheckpointDir = t.TempDir()
	}
	if c.a.captureBackend == nil {
		local, err := checkpointstore.NewLocal(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		c.a.captureBackend = checkpointstore.NewConfigMapBackend(local, c.a.kubeClient, "nvsnap-system", logrus.New())
	}
	for _, id := range ids {
		sum := sha256.Sum256([]byte(id))
		hash := hex.EncodeToString(sum[:])
		if err := os.MkdirAll(filepath.Join(c.a.config.CheckpointDir, id), 0o755); err != nil {
			t.Fatal(err)
		}
		b, _ := json.Marshal(CheckpointMetadata{ID: id, Hash: hash})
		if err := os.WriteFile(filepath.Join(c.a.config.CheckpointDir, id, "metadata.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
		meta := map[string]string{"engine": "criu", "checkpoint_id": id, checkpointstore.CRIUScopeMetaKey: scope}
		if err := c.a.captureBackend.(checkpointstore.ManifestRecorder).RecordManifest(context.Background(), hash,
			checkpointstore.Manifest{Hash: hash, CaptureMethod: "criu", SourcePodMeta: meta}); err != nil {
			t.Fatal(err)
		}
	}
}

// MAJOR (third review), the backstop: a GPU member's placeholder that
// registers through Kubernetes and whose registration the capture did not
// keep fails the restore before anything is restored, in the captured
// namespace too, rather than restore unroutable.
func TestNSRestoreRefusesAKubeDiscoveryWorkerWithoutARegistration(t *testing.T) {
	for _, ns := range []string{"a", "b"} {
		t.Run(ns, func(t *testing.T) {
			b := newCrossBed(t)
			rec := b.rec
			rec.Registrations = []string{"", "", ""}
			if ns == "a" {
				rec.State, rec.SourceNamespace = nscapture.StateVerifying, "a"
			}
			b.put(t, rec)
			view, ok, why := rec.For(ns)
			if !ok {
				t.Fatal(why)
			}
			var ph []*corev1.Pod
			for i, id := range view.Checkpoints {
				ph = append(ph, b.placeholder(ns, "ph-"+id, strconv.Itoa(i), id, id == "ck-w"))
			}
			n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
			err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(context.Background(), view, ph)
			if err == nil || !strings.Contains(err.Error(), "its capture kept no registration") {
				t.Fatalf("restore: %v", err)
			}
		})
	}
}

// MAJOR (third review): a namespace capture reads its Kubernetes-discovery
// GPU workers' registrations before anything is held (the Capturer's
// Registrations): one that can never be kept (container discovery mode
// without a readiness probe) is a structural refusal, one that cannot be
// read now (the list failed) transient. Members that do not register
// through Kubernetes have none.
func TestNamespaceMemberRegistrations(t *testing.T) {
	ctx := context.Background()
	worker := func() *corev1.Pod {
		p := kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes")
		p.Spec.Containers[0].Resources.Limits = corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("8")}
		return p
	}
	plan := func(p *corev1.Pod) *nscapture.Plan {
		etcd := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "a", Name: "etcd-0"}}
		other := kubeRank("a", "plain", "u-plain", "10.0.0.3", "etcd")
		return &nscapture.Plan{Namespace: "a", Members: []nscapture.Member{{Pod: etcd}, {Pod: other, GPU: true}, {Pod: p, GPU: true}}}
	}
	a := &Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.1")))}
	regs, r := a.memberRegistrations(ctx, plan(worker()))
	if r != nil || len(regs) != 3 || regs[0] != "" || regs[1] != "" || !strings.Contains(regs[2], "10.0.0.1") {
		t.Fatalf("%q %+v", regs, r)
	}
	p := worker()
	p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, corev1.EnvVar{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"})
	// Registrations are written only after the restore succeeded
	// (writeRegistrations): a worker ready while still a placeholder is
	// captured too.
	if regs, r := a.memberRegistrations(ctx, plan(p)); r != nil || !strings.Contains(regs[2], "10.0.0.1") {
		t.Fatalf("container mode without a readiness probe: %q %+v", regs, r)
	}
	dyn := fakeDyn()
	dyn.PrependReactor("list", "*", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewTooManyRequests("slow down", 1)
	})
	if _, r := (&Agent{dynClient: dyn}).memberRegistrations(ctx, plan(worker())); r == nil || r.Class() != nscapture.Transient {
		t.Fatalf("list failed: %+v", r)
	}
}

// MINOR 3 (third review), end to end: a capture of namespace a whose
// Kubernetes-discovery worker depends on nothing of it keeps the
// worker's registration (memberRegistrations, DecideNamespace), and the
// verify restore into a writes it for the worker's placeholder.
func TestNSCaptureToVerifyRestoreWritesTheRegistration(t *testing.T) {
	ctx := context.Background()
	b := newCrossBed(t)
	b.a.dynClient = fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.1")))
	worker := kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes")
	worker.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "main", State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}}}
	members := []nscapture.Member{
		{Pod: &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "a", Name: "fe-0"}, Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main"}}}}, Slot: b.rec.Slots[0]},
		{Pod: &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "a", Name: "etcd-0"}, Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main"}}}}, Slot: b.rec.Slots[1]},
		{Pod: worker, Slot: b.rec.Slots[2], GPU: true},
	}
	regs, r := b.a.memberRegistrations(ctx, &nscapture.Plan{Namespace: "a", Members: members})
	if r != nil {
		t.Fatal(r)
	}
	results := make([]nscapture.MemberResult, len(members))
	for i := range members {
		results[i] = nscapture.MemberResult{CheckpointID: b.rec.Checkpoints[i], Container: "main", Registrations: regs[i]}
	}
	rec := nscapture.Record{Key: b.rec.Key, State: nscapture.StateVerifying, Scope: b.rec.Scope, SourceNamespace: "a",
		Slots: b.rec.Slots, Controllers: b.rec.Controllers, Checkpoints: b.rec.Checkpoints, Nodes: b.rec.Nodes,
		Containers: b.rec.Containers, GPU: b.rec.GPU}
	nscapture.DecideNamespace(&rec, members, "a", results, nil, func(string, string) (nscapture.Ref, error) { return nscapture.Ref{}, nil })
	if rec.DependsOn[2] != "" || rec.Registrations[2] == "" {
		t.Fatalf("worker depends %q, registration %q", rec.DependsOn[2], rec.Registrations[2])
	}
	b.put(t, rec)
	d := map[string]string{}
	rec.Encode(d)
	back, _, err := nscapture.DecodeRecord(rec.Key, d)
	if err != nil {
		t.Fatal(err)
	}
	view, ok, why := back.For("a")
	if !ok {
		t.Fatal(why)
	}
	b.a.dynClient = fakeDyn()
	var ph []*corev1.Pod
	for i, id := range view.Checkpoints {
		ph = append(ph, b.placeholder("a", "ph-"+id, strconv.Itoa(i), id, id == "ck-w"))
	}
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	verifyRestoreRegistration(t, b, n, view, ph)
}

// verifyRestoreRegistration runs the verify restore of view into ph. No
// runtime here, so the restore itself fails: its registration checks
// pass, and nothing is written, since a registration is written only once
// the restore succeeded (writeRegistrations). It then writes what the
// restore prepares, as a restore that succeeded does
// (writeRestoredRegistrations), and returns the worker's registration.
func verifyRestoreRegistration(t *testing.T, b *crossBed, n *nsCapture, view nscapture.Record, ph []*corev1.Pod) *unstructured.Unstructured {
	t.Helper()
	ctx := context.Background()
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(ctx, view, ph)
	if err == nil || strings.Contains(err.Error(), "registrations:") {
		t.Fatalf("restore without a runtime: %v", err)
	}
	if _, gerr := b.a.dynClient.Resource(dynamoWorkerMetadata).Namespace("a").Get(ctx, "ph-ck-w", metav1.GetOptions{}); !apierrors.IsNotFound(gerr) {
		t.Fatalf("a registration was written for a restore that failed: %v", gerr)
	}
	later, err := b.a.writeNamespaceRegistrations(ctx, view, ph)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.a.writeRestoredRegistrations(ctx, later); err != nil {
		t.Fatal(err)
	}
	got, err := b.a.dynClient.Resource(dynamoWorkerMetadata).Namespace("a").Get(ctx, "ph-ck-w", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("the verify restore did not write the worker's registration: %v", err)
	}
	return got
}

// MINOR 1 and 2 (third review): a ConfigMap read is transient only for a
// timeout, throttling or a server error; Forbidden is not (the reference
// is then unknown). What it reads carries when it was last written.
func TestReadMemberRef(t *testing.T) {
	ctx := context.Background()
	edited := metav1.NewTime(time.Now().Add(-time.Minute).Truncate(time.Second))
	kc := fake.NewSimpleClientset(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Namespace: "a", Name: "cm",
		CreationTimestamp: metav1.NewTime(edited.Add(-time.Hour)),
		ManagedFields:     []metav1.ManagedFieldsEntry{{Manager: "kubectl", Time: &edited}}}, Data: map[string]string{"k": "v"}})
	a := &Agent{kubeClient: kc}
	r, err := a.readMemberRef(ctx, "a", "cm")
	if err != nil || !r.Found || r.Data["k"] != "v" || !r.Changed.Equal(edited.Time) {
		t.Fatalf("%+v %v", r, err)
	}
	if r, err := a.readMemberRef(ctx, "a", "absent"); err != nil || r.Found {
		t.Fatalf("absent: %+v %v", r, err)
	}
	for _, tc := range []struct {
		err       error
		transient bool
	}{
		{apierrors.NewTooManyRequests("slow down", 1), true},
		{apierrors.NewServiceUnavailable("down"), true},
		{apierrors.NewTimeoutError("slow", 1), true},
		{apierrors.NewForbidden(schema.GroupResource{Resource: "configmaps"}, "cm", errors.New("no")), false},
	} {
		kc := fake.NewSimpleClientset()
		kc.PrependReactor("get", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) { return true, nil, tc.err })
		_, err := (&Agent{kubeClient: kc}).readMemberRef(ctx, "a", "cm")
		if err == nil || errors.Is(err, nscapture.ErrRefTransient) != tc.transient {
			t.Errorf("%v: %v, transient want %v", tc.err, err, tc.transient)
		}
	}
}

// Item 1 (final review): the namespace's registrations are listed once,
// whatever the number of workers, and within nsRegistrationsDeadline;
// past it the attempt is refused, transient.
func TestMemberRegistrationsListOnceWithinADeadline(t *testing.T) {
	ctx := context.Background()
	rank := func(name, uid, ip string) *corev1.Pod {
		p := kubeRank("a", name, uid, ip, "kubernetes")
		p.Spec.Containers[0].Resources.Limits = corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("8")}
		return p
	}
	plan := &nscapture.Plan{Namespace: "a", Members: []nscapture.Member{
		{Pod: rank("w-0", "u-0", "10.0.0.1"), GPU: true}, {Pod: rank("w-1", "u-1", "10.0.0.2"), GPU: true}}}
	dyn := fakeDyn(workerCR("a", "w-0", "w-0", "u-0", true, workerSpec("10.0.0.1")), workerCR("a", "w-1", "w-1", "u-1", true, workerSpec("10.0.0.2")))
	lists := 0
	dyn.PrependReactor("list", "*", func(k8stesting.Action) (bool, runtime.Object, error) {
		lists++
		return false, nil, nil
	})
	regs, r := (&Agent{kubeClient: noServices(), dynClient: dyn}).memberRegistrations(ctx, plan)
	if r != nil || regs[0] == "" || regs[1] == "" || lists != 1 {
		t.Fatalf("%q %+v, %d lists", regs, r, lists)
	}
	defer func(d time.Duration) { nsRegistrationsDeadline = d }(nsRegistrationsDeadline)
	nsRegistrationsDeadline = 20 * time.Millisecond
	slow := fakeDyn()
	slow.PrependReactor("list", "*", func(k8stesting.Action) (bool, runtime.Object, error) {
		time.Sleep(100 * time.Millisecond)
		return false, nil, nil
	})
	if _, r := (&Agent{dynClient: slow}).memberRegistrations(ctx, plan); r == nil || r.Class() != nscapture.Transient || !strings.Contains(r.Detail, "past") {
		t.Fatalf("past the deadline: %+v", r)
	}
}

// realPod is a real pod fixture of the webhook's tests, in namespace ns.
func realPod(t *testing.T, name, ns string) *corev1.Pod {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "webhook", "testdata", "realpods", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var p corev1.Pod
	if err := json.Unmarshal(b, &p); err != nil {
		t.Fatal(err)
	}
	p.Namespace, p.Name, p.UID = ns, name, types.UID(ns+"/"+name)
	p.Status.PodIP = "10.0.0.7"
	return &p
}

// Item 3 (final review), pinned as it is: on the real DeepSeek workers the
// Dynamo env (DYN_DISCOVERY_BACKEND=kubernetes) is on the native "runtime"
// sidecar, a restartable init container, not on the GPU container. Such a
// pod is not read as a Kubernetes-discovery worker: no registration is
// kept, none is required at restore (the restore proceeds), and the
// container the capture dumps is the GPU container, never the sidecar,
// which starts cold in the placeholder and registers again. Changing the
// classification must change this test (NAMESPACE-CAPTURE-V2.md).
func TestRealDynamoSidecarWorkersKeepNoRegistration(t *testing.T) {
	ctx := context.Background()
	for _, name := range []string{"prefill", "decode-leader"} {
		p := realPod(t, name, "a")
		sidecar := false
		for _, c := range p.Spec.InitContainers {
			if c.Name == "runtime" && c.RestartPolicy != nil && *c.RestartPolicy == corev1.ContainerRestartPolicyAlways {
				for _, e := range c.Env {
					sidecar = sidecar || (e.Name == "DYN_DISCOVERY_BACKEND" && e.Value == "kubernetes")
				}
			}
		}
		if !sidecar {
			t.Fatalf("%s: the fixture no longer has the Kubernetes-discovery runtime sidecar", name)
		}
		if kubeDiscoveryRank(p) {
			t.Fatalf("%s: now read as a Kubernetes-discovery worker: the classification changed", name)
		}
		if got := gpuContainer(p); got != "main" {
			t.Fatalf("%s: the dumped container is %q, not the GPU container", name, got)
		}
		regs, r := (&Agent{}).memberRegistrations(ctx, &nscapture.Plan{Namespace: "a", Members: []nscapture.Member{{Pod: p, GPU: true}}})
		if r != nil || regs[0] != "" {
			t.Fatalf("%s: %q %+v", name, regs, r)
		}
		rec := nscapture.Record{GPU: []bool{true}, Registrations: []string{""}}
		if _, err := (&Agent{}).writeNamespaceRegistrations(ctx, rec, []*corev1.Pod{realPod(t, name, "b")}); err != nil {
			t.Fatalf("%s: the restore does not proceed: %v", name, err)
		}
	}
}

// collisionBed is the verify restore of b's capture into a, with every
// placeholder running on a node whose agent (a harness) serves the
// checkpoints' metadata; the worker's placeholder has workerIP, and the
// etcd member had 10.0.0.5 at capture.
func (b *crossBed) collisionBed(t *testing.T, workerIP string) (nscapture.Record, []*corev1.Pod, *groupRestoreHarness) {
	t.Helper()
	rec := b.rec
	rec.State, rec.SourceNamespace = nscapture.StateVerifying, "a"
	return b.groupBed(t, rec, "a", workerIP)
}

// groupBed is the bed's capture rec (written as the record) restored into
// namespace ns through the group restore harness, its placeholders on one
// node; the worker's placeholder has address workerIP.
func (b *crossBed) groupBed(t *testing.T, rec nscapture.Record, ns, workerIP string) (nscapture.Record, []*corev1.Pod, *groupRestoreHarness) {
	t.Helper()
	ctx := context.Background()
	b.put(t, rec)
	view, ok, why := rec.For(ns)
	if !ok {
		t.Fatal(why)
	}
	g := func(i int, companion bool) *GPUShareGroupInfo {
		return &GPUShareGroupInfo{Session: "s", Index: i, Size: 3, Companion: companion}
	}
	h := newGroupRestoreHarness(t, map[string]*CheckpointMetadata{
		"ck-fe":   {SourcePodIP: "10.0.0.4", GPUShareGroup: g(0, true)},
		"ck-etcd": {SourcePodIP: "10.0.0.5", GPUShareGroup: g(1, true)},
		"ck-w":    {SourcePodIP: "10.0.0.6", GPUShareGroup: g(2, false)},
	})
	host, port, err := net.SplitHostPort(strings.TrimPrefix(h.srv.URL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	b.a.config.ListenAddr = ":" + port
	if _, err := b.kc.CoreV1().Nodes().Create(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-x"},
		Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: host}}}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	ips := map[string]string{"ck-fe": "10.1.0.4", "ck-etcd": "10.1.0.5", "ck-w": workerIP}
	var ph []*corev1.Pod
	for i, id := range view.Checkpoints {
		p := b.placeholder(ns, "ph-"+id, strconv.Itoa(i), id, id == "ck-w")
		p.Spec.NodeName, p.Status.PodIP = "node-x", ips[id]
		if _, err := b.kc.CoreV1().Pods(ns).Create(ctx, p, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		ph = append(ph, p)
	}
	return view, ph, h
}

// A placeholder that got the address another member had at capture fails
// the namespace's group restore before anything is restored; the engine
// says so as nscapture.ReplacePlaceholders, naming only that placeholder,
// so the driver replaces it rather than end the namespace cold.
func TestNSRestoreAddressCollisionAsksForReplacement(t *testing.T) {
	b := newCrossBed(t)
	view, ph, h := b.collisionBed(t, "10.0.0.5")
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(ctx, view, ph)
	var rp *nscapture.ReplacePlaceholders
	if !errors.As(err, &rp) || strings.Join(rp.Pods, ",") != "a/ph-ck-w" {
		t.Fatalf("restore: %v (%T); want a replacement of a/ph-ck-w", err, err)
	}
	if ac := new(addressCollision); !errors.As(err, &ac) {
		t.Fatalf("the collision is not kept as the cause: %v", err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 0 {
		t.Fatalf("%d member restores started before the collision was found", len(h.requests))
	}
}

// Any other failure of the group restore is not a replacement: the driver
// ends the namespace cold, as before.
func TestNSRestoreOtherFailureIsNoReplacement(t *testing.T) {
	b := newCrossBed(t)
	view, ph, h := b.collisionBed(t, "10.1.0.6")
	delete(h.ckpts, "ck-fe") // its node cannot fetch the checkpoint
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(ctx, view, ph)
	var rp *nscapture.ReplacePlaceholders
	if err == nil || errors.As(err, &rp) || !strings.Contains(err.Error(), "ck-fe") {
		t.Fatalf("restore: %v; want a failure of ck-fe that is no replacement", err)
	}
}

// The registrations the attempt wrote for a placeholder it replaces go
// before the replacement comes: a replacement of the same name could not
// write its own over another pod's.
func TestNSRestoreCollisionDeletesTheReplacedRegistrations(t *testing.T) {
	b := newCrossBed(t)
	view, ph, _ := b.collisionBed(t, "10.0.0.5")
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(ctx, view, ph)
	var rp *nscapture.ReplacePlaceholders
	if !errors.As(err, &rp) {
		t.Fatalf("restore: %v", err)
	}
	if _, gerr := b.a.dynClient.Resource(dynamoWorkerMetadata).Namespace("a").Get(ctx, "ph-ck-w", metav1.GetOptions{}); !apierrors.IsNotFound(gerr) {
		t.Fatalf("the replaced placeholder's registration is left: %v", gerr)
	}
}

// A namespace restore is bound to the placeholders' UIDs: a placeholder
// replaced under the same name, or being deleted, since the driver listed
// it is refused before any member restores.
func TestNSRestoreRefusesAReplacedOrTerminatingPlaceholder(t *testing.T) {
	for _, tc := range []string{"replaced", "terminating"} {
		t.Run(tc, func(t *testing.T) {
			b := newCrossBed(t)
			view, ph, h := b.collisionBed(t, "10.1.0.6")
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			cur, err := b.kc.CoreV1().Pods("a").Get(ctx, "ph-ck-etcd", metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			want := "being deleted"
			if tc == "replaced" {
				cur.UID, want = "a/ph-ck-etcd-2", "was replaced"
			} else {
				now := metav1.Now()
				cur.DeletionTimestamp = &now
			}
			if _, err := b.kc.CoreV1().Pods("a").Update(ctx, cur, metav1.UpdateOptions{}); err != nil {
				t.Fatal(err)
			}
			n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
			err = (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(ctx, view, ph)
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("restore: %v; want %q", err, want)
			}
			h.mu.Lock()
			defer h.mu.Unlock()
			if len(h.requests) != 0 {
				t.Fatalf("%d member restores started", len(h.requests))
			}
		})
	}
}

// A restore into another namespace whose capture recorded a Service the
// new namespace lacks is refused before anything is written or restored:
// a name of that Service the restored processes hold (built from the
// namespace they read at startup, the service-account namespace file
// among them) would reach the captured instance.
func TestNSRestoreElsewhereRefusesACapturedServiceTheNewNamespaceLacks(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	rec := b.rec
	rec.Services = []string{"backend=10.96.0.10"}
	b.put(t, rec)
	view, ok, why := rec.For("b")
	if !ok {
		t.Fatal(why)
	}
	var ph []*corev1.Pod
	for i, id := range view.Checkpoints {
		ph = append(ph, b.placeholder("b", "ph-"+id, strconv.Itoa(i), id, id == "ck-w"))
	}
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(ctx, view, ph)
	if err == nil || !strings.Contains(err.Error(), "Service backend of the captured namespace a") {
		t.Fatalf("restore into b without the captured Service backend: %v, want a refusal naming it", err)
	}
}

// A restore into another namespace sends every member's restore the
// Service moves and names (restore_services.go): the captured cluster
// address moved to the new namespace's Service's in the inet address
// map, and the headless Service's captured names pointing at the
// restore's own pods in the host aliases (no line for a ClusterIP
// Service's name). The capture's names carry no
// cluster domain here, so the name under it is left to each restoring
// agent (InClusterDomain).
func TestNSRestoreElsewhereSendsTheServiceMovesToEveryMember(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	rec := b.rec
	rec.Services = []string{"backend=10.96.0.10", "workers=None"}
	// backend had one endpoint at capture, the worker: the same-namespace
	// alias (ServiceAddrs) would map its address to the restored worker.
	// Elsewhere the move to the new namespace's backend wins, so the
	// address follows that Service rather than one pod.
	rec.ServiceAddrs = "10.96.0.10=10.0.0.6"
	for _, s := range []*corev1.Service{
		{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "backend"}, Spec: corev1.ServiceSpec{ClusterIP: "10.96.1.10"}},
		{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "workers"}, Spec: corev1.ServiceSpec{ClusterIP: corev1.ClusterIPNone, Selector: map[string]string{"role": "worker"}}},
	} {
		if _, err := b.kc.CoreV1().Services("b").Create(ctx, s, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := b.kc.DiscoveryV1().EndpointSlices("b").Create(ctx, &discoveryv1.EndpointSlice{
		ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "workers-x", Labels: map[string]string{discoveryv1.LabelServiceName: "workers"}},
		Endpoints:  []discoveryv1.Endpoint{{Addresses: []string{"10.1.0.6"}}}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	view, ph, h := b.groupBed(t, rec, "b", "10.1.0.6")
	// The headless workers Service selects the restore's worker.
	w, err := b.kc.CoreV1().Pods("b").Get(ctx, "ph-ck-w", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	w.Labels = map[string]string{"role": "worker"}
	if _, err := b.kc.CoreV1().Pods("b").Update(ctx, w, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	rctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	_ = (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(rctx, view, ph)
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != len(view.Checkpoints) {
		t.Fatalf("%d member restores for %d members", len(h.requests), len(view.Checkpoints))
	}
	for _, req := range h.requests {
		if !strings.Contains(","+req.InetAddrMap+",", ",10.96.0.10=10.96.1.10,") {
			t.Errorf("%s: inet address map %q does not move the captured backend address", req.CheckpointID, req.InetAddrMap)
		}
		got := map[string]hostAlias{}
		for _, a := range req.HostAliases {
			got[a.IP] = a
		}
		be, wk := got["10.96.1.10"], got["10.1.0.6"]
		if be.IP != "" {
			t.Errorf("%s: ClusterIP backend pinned in /etc/hosts %+v (known limit: its name goes to cluster DNS)", req.CheckpointID, be)
		}
		if strings.Join(wk.Names, " ") != "workers.a workers.a.svc" {
			t.Errorf("%s: headless alias %+v (aliases %+v)", req.CheckpointID, wk, req.HostAliases)
		}
	}
}

// A headless backend Service selects pods this restore does not restore
// (a Deployment that rolls). Its name cannot be pointed at their addresses:
// after a rollout the restored processes would resolve it to a dead
// address, or to an unrelated pod that got it. The restore is refused,
// naming the Service, before anything is restored; after the rollout no
// member holds the old address under the name.
func TestNSRestoreElsewhereDoesNotFreezeAHeadlessBackendsAddresses(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	rec := b.rec
	rec.Services = []string{"backend=None"}
	sel := map[string]string{"app": "backend"}
	if _, err := b.kc.CoreV1().Services("b").Create(ctx, &corev1.Service{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "backend"},
		Spec: corev1.ServiceSpec{ClusterIP: corev1.ClusterIPNone, Selector: sel}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	backendPod := func(name, ip string) {
		t.Helper()
		p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: name, Labels: sel},
			Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: ip}}
		if _, err := b.kc.CoreV1().Pods("b").Create(ctx, p, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		sl := &discoveryv1.EndpointSlice{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "backend-x", Labels: map[string]string{discoveryv1.LabelServiceName: "backend"}},
			Endpoints: []discoveryv1.Endpoint{{Addresses: []string{ip}}}}
		if _, err := b.kc.DiscoveryV1().EndpointSlices("b").Update(ctx, sl, metav1.UpdateOptions{}); err != nil {
			if _, err := b.kc.DiscoveryV1().EndpointSlices("b").Create(ctx, sl, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
		}
	}
	backendPod("backend-1", "10.2.0.1")
	view, ph, h := b.groupBed(t, rec, "b", "10.1.0.6")
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	rctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(rctx, view, ph)

	// The backend rolls: its pod and address are replaced.
	if err := b.kc.CoreV1().Pods("b").Delete(ctx, "backend-1", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	backendPod("backend-2", "10.2.0.2")

	h.mu.Lock()
	defer h.mu.Unlock()
	for _, req := range h.requests {
		for _, a := range req.HostAliases {
			for _, name := range a.Names {
				if strings.HasPrefix(name, "backend.a") {
					t.Errorf("%s: %s points at %s, an address of a pod the restore does not restore; after the rollout it is dead", req.CheckpointID, name, a.IP)
				}
			}
		}
	}
	if err == nil || !strings.Contains(err.Error(), "backend") || !strings.Contains(err.Error(), "backend-1") {
		t.Fatalf("restore: %v; want a refusal naming the Service backend and the pod it selects that the restore does not restore", err)
	}
	if len(h.requests) != 0 {
		t.Fatalf("%d member restores started", len(h.requests))
	}
}

// The wiring of the cluster-wide check: the restore reads every
// namespace's Services, so a third namespace's Service that holds a moved
// captured address refuses the restore before any member restore is sent.
// Listing only the new namespace's Services would miss it.
func TestNSRestoreElsewhereRefusesAMovedAddressAThirdNamespaceHolds(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	rec := b.rec
	rec.Services = []string{"backend=10.96.0.10"}
	for _, s := range []*corev1.Service{
		{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "backend"}, Spec: corev1.ServiceSpec{ClusterIP: "10.96.1.10"}},
		{ObjectMeta: metav1.ObjectMeta{Namespace: "team-c", Name: "metrics"}, Spec: corev1.ServiceSpec{ClusterIP: "10.96.0.10"}},
	} {
		if _, err := b.kc.CoreV1().Services(s.Namespace).Create(ctx, s, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	view, ph, h := b.groupBed(t, rec, "b", "10.1.0.6")
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	rctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(rctx, view, ph)
	if err == nil || !strings.Contains(err.Error(), "metrics of namespace team-c") {
		t.Fatalf("restore with team-c/metrics at the moved address: %v, want a refusal naming it", err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 0 {
		t.Fatalf("%d member restores sent before the refusal", len(h.requests))
	}
}

// The tenth-pass case through the restore itself: captured frontend was
// recreated in the captured namespace at backend's old VIP. The move of
// backend's VIP would send frontend's traffic from the restored pods to
// the new namespace's backend, so the restore is refused before any
// member restore (which installs the rules) is sent.
func TestNSRestoreElsewhereRefusesASourceServiceAtAnotherCapturedVIP(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	rec := b.rec
	rec.Services = []string{"backend=10.96.0.10", "frontend=10.96.0.11"}
	for _, s := range []*corev1.Service{
		{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "backend"}, Spec: corev1.ServiceSpec{ClusterIP: "10.96.1.10"}},
		{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "frontend"}, Spec: corev1.ServiceSpec{ClusterIP: "10.96.1.11"}},
		{ObjectMeta: metav1.ObjectMeta{Namespace: "a", Name: "frontend"}, Spec: corev1.ServiceSpec{ClusterIP: "10.96.0.10"}},
	} {
		if _, err := b.kc.CoreV1().Services(s.Namespace).Create(ctx, s, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	view, ph, h := b.groupBed(t, rec, "b", "10.1.0.6")
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	rctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	err := (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(rctx, view, ph)
	if err == nil || !strings.Contains(err.Error(), "Service frontend of namespace a") {
		t.Fatalf("restore with a/frontend at backend's captured VIP: %v, want a refusal naming it", err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 0 {
		t.Fatalf("%d member restores sent before the refusal", len(h.requests))
	}
}

// nsRestoreEngine.Restore end to end, over the group-restore harness (a
// stub agent per node, gpushare members that report restored): the verify
// restore of a capture in its own namespace records the pods it made. When
// that write fails, RecordRestored returns the error and changes nothing:
// the driver then does not complete the session, so the next driver
// records the pods, or the session's bound ends it cold, which fails the
// capture being verified (resolveColdVerify).
func TestNSRestoreRecordsItsPodsOrReportsWhyNot(t *testing.T) {
	// mode: "" the write succeeds; "fails" it fails; "reply lost" it is
	// committed and its reply lost (the update errors after it landed).
	for _, mode := range []string{"", "fails", "reply lost"} {
		t.Run(fmt.Sprintf("write %q", mode), func(t *testing.T) {
			b := newCrossBed(t)
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			rec := b.rec
			rec.State, rec.SourceNamespace = nscapture.StateVerifying, "a"
			b.put(t, rec)
			view, ok, why := rec.For("a")
			if !ok {
				t.Fatal(why)
			}
			h := newGroupRestoreHarness(t, map[string]*CheckpointMetadata{
				"ck-w":    {SourcePodIP: "10.0.0.1", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 0, Size: len(view.Checkpoints)}},
				"ck-fe":   {SourcePodIP: "10.0.0.3", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 1, Size: len(view.Checkpoints), Companion: true}},
				"ck-etcd": {SourcePodIP: "10.0.0.4", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 2, Size: len(view.Checkpoints), Companion: true}},
			})
			host, port, err := net.SplitHostPort(strings.TrimPrefix(h.srv.URL, "http://"))
			if err != nil {
				t.Fatal(err)
			}
			b.a.config.ListenAddr = ":" + port
			if _, err := b.kc.CoreV1().Nodes().Create(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n"},
				Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: host}}}}, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			var ph []*corev1.Pod
			for i, id := range view.Checkpoints {
				p := b.placeholder("a", "ph-"+id, strconv.Itoa(i), id, id == "ck-w")
				p.Spec.NodeName, p.Status.PodIP = "n", "10.1.0."+strconv.Itoa(10+i)
				if _, err := b.kc.CoreV1().Pods("a").Create(ctx, p, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
				ph = append(ph, p)
			}
			if mode != "" {
				failed := false
				b.kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
					cm, _ := a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
					if failed || cm == nil || cm.Name != criuGroupConfigMapName(rec.Key) || cm.Data[groupRestoredPodsKey] == "" {
						return false, nil, nil
					}
					failed = true
					if mode == "reply lost" {
						if err := b.kc.Tracker().Update(a.GetResource(), cm, a.GetNamespace()); err != nil {
							return true, nil, err
						}
						return true, nil, apierrors.NewServiceUnavailable("the reply was lost")
					}
					return true, nil, errWriteRefused()
				})
			}
			n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
			eng := &nsRestoreEngine{n: n, log: quietEntry()}
			if err := eng.Restore(ctx, view, ph); err != nil {
				t.Fatalf("restore: %v", err)
			}
			// As the driver does after Complete, before it completes the
			// session.
			rerr := eng.RecordRestored(ctx, view, ph, ownsAlways)
			cm, err := b.kc.CoreV1().ConfigMaps(b.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(rec.Key), metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			switch d := cm.Data; {
			case mode == "fails" && (rerr == nil || d["state"] != criuGroupStateVerifying || d[groupRestoredPodsKey] != ""):
				t.Fatalf("a failed write: err %v, record %v; want the error and the record unchanged", rerr, d)
			case mode != "fails" && (rerr != nil || d["state"] != criuGroupStateVerifying || d[groupRestoredPodsKey] == ""):
				t.Fatalf("the restore did not record its pods for verification (err %v): %v", rerr, d)
			}
		})
	}
}

// viewScale answers /scale reads with each controller's count, by name.
type viewScale map[string]int32

func (v viewScale) Replicas(_ context.Context, _, _, _, name string) (int32, error) {
	return v[name], nil
}

func TestFunctionNamespaceRoutesExistingV1Placeholder(t *testing.T) {
	noServiceAccount(t)
	ctx := t.Context()
	p := criuPlaceholderPod(corev1.PodRunning, true)
	p.Spec.Containers = []corev1.Container{{Name: "inference", Command: []string{webhook.IdleBin}}}
	p.Spec.ReadinessGates = []corev1.PodReadinessGate{{ConditionType: webhook.CRIURestoredCondition}}
	p.Spec.NodeName = "node-1"
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: p.Namespace, Labels: map[string]string{"function-version-id": "old-admission"}}}
	kc := fake.NewSimpleClientset(ns, p)
	a := &Agent{kubeClient: kc, log: quietLog(), config: Config{NodeName: p.Spec.NodeName}}
	c := a.criuRestorer()
	id := p.Annotations[webhook.CRIURestoreAnnotation]
	vouchScope(t, c, "function-version/old-admission", id)
	if err := os.WriteFile(filepath.Join(a.config.CheckpointDir, id, "inventory.img"), []byte("local"), 0o600); err != nil {
		t.Fatal(err)
	}
	prev := restoreForRequest
	t.Cleanup(func() { restoreForRequest = prev })
	called := make(chan RestoreRequest, 2)
	restoreForRequest = func(_ *Agent, _ context.Context, req RestoreRequest) (*RestoreResult, error) {
		called <- req
		return &RestoreResult{}, nil
	}
	for range 3 {
		c.consider(ctx, p)
	}
	select {
	case req := <-called:
		if req.PlaceholderPodUID != string(p.UID) || req.CheckpointID != id {
			t.Fatal("changed placeholder")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("placeholder left without a driver")
	}
	eventually(t, "the restored mark", func() bool {
		live, err := kc.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{})
		return err == nil && live.Annotations[webhook.CRIURestoredAnnotation] != ""
	})
	live, err := kc.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	// A restarted agent must leave a marked pod with the namespace driver.
	next := (&Agent{kubeClient: kc, log: quietLog(), config: a.config}).criuRestorer()
	if !next.considerNamespace(ctx, live) {
		t.Error("a marked placeholder went back to v1")
	}
	eventually(t, "namespace attempt to finish", func() bool {
		_, busy := next.a.namespaceCapture().running.Load(p.Namespace)
		return !busy
	})
	if len(called) != 0 {
		t.Error("duplicate restore")
	}
}
