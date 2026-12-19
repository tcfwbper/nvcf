// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/vishvananda/netlink"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// RDMA a process holds outside the shim is a transport the capture cannot
// release: refused for the configuration. Anything else may clear.
func TestPreflightRefusalClasses(t *testing.T) {
	r := preflightRefusal([]PreflightFinding{{Pod: "ns/a", Check: "agents", Detail: "an agent is not settled"}})
	if r.Reason != nscapture.ReasonPreflight || r.Class() != nscapture.Transient || !strings.Contains(r.Detail, "ns/a: agents") {
		t.Fatalf("%+v", r)
	}
	r = preflightRefusal([]PreflightFinding{
		{Pod: "ns/a", Check: "agents", Detail: "x"},
		{Pod: "ns/b", Check: "rdma", Detail: "process 7 holds RDMA devices /dev/infiniband/uverbs0"},
	})
	if r.Reason != nscapture.ReasonTransport || r.Class() != nscapture.Structural || !strings.Contains(r.Detail, "uverbs0") {
		t.Fatalf("%+v", r)
	}
}

func diagConn(state uint8, src string, sport uint16, dst string, dport uint16, rq uint32, rx uint64) *netlink.InetDiagTCPInfoResp {
	s := &netlink.Socket{State: state, RQueue: rq}
	s.ID.Source, s.ID.SourcePort = net.ParseIP(src), sport
	s.ID.Destination, s.ID.DestinationPort = net.ParseIP(dst), dport
	return &netlink.InetDiagTCPInfoResp{InetDiagMsg: s, TCPInfo: &netlink.TCPInfo{Bytes_received: rx}}
}

// A connection is inbound when its local port is one the namespace
// listens on; listening sockets themselves are not connections.
func TestInboundConnsMarksListeningPorts(t *testing.T) {
	got := inboundConns([]*netlink.InetDiagTCPInfoResp{
		diagConn(tcpStateListen, "0.0.0.0", 8000, "0.0.0.0", 0, 0, 0),
		diagConn(tcpStateEstablished, "10.0.0.2", 8000, "10.9.9.9", 5555, 12, 300),
		diagConn(tcpStateEstablished, "10.0.0.2", 41000, "10.9.9.7", 443, 0, 900),
		{InetDiagMsg: nil},
	}, nil)
	if len(got) != 2 {
		t.Fatalf("conns %+v", got)
	}
	in, out := got[0], got[1]
	if !in.Inbound || in.Local != "10.0.0.2:8000" || in.Remote != "10.9.9.9:5555" || in.RecvQ != 12 || in.BytesReceived != 300 {
		t.Fatalf("inbound %+v", in)
	}
	if out.Inbound {
		t.Fatalf("outbound marked inbound: %+v", out)
	}
}

// Connections to members and loopback survive the dump; any other peer's
// is closed before it.
func TestKeepPeer(t *testing.T) {
	keep := keepPeer(map[string]bool{"10.0.0.5": true, "fd00::5": true})
	for ip, want := range map[string]bool{"10.0.0.5": true, "127.0.0.1": true, "::1": true, "fd00::5": true, "10.0.0.6": false, "172.20.0.1": false} {
		if got := keep(net.ParseIP(ip)); got != want {
			t.Errorf("%s: keep %v, want %v", ip, got, want)
		}
	}
}

// Namespace capture lets a namespace of one GPU member vote and restore
// alone; the group paths keep their two-member floor otherwise.
func TestGroupMinimumMembers(t *testing.T) {
	g := &GPUShareGroupInfo{Session: "s1", Index: 0, Size: 1}
	one := []groupRestoreEntry{{Name: "a", OldIP: "10.0.0.1", NewIP: "10.1.0.1", Group: g}}
	if _, err := planGroupRestore(one); err == nil || !strings.Contains(err.Error(), "at least 2") {
		t.Fatalf("v1 floor: %v", err)
	}
	if got, err := planGroupRestoreMin(one, 1, groupPart{}); err != nil || got != "10.0.0.1=10.1.0.1" {
		t.Fatalf("one member: %q %v", got, err)
	}
	if _, err := planGroupRestoreMin(nil, 0, groupPart{}); err == nil {
		t.Fatal("no member accepted")
	}
	a := &Agent{}
	log := logrus.NewEntry(logrus.New())
	m := []CheckpointRequest{{}}
	if _, err := a.groupCheckpoint(context.Background(), GroupCheckpointRequest{Members: m}, log); err == nil || !strings.Contains(err.Error(), "at least 2") {
		t.Fatalf("checkpoint v1 floor: %v", err)
	}
	if _, err := a.groupCheckpoint(context.Background(), GroupCheckpointRequest{Members: m, minMembers: 1}, log); err == nil || strings.Contains(err.Error(), "at least") {
		t.Fatalf("checkpoint one member: %v (want past the member count)", err)
	}
	rm := []GroupRestoreMember{{}}
	if _, err := a.groupRestore(context.Background(), GroupRestoreRequest{Members: rm}, log); err == nil || !strings.Contains(err.Error(), "at least 2") {
		t.Fatalf("restore v1 floor: %v", err)
	}
	if _, err := a.groupRestore(context.Background(), GroupRestoreRequest{Members: rm, minMembers: 1}, log); err == nil || strings.Contains(err.Error(), "at least") {
		t.Fatalf("restore one member: %v (want past the member count)", err)
	}
}

func TestSessionPods(t *testing.T) {
	now := metav1.NewTime(time.Now())
	pod := func(name, key string, mod func(*corev1.Pod)) corev1.Pod {
		p := corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: name, Annotations: map[string]string{}}, Status: corev1.PodStatus{Phase: corev1.PodRunning}}
		if key != "" {
			p.Annotations[nscapture.SessionAnnotation] = key
		}
		if mod != nil {
			mod(&p)
		}
		return p
	}
	got := sessionPods([]corev1.Pod{
		pod("restored", "ns2-a", func(p *corev1.Pod) { p.Annotations[webhook.CRIURestoredAnnotation] = "t" }),
		pod("placeholder", "ns2-a", nil),
		pod("other-record", "ns2-b", nil),
		pod("cold", "", nil),
		pod("deleting", "ns2-a", func(p *corev1.Pod) { p.DeletionTimestamp = &now }),
		pod("done", "ns2-a", func(p *corev1.Pod) { p.Status.Phase = corev1.PodFailed }),
	}, "ns2-a", "")
	var names []string
	for _, p := range got {
		names = append(names, p.Name)
	}
	if strings.Join(names, ",") != "restored,placeholder" {
		t.Fatalf("session pods %v", names)
	}
}

func TestNamespaceCaptureConfig(t *testing.T) {
	c := NamespaceCaptureConfig{}.nsConfig()
	d := nscapture.DefaultConfig()
	if c.WarmFor != d.WarmFor || c.RestoreWait != d.RestoreWait || len(c.IndexLabelKeys) != len(d.IndexLabelKeys) {
		t.Fatalf("defaults %+v", c)
	}
	if strings.Join(c.ScopeLabels, ",") != strings.Join(criuScopeLabels, ",") {
		t.Fatalf("scope labels %v, want v1's %v", c.ScopeLabels, criuScopeLabels)
	}
	c = NamespaceCaptureConfig{EdgeServiceSelector: "role=edge", ExcludeSelector: "app=x", IndexLabelKeys: []string{"idx"},
		WarmFor: time.Minute * 2, RestoreWait: time.Minute}.nsConfig()
	if c.EdgeServiceSelector != "role=edge" || c.Exclude.Selector != "app=x" || c.IndexLabelKeys[0] != "idx" || c.WarmFor != 2*time.Minute || c.RestoreWait != time.Minute {
		t.Fatalf("overrides %+v", c)
	}
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
}

// A function namespace's pods are namespace capture's and any other
// namespace's stay v1's.
func TestNamespaceCaptureOwnsFunctionNamespacesOnly(t *testing.T) {
	kc := fake.NewSimpleClientset(
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-nscap-fn", Labels: map[string]string{"function-version-id": "fv-1"}}},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "nscap-plain"}},
	)
	pod := func(ns string) *corev1.Pod {
		return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "p"}}
	}
	b := newTestAgent(t, t.TempDir())
	b.kubeClient = kc
	n := b.namespaceCapture()
	if n == nil {
		t.Fatal("no namespace capture")
	}
	if owned, ok := n.owns(context.Background(), pod("sr-nscap-fn")); !owned || !ok {
		t.Fatalf("function namespace: owned %v ok %v", owned, ok)
	}
	if owned, ok := n.owns(context.Background(), pod("nscap-plain")); owned || !ok {
		t.Fatalf("plain namespace: owned %v ok %v", owned, ok)
	}
	if owned, ok := n.owns(context.Background(), pod("nscap-missing")); owned || ok {
		t.Fatalf("unreadable namespace: owned %v ok %v (nothing may act)", owned, ok)
	}
	c := newTestAgent(t, t.TempDir())
	c.kubeClient = kc
	c.config.NamespaceCapture = NamespaceCaptureConfig{EdgeServiceSelector: "a in (b"}
	if c.namespaceCapture() != nil {
		t.Fatal("an invalid configuration ran")
	}
}

// The webhook finds the record the capture wrote, under the same key.
func TestNamespaceCaptureAdmissionFindsTheRecord(t *testing.T) {
	kc := fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-rec", Labels: map[string]string{"function-version-id": "fv-rec"}}})
	b := newTestAgent(t, t.TempDir())
	b.kubeClient = kc
	adm := b.namespaceCaptureAdmission()
	if adm == nil || adm.Sessions == nil {
		t.Fatal("no namespace capture admission")
	}
	ctx := context.Background()
	labels := map[string]string{"function-version-id": "fv-rec"}
	if _, ok, err := adm.Record(ctx, "sr-rec", labels); ok || err != nil {
		t.Fatalf("no record yet: ok %v err %v", ok, err)
	}
	scope, _ := adm.Config.Scope(labels)
	key := nscapture.RecordKey(scope, b.keyDriver(ctx))
	rec := nscapture.Record{Key: key, State: nscapture.StateComplete, Scope: scope, ServicesRecorded: true, Namespace: "sr-cap", Checkpoints: []string{"ck-0"}, GPU: []bool{true},
		Slots: []nscapture.Slot{{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"}}, Controllers: map[string]int{"apps/StatefulSet/w": 1}}
	d := map[string]string{}
	rec.Encode(d)
	if _, err := kc.CoreV1().ConfigMaps(b.criuFailedNamespace()).Create(ctx, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{
		Name: criuGroupConfigMapName(key), Namespace: b.criuFailedNamespace()}, Data: d}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	got, ok, err := adm.Record(ctx, "sr-rec", labels)
	if !ok || err != nil || got.Key != key || got.Checkpoints[0] != "ck-0" {
		t.Fatalf("record %+v ok %v err %v", got, ok, err)
	}
	// A2: one recorded under an older rule (no namespace) is captured
	// again: admission finds none, and holds the namespace for it, also
	// with its attempts spent (once outside them). Past that one
	// recapture, it is found (and restores nowhere).
	cm, _ := kc.CoreV1().ConfigMaps(b.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	delete(cm.Data, "namespace")
	cm.Data["captures"] = "1"
	if _, err := kc.CoreV1().ConfigMaps(b.criuFailedNamespace()).Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := adm.Record(ctx, "sr-rec", labels); ok || err != nil {
		t.Fatalf("an older-rule record with attempts left was found: %v %v", ok, err)
	}
	cm.Data["captures"] = strconv.Itoa(criuGroupMaxCaptures)
	if _, err := kc.CoreV1().ConfigMaps(b.criuFailedNamespace()).Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := adm.Record(ctx, "sr-rec", labels); ok || err != nil {
		t.Fatalf("an older-rule record with its attempts spent was found, so never captured again: %v %v", ok, err)
	}
	// Its one recapture for the current rule made (the claim records the
	// rule), it is found, whatever its attempts.
	cm.Data["captures"] = strconv.Itoa(criuGroupMaxCaptures + 1)
	cm.Data[nscapture.RuleRecaptureKey] = nscapture.RecordRule
	if _, err := kc.CoreV1().ConfigMaps(b.criuFailedNamespace()).Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if got, ok, err := adm.Record(ctx, "sr-rec", labels); !ok || err != nil {
		t.Fatalf("past its one recapture: not found: %v %v", ok, err)
	} else if ok, _ := got.Restorable("sr-rec"); ok {
		t.Fatal("an older-rule record restores")
	}
	d["namespace"] = "sr-cap"
	// A v1 record under the key is not a namespace capture.
	delete(d, nscapture.SchemaVersionKey)
	cm, _ = kc.CoreV1().ConfigMaps(b.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	cm.Data = d
	if _, err := kc.CoreV1().ConfigMaps(b.criuFailedNamespace()).Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := adm.Record(ctx, "sr-rec", labels); ok {
		t.Fatal("a record without the v2 schema was read as one")
	}
}

// A placeholder already running a GPU process (a CUDA sidecar sharing its
// pid namespace) refuses the restore. Namespace capture must not read that
// refusal as "already restored": nothing proves the restored tree runs.
func TestNamespaceRestoreRefusalIsAFailure(t *testing.T) {
	ph := []*corev1.Pod{
		{ObjectMeta: metav1.ObjectMeta{Name: "p0", Namespace: "ns", Annotations: map[string]string{webhook.CRIURestoreAnnotation: "ck", webhook.CRIURestoreContainerAnnotation: "main"}}},
		{ObjectMeta: metav1.ObjectMeta{Name: "p1", Namespace: "ns", Annotations: map[string]string{webhook.CRIURestoreAnnotation: "ck", webhook.CRIURestoreContainerAnnotation: "main"}}},
	}
	req := nsRestoreRequest(nscapture.Record{ServiceAddrs: "a=b"}, ph)
	if len(req.Members) != 2 || req.minMembers != 1 || !req.KeepFailedPods || req.ServiceAddrs != "a=b" || !req.Members[1].ReservePIDs {
		t.Fatalf("request = %+v", req)
	}
	refused := GroupRestoreMemberResult{Failure: report.FailureOf(errNotPlaceholder, codeRestoreFailed)}
	all := []GroupRestoreMemberResult{refused, refused}
	if refusalCountsAsRestored(req, all) {
		t.Error("a namespace restore must fail when every placeholder refuses: a sidecar's GPU process is not the restored engine")
	}
}

// A restart of the restored container after the restore is read as the
// engine gone, at once, and ends the whole session: every pod it admitted
// is deleted so the controllers recreate them cold. (A namespace restore
// goes through the group restore, which writes the captured members' names
// into each placeholder's /etc/hosts, restore_hostnames.go; a restarted
// container starts cold, from the new namespace's spec, so nothing it
// needs is lost with it.)
func TestNamespaceRestoreEndsOnAContainerRestart(t *testing.T) {
	key := nscapture.RecordKeyPrefix + "abc"
	restored := time.Now().Add(-time.Minute)
	pod := func(name string) *corev1.Pod {
		return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "fn", UID: "u-" + types.UID(name),
			Annotations: map[string]string{nscapture.SessionAnnotation: key, webhook.CRIUGroupAnnotation: key,
				webhook.CRIURestoreAnnotation: "ck", webhook.CRIURestoredAnnotation: restored.UTC().Format(time.RFC3339)}},
			Status: corev1.PodStatus{Phase: corev1.PodRunning}}
	}
	p0, p1 := pod("p0"), pod("p1")
	other := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "x", Namespace: "fn"}}
	p0.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "main", RestartCount: 1,
		LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{FinishedAt: metav1.NewTime(time.Now())}}}}
	kc := fake.NewSimpleClientset(p0, p1, other)
	a := &Agent{kubeClient: kc, log: logrus.New()}
	c := a.criuRestorer()
	ctx := context.Background()

	reason, sure := c.restoredEngineGone(ctx, p0, "main")
	if reason == "" || !sure {
		t.Fatalf("restart after restore: reason %q sure %v; want an immediate failure", reason, sure)
	}
	// A restart before the restore is not this restore's failure.
	early := p1.DeepCopy()
	early.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "main", RestartCount: 1,
		LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{FinishedAt: metav1.NewTime(restored.Add(-time.Minute))}}}}
	a.runtime = pidRuntime{}
	if r, s := c.restoredEngineGone(ctx, early, "main"); s {
		t.Errorf("a restart before the restore read as sure: %q", r)
	}

	c.failRestored(ctx, p0, restoredRef{group: key, checkpoint: "ck"}, errors.New("the restored engine is gone: "+reason))
	left := remainingPods(t, kc)
	if len(left) != 1 || !strings.HasSuffix(left[0], "x") {
		t.Errorf("pods left = %v; the session's pods must all go, nothing else", left)
	}
}

// Node agents not settled (a rollout in progress) is waited out with the
// namespace held; a record another capture is writing is busy.
func TestAgentsUnsettledAndBusyRecordAreWaitedOut(t *testing.T) {
	r := agentsRefusal(agentsSettledOn([]corev1.Pod{agentPod("a", "n1", "5d5b747bdd", true), agentPod("b", "n2", "7878db479d", true)}, []string{"n1"}))
	if r.Reason != nscapture.ReasonAgentsUnsettled || !nscapture.Waits(r.Reason) || !strings.Contains(r.Detail, "rollout") {
		t.Fatalf("%+v", r)
	}
	never := func(map[string]string) bool { return false }
	if why, busy, _ := recordBlocks(map[string]string{"state": criuGroupStateCapturing}, "s", never); why == "" || !busy {
		t.Fatalf("capturing: %q busy %v", why, busy)
	}
	if why, busy, _ := recordBlocks(map[string]string{"state": criuGroupStateVerifying}, "s", never); why == "" || busy {
		t.Fatalf("verifying: %q busy %v", why, busy)
	}
	if why, busy, _ := recordBlocks(map[string]string{nsRefusalClassKey: string(nscapture.Structural), nsRefusedStickyKey: "s", "state": criuGroupStateFailed}, "s", never); why == "" || busy {
		t.Fatalf("refused: %q busy %v", why, busy)
	}
}

// A verify restore that ends cold (here: its wait ran out) fails the
// capture, so the namespace's next warm instance captures it again rather
// than finding it "verifying" for good; the attempts bound the retries, and
// a cold session older than the capture says nothing of it.
func TestColdVerifyFailsTheCapture(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		name       string
		captures   string
		staleCold  bool
		wantState  string
		wantBlocks bool
	}{
		{"attempts left: captured again", "1", false, criuGroupStateRestoreFailed, false},
		{"out of attempts: no loop", strconv.Itoa(criuGroupMaxCaptures), false, criuGroupStateRestoreFailed, true},
		{"a cold session older than the capture", "1", true, criuGroupStateVerifying, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, _ := lifecycleAgent(t, "GB300-cold-verify")
			cfg := nscapture.DefaultConfig()
			n := &nsCapture{a: c.a, c: c, cfg: cfg,
				sessions: &nscapture.Sessions{Client: c.a.kubeClient, Namespace: c.a.criuFailedNamespace(), Config: cfg}}
			key := nscapture.RecordKey("fv-1", 0)
			if _, err := c.a.kubeClient.CoreV1().Namespaces().Create(ctx, &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-a"}}, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			if tc.staleCold {
				// An earlier claim's session, however recent: not this
				// claim's.
				if err := n.sessions.Reset(ctx, "sr-a", key, "claim-0"); err != nil {
					t.Fatal(err)
				}
				if _, err := n.sessions.FlipCold(ctx, "sr-a", "an earlier capture's restore"); err != nil {
					t.Fatal(err)
				}
			}
			d := map[string]string{nscapture.SchemaVersionKey: nscapture.SchemaVersion, "state": criuGroupStateVerifying,
				"sourceNamespace": "sr-a", "size": "1", "checkpoint.0": "ck-0", "slot.0": "x", "captures": tc.captures,
				"startedAt": time.Now().UTC().Format(time.RFC3339), nsClaimKey: "claim-1"}
			if _, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Create(ctx, &corev1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key)}, Data: d}, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			if !tc.staleCold {
				// The capture opens the session after its record; the
				// restore's wait runs out.
				if err := n.sessions.Reset(ctx, "sr-a", key, "claim-1"); err != nil {
					t.Fatal(err)
				}
				if _, err := n.sessions.FlipCold(ctx, "sr-a", "no placeholder advanced for 10m0s; waiting on: slot 4 pod frontend-0: init download-ngc-model (1 of 1) running"); err != nil {
					t.Fatal(err)
				}
			}
			e := &nsEngine{n: n, log: quietEntry(), containers: map[string]string{}}
			why, busy, err := e.RecordBlocks(ctx, key, "sticky")
			if err != nil || busy || (why != "") != tc.wantBlocks {
				t.Fatalf("blocks %q busy %v err %v, want blocked %v", why, busy, err, tc.wantBlocks)
			}
			cm, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if cm.Data["state"] != tc.wantState {
				t.Fatalf("state %q, want %q: %v", cm.Data["state"], tc.wantState, cm.Data)
			}
			if tc.wantState == criuGroupStateRestoreFailed && !strings.Contains(cm.Data["reason"], "download-ngc-model") {
				t.Fatalf("reason %q", cm.Data["reason"])
			}
		})
	}
}

// The agent of any placeholder's node drives its namespace's restore, not
// only slot 0's: with slot 0 never admitted (or never scheduled), slot 1's
// agent drives, and the session records what it waits on. A session left
// `restoring` (an agent restart mid-restore) is driven again too, so it
// ends within its bound instead of leaving placeholders idle, and so is
// one left restored and never completed, from a placeholder already
// marked restored (a driver that stopped between the marks and the
// completion).
func TestNamespaceRestoreDrivenFromAnySlot(t *testing.T) {
	for _, state := range []string{nscapture.SessionPending, nscapture.SessionRestoring, nscapture.SessionRestored} {
		t.Run(state, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			ns := "sr-any"
			kc := fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: ns, Labels: map[string]string{"function-version-id": "fv-any"}}})
			a := newTestAgent(t, t.TempDir())
			a.kubeClient = kc
			a.config.NodeName = "node-1"
			n := a.namespaceCapture()
			scope, _ := n.cfg.Scope(map[string]string{"function-version-id": "fv-any"})
			key := nscapture.RecordKey(scope, 0)
			rec := nscapture.Record{Key: key, State: nscapture.StateComplete, Scope: scope, ServicesRecorded: true, Namespace: "sr-cap", Checkpoints: []string{"ck-0", "ck-1"}, GPU: []bool{true, true},
				Slots: []nscapture.Slot{{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"},
					{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: nscapture.FingerprintRule + "-f", Index: "1"}},
				Controllers: map[string]int{"apps/StatefulSet/w": 2}}
			d := map[string]string{}
			rec.Encode(d)
			if _, err := kc.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{
				Name: criuGroupConfigMapName(key), Namespace: a.criuFailedNamespace()}, Data: d}, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			if _, err := n.sessions.Begin(ctx, ns, key); err != nil {
				t.Fatal(err)
			}
			if state == nscapture.SessionRestoring {
				if moved, err := n.sessions.Mark(ctx, ns, nscapture.SessionPending, nscapture.SessionRestoring); !moved || err != nil {
					t.Fatalf("mark %v %v", moved, err)
				}
				// Left restoring past its bound by a driver that
				// stopped: the driver's effect is to end it.
				later := time.Now().Add(n.cfg.RestoreTimeout + n.cfg.RestoreWait + time.Hour)
				n.sessions.Now = func() time.Time { return later }
			}
			if state == nscapture.SessionRestored {
				sess, _ := n.sessions.Get(ctx, ns)
				if moved, err := n.sessions.BeginRestore(ctx, ns, sess, "stopped"); !moved || err != nil {
					t.Fatalf("begin %v %v", moved, err)
				}
				mine := *sess
				mine.State, mine.Restorer = nscapture.SessionRestoring, "stopped"
				if moved, err := n.sessions.EndRestore(ctx, ns, &mine, nscapture.SessionRestored, ""); !moved || err != nil {
					t.Fatalf("end %v %v", moved, err)
				}
				later := time.Now().Add(n.cfg.RestoreWait + time.Hour)
				n.sessions.Now = func() time.Time { return later }
			}
			opened, _ := n.sessions.Get(ctx, ns)
			ph := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "w-1", Namespace: ns, UID: "u-w-1",
				Annotations: map[string]string{nscapture.SessionAnnotation: key, nscapture.SlotAnnotation: "1",
					webhook.CRIURestoreAnnotation: "ck-1", nscapture.SessionIDAnnotation: nscapture.SessionID(opened)}},
				Spec: corev1.PodSpec{NodeName: "node-1"}}
			if state == nscapture.SessionRestored {
				ph.Annotations[webhook.CRIURestoredAnnotation] = "ck-1"
			}
			if _, err := kc.CoreV1().Pods(ns).Create(ctx, ph, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			n.considerPlaceholder(ctx, ph)
			// The driver's effect, not its bookkeeping: pending, it
			// records what the restore waits on; restoring past its
			// bound, it ends the session cold.
			deadline := time.Now().Add(5 * time.Second)
			for {
				sess, err := n.sessions.Get(ctx, ns)
				if err != nil {
					t.Fatal(err)
				}
				if (state == nscapture.SessionPending && !sess.ProgressAt.IsZero()) ||
					(state != nscapture.SessionPending && sess.State == nscapture.SessionCold) {
					break
				}
				if time.Now().After(deadline) {
					t.Fatalf("no driver for a session whose slot 0 placeholder is absent: session %+v", sess)
				}
				time.Sleep(10 * time.Millisecond)
			}
			cancel()
			for deadline = time.Now().Add(5 * time.Second); ; {
				driving := false
				n.driving.Range(func(any, any) bool { driving = true; return false })
				if !driving {
					break
				}
				if time.Now().After(deadline) {
					t.Fatal("the driver did not exit once cancelled")
				}
				time.Sleep(10 * time.Millisecond)
			}
		})
	}
}

// ReleaseEdge never sets a pod marked as being captured into service (it
// would serve frozen); a pod merely awaiting its capture is released.
func TestNSReleaseEdgeSkipsAPodBeingCaptured(t *testing.T) {
	gated := func(name, reason string) *corev1.Pod {
		return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "sr-a", UID: types.UID("u-" + name)},
			Spec:   corev1.PodSpec{ReadinessGates: []corev1.PodReadinessGate{{ConditionType: capturehold.Condition}}},
			Status: corev1.PodStatus{Conditions: []corev1.PodCondition{{Type: capturehold.Condition, Status: corev1.ConditionFalse, Reason: reason}}}}
	}
	capt, await := gated("capt", capturehold.CapturingReason), gated("await", capturehold.AwaitingReason)
	kc := fake.NewSimpleClientset(capt, await)
	a := newTestAgent(t, t.TempDir())
	a.kubeClient = kc
	e := &nsEngine{n: a.namespaceCapture(), log: logrus.NewEntry(a.log)}
	e.ReleaseEdge(context.Background(), []*corev1.Pod{capt, await}, "NotCaptured", "test")
	for name, want := range map[string]bool{"capt": false, "await": true} {
		p, err := kc.CoreV1().Pods("sr-a").Get(context.Background(), name, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		if capturehold.Settled(p) != want {
			t.Errorf("%s released=%v, want %v", name, capturehold.Settled(p), want)
		}
	}
}

// A namespace plan is selected before the driver reads the pod and
// before the member opens its container. Reusing the name at either
// step must not checkpoint the replacement.
func TestNamespaceCheckpointPinsSourceUID(t *testing.T) {
	for _, tc := range []struct {
		name                      string
		planned, current, runtime string
		wantRequests              int32
		wantSuccess               bool
	}{
		{"same pod", markerUID, markerUID, markerUID, 1, true},
		{"plan missing UID", "", markerUID, markerUID, 0, false},
		{"replaced before driver", markerUID, otherMarkerUID, otherMarkerUID, 0, false},
		{"driver missing UID", markerUID, "", markerUID, 0, false},
		{"replaced before lookup", markerUID, markerUID, otherMarkerUID, 1, false},
		{"runtime missing UID", markerUID, markerUID, "", 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var requests atomic.Int32
			peer := &Agent{runtime: uidRuntime{uid: tc.runtime}, log: quietLog()}
			// Stop at the reservation if the member accepts the container.
			peer.capturing.Store("0123456789abcdef", struct{}{})
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/v1/checkpoint" {
					w.WriteHeader(http.StatusNoContent)
					return
				}
				requests.Add(1)
				var req CheckpointRequest
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				_, err := peer.Checkpoint(r.Context(), req)
				if !tc.wantSuccess {
					if err == nil || !strings.Contains(err.Error(), "source pod UID") {
						t.Errorf("want refusal before capture reservation, got %v", err)
					}
					w.WriteHeader(http.StatusConflict)
					return
				}
				if !errors.Is(err, ErrCaptureInProgress) {
					t.Errorf("matching UID did not reach reservation: %v", err)
				}
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(CheckpointResult{CheckpointID: "ck-a", ContainerName: "main"})
			}))
			defer srv.Close()
			u, err := url.Parse(srv.URL)
			if err != nil {
				t.Fatal(err)
			}
			node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1"},
				Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: "InternalIP", Address: u.Hostname()}}}}
			p := memberPod("a", true, 0)
			p.UID, p.Spec.NodeName = types.UID(tc.planned), "n1"
			current := p.DeepCopy()
			current.UID = types.UID(tc.current)
			a := &Agent{kubeClient: fake.NewClientset(node, current), config: Config{ListenAddr: ":" + u.Port()}, log: quietLog()}
			e := &nsEngine{n: &nsCapture{a: a}, log: quietEntry()}
			out, stopped, err := e.Checkpoint(t.Context(), &nscapture.Plan{Members: []nscapture.Member{{Pod: p, GPU: true}}})
			if requests.Load() != tc.wantRequests || (err == nil) != tc.wantSuccess || (!tc.wantSuccess && (stopped || len(out) != 0)) {
				t.Fatalf("requests=%d stopped=%v results=%d err=%v", requests.Load(), stopped, len(out), err)
			}
		})
	}
}

// The namespace capture judges a restore elsewhere from the host names
// each member's capture recorded (nscapture.DecideNamespace): the agent's
// checkpoint result carries them to it.
func TestNamespaceCheckpointCarriesTheMembersHostNames(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/checkpoint" {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		var req CheckpointRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(CheckpointResult{CheckpointID: "ck-" + req.PodName, ContainerName: "main",
			HostNames: []string{req.PodName + "-0.svc0.ns.svc.cluster.local", req.PodName + "-0"}})
	}))
	defer srv.Close()
	u, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1"},
		Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: "InternalIP", Address: u.Hostname()}}}}
	p := memberPod("a", true, 0)
	p.Spec.NodeName = "n1"
	a := &Agent{kubeClient: fake.NewClientset(node, p), config: Config{ListenAddr: ":" + u.Port()}, log: quietLog()}
	e := &nsEngine{n: &nsCapture{a: a}, log: quietEntry(), containers: map[string]string{}}
	out, _, err := e.Checkpoint(context.Background(), &nscapture.Plan{Members: []nscapture.Member{{Pod: p}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || strings.Join(out[0].HostNames, " ") != "a-0.svc0.ns.svc.cluster.local a-0" {
		t.Fatalf("results %+v", out)
	}
}

// A restore into another namespace leaves out the members that start cold
// there (a frontend reading its namespace): the remaining members of the
// group checkpoint restore with their own indices. Before, such a restore
// failed "the instance had 4 pods, the request restores 3" and the
// namespace started cold.
func TestNamespaceRestoreElsewhereOfPartOfTheGroup(t *testing.T) {
	g := func(i int) *GPUShareGroupInfo { return &GPUShareGroupInfo{Session: "s1", Index: i, Size: 4} }
	part := []groupRestoreEntry{
		{Name: "decode", OldIP: "10.0.0.2", NewIP: "10.1.0.2", Group: g(1)},
		{Name: "prefilla", OldIP: "10.0.0.3", NewIP: "10.1.0.3", Group: g(2)},
		{Name: "prefillb", OldIP: "10.0.0.4", NewIP: "10.1.0.4", Group: g(3)},
	}
	if _, err := planGroupRestoreMin(part, 1, groupPart{}); err == nil {
		t.Fatal("without the group size, part of a group must not restore")
	}
	got, err := planGroupRestoreMin(part, 1, groupPart{Size: 4, Ranks: 3})
	if err != nil || got != "10.0.0.2=10.1.0.2,10.0.0.3=10.1.0.3,10.0.0.4=10.1.0.4" {
		t.Fatalf("plan = %q, %v", got, err)
	}
	if _, err := planGroupRestoreMin(part, 1, groupPart{Size: 2, Ranks: 3}); err == nil {
		t.Error("more members than the group size must not restore")
	}
	if _, err := planGroupRestoreMin(part, 1, groupPart{Size: 5, Ranks: 3}); err == nil {
		t.Error("a group size other than the checkpoints' must not restore")
	}
	ph := []*corev1.Pod{{ObjectMeta: metav1.ObjectMeta{Name: "p0", Namespace: "ns", Annotations: map[string]string{webhook.CRIURestoreAnnotation: "ck"}}}}
	if req := nsRestoreRequest(nscapture.Record{GroupSize: 4, GroupRanks: 3}, ph); req.group != (groupPart{Size: 4, Ranks: 3}) {
		t.Fatalf("request group %+v, want the record's size 4 and 3 GPU ranks", req.group)
	}
	if req := nsRestoreRequest(nscapture.Record{}, ph); req.group != (groupPart{}) {
		t.Fatalf("own namespace: group %+v, want zero (every member)", req.group)
	}
}

// Part of a group restores only when every GPU rank of it does: a member
// left out must hold no GPU state. A restore with fewer GPU ranks than
// the capture dumped would resume an engine missing a rank.
func TestPartOfAGroupRestoresEveryGPURank(t *testing.T) {
	g := func(i int, companion bool) *GPUShareGroupInfo {
		return &GPUShareGroupInfo{Session: "s1", Index: i, Size: 4, Companion: companion}
	}
	frontend := groupRestoreEntry{Name: "frontend", OldIP: "10.0.0.1", NewIP: "10.1.0.1", Group: g(0, true)}
	decode := groupRestoreEntry{Name: "decode", OldIP: "10.0.0.2", NewIP: "10.1.0.2", Group: g(1, false)}
	prefilla := groupRestoreEntry{Name: "prefilla", OldIP: "10.0.0.3", NewIP: "10.1.0.3", Group: g(2, false)}
	prefillb := groupRestoreEntry{Name: "prefillb", OldIP: "10.0.0.4", NewIP: "10.1.0.4", Group: g(3, false)}
	// The frontend (no GPU state) left out: the three ranks restore.
	if _, err := planGroupRestoreMin([]groupRestoreEntry{decode, prefilla, prefillb}, 1, groupPart{Size: 4, Ranks: 3}); err != nil {
		t.Fatalf("every rank restored: %v", err)
	}
	for name, part := range map[string][]groupRestoreEntry{
		"a GPU rank left out, the frontend restored": {frontend, decode, prefilla},
		"a GPU rank and the frontend left out":       {decode, prefilla},
	} {
		_, err := planGroupRestoreMin(part, 1, groupPart{Size: 4, Ranks: 3})
		if err == nil || !strings.Contains(err.Error(), "GPU ranks") {
			t.Errorf("%s: %v, want refused for the missing GPU rank", name, err)
		}
	}
	// A partial restore without the GPU rank count fails closed.
	if _, err := planGroupRestoreMin([]groupRestoreEntry{decode, prefilla, prefillb}, 1, groupPart{Size: 4}); err == nil {
		t.Error("part of a group restored without its GPU rank count")
	}
	// Into the captured namespace (zero part) nothing changes: every
	// member, companions included, restores.
	if _, err := planGroupRestoreMin([]groupRestoreEntry{frontend, decode, prefilla, prefillb}, 1, groupPart{}); err != nil {
		t.Fatalf("whole group: %v", err)
	}
}

// A restore into another namespace that ends cold because a slot never got
// a running placeholder (a controller there that waits for another pod's
// readiness never creates it) is counted against the capture: after
// criuGroupMaxRestoreFailures of them the capture is restore-failed, so
// scale-ups stop waiting RestoreWait for a placeholder that never comes.
// Counted once per session, and never for the captured namespace.
func TestUnfilledRestoreElsewhereCountsAgainstTheCapture(t *testing.T) {
	for _, tc := range []struct {
		name, ns  string
		wantState string
	}{
		{"another namespace", "sr-new", criuGroupStateRestoreFailed},
		{"the captured namespace", "sr-cap", criuGroupStateComplete},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			kc := fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: tc.ns, Labels: map[string]string{"function-version-id": "fv-u"}}})
			a := newTestAgent(t, t.TempDir())
			a.kubeClient = kc
			a.config.NodeName = "node-1"
			n := a.namespaceCapture()
			n.sessions.Config.RestoreWait = time.Nanosecond
			scope, _ := n.cfg.Scope(map[string]string{"function-version-id": "fv-u"})
			key := nscapture.RecordKey(scope, 0)
			rec := nscapture.Record{Key: key, State: nscapture.StateComplete, Scope: scope, ServicesRecorded: true, Namespace: "sr-cap", Checkpoints: []string{"ck-0", "ck-1"}, GPU: []bool{true, true},
				Slots: []nscapture.Slot{{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"},
					{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: nscapture.FingerprintRule + "-f", Index: "1"}},
				Controllers: map[string]int{"apps/StatefulSet/w": 2}}
			d := map[string]string{}
			rec.Encode(d)
			cms := kc.CoreV1().ConfigMaps(a.criuFailedNamespace())
			if _, err := cms.Create(ctx, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{
				Name: criuGroupConfigMapName(key), Namespace: a.criuFailedNamespace()}, Data: d}, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			leader := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "w-1", Namespace: tc.ns}}
			state := func() map[string]string {
				cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
				if err != nil {
					t.Fatal(err)
				}
				return cm.Data
			}
			for i := 0; i < criuGroupMaxRestoreFailures; i++ {
				if err := n.sessions.Reset(ctx, tc.ns, key, "claim-1"); err != nil {
					t.Fatal(err)
				}
				n.drive(ctx, leader, key)
				if s, _ := n.sessions.Get(ctx, tc.ns); s == nil || s.State != nscapture.SessionCold {
					t.Fatalf("restore %d: session %+v", i, s)
				}
				if i == 0 {
					before := state()[groupRestoreFailuresKey]
					// Another driver finding the session cold counts nothing.
					n.drive(ctx, leader, key)
					if got := state()[groupRestoreFailuresKey]; got != before {
						t.Fatalf("counted twice: %q then %q", before, got)
					}
				}
			}
			if got := state(); got["state"] != tc.wantState {
				t.Fatalf("state %q, want %q: %v", got["state"], tc.wantState, got)
			}
		})
	}
}

// endCapture ends only this capture's record (its claim), capturing or
// verifying, restore-failed: captured again within its attempts.
func TestEndCapture(t *testing.T) {
	for _, tc := range []struct {
		name, state, claim string
		ended              bool
	}{
		{"verifying, this claim", criuGroupStateVerifying, "s1", true},
		{"capturing, this claim", criuGroupStateCapturing, "s1", true},
		{"another claim", criuGroupStateVerifying, "s0", false},
		{"complete", criuGroupStateComplete, "s1", false},
		{"failed", criuGroupStateFailed, "s1", false},
	} {
		d := map[string]string{"state": tc.state, nsClaimKey: tc.claim, "captures": "1"}
		if got := endCapture(d, "s1", report.Msg("no session")); got != tc.ended {
			t.Errorf("%s: ended %v", tc.name, got)
		}
		if tc.ended && (d["state"] != criuGroupStateRestoreFailed || d["reason"] != "no session" || !criuGroupRecaptures(d, time.Now(), "b")) {
			t.Errorf("%s: %v", tc.name, d)
		}
	}
}

// A complete capture whose slots carry fingerprints of an older rule
// (FingerprintRule), which no pod admitted now matches, is captured again
// once: admission finds no capture and holds the namespace for it, also
// with its attempts spent, and its next warm instance captures. Past that
// one recapture it is found again, and no budget is spent meanwhile.
func TestNamespaceCaptureOlderRuleFingerprintsAreCapturedAgain(t *testing.T) {
	kc := fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-new", Labels: map[string]string{"function-version-id": "fv-fp"}}})
	b := newTestAgent(t, t.TempDir())
	b.kubeClient = kc
	adm := b.namespaceCaptureAdmission()
	ctx := context.Background()
	labels := map[string]string{"function-version-id": "fv-fp"}
	scope, _ := adm.Config.Scope(labels)
	key := nscapture.RecordKey(scope, b.keyDriver(ctx))
	rec := nscapture.Record{Key: key, State: nscapture.StateComplete, Scope: scope, ServicesRecorded: true, Namespace: "sr-cap", Checkpoints: []string{"ck-0"}, GPU: []bool{true},
		Slots: []nscapture.Slot{{Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: "01b2b0956e538ebe", Index: "0"}}, Controllers: map[string]int{"apps/StatefulSet/w": 1}}
	d := map[string]string{}
	rec.Encode(d)
	d["captures"] = strconv.Itoa(criuGroupMaxCaptures)
	cms := kc.CoreV1().ConfigMaps(b.criuFailedNamespace())
	if _, err := cms.Create(ctx, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: b.criuFailedNamespace()}, Data: d}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if !criuGroupRecaptures(d, time.Now(), b.currentBundle()) {
		t.Fatal("the configuration is not captured again")
	}
	if _, ok, err := adm.Record(ctx, "sr-new", labels); ok || err != nil {
		t.Fatalf("admission found the older-rule capture (its pods would start cold, never captured again): %v %v", ok, err)
	}
	// Its one recapture for the current rule made (the claim records the
	// rule): a record still of the older rule after it is not captured
	// again.
	d["captures"] = strconv.Itoa(criuGroupMaxCaptures + 1)
	d[nscapture.RuleRecaptureKey] = nscapture.RecordRule
	if criuGroupRecaptures(d, time.Now(), b.currentBundle()) {
		t.Fatal("captured again past its one recapture")
	}
	// The recapture's record, of the current rule, is found.
	rec.Slots[0].Fingerprint = nscapture.Fingerprint(&corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "i"}}}, "sr-cap")
	d2 := map[string]string{"captures": d["captures"]}
	rec.Encode(d2)
	cm, _ := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	cm.Data = d2
	if _, err := cms.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if criuGroupRecaptures(d2, time.Now(), b.currentBundle()) {
		t.Fatal("a current-rule capture is captured again")
	}
	if got, ok, err := adm.Record(ctx, "sr-new", labels); !ok || err != nil || got.Key != key {
		t.Fatalf("the current-rule capture is not found: %v %v", ok, err)
	}
}

// A verify restore whose capture's slots carry fingerprints of an older
// rule (its pods admitted by an agent of another build) ends cold because
// no slot can match, which says nothing of the capture: it is abandoned
// and its attempt given back, so even a last attempt is captured again.
// A capture of the current rule whose verify restore ends cold fails, as
// before.
func TestColdVerifyOfOlderRuleSlotsGivesTheAttemptBack(t *testing.T) {
	started := time.Now().Add(-time.Hour)
	verifying := func(fp string) map[string]string {
		return map[string]string{nscapture.SchemaVersionKey: nscapture.SchemaVersion, "state": criuGroupStateVerifying,
			"sourceNamespace": "sr-a", "namespace": "sr-a", nscapture.ServicesKey: "none", "startedAt": started.UTC().Format(time.RFC3339),
			"captures": strconv.Itoa(criuGroupMaxCaptures), "size": "1", "slot.0": "apps/StatefulSet/w/" + fp + "/0",
			"checkpoint.0": "ck-0", "node.0": "n0", nsClaimKey: "claim-1"}
	}
	sess := &nscapture.Session{Namespace: "sr-a", Record: "k", Claim: "claim-1", State: nscapture.SessionCold, CreatedAt: time.Now(),
		Reason: "pod w-0: no slot of the capture matches apps/StatefulSet/w/n1-0a/0: " + nscapture.OlderRuleMismatch + " (now n1), which no pod admitted now matches"}

	d := verifying("01b2b0956e538ebe")
	if !coldVerifyFailed(d, "k", sess) {
		t.Fatal("the record is left verifying")
	}
	if d["state"] != criuGroupStateAbandoned || !strings.Contains(d["reason"], "older rule") {
		t.Fatalf("state %s reason %q: want abandoned for the older rule", d["state"], d["reason"])
	}
	if !captureBudgetLeft(d, false) || !criuGroupRecaptures(d, time.Now(), "any") {
		t.Fatalf("its last attempt was spent: %v", d)
	}

	// An older-rule capture whose verify restore ended cold for another
	// reason failed: its attempt is spent.
	real := *sess
	real.Reason = "the restore failed: member 0: criu restore failed"
	d = verifying("01b2b0956e538ebe")
	if !coldVerifyFailed(d, "k", &real) || d["state"] != criuGroupStateRestoreFailed || d[groupAbandonedCapturesKey] != "" {
		t.Fatalf("an older-rule capture's real failure: %v", d)
	}

	d = verifying(nscapture.FingerprintRule + "-0a")
	if !coldVerifyFailed(d, "k", sess) || d["state"] != criuGroupStateRestoreFailed || d[groupAbandonedCapturesKey] != "" {
		t.Fatalf("a current-rule capture's cold verify: %v", d)
	}
	if criuGroupRecaptures(d, time.Now(), "any") {
		t.Fatal("a failed last attempt is captured again")
	}
}

// A remote agent may start after the claim but before the driver sends
// any request. Even if startup lists the record late, it cannot treat the
// previous agent as having stopped the members. After dispatch either a
// GPU rank or a CPU companion can be interrupted.
func TestNamespaceCaptureRecoveryOnlyAfterDispatch(t *testing.T) {
	for _, mode := range []string{"companion", "rank", "trimmed", "superseded", "before dispatch", "undelivered", "stale session", "wrong node"} {
		t.Run(mode, func(t *testing.T) {
			noServiceAccount(t)
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			t.Setenv("NVSNAP_DISABLE_CUDA", "false")
			p, q := memberPod("leader", true, 0), memberPod("peer", true, 0)
			p.Namespace, q.Namespace = "fn", "fn"
			p.Spec.NodeName, q.Spec.NodeName = "driver", "remote"
			kc := fake.NewClientset(p, q)
			peer := &Agent{runtime: uidRuntime{uid: string(q.UID)}, kubeClient: kc, config: Config{NodeName: "remote"}, log: quietLog()}
			if mode == "wrong node" {
				peer.config.NodeName = "other"
			}
			var requests atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/v1/checkpoint" {
					w.WriteHeader(http.StatusNoContent)
					return
				}
				requests.Add(1)
				var req CheckpointRequest
				if decodeErr := json.NewDecoder(r.Body).Decode(&req); decodeErr != nil {
					t.Error(decodeErr)
				}
				if req.PodName == q.Name && mode != "undelivered" {
					// Stop the real receiver after reservation and recovery
					// bookkeeping, without running a dump.
					req.CapturePath = capturePathRootfs
					if mode == "stale session" {
						req.GroupSession = "old"
					}
					_, receiveErr := peer.Checkpoint(r.Context(), req)
					var redirect *BackendRedirectError
					if got, want := errors.As(receiveErr, &redirect), mode != "stale session" && mode != "wrong node"; got != want {
						t.Errorf("receiver reached redirect=%t, want %t, err %v", got, want, receiveErr)
					}
				}
				w.WriteHeader(http.StatusConflict)
			}))
			defer srv.Close()
			u, err := url.Parse(srv.URL)
			if err != nil {
				t.Fatal(err)
			}
			node := func(name string) *corev1.Node {
				return &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: name},
					Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: u.Hostname()}}}}
			}
			for _, name := range []string{"driver", "remote"} {
				if _, createErr := kc.CoreV1().Nodes().Create(ctx, node(name), metav1.CreateOptions{}); createErr != nil {
					t.Fatal(createErr)
				}
			}
			a := &Agent{kubeClient: kc, config: Config{NodeName: "driver", ListenAddr: ":" + u.Port()}, log: quietLog()}
			e := &nsEngine{n: &nsCapture{a: a, c: a.criuRestorer()}, log: quietEntry()}
			plan := &nscapture.Plan{Members: []nscapture.Member{{Pod: p, GPU: true}, {Pod: q, GPU: mode == "rank"}}}
			if mode == "trimmed" {
				plan.Members[0], plan.Members[1] = plan.Members[1], plan.Members[0]
				plan.Members[0].GPU = true
			}
			claimed, claim, err := e.ClaimRecord(ctx, "k1", plan)
			if err != nil || !claimed {
				t.Fatalf("claim: %v", err)
			}
			restart := func(at time.Time) {
				fresh := &Agent{kubeClient: kc, config: Config{NodeName: "remote"}, log: quietLog()}
				fresh.criuRestorer().recoverInterruptedCaptures(ctx, at)
			}
			early := time.Now()
			if mode == "before dispatch" {
				restart(early)
				if len(remainingPods(t, kc)) != 2 || groupData(t, kc)["state"] != criuGroupStateCapturing {
					t.Fatal("claim alone caused deletion")
				}
				return
			}
			if mode == "superseded" {
				setRecord(t, kc, map[string]string{nsClaimKey: claim + "new"})
			}
			// The fixture's peers return errors. Leave the capturing record
			// in place as if a participating agent had stopped mid-dispatch.
			_, _, _ = e.Checkpoint(ctx, plan)
			if mode == "superseded" {
				if requests.Load() != 0 {
					t.Fatalf("sent %d requests after losing claim", requests.Load())
				}
				return
			}
			if requests.Load() != 2 {
				t.Fatalf("requests = %d, want 2", requests.Load())
			}
			// The receiver's delayed startup scan must not interrupt
			// its own request, even when its clock is ahead.
			peer.criuRestorer().recoverInterruptedCaptures(ctx, early.Add(time.Hour))
			if len(remainingPods(t, kc)) != 2 {
				t.Fatal("a delayed startup scan lost the current capture")
			}
			restart(time.Now())
			if mode == "undelivered" || mode == "stale session" || mode == "wrong node" {
				if len(remainingPods(t, kc)) != 2 || groupData(t, kc)["state"] != criuGroupStateCapturing {
					t.Fatal("a peer that never accepted the request deleted the group")
				}
				return
			}
			if left := remainingPods(t, kc); len(left) != 0 || groupData(t, kc)["state"] != criuGroupStateFailed {
				t.Fatalf("interrupted group survived: %v", left)
			}
		})
	}
}

// A restart can occur after a failed dump is recorded but before any
// delete. A failure before stopping anyone never carries this obligation.
func TestNamespaceCaptureStoppedCleanup(t *testing.T) {
	for _, mode := range []string{"restart", "normal", "conflict", "not stopped"} {
		t.Run(mode, func(t *testing.T) {
			noServiceAccount(t)
			setDeleteRetry(t, time.Millisecond, 2*time.Millisecond, 40*time.Millisecond)
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			p := memberPod("leader", true, 0)
			p.Namespace, p.Spec.NodeName = "fn", "driver"
			// A GPU rank that fails after the vote has stopped. Before
			// the vote the same error leaves the source serving.
			voted := make(chan struct{}, 1)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.URL.Path == "/v1/checkpoint":
					if mode != "not stopped" {
						select {
						case <-voted:
						case <-r.Context().Done():
						}
					}
					w.WriteHeader(http.StatusConflict)
				case strings.HasPrefix(r.URL.Path, "/v1/gpushare/fabric/") && r.Method == http.MethodGet && mode != "not stopped":
					_ = json.NewEncoder(w).Encode(fabricState{Vote: &fabricVote{Attempt: 1, OK: true}})
				case r.URL.Query().Get("verdict") == "go":
					select {
					case voted <- struct{}{}:
					default:
					}
					w.WriteHeader(http.StatusNoContent)
				default:
					w.WriteHeader(http.StatusNoContent)
				}
			}))
			defer srv.Close()
			u, err := url.Parse(srv.URL)
			if err != nil {
				t.Fatal(err)
			}
			node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "driver"},
				Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: u.Hostname()}}}}
			kc := fake.NewClientset(p, node)
			conflict := mode == "conflict"
			kc.PrependReactor("delete", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
				if conflict {
					return true, nil, apierrors.NewConflict(action.GetResource().GroupResource(), p.Name, errors.New("pod changed"))
				}
				return false, nil, nil
			})
			a := &Agent{kubeClient: kc, config: Config{NodeName: "driver", ListenAddr: ":" + u.Port()}, log: quietLog()}
			e := &nsEngine{n: a.namespaceCapture(), log: quietEntry()}
			plan := &nscapture.Plan{Members: []nscapture.Member{{Pod: p, GPU: true}}}
			ok, claim, err := e.ClaimRecord(ctx, "k1", plan)
			if !ok || err != nil {
				t.Fatalf("claim: %v", err)
			}
			_, stopped, dumpErr := e.Checkpoint(ctx, plan)
			if dumpErr == nil || stopped != (mode != "not stopped") {
				t.Fatalf("stopped = %t, dump = %v", stopped, dumpErr)
			}
			record := nscapture.Record{Key: "k1", State: nscapture.StateFailed}
			ok, err = e.CommitRecord(ctx, "k1", claim, record, &nscapture.Refusal{Reason: nscapture.ReasonCaptureFailed})
			if !ok || err != nil {
				t.Fatalf("commit: %v", err)
			}
			if mode == "normal" || conflict {
				e.DeleteMembers(ctx, nscapture.Deletion{Record: "k1"}, plan.Pods())
				if pendingCaptureCleanup(groupData(t, kc)) != conflict {
					t.Fatalf("cleanup marker after delete, conflict = %v", conflict)
				}
				conflict = false
			}
			restart := &Agent{kubeClient: kc, config: Config{NodeName: "other"}, log: quietLog()}
			restart.criuRestorer().recoverInterruptedCaptures(ctx, time.Now())
			if gone := len(remainingPods(t, kc)) == 0; gone != stopped || pendingCaptureCleanup(groupData(t, kc)) {
				t.Fatalf("deleted=%v, stopped failure=%v, record=%v", gone, stopped, groupData(t, kc))
			}
		})
	}
}
