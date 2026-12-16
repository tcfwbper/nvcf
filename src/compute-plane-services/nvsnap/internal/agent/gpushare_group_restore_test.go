// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/mux"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

// groupRestoreHarness serves a stub agent for every target node: ensure-local
// and metadata reads answer from checkpoints, and /v1/restore behaves like a
// gpushare member of a group restore (report restored, wait for the unlock,
// write its handle list, wait for the merged one).
type groupRestoreHarness struct {
	a        *Agent
	srv      *httptest.Server
	ckpts    map[string]*CheckpointMetadata
	failCkpt string
	// failErr is failCkpt's restore error (default: CRIU's), replied as
	// the agent replies it (writeRestoreFailure).
	failErr error
	// failOther fails more checkpoints, each with its error.
	failOther map[string]string
	// spans are the checkpoints' restore-span-ms on their nodes.
	spans map[string]string
	// exits are the pods whose restored tree exits during the hold for
	// the unlock (the restore's watch, restoredTreeExited).
	exits map[string]bool

	mu       sync.Mutex
	requests []RestoreRequest
	ins      map[string]string
	// resumed is when the last GPU member had its merged handle list (its
	// GPU memory reloaded); companionAt when each companion's restore was
	// asked for.
	resumed     time.Time
	companionAt map[string]time.Time
}

func newGroupRestoreHarness(t *testing.T, ckpts map[string]*CheckpointMetadata) *groupRestoreHarness {
	t.Helper()
	h := &groupRestoreHarness{ckpts: ckpts, ins: map[string]string{}}
	r := mux.NewRouter()
	h.a = &Agent{config: Config{CheckpointDir: t.TempDir()}}
	r.HandleFunc("/v1/gpushare/fabric/{session}/{namespace}/{pod}", h.a.fabricStateHandler).Methods("GET")
	r.HandleFunc("/v1/gpushare/fabric/{session}/{namespace}/{pod}/in", h.a.fabricInHandler).Methods("PUT")
	r.HandleFunc("/v1/gpushare/fabric/{session}/{namespace}/{pod}/unlock", h.a.fabricUnlockHandler).Methods("PUT")
	r.HandleFunc("/v1/checkpoints/{id}/ensure-local", func(w http.ResponseWriter, r *http.Request) {
		if _, ok := h.ckpts[mux.Vars(r)["id"]]; !ok {
			http.Error(w, "no such checkpoint", http.StatusBadGateway)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	}).Methods("POST")
	// Each node's answer for its checkpoint's clock budget, from the
	// agent's own handler: the checkpoint's directory, with its node's
	// span (spans) when it has one, and any sized files a test wrote.
	r.HandleFunc("/v1/checkpoints/{id}/restore-clock", func(w http.ResponseWriter, r *http.Request) {
		id := mux.Vars(r)["id"]
		if _, ok := h.ckpts[id]; ok {
			dir := filepath.Join(h.a.config.CheckpointDir, id)
			if fi, err := os.Stat(dir); err == nil && !fi.IsDir() {
				http.Error(w, "checkpoint not found", http.StatusNotFound)
				return
			}
			if err := os.MkdirAll(dir, 0o755); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			if span, ok := h.spans[id]; ok {
				if err := os.WriteFile(filepath.Join(dir, restoreSpanFile), []byte(span), 0o600); err != nil {
					http.Error(w, err.Error(), http.StatusInternalServerError)
					return
				}
			}
		}
		h.a.restoreClockInputHandler(w, r)
	}).Methods("GET")
	r.HandleFunc("/v1/checkpoints/{id}/file", func(w http.ResponseWriter, r *http.Request) {
		id := mux.Vars(r)["id"]
		md, ok := h.ckpts[id]
		if !ok || r.URL.Query().Get("path") != "metadata.json" {
			http.Error(w, "file not found", http.StatusNotFound)
			return
		}
		_ = json.NewEncoder(w).Encode(md)
	}).Methods("GET")
	r.HandleFunc("/v1/restore", h.restore).Methods("POST")
	h.srv = httptest.NewServer(r)
	t.Cleanup(h.srv.Close)
	return h
}

func (h *groupRestoreHarness) restore(w http.ResponseWriter, r *http.Request) {
	var req RestoreRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	h.mu.Lock()
	h.requests = append(h.requests, req)
	h.mu.Unlock()
	if text, ok := h.failOther[req.CheckpointID]; ok {
		writeRestoreFailure(w, errors.New("restore failed: "+text))
		return
	}
	if req.CheckpointID == h.failCkpt {
		err := h.failErr
		if err == nil {
			err = &toolError{Tool: "criu", Step: "restore", Code: sig("CRIU_RESTORE_FAILED"), Exit: 1, err: errors.New("exit status 1")}
		}
		writeRestoreFailure(w, fmt.Errorf("restore failed: %w", err))
		return
	}
	// The placeholder's work volume.
	workDir := filepath.Join(h.a.config.CheckpointDir, "work-"+req.PlaceholderPodName)
	if err := os.MkdirAll(workDir, 0o755); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	work, err := openConfinedDir(workDir)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	defer func() { _ = work.Close() }()
	sess, err := h.a.openRestoreSession(restoreV2GroupOf(req), work, true)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	defer sess.close()
	if md := h.ckpts[req.CheckpointID]; md.GPUShareGroup == nil || !md.GPUShareGroup.Companion {
		// A GPU rank: the tool's resume (its list, then the merged one)
		// before it reports restored.
		if werr := sess.dir.write("out", []byte(req.PlaceholderPodName+"-old "+req.PlaceholderPodName+"-new\n")); werr != nil {
			http.Error(w, werr.Error(), http.StatusInternalServerError)
			return
		}
		for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(10 * time.Millisecond) {
			if b, rerr := sess.dir.read("in", fabricInLimit); rerr == nil {
				h.mu.Lock()
				h.ins[req.PlaceholderPodName] = string(b)
				h.resumed = time.Now()
				h.mu.Unlock()
				break
			}
			if time.Now().After(deadline) {
				http.Error(w, "no handle list", http.StatusInternalServerError)
				return
			}
		}
	} else {
		h.mu.Lock()
		if h.companionAt == nil {
			h.companionAt = map[string]time.Time{}
		}
		h.companionAt[req.PlaceholderPodName] = time.Now()
		h.mu.Unlock()
	}
	var watch func() error
	if h.exits[req.PlaceholderPodName] {
		watch = func() error {
			return errors.New("criu-v2: the restored tree exited after resume: its root exited with status 1")
		}
	}
	if watch == nil {
		watch = func() error { return nil }
	}
	// The rank's real wait (restoreV2's awaitOpen).
	if err := sess.awaitOpenRestored(r.Context(), watch, func() error { return nil }, quietFabricLog()); err != nil {
		writeRestoreFailure(w, fmt.Errorf("restore failed: %w", err))
		return
	}
	_ = json.NewEncoder(w).Encode(&RestoreResult{NewPodName: req.PlaceholderPodName})
}

// groupRestoreCluster has a node per target pod, all resolving to the
// harness, and the target pods with their new IPs.
func groupRestoreCluster(t *testing.T, h *groupRestoreHarness, podIPs map[string]string) *fake.Clientset {
	t.Helper()
	host, port, err := net.SplitHostPort(strings.TrimPrefix(h.srv.URL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	h.a.config.ListenAddr = ":" + port
	var objs []runtime.Object
	for pod, ip := range podIPs {
		node := "node-" + pod
		objs = append(objs,
			&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: node}, Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: host}}}},
			&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: pod, Namespace: "llm"}, Spec: corev1.PodSpec{NodeName: node}, Status: corev1.PodStatus{PodIP: ip}})
	}
	kc := fake.NewSimpleClientset(objs...)
	h.a.kubeClient = kc
	return kc
}

func groupCkpts() map[string]*CheckpointMetadata {
	return map[string]*CheckpointMetadata{
		"c0": {SourcePodIP: "10.0.0.1", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 0, Size: 2}},
		"c1": {SourcePodIP: "10.0.0.2", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 1, Size: 2}},
	}
}

func groupRestoreReq() GroupRestoreRequest {
	return GroupRestoreRequest{Members: []GroupRestoreMember{
		{CheckpointID: "c1", PlaceholderNamespace: "llm", PlaceholderPodName: "new-1"},
		{CheckpointID: "c0", PlaceholderNamespace: "llm", PlaceholderPodName: "new-0"},
	}}
}

func TestGroupRestore_OneMapUnlockThenExchange(t *testing.T) {
	h := newGroupRestoreHarness(t, groupCkpts())
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	res, err := h.a.groupRestore(ctx, groupRestoreReq(), quietFabricLog())
	if err != nil {
		t.Fatalf("group restore: %v", err)
	}
	wantMap := "10.0.0.1=10.1.0.10,10.0.0.2=10.1.0.11"
	if res.InetAddrMap != wantMap {
		t.Errorf("map = %q, want %q (every pod, index order)", res.InetAddrMap, wantMap)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 2 {
		t.Fatalf("%d restores started, want 2", len(h.requests))
	}
	for _, r := range h.requests {
		if r.InetAddrMap != wantMap || r.GPUShareFabricSession != res.Session {
			t.Errorf("member %s restored with map %q session %q; every pod needs the same full map", r.PlaceholderPodName, r.InetAddrMap, r.GPUShareFabricSession)
		}
	}
	if !res.Fabric.Unlocked || !res.Fabric.Exchanged || res.Fabric.Handles != 2 {
		t.Errorf("fabric = %+v, want unlocked and both lists exchanged", res.Fabric)
	}
	if h.ins["new-0"] != h.ins["new-1"] || !strings.Contains(h.ins["new-0"], "new-0-old") || !strings.Contains(h.ins["new-0"], "new-1-old") {
		t.Errorf("merged lists = %q / %q", h.ins["new-0"], h.ins["new-1"])
	}
}

func TestGroupRestore_FailureDeletesTheTargetPods(t *testing.T) {
	h := newGroupRestoreHarness(t, groupCkpts())
	h.failCkpt = "c1"
	kc := groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	res, err := h.a.groupRestore(ctx, groupRestoreReq(), quietFabricLog())
	if err == nil {
		t.Fatal("group restore succeeded with a failed member")
	}
	if res == nil || res.Fabric.Unlocked {
		t.Fatalf("result = %+v: the survivors must be aborted, not unlocked", res)
	}
	pods, _ := kc.CoreV1().Pods("llm").List(ctx, metav1.ListOptions{})
	if len(pods.Items) != 0 || len(res.DeletedPods) != 2 {
		t.Errorf("pods left %d, deleted %v; a failed instance's pods go, so their locks go with them", len(pods.Items), res.DeletedPods)
	}
}

func TestGroupRestore_RejectsCheckpointsOfOtherInstances(t *testing.T) {
	ckpts := groupCkpts()
	ckpts["c1"].GPUShareGroup.Session = "other"
	h := newGroupRestoreHarness(t, ckpts)
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	if _, err := h.a.groupRestore(context.Background(), groupRestoreReq(), quietFabricLog()); err == nil {
		t.Fatal("restored checkpoints of two instances as one")
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 0 {
		t.Errorf("%d restores started before the plan was checked", len(h.requests))
	}
}

func TestGroupRestore_CompanionsRestoreAfterTheRanksResume(t *testing.T) {
	ckpts := map[string]*CheckpointMetadata{
		"c0": {SourcePodIP: "10.0.0.1", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 0, Size: 3}},
		"c1": {SourcePodIP: "10.0.0.2", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 1, Size: 3}},
		"e":  {SourcePodIP: "10.0.0.5", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 2, Size: 3, Companion: true}},
	}
	h := newGroupRestoreHarness(t, ckpts)
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11", "etcd": "10.1.0.15"})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	req := GroupRestoreRequest{Members: []GroupRestoreMember{
		{CheckpointID: "c0", PlaceholderNamespace: "llm", PlaceholderPodName: "new-0"},
		{CheckpointID: "c1", PlaceholderNamespace: "llm", PlaceholderPodName: "new-1"},
		{CheckpointID: "e", PlaceholderNamespace: "llm", PlaceholderPodName: "etcd"},
	}}
	res, err := h.a.groupRestore(ctx, req, quietFabricLog())
	if err != nil {
		t.Fatalf("group restore: %v", err)
	}
	if !res.Fabric.Unlocked || !res.Fabric.Exchanged || res.Fabric.Handles != 2 {
		t.Errorf("fabric = %+v, want unlocked and the two ranks' handles exchanged", res.Fabric)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	at, ok := h.companionAt["etcd"]
	if !ok {
		t.Fatal("the companion was never restored")
	}
	if at.Before(h.resumed) {
		t.Errorf("companion restore asked for at %v, before the last GPU rank resumed at %v", at, h.resumed)
	}
}

// A namespace restore into another namespace restores part of the group
// checkpoint (nsRestoreRequest's group): the frontend that starts cold
// there is left out, every GPU rank and the etcd restore. A member left
// out that held GPU state refuses the restore before any member starts.
func TestGroupRestore_PartOfTheGroup(t *testing.T) {
	ckpts := map[string]*CheckpointMetadata{
		// Index 0, the frontend, starts cold: no checkpoint is restored.
		"c1": {SourcePodIP: "10.0.0.2", GPUShareGroup: &GPUShareGroupInfo{Session: "sp", Index: 1, Size: 4}},
		"c2": {SourcePodIP: "10.0.0.3", GPUShareGroup: &GPUShareGroupInfo{Session: "sp", Index: 2, Size: 4}},
		"e":  {SourcePodIP: "10.0.0.5", GPUShareGroup: &GPUShareGroupInfo{Session: "sp", Index: 3, Size: 4, Companion: true}},
	}
	member := func(ckpt, pod string) GroupRestoreMember {
		return GroupRestoreMember{CheckpointID: ckpt, PlaceholderNamespace: "llm", PlaceholderPodName: pod}
	}
	t.Run("every GPU rank", func(t *testing.T) {
		h := newGroupRestoreHarness(t, ckpts)
		groupRestoreCluster(t, h, map[string]string{"new-1": "10.1.0.11", "new-2": "10.1.0.12", "etcd": "10.1.0.15"})
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		req := GroupRestoreRequest{minMembers: 1, group: groupPart{Size: 4, Ranks: 2},
			Members: []GroupRestoreMember{member("c1", "new-1"), member("c2", "new-2"), member("e", "etcd")}}
		res, err := h.a.groupRestore(ctx, req, quietFabricLog())
		if err != nil {
			t.Fatalf("group restore: %v", err)
		}
		if want := "10.0.0.2=10.1.0.11,10.0.0.3=10.1.0.12,10.0.0.5=10.1.0.15"; res.InetAddrMap != want {
			t.Errorf("map = %q, want %q", res.InetAddrMap, want)
		}
		if !res.Fabric.Unlocked || !res.Fabric.Exchanged || res.Fabric.Handles != 2 {
			t.Errorf("fabric = %+v, want unlocked and the two ranks' handles exchanged", res.Fabric)
		}
	})
	t.Run("a GPU rank left out", func(t *testing.T) {
		h := newGroupRestoreHarness(t, ckpts)
		groupRestoreCluster(t, h, map[string]string{"new-1": "10.1.0.11", "etcd": "10.1.0.15"})
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		req := GroupRestoreRequest{minMembers: 1, KeepFailedPods: true, group: groupPart{Size: 4, Ranks: 2},
			Members: []GroupRestoreMember{member("c1", "new-1"), member("e", "etcd")}}
		_, err := h.a.groupRestore(ctx, req, quietFabricLog())
		if err == nil || !strings.Contains(err.Error(), "1 of the group's 2 GPU ranks") {
			t.Fatalf("restore with a GPU rank left out: %v, want refused", err)
		}
		h.mu.Lock()
		defer h.mu.Unlock()
		if len(h.requests) != 0 {
			t.Errorf("%d restores started before the plan was checked", len(h.requests))
		}
	})
}

// A GPU rank that fails leaves the companions unrestored.
func TestGroupRestore_FailedRankSkipsCompanions(t *testing.T) {
	ckpts := map[string]*CheckpointMetadata{
		"c0": {SourcePodIP: "10.0.0.1", GPUShareGroup: &GPUShareGroupInfo{Session: "sy", Index: 0, Size: 2}},
		"e":  {SourcePodIP: "10.0.0.5", GPUShareGroup: &GPUShareGroupInfo{Session: "sy", Index: 1, Size: 2, Companion: true}},
	}
	h := newGroupRestoreHarness(t, ckpts)
	h.failCkpt = "c0"
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "etcd": "10.1.0.15"})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	_, err := h.a.groupRestore(ctx, GroupRestoreRequest{KeepFailedPods: true, Members: []GroupRestoreMember{
		{CheckpointID: "c0", PlaceholderNamespace: "llm", PlaceholderPodName: "new-0"},
		{CheckpointID: "e", PlaceholderNamespace: "llm", PlaceholderPodName: "etcd"},
	}}, quietFabricLog())
	if err == nil {
		t.Fatal("group restore succeeded with a failed rank")
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if _, ok := h.companionAt["etcd"]; ok {
		t.Error("the companion was restored although its GPU rank failed")
	}
}

// A GPU rank refused for its node (it cannot resume NIXL) leaves the
// companions unrestored; the group's restore is still one that did not
// run for its node (errNIXLResumeUnavailable), not a restore failure.
func TestGroupRestore_NIXLNodeRefusalWithACompanion(t *testing.T) {
	ckpts := map[string]*CheckpointMetadata{
		"c0": {SourcePodIP: "10.0.0.1", GPUShareGroup: &GPUShareGroupInfo{Session: "sy", Index: 0, Size: 2}},
		"e":  {SourcePodIP: "10.0.0.5", GPUShareGroup: &GPUShareGroupInfo{Session: "sy", Index: 1, Size: 2, Companion: true}},
	}
	h := newGroupRestoreHarness(t, ckpts)
	h.failCkpt = "c0"
	h.failErr = fmt.Errorf("%w: %w", errNIXLResumeUnavailable, errCheckpointUnavailable)
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "etcd": "10.1.0.15"})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	_, err := h.a.groupRestore(ctx, GroupRestoreRequest{Members: []GroupRestoreMember{
		{CheckpointID: "c0", PlaceholderNamespace: "llm", PlaceholderPodName: "new-0"},
		{CheckpointID: "e", PlaceholderNamespace: "llm", PlaceholderPodName: "etcd"},
	}}, quietFabricLog())
	if !errors.Is(err, errNIXLResumeUnavailable) || errors.As(err, new(*groupRestoreFailure)) {
		t.Fatalf("err = %v (%T), want a node refusal, not a restore failure", err, err)
	}
}

// Every GPU rank gets the slowest rank's last restore span, or "unknown"
// when a rank's node has none, so that the ranks budget their clocks alike
// and resume together; the companions keep their own.
// emptyCkptEstimate is the estimate of a checkpoint directory with
// nothing in it: the fixed parts only.
const emptyCkptEstimate = restoreClockSlack + restoreGPUSlack

func TestGroupRestore_OneClockBudgetForTheRanks(t *testing.T) {
	for _, c := range []struct {
		name  string
		spans map[string]string
		want  time.Duration
	}{
		{"every rank restored before", map[string]string{"c0": "40000\n", "c1": "41500\n", "e": "900\n"}, spanBudget(41500)},
		// The new rank's estimate is past the other's span.
		{"a rank new to its node", map[string]string{"c0": "40000\n", "e": "900\n"}, emptyCkptEstimate},
		{"a span that does not parse", map[string]string{"c0": "40000\n", "c1": "soon\n"}, emptyCkptEstimate},
		// A rank's own span past the other's estimate.
		{"a long known span", map[string]string{"c0": "90000\n"}, spanBudget(90000)},
	} {
		t.Run(c.name, func(t *testing.T) {
			ckpts := map[string]*CheckpointMetadata{
				"c0": {SourcePodIP: "10.0.0.1", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 0, Size: 3}},
				"c1": {SourcePodIP: "10.0.0.2", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 1, Size: 3}},
				"e":  {SourcePodIP: "10.0.0.5", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 2, Size: 3, Companion: true}},
			}
			h := newGroupRestoreHarness(t, ckpts)
			h.spans = c.spans
			groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11", "etcd": "10.1.0.15"})
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			req := GroupRestoreRequest{Members: []GroupRestoreMember{
				{CheckpointID: "c0", PlaceholderNamespace: "llm", PlaceholderPodName: "new-0"},
				{CheckpointID: "c1", PlaceholderNamespace: "llm", PlaceholderPodName: "new-1"},
				{CheckpointID: "e", PlaceholderNamespace: "llm", PlaceholderPodName: "etcd"},
			}}
			if _, err := h.a.groupRestore(ctx, req, quietFabricLog()); err != nil {
				t.Fatalf("group restore: %v", err)
			}
			h.mu.Lock()
			defer h.mu.Unlock()
			if len(h.requests) != 3 {
				t.Fatalf("%d restores, want 3", len(h.requests))
			}
			for _, r := range h.requests {
				want := c.want.Milliseconds()
				if r.CheckpointID == "e" {
					want = 0
				}
				if r.GroupRestoreClockBudgetMS != want {
					t.Errorf("%s: budget %d ms, want %d", r.CheckpointID, r.GroupRestoreClockBudgetMS, want)
				}
			}
		})
	}
}

// The SGLang GLM disaggregated instance whose decodes exited before the
// unlock: 4 decodes (estimate 115 s each) and a prefill (estimate 327 s),
// on nodes new to their checkpoints. Driven through groupRestore, every
// rank's restore request carries the same budget, and each rank takes it
// as given (rankClockBudget), so all resume together: the learned span's
// 2m55s when the cluster has one, else the prefill's estimate. Before, the
// decodes took 1m55s, the prefill 2m55s (or its 5m27s estimate).
func TestGroupRestore_RanksOfDifferentSizesGetOneBudget(t *testing.T) {
	gpu := &CatalogInfo{GPUType: "NVIDIA-GB200"}
	ckpts := map[string]*CheckpointMetadata{"etcd": {SourcePodIP: "10.0.0.9", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 5, Size: 6, Companion: true}}}
	pods := map[string]string{"etcd": "10.1.0.19"}
	req := GroupRestoreRequest{}
	for i, id := range []string{"dec0", "dec1", "dec2", "dec3", "pre"} {
		size := int64(44e9 + 629e9)
		if id == "pre" {
			size = 755e9 + 479e9
		}
		ckpts[id] = &CheckpointMetadata{SourcePodIP: fmt.Sprintf("10.0.0.%d", i+1), CheckpointSize: size, CatalogInfo: gpu,
			GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: i, Size: 6}}
		pod := "new-" + id
		pods[pod] = fmt.Sprintf("10.1.0.%d", i+10)
		req.Members = append(req.Members, GroupRestoreMember{CheckpointID: id, PlaceholderNamespace: "llm", PlaceholderPodName: pod})
	}
	req.Members = append(req.Members, GroupRestoreMember{CheckpointID: "etcd", PlaceholderNamespace: "llm", PlaceholderPodName: "etcd"})
	for _, c := range []struct {
		name    string
		learned bool
	}{{"learned span", true}, {"no learned span", false}} {
		t.Run(c.name, func(t *testing.T) {
			h := newGroupRestoreHarness(t, ckpts)
			root := h.a.config.CheckpointDir
			for _, id := range []string{"dec0", "dec1", "dec2", "dec3"} {
				writeSized(t, filepath.Join(root, id, "pages-1.img"), 44e9)
				writeSized(t, filepath.Join(root, id, "gpushare", "chunks", "a"), 629e9)
			}
			writeSized(t, filepath.Join(root, "pre", "pages-1.img"), 755e9)
			writeSized(t, filepath.Join(root, "pre", "gpushare", "chunks", "a"), 479e9)
			kc := groupRestoreCluster(t, h, pods)
			want := restoreSpanEstimate(filepath.Join(root, "pre"))
			if c.learned {
				// A sample that learns to 154292 ms for the prefill's size.
				sample := spanSample{bytes: 755e9 + 479e9, ms: 128577}
				if ms, _ := learnedSpan([]spanSample{sample}, sample.bytes); ms != 154292 {
					t.Fatalf("sample learns %d ms, want the logged 154292", ms)
				}
				if _, err := kc.CoreV1().ConfigMaps(h.a.agentNamespace()).Create(t.Context(), &corev1.ConfigMap{
					ObjectMeta: metav1.ObjectMeta{Name: restoreSpansConfigMap, Namespace: h.a.agentNamespace()},
					Data:       map[string]string{learnedSpanKey(gpu.GPUType, 6): addSpanSample("", sample)},
				}, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
				want = spanBudget(154292)
			}
			ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
			defer cancel()
			if _, err := h.a.groupRestore(ctx, req, quietFabricLog()); err != nil {
				t.Fatalf("group restore: %v", err)
			}
			h.mu.Lock()
			defer h.mu.Unlock()
			if len(h.requests) != 6 {
				t.Fatalf("%d restores, want 6", len(h.requests))
			}
			for _, r := range h.requests {
				if r.CheckpointID == "etcd" {
					if r.GroupRestoreClockBudgetMS != 0 {
						t.Errorf("companion: budget %d ms, want its own", r.GroupRestoreClockBudgetMS)
					}
					continue
				}
				// What the rank's restore budgets with, from its request.
				g := restoreV2Group{Session: r.GPUShareFabricSession, ClockBudget: time.Duration(r.GroupRestoreClockBudgetMS) * time.Millisecond}
				got, err := h.a.rankClockBudget(t.Context(), filepath.Join(root, r.CheckpointID), h.ckpts[r.CheckpointID], g, true, quietFabricLog())
				if err != nil || got != want.Truncate(time.Millisecond) {
					t.Errorf("%s: budget %s %v, want the group's %s", r.CheckpointID, got, err, want)
				}
			}
		})
	}
}

// A rank whose node cannot say what its restore's clock budget is (an
// agent without the endpoint, a checkpoint it does not hold, or an answer
// without an estimate) fails the group restore before any member
// restores: a budget too short for it would resume the others ahead of it.
func TestGroupRestore_UnknownRankBudgetFailsClosed(t *testing.T) {
	h := newGroupRestoreHarness(t, groupCkpts())
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	// c1's directory is a file: not a checkpoint the node holds.
	if err := os.WriteFile(filepath.Join(h.a.config.CheckpointDir, "c1"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	_, err := h.a.groupRestore(ctx, groupRestoreReq(), quietFabricLog())
	if err == nil || !strings.Contains(err.Error(), "clock budget") {
		t.Fatalf("err = %v, want the rank's unknown clock budget", err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 0 {
		t.Errorf("%d members restored, want none", len(h.requests))
	}
}

// A rank new to its node budgets with the cluster's learned span, from the
// largest rank's checkpoint, rather than its estimate; the group takes the
// largest of the ranks' budgets, so never less than another rank's own
// last span; the companions keep their own budget.
func TestGroupRestore_LearnedSpanForANewRank(t *testing.T) {
	for _, c := range []struct {
		name   string
		c0Span string
		want   time.Duration
	}{
		// 10 s for 100 GB, scaled to rank c1's 200 GB, with the margin,
		// under c1's estimate: c1's budget, past c0's own.
		{"learned above the known span", "20000\n", spanBudget(24000)},
		// A rank's own span past the learned one's budget sets it.
		{"known span above the learned", "40000\n", spanBudget(40000)},
	} {
		t.Run(c.name, func(t *testing.T) { learnedSpanForANewRank(t, c.c0Span, c.want) })
	}
}

func learnedSpanForANewRank(t *testing.T, c0Span string, want time.Duration) {
	gpu := &CatalogInfo{GPUType: "NVIDIA-GB300"}
	ckpts := map[string]*CheckpointMetadata{
		"c0": {SourcePodIP: "10.0.0.1", CheckpointSize: 100 << 30, CatalogInfo: gpu, GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 0, Size: 3}},
		"c1": {SourcePodIP: "10.0.0.2", CheckpointSize: 200 << 30, CatalogInfo: gpu, GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 1, Size: 3}},
		"e":  {SourcePodIP: "10.0.0.5", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 2, Size: 3, Companion: true}},
	}
	h := newGroupRestoreHarness(t, ckpts)
	h.spans = map[string]string{"c0": c0Span, "e": "900\n"}
	kc := groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11", "etcd": "10.1.0.15"})
	if _, err := kc.CoreV1().ConfigMaps(h.a.agentNamespace()).Create(context.Background(), &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: restoreSpansConfigMap, Namespace: h.a.agentNamespace()},
		Data:       map[string]string{"NVIDIA-GB300.m3": addSpanSample("", spanSample{100 << 30, 10000})},
	}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	req := GroupRestoreRequest{Members: []GroupRestoreMember{
		{CheckpointID: "c0", PlaceholderNamespace: "llm", PlaceholderPodName: "new-0"},
		{CheckpointID: "c1", PlaceholderNamespace: "llm", PlaceholderPodName: "new-1"},
		{CheckpointID: "e", PlaceholderNamespace: "llm", PlaceholderPodName: "etcd"},
	}}
	if _, err := h.a.groupRestore(ctx, req, quietFabricLog()); err != nil {
		t.Fatalf("group restore: %v", err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 3 {
		t.Fatalf("%d restores, want 3", len(h.requests))
	}
	for i := range h.requests {
		r := &h.requests[i]
		w := want.Milliseconds()
		if r.CheckpointID == "e" {
			w = 0
		}
		if r.GroupRestoreClockBudgetMS != w {
			t.Errorf("%s: budget %d ms, want %d", r.CheckpointID, r.GroupRestoreClockBudgetMS, w)
		}
	}
}

// A member whose node cannot bring a paused NIXL KV connector back refuses
// before CRIU runs; the group's restore then did not run, as far as the
// checkpoint goes: it is not counted against it (not a
// groupRestoreFailure), and the target pods still go.
func TestGroupRestore_NIXLResumeUnavailableIsNotRun(t *testing.T) {
	h := newGroupRestoreHarness(t, groupCkpts())
	h.failCkpt = "c1"
	h.failErr = fmt.Errorf("%w: %w", errNIXLResumeUnavailable, errCheckpointUnavailable)
	kc := groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	_, err := h.a.groupRestore(ctx, groupRestoreReq(), quietFabricLog())
	if err == nil || errors.As(err, new(*groupRestoreFailure)) || !errors.Is(err, errCheckpointUnavailable) {
		t.Fatalf("err = %v (%T), want a restore that did not run", err, err)
	}
	if pods, _ := kc.CoreV1().Pods("llm").List(ctx, metav1.ListOptions{}); len(pods.Items) != 0 {
		t.Errorf("%d target pods left; they go as after any failure", len(pods.Items))
	}
}

// A member refused for its node (it cannot resume NIXL): the error
// groupRestore returns, whose members' errors are only strings, still
// carries errNIXLResumeUnavailable, so failGroup records a node refusal,
// not a stall that would turn the configuration cold.
func TestGroupRestore_NIXLNodeRefusalReachesTheRecordAsOne(t *testing.T) {
	h := newGroupRestoreHarness(t, groupCkpts())
	h.failCkpt = "c1"
	h.failErr = fmt.Errorf("%w: %w", errNIXLResumeUnavailable, errCheckpointUnavailable)
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	_, err := h.a.groupRestore(ctx, groupRestoreReq(), quietFabricLog())
	if !errors.Is(err, errNIXLResumeUnavailable) {
		t.Fatalf("err = %v, want it to carry errNIXLResumeUnavailable", err)
	}
	c, kc, leader := groupFixture(t)
	c.failGroup(ctx, leader, "k1", errors.As(err, new(*groupRestoreFailure)), err, quietFabricLog())
	cm, gerr := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if gerr != nil {
		t.Fatal(gerr)
	}
	if cm.Data["stalls"] != "" || cm.Data[groupNodeRefusalsKey] != "1" {
		t.Errorf("record = %v, want one node refusal and no stall", cm.Data)
	}
}

// One member refused (its node cannot resume NIXL) and another failed on
// its own: the group's failure is the other member's, a restore that ran
// and failed, not masked as one that did not run.
func TestGroupRestore_NIXLRefusalDoesNotMaskAnotherFailure(t *testing.T) {
	ckpts := map[string]*CheckpointMetadata{
		"c0": {SourcePodIP: "10.0.0.1", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 0, Size: 3}},
		"c1": {SourcePodIP: "10.0.0.2", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 1, Size: 3}},
		"c2": {SourcePodIP: "10.0.0.3", GPUShareGroup: &GPUShareGroupInfo{Session: "sx", Index: 2, Size: 3}},
	}
	h := newGroupRestoreHarness(t, ckpts)
	h.failCkpt = "c1"
	h.failErr = fmt.Errorf("%w: %w", errNIXLResumeUnavailable, errCheckpointUnavailable)
	h.failOther = map[string]string{"c2": "criu-v2 restore: exit status 1"}
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11", "new-2": "10.1.0.12"})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	_, err := h.a.groupRestore(ctx, GroupRestoreRequest{Members: []GroupRestoreMember{
		{CheckpointID: "c0", PlaceholderNamespace: "llm", PlaceholderPodName: "new-0"},
		{CheckpointID: "c1", PlaceholderNamespace: "llm", PlaceholderPodName: "new-1"},
		{CheckpointID: "c2", PlaceholderNamespace: "llm", PlaceholderPodName: "new-2"},
	}}, quietFabricLog())
	if !errors.As(err, new(*groupRestoreFailure)) {
		t.Fatalf("err = %v (%T), want a restore that ran and failed", err, err)
	}
}

// Each member's restore is bound to the placeholder UID the group restore
// was set up for, so a pod replaced under the same name after the target
// pods were first seen is refused by the member's own restore
// (placeholderOfPod); an empty UID (an older driver) binds nothing.
func TestGroupRestore_ForwardsPlaceholderUID(t *testing.T) {
	h := newGroupRestoreHarness(t, groupCkpts())
	kc := groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	for _, name := range []string{"new-0", "new-1"} {
		p, err := kc.CoreV1().Pods("llm").Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		p.UID = types.UID("uid-" + name)
		if _, err := kc.CoreV1().Pods("llm").Update(ctx, p, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	req := groupRestoreReq()
	req.Members[0].PlaceholderUID = "uid-new-1"
	if _, err := h.a.groupRestore(ctx, req, quietFabricLog()); err != nil {
		t.Fatalf("group restore: %v", err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	got := map[string]string{}
	for _, r := range h.requests {
		got[r.PlaceholderPodName] = r.PlaceholderPodUID
	}
	if got["new-1"] != "uid-new-1" || got["new-0"] != "" {
		t.Fatalf("restore requests bound to %v; want new-1 to its UID, new-0 to none", got)
	}
}

// Names follow the new pods: every member restores with each captured pod's
// DNS names pointed at the pod that now holds its rank.
func TestGroupRestore_CapturedNamesPointAtTheNewPods(t *testing.T) {
	ckpts := groupCkpts()
	ckpts["c0"].SourceHostNames = []string{"ldr-0.g-0.old.svc.cluster.local", "ldr-0"}
	ckpts["c1"].SourceHostNames = []string{"wkr-0.g-0.old.svc.cluster.local", "wkr-0"}
	h := newGroupRestoreHarness(t, ckpts)
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	if _, err := h.a.groupRestore(ctx, groupRestoreReq(), quietFabricLog()); err != nil {
		t.Fatalf("group restore: %v", err)
	}
	want := []hostAlias{
		{IP: "10.1.0.10", Names: []string{"ldr-0.g-0.old.svc.cluster.local", "ldr-0"}},
		{IP: "10.1.0.11", Names: []string{"wkr-0.g-0.old.svc.cluster.local", "wkr-0"}},
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 2 {
		t.Fatalf("%d restores started, want 2", len(h.requests))
	}
	for _, r := range h.requests {
		if !reflect.DeepEqual(r.HostAliases, want) {
			t.Errorf("member %s: aliases %v, want %v (every pod needs every name)", r.PlaceholderPodName, r.HostAliases, want)
		}
	}
}

// A member captured without its names (its leader's line missing from the
// captured /etc/hosts) beside members with theirs: its name would still
// resolve to the captured pod, so the group restore refuses before any
// member restores.
func TestGroupRestore_MemberWithoutCapturedNamesRefused(t *testing.T) {
	ckpts := groupCkpts()
	ckpts["c1"].SourceHostNames = []string{"wkr-0.g-0.old.svc.cluster.local", "wkr-0"}
	h := newGroupRestoreHarness(t, ckpts)
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	if _, err := h.a.groupRestore(context.Background(), groupRestoreReq(), quietFabricLog()); err == nil {
		t.Fatal("group restore without the leader's names succeeded")
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 0 {
		t.Errorf("%d members restored; none may start", len(h.requests))
	}
}

// A name two captured pods claim cannot be pointed at one new pod: the group
// restore refuses before any member restores.
func TestGroupRestore_AmbiguousCapturedNameRefused(t *testing.T) {
	ckpts := groupCkpts()
	ckpts["c0"].SourceHostNames = []string{"same"}
	ckpts["c1"].SourceHostNames = []string{"same"}
	h := newGroupRestoreHarness(t, ckpts)
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	if _, err := h.a.groupRestore(context.Background(), groupRestoreReq(), quietFabricLog()); err == nil {
		t.Fatal("group restore with an ambiguous name succeeded")
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != 0 {
		t.Errorf("%d members restored; none may start", len(h.requests))
	}
}

// A rank whose restored tree exits while it holds its network locked for
// the other pods fails its restore then, naming the exit, and the driver
// aborts the others rather than wait for an unlock that would find the
// tree gone.
func TestGroupRestore_ExitDuringTheHoldAbortsTheGroup(t *testing.T) {
	h := newGroupRestoreHarness(t, groupCkpts())
	h.exits = map[string]bool{"new-1": true}
	groupRestoreCluster(t, h, map[string]string{"new-0": "10.1.0.10", "new-1": "10.1.0.11"})
	req := groupRestoreReq()
	req.KeepFailedPods = true
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	res, err := h.a.groupRestore(ctx, req, quietFabricLog())
	if err == nil {
		t.Fatal("group restore succeeded with a rank's tree gone")
	}
	byPod := map[string]report.Code{}
	for _, m := range res.Members {
		byPod[m.Pod] = m.Failure.Code
	}
	if code := byPod["llm/new-1"]; code != codeExitDuringHold || !report.HasCode(err, codeExitDuringHold) {
		t.Errorf("exiting rank: %v, want its exit during the hold in the peer reply and the group failure", code)
	}
	if code := byPod["llm/new-0"]; code != codeGroupAborted {
		t.Errorf("other rank: %v, want aborted", code)
	}
	if res.Fabric.Unlocked {
		t.Error("the group was unlocked")
	}
}
