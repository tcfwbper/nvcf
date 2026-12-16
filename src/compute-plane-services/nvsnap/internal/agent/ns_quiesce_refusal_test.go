// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"

	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// ucxMemberError is a GPU member's failure as its agent answered the
// group checkpoint on a TRT-LLM disaggregated workload whose Open MPI
// (HPC-X) loads UCX.
const ucxMemberError = "gpushare suspend: nvsnap-gpu-suspend suspend: exit status 1: " +
	"pid=1 quiesce: err UCX cannot be released: /opt/hpcx/ompi/lib/./libopen-pal.so.80 calls ucp_worker_flush_nb, which this library does not handle | " +
	"pid=1 resume: ok resumed (command: nvsnap-gpu-suspend --timeout-ms 120000 suspend 1; output: " +
	"pid=1 quiesce: err UCX cannot be released: /opt/hpcx/ompi/lib/./libopen-pal.so.80 calls ucp_worker_flush_nb, which this library does not handle\npid=1 resume: ok resumed)"

func testQuiesceFailure(s string) report.Failure {
	if code := quiesceCode(s); !code.IsZero() {
		return report.Fail(code)
	}
	return report.Fail(codeCaptureFailed)
}

// checkpointFailing runs nsEngine.Checkpoint for one GPU member whose
// agent answers the checkpoint with HTTP 500 and body; the member mounts
// the agent's current bundle.
func checkpointFailing(t *testing.T, body string) error {
	t.Helper()
	return checkpointFailingBundles(t, body, "b2", "b2")
}

// checkpointFailingBundles is checkpointFailing with the member's pod
// mounting bundle podBundle and the agent's current bundle current (""
// for none).
func checkpointFailingBundles(t *testing.T, body, podBundle, current string) error {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/checkpoint" {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		writeFailure(w, http.StatusInternalServerError, testQuiesceFailure(body))
	}))
	t.Cleanup(srv.Close)
	u, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1"},
		Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: "InternalIP", Address: u.Hostname()}}}}
	root := t.TempDir()
	if current != "" {
		if err := os.MkdirAll(filepath.Join(root, "versions", current), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, "current-bundle"), []byte(current), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	p := memberPod("decode-0", true, 0)
	p.Spec.NodeName = "n1"
	if podBundle != "" {
		p.Spec.Volumes = []corev1.Volume{{Name: "nvsnap-gpushare-lib",
			VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{Path: root + "/versions/" + podBundle}}}}
	}
	a := &Agent{kubeClient: fake.NewClientset(node, p), config: Config{ListenAddr: ":" + u.Port(), Webhook: WebhookConfig{HostBundleRoot: root}}, log: quietLog()}
	e := &nsEngine{n: &nsCapture{a: a}, log: quietEntry(), containers: map[string]string{}}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	_, stopped, err := e.Checkpoint(ctx, &nscapture.Plan{Members: []nscapture.Member{{Pod: p, GPU: true}}})
	if stopped {
		t.Fatal("a refused quiesce reported the members stopped")
	}
	if err == nil {
		t.Fatal("the checkpoint did not fail")
	}
	return err
}

// The engine reads a GPU member's quiesce refused by name for what the
// workload's code holds as a structural refusal naming the holder and the
// member; a busy quiesce stays a plain error (capture-failed, transient).
func TestNSCheckpointClassesAQuiesceRefusalByName(t *testing.T) {
	err := checkpointFailing(t, ucxMemberError)
	var r *nscapture.Refusal
	if !errors.As(err, &r) || r.Reason != "quiesce-refused" || r.Class() != nscapture.Structural {
		t.Fatalf("want a structural quiesce-refused refusal, got %v", err)
	}
	for _, want := range []string{"UCX cannot be released", "ns/decode-0"} {
		if !strings.Contains(r.Detail, want) {
			t.Fatalf("detail %q does not name %q", r.Detail, want)
		}
	}
	if !strings.HasPrefix(r.Detail, "UCX cannot be released") {
		t.Fatalf("detail %q: the holder is not first (the status keeps 300 bytes)", r.Detail)
	}

	err = checkpointFailing(t, strings.ReplaceAll(ucxMemberError,
		"UCX cannot be released: /opt/hpcx/ompi/lib/./libopen-pal.so.80 calls ucp_worker_flush_nb, which this library does not handle", "busy (GPU work did not drain)"))
	if errors.As(err, &r) {
		t.Fatalf("a busy quiesce was classed as a refusal: %v", r)
	}
}

// The life of a structural quiesce refusal in the record: committed over
// the claim, sticky for this bundle, shim flags and agent build, the
// attempt given back; the configuration's next instance is not captured
// (nothing frozen); an agent of another build takes it over and captures
// again. A transient failure is counted and recaptured as before.
func TestNSStructuralQuiesceRefusalRecord(t *testing.T) {
	old := agentBuildID
	t.Cleanup(func() { agentBuildID = old })
	build := "agent-1"
	agentBuildID = func() string { return build }

	ctx := context.Background()
	labels := map[string]string{"function-version-id": "fv-q"}
	kc := fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-a", Labels: labels}},
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-b", Labels: labels}})
	a := newTestAgent(t, t.TempDir())
	a.kubeClient = kc
	n := a.namespaceCapture()
	e := &nsEngine{n: n, log: quietEntry(), containers: map[string]string{}}
	scope, _ := n.cfg.Scope(labels)
	key := nscapture.RecordKey(scope, a.keyDriver(ctx))
	slot := nscapture.Slot{Group: "apps", Kind: "StatefulSet", Name: "decode", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"}
	plan := func(ns string) *nscapture.Plan {
		p := memberPod("decode-0", true, 0)
		p.Namespace = ns
		return &nscapture.Plan{Namespace: ns, Scope: scope, Members: []nscapture.Member{{Pod: p, GPU: true, Slot: slot}}}
	}
	data := func() map[string]string {
		t.Helper()
		cm, err := kc.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		return cm.Data
	}
	refusal := &nscapture.Refusal{Reason: "quiesce-refused", Detail: "UCX cannot be released: /opt/hpcx/ompi/lib/./libopen-pal.so.80 calls ucp_worker_flush_nb, which this library does not handle (pod sr-a/decode-0)"}

	claimed, started, err := e.ClaimRecord(ctx, key, plan("sr-a"))
	if err != nil || !claimed {
		t.Fatalf("first claim: %v %v", claimed, err)
	}
	if written, err := e.CommitRecord(ctx, key, started, nscapture.Record{Key: key, State: nscapture.StateFailed, Scope: scope, Slots: []nscapture.Slot{slot}}, refusal); err != nil || !written {
		t.Fatalf("commit: %v %v", written, err)
	}
	d := data()
	if d["state"] != criuGroupStateFailed || d[nsRefusalClassKey] != string(nscapture.Structural) || d[nsRefusedStickyKey] != e.Sticky(key) {
		t.Fatalf("not recorded as a structural refusal under this agent: %v", d)
	}
	if !strings.Contains(d["reason"], "quiesce-refused") || strings.Contains(d["reason"], "libopen-pal") {
		t.Fatalf("reason %q must name the refusal without raw workload paths", d["reason"])
	}
	if d["captures"] != "0" {
		t.Fatalf("captures %q: a refusal that froze nothing spent an attempt", d["captures"])
	}

	// The next scale-up: its attempt is skipped (nothing claimed, nothing
	// frozen), whatever its namespace.
	why, busy, err := e.RecordBlocks(ctx, key, e.Sticky(key))
	if err != nil || busy || !strings.Contains(why, "quiesce-refused") || strings.Contains(why, "libopen-pal") {
		t.Fatalf("the refusal does not block the next instance's capture: %q %v %v", why, busy, err)
	}
	if claimed, _, _ := e.ClaimRecord(ctx, key, plan("sr-b")); claimed {
		t.Fatal("the next instance claimed the refused record")
	}

	// A new agent build (one that may release the holder): tried again,
	// and the claim takes the refusal over, under the same node bundle.
	build = "agent-2"
	if why, _, err := e.RecordBlocks(ctx, key, e.Sticky(key)); why != "" || err != nil {
		t.Fatalf("a new build is still refused: %q %v", why, err)
	}
	claimed, started, err = e.ClaimRecord(ctx, key, plan("sr-b"))
	if err != nil || !claimed {
		t.Fatalf("a new build cannot claim the refused record: %v %v (%v)", claimed, err, data())
	}
	if d := data(); d[nsRefusalClassKey] != "" || d["captures"] != "1" {
		t.Fatalf("claimed: %v", d)
	}

	// A transient quiesce error is a failed capture: counted, no refusal
	// class, captured again under another bundle while attempts remain.
	failure := &nscapture.Refusal{Reason: nscapture.ReasonCaptureFailed, Detail: "group checkpoint s1: 1 of 1 members failed: sr-b/decode-0: pid=1 quiesce: err busy (GPU work did not drain)"}
	if written, err := e.CommitRecord(ctx, key, started, nscapture.Record{Key: key, State: nscapture.StateFailed, Scope: scope, Slots: []nscapture.Slot{slot}}, failure); err != nil || !written {
		t.Fatalf("commit: %v %v", written, err)
	}
	d = data()
	if d[nsRefusalClassKey] != "" || d["captures"] != "1" {
		t.Fatalf("a transient failure: %v", d)
	}
	if !criuGroupRecaptures(d, time.Now(), "bundle-2") {
		t.Fatal("a transient failure with attempts left is not captured again")
	}
	d["captures"] = "3"
	if criuGroupRecaptures(d, time.Now(), "bundle-2") {
		t.Fatal("a transient failure past its attempts is captured again")
	}
}

// Each quiesce reply, as a member's error carries it, classed: the
// structural ones name what the workload's code holds; busy, failed reads,
// the memory guard and replies this agent does not know are transient.
func TestQuiesceRefusalClasses(t *testing.T) {
	member := func(reply string) string {
		return "500 Internal Server Error: gpushare suspend: nvsnap-gpu-suspend suspend: exit status 1: pid=7 quiesce: err " + reply +
			" (3 times) | pid=7 resume: ok resumed (command: nvsnap-gpu-suspend suspend 7; output: pid=7 quiesce: err " + reply + ")"
	}
	for _, tc := range []struct {
		reply      string
		structural bool
	}{
		{"UCX cannot be released: /opt/hpcx/ompi/lib/./libopen-pal.so.80 calls ucp_worker_flush_nb, which this library does not handle", true},
		{"UCX cannot be released: a UCX context made by libfoo.so set ucp_params_t field_mask bits 0x40, which this library does not keep", true},
		{"UCX cannot be released: a UCX worker reports to the app's own event fd", true},
		{"UCX cannot be released: UCX memory was mapped with ALLOCATE, from an exported handle, or with a memory type this library does not keep", true},
		{"UCX's GPU-device API is in use (1 device memory list(s)): GPU kernels hold NIC handles that no release can take back", true},
		{"NCCL GIN is in use (2 device context(s), plugin libnccl-net.so, type GDAKI): GPU kernels hold NIC queues and doorbells that no release can take back", true},
		{"NCCL RMA is in use (1 context(s), plugin built-in): not releasable yet", true},
		{"NCCL GIN plugin libnccl-net-x.so is loaded and its contexts are not counted: GIN use cannot be ruled out", true},
		{"NCCL RMA plugin libnccl-net-x.so is loaded and its contexts are not counted: RMA use cannot be ruled out", true},
		{"DEVX objects made through dlsym are not all counted: GIN use cannot be ruled out", true},
		{"NCCL net plugin libnccl-net-aws.so holds RDMA (2 device file(s), 0 DEVX event file(s)): not releasable yet", true},
		{"3 DEVX object(s) made by /usr/lib/libfoo.so are live: not releasable yet", true},
		{"4 NIC doorbell page(s) registered for GPU access (GPU-initiated networking, as NCCL GIN's GDAKI): GPU kernels hold NIC queues and doorbells that no release can take back", true},
		{"2 RDMA device file(s) open, 1 mapped, outside NCCL's verbs library (libmlx5.so): CRIU cannot dump them", true},
		{"1 CUDA IPC import(s) of memory not allocated through libnvsnap_gpushare (cuMemAlloc >= 2 MiB) cannot be restored", true},

		{"busy (GPU work did not drain)", false},
		{"busy (state lock)", false},
		{"busy (UCX: 1 call(s) in progress, 0 request(s) not freed by the app)", false},
		{"busy (NCCL verbs: 2 queue pair(s) did not finish their sends in 5 s)", false},
		{"synchronize: CUDA_ERROR_LAUNCH_FAILED", false},
		{"UCX cannot be released: this process's epoll sets cannot be read (Permission denied): the app's watch on a UCX worker's event fd would be lost", false},
		{"cannot read this process's open files (Permission denied): RDMA a dump cannot save was not looked for", false},
		{"a reply this agent has never seen", false},
		// A moment's, not the code's: NCCL's files changing during the
		// scan, no memory to list or count DEVX objects.
		{"busy (NCCL RDMA files changed during the scan)", false},
		{"busy (no memory to list the DEVX objects)", false},
		{"a DEVX object was made with no memory left to count it: GIN use cannot be ruled out", false},
	} {
		r := quiesceRefusal([]GroupMemberResult{
			{Namespace: "sr-a", PodName: "frontend-0", Failure: testQuiesceFailure("group capture s1: aborted at the freeze point")},
			{Namespace: "sr-a", PodName: "decode-0", Failure: testQuiesceFailure(member(tc.reply))},
		})
		if got := r != nil; got != tc.structural {
			t.Errorf("%q: structural %v, want %v", tc.reply, got, tc.structural)
			continue
		}
		if r != nil && (r.Reason != nscapture.ReasonQuiesceRefused || r.Class() != nscapture.Structural || structuralQuiesceReply(member(tc.reply)) != tc.reply || r.Detail != quiesceReasons[quiesceCode(member(tc.reply))]+" (pod sr-a/decode-0)") {
			t.Errorf("%q: refusal %+v", tc.reply, r)
		}
	}
	// A member left needing replacement is not a refusal that froze
	// nothing, whatever another member's reply.
	if r := quiesceRefusal([]GroupMemberResult{
		{Namespace: "sr-a", PodName: "decode-0", Failure: testQuiesceFailure(member("NCCL RMA is in use (1 context(s), plugin built-in): not releasable yet"))},
		{Namespace: "sr-a", PodName: "decode-1", Failure: report.FailureOf(errSourceLeftSuspended, codeInternal)},
	}); r != nil {
		t.Fatalf("a member left suspended: %+v", r)
	}
}

// Each structural pattern matches a quiesce reply the shim can print: a
// reply reworded in the shim must be reworded here too, or its refusal is
// read as transient (bounded by the attempts, never sticky by mistake).
func TestStructuralQuiesceRepliesAreTheShims(t *testing.T) {
	dir := "../../docker/agent/gpushare"
	files, _ := filepath.Glob(filepath.Join(dir, "*.c"))
	if len(files) == 0 {
		t.Skip("shim sources not in the test's tree")
	}
	var src strings.Builder
	have := map[string]bool{}
	for _, f := range files {
		b, err := os.ReadFile(f) //nolint:gosec // this tree's shim sources
		if err != nil {
			t.Fatal(err)
		}
		src.Write(b)
		have[filepath.Base(f)] = true
	}
	// Some replies come from shim code that other PRs add (the UCX
	// release, UCX's GPU-device API, NCCL GIN and net plugins). A reply
	// is pinned whenever the code that prints it is in this tree, so a
	// tree with all of them pins every pattern, and a reworded reply
	// still fails here.
	inTree := func(owner string) bool {
		if strings.HasSuffix(owner, ".c") {
			return have[owner]
		}
		return strings.Contains(src.String(), owner)
	}
	// The literal start of each pattern's reply, as the shim writes it,
	// with the file or symbol of the shim code that prints it.
	for i, p := range []struct{ lit, owner string }{
		{`"err UCX cannot be released: %s calls %s, which this library does not handle"`, "nvsnap_ucx.c"},
		{`"err UCX's GPU-device API is in use (%d device memory list(s)): GPU kernels hold NIC "`, "ucx_dev_live"},
		{`"err NCCL GIN is in use (`, "nvsnap_rdma_users.c"},
		{`"err NCCL %s plugin %s is loaded and its contexts are not counted: %s use cannot be ruled out"`, "nvsnap_rdma_users.c"},
		{`"err DEVX objects made through dlsym are not all counted: GIN use cannot be ruled out"`, "nvsnap_rdma_users.c"},
		{`"err NCCL net plugin %s holds RDMA (`, "nvsnap_rdma_users.c"},
		{`"err %d DEVX object(s) made by %s%s are live: not releasable yet"`, "nvsnap_rdma_users.c"},
		{`"err %d NIC doorbell page(s) registered for GPU access (`, "nvsnap_rdma_users.c"},
		// The prefix the pattern reads; the counts that follow differ
		// with the shim's DEVX and net-plugin accounting.
		{`"err %d RDMA device file(s) open, %d mapped`, "gpushare.c"},
		{`"err %d CUDA IPC import(s) of memory not allocated through "`, "gpushare.c"},
		{`"a UCX context made by %s set ucp_params_t field_mask bits %#llx, which this "`, "nvsnap_ucx.c"},
		{`"a UCX worker reports to the app's own event fd"`, "nvsnap_ucx.c"},
		{`"UCX memory was mapped with ALLOCATE, from an exported handle, or with "`, "nvsnap_ucx.c"},
		{`"err NCCL RMA is in use (`, "nvsnap_rdma_users.c"},
	} {
		if !inTree(p.owner) {
			t.Logf("%d: %s is not in this tree; %s is not pinned", i, p.owner, p.lit)
			continue
		}
		if !strings.Contains(src.String(), strings.TrimSuffix(p.lit, `"`)) {
			t.Errorf("%d: the shim no longer prints %s", i, p.lit)
		}
	}
	// The shim's transient replies for a moment's state that would
	// otherwise print a structural one: each in the sources, each read
	// transient.
	for _, p := range []struct{ lit, owner string }{
		{`"err busy (NCCL RDMA files changed during the scan)"`, "gpushare.c"},
	} {
		lit := p.lit
		if reply := structuralQuiesceReply("pid=1 quiesce: " + strings.Trim(lit, `"`)); reply != "" {
			t.Errorf("%s is read as structural", lit)
		}
		if !inTree(p.owner) {
			t.Logf("%s is not in this tree; %s is not pinned", p.owner, lit)
			continue
		}
		if !strings.Contains(src.String(), lit) {
			t.Errorf("the shim no longer prints %s", lit)
		}
	}
	// And every pattern is pinned above (one literal per pattern, the UCX
	// pattern's alternatives counted with it).
	if len(structuralQuiesceReplies) != 10 {
		t.Fatalf("%d structural patterns: pin each new one to the shim's reply above", len(structuralQuiesceReplies))
	}
}

// Two agents whose sticky keys differ (agents of two builds during a
// stalled rollout, or a node whose bundle is not staged) on a
// configuration the shim refuses every time: each agent quiesces it once,
// never again, though each refusal gives its capture attempt back. A third
// agent build is tried once more. (Ported from the adversarial review's
// repro: before, 20 alternating rounds quiesced 20 times.)
func TestNSStructuralRefusalDoesNotBounceBetweenAgents(t *testing.T) {
	old := agentBuildID
	t.Cleanup(func() { agentBuildID = old })
	build := "agent-1"
	agentBuildID = func() string { return build }
	ctx := context.Background()
	labels := map[string]string{"function-version-id": "fv-q"}
	kc := fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-a", Labels: labels}})
	a := newTestAgent(t, t.TempDir())
	a.kubeClient = kc
	n := a.namespaceCapture()
	e := &nsEngine{n: n, log: quietEntry(), containers: map[string]string{}}
	scope, _ := n.cfg.Scope(labels)
	key := nscapture.RecordKey(scope, a.keyDriver(ctx))
	slot := nscapture.Slot{Group: "apps", Kind: "StatefulSet", Name: "decode", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"}
	p := memberPod("decode-0", true, 0)
	p.Namespace = "sr-a"
	plan := &nscapture.Plan{Namespace: "sr-a", Scope: scope, Members: []nscapture.Member{{Pod: p, GPU: true, Slot: slot}}}
	refusal := &nscapture.Refusal{Reason: nscapture.ReasonQuiesceRefused, Detail: "NCCL GIN is in use"}
	// round is one scale-up under build b: whether it quiesced, and
	// whether admission found the refusal (the instance not held).
	round := func(b string) (quiesced, notHeld bool) {
		t.Helper()
		build = b
		_, found, err := n.record(ctx, "sr-a", labels)
		if err != nil {
			t.Fatal(err)
		}
		if why, _, _ := e.RecordBlocks(ctx, key, e.Sticky(key)); why != "" {
			if !found {
				t.Fatalf("build %s: the capture is skipped, yet admission holds the instance for it", b)
			}
			return false, found
		}
		claimed, started, err := e.ClaimRecord(ctx, key, plan)
		if err != nil || !claimed {
			t.Fatalf("build %s: not blocked, yet not claimed (the instance would wait as record-busy): %v %v", b, claimed, err)
		}
		if _, err := e.CommitRecord(ctx, key, started, nscapture.Record{Key: key, State: nscapture.StateFailed, Scope: scope, Slots: []nscapture.Slot{slot}}, refusal); err != nil {
			t.Fatal(err)
		}
		return true, found
	}
	quiesces := 0
	for i := 0; i < 20; i++ {
		if q, _ := round([]string{"agent-1", "agent-2"}[i%2]); q {
			quiesces++
		}
	}
	if quiesces != 2 {
		t.Fatalf("two alternating agent builds quiesced a configuration refused every time %d times, want once each", quiesces)
	}
	if q, _ := round("agent-3"); !q {
		t.Fatal("a new agent build is not tried")
	}
	if q, notHeld := round("agent-3"); q || !notHeld {
		t.Fatalf("a build that was refused is tried again (%v) or its instance held (%v)", q, !notHeld)
	}
}

// The refusal came from the shim the members' pods mounted at admission,
// not from the capturing agent's current bundle: an instance admitted
// under another bundle than the agent's (an agent rollout since) is a
// failed capture, counted, not a refusal sticky under the new bundle,
// which would never try the new bundle's shim.
func TestNSQuiesceRefusalOfAnotherBundleIsTransient(t *testing.T) {
	if err := checkpointFailingBundles(t, ucxMemberError, "b1", "b2"); func() bool { var r *nscapture.Refusal; return errors.As(err, &r) }() {
		t.Fatalf("a refusal from a member of bundle b1, captured under b2, was classed structural: %v", err)
	}
	if err := checkpointFailingBundles(t, ucxMemberError, "", ""); func() bool { var r *nscapture.Refusal; return errors.As(err, &r) }() {
		t.Fatalf("a refusal on a node with no bundle staged was classed structural: %v", err)
	}
	var r *nscapture.Refusal
	if err := checkpointFailingBundles(t, ucxMemberError, "b2", "b2"); !errors.As(err, &r) || r.Class() != nscapture.Structural {
		t.Fatalf("a refusal from the agent's own bundle is not structural: %v", err)
	}
}

// A quiesce refusal from members of another bundle than the agent's (an
// instance admitted before the agents rolled to b2) is a failed capture
// (sameBundle) whose failure is the members' bundle's, not the agent's: a
// later instance admitted under b2 is tried with b2's shim, not blocked
// until a third bundle as "the record is failed". The same failure from
// members of the agent's own bundle is counted under it, as before.
// (Ported from the re-review's TestReviewOtherBundleFailureUnderAgentBundle.)
func TestNSOtherBundleFailureIsNotTheAgentBundles(t *testing.T) {
	for _, tc := range []struct {
		podBundle string
		blocked   bool
	}{{"b1", false}, {"b2", true}} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/v1/checkpoint" {
				w.WriteHeader(http.StatusNoContent)
				return
			}
			writeFailure(w, http.StatusInternalServerError, testQuiesceFailure(ucxMemberError))
		}))
		u, err := url.Parse(srv.URL)
		if err != nil {
			t.Fatal(err)
		}
		root := t.TempDir()
		if err := os.MkdirAll(filepath.Join(root, "versions", "b2"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, "current-bundle"), []byte("b2"), 0o644); err != nil {
			t.Fatal(err)
		}
		ctx := context.Background()
		labels := map[string]string{"function-version-id": "fv-q"}
		p := memberPod("decode-0", true, 0)
		p.Namespace, p.Spec.NodeName = "sr-a", "n1"
		p.Spec.Volumes = []corev1.Volume{{Name: "nvsnap-gpushare-lib",
			VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{Path: root + "/versions/" + tc.podBundle}}}}
		node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1"},
			Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: "InternalIP", Address: u.Hostname()}}}}
		kc := fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-a", Labels: labels}}, node, p)
		a := newTestAgent(t, t.TempDir())
		a.kubeClient = kc
		a.config.ListenAddr = ":" + u.Port()
		a.config.Webhook.HostBundleRoot = root
		n := a.namespaceCapture()
		e := &nsEngine{n: n, log: quietEntry(), containers: map[string]string{}}
		scope, _ := n.cfg.Scope(labels)
		key := nscapture.RecordKey(scope, a.keyDriver(ctx))
		slot := nscapture.Slot{Group: "apps", Kind: "StatefulSet", Name: "decode", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"}
		plan := &nscapture.Plan{Namespace: "sr-a", Scope: scope, Members: []nscapture.Member{{Pod: p, GPU: true, Slot: slot}}}
		claimed, started, err := e.ClaimRecord(ctx, key, plan)
		if err != nil || !claimed {
			t.Fatal(claimed, err)
		}
		_, _, cerr := e.Checkpoint(ctx, plan)
		srv.Close()
		var r *nscapture.Refusal
		if cerr == nil || (errors.As(cerr, &r) && tc.podBundle != "b2") {
			t.Fatalf("pods of %s: checkpoint %v", tc.podBundle, cerr)
		}
		f := &nscapture.Refusal{Reason: nscapture.ReasonCaptureFailed, Detail: cerr.Error()}
		if r != nil {
			f = r
		}
		if _, err := e.CommitRecord(ctx, key, started, nscapture.Record{Key: key, State: nscapture.StateFailed, Scope: scope, Slots: []nscapture.Slot{slot}}, f); err != nil {
			t.Fatal(err)
		}
		why, _, _ := e.RecordBlocks(ctx, key, e.Sticky(key))
		if blocked := why != ""; blocked != tc.blocked {
			t.Errorf("pods of %s, agent of b2: the next instance blocked %v (%q), want %v", tc.podBundle, blocked, why, tc.blocked)
		}
	}
}

// A definitive structural reply outranks a racy one (racyQuiesceReplies),
// whatever the member order and within one member's error: the refusal
// is sticky and names the definitive reply. With only racy replies, the
// first is kept.
func TestQuiesceRefusalPrefersADefinitiveReply(t *testing.T) {
	const racy = "2 RDMA device file(s) open, 1 mapped, outside NCCL's verbs library (libmlx5.so): CRIU cannot dump them"
	const ipc = "1 CUDA IPC import(s) of memory not allocated through libnvsnap_gpushare (cuMemAlloc >= 2 MiB) cannot be restored"
	member := func(reply string) string {
		return "500 Internal Server Error: gpushare suspend: nvsnap-gpu-suspend suspend: exit status 1: pid=7 quiesce: err " + reply + " (command: nvsnap-gpu-suspend suspend 7)"
	}
	for _, order := range [][2]string{{racy, ipc}, {ipc, racy}} {
		r := quiesceRefusal([]GroupMemberResult{
			{Namespace: "sr-a", PodName: "decode-0", Failure: testQuiesceFailure(member(order[0]))},
			{Namespace: "sr-a", PodName: "decode-1", Failure: testQuiesceFailure(member(order[1]))},
		})
		if r == nil || !strings.HasPrefix(r.Detail, quiesceReasons[codeQuiesceIPC]) || racyQuiesceKind(r) != "" {
			t.Errorf("members %q then %q: refusal %+v, want the CUDA IPC reply, not racy", order[0], order[1], r)
		}
	}
	one := "pid=1 quiesce: err " + racy + " | pid=2 quiesce: err " + ipc
	if r := quiesceRefusal([]GroupMemberResult{{Namespace: "sr-a", PodName: "decode-0", Failure: testQuiesceFailure(one)}}); r == nil || !strings.HasPrefix(r.Detail, quiesceReasons[codeQuiesceIPC]) {
		t.Errorf("one member with both replies: refusal %+v, want the CUDA IPC reply", r)
	}
	r := quiesceRefusal([]GroupMemberResult{
		{Namespace: "sr-a", PodName: "decode-0", Failure: testQuiesceFailure(member(racy))},
		{Namespace: "sr-a", PodName: "decode-1", Failure: testQuiesceFailure(member(racy))},
	})
	if r == nil || r.Detail != quiesceReasons[codeQuiesceRDMA]+" (pod sr-a/decode-0)" || racyQuiesceKind(r) == "" {
		t.Errorf("racy replies only: refusal %+v, want the first, racy", r)
	}
}
