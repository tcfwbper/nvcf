// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"
)

// fakeFabricMember plays one node's tool for driveFabric.
type fakeFabricMember struct {
	name string
	mu   sync.Mutex
	st   fabricState
	reg  bool
	// failVerdicts fails that many verdict deliveries; stall makes State
	// wait for its context.
	failVerdicts int
	stall        bool
	// verdicts and ins record what the driver sent.
	verdicts []string
	ins      []string
	unlocks  []string
	opens    []string
}

func (f *fakeFabricMember) Name() string { return f.name }
func (f *fakeFabricMember) State(ctx context.Context) (fabricState, bool, error) {
	f.mu.Lock()
	if f.stall {
		f.mu.Unlock()
		<-ctx.Done()
		return fabricState{}, false, ctx.Err()
	}
	defer f.mu.Unlock()
	return f.st, f.reg, nil
}
func (f *fakeFabricMember) Verdict(_ context.Context, attempt int, verdict string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.failVerdicts > 0 {
		f.failVerdicts--
		return errors.New("connection reset")
	}
	f.verdicts = append(f.verdicts, fmt.Sprintf("%d %s", attempt, verdict))
	return nil
}
func (f *fakeFabricMember) PutIn(_ context.Context, data []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.ins = append(f.ins, string(data))
	f.st.HaveIn = true
	return nil
}
func (f *fakeFabricMember) Unlock(_ context.Context, verdict string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.unlocks = append(f.unlocks, verdict)
	return nil
}
func (f *fakeFabricMember) Open(_ context.Context, token, verdict string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.opens = append(f.opens, token+" "+verdict)
	return nil
}

// holds reports the member's tool holds its launches at the resume until
// the driver's open verdict (--sync-open).
func (f *fakeFabricMember) holds() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.reg = true
	f.st.HoldsOpen = true
}

// resumed reports the member resumed, its launches held, under token.
func (f *fakeFabricMember) resumed(token string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.reg = true
	f.st.HoldsOpen = true
	f.st.Resumed = token
}

func (f *fakeFabricMember) opened() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.opens...)
}

func (f *fakeFabricMember) restored() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.reg = true
	f.st.Restored = true
}
func (f *fakeFabricMember) unlocked() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.unlocks...)
}
func (f *fakeFabricMember) vote(attempt int, ok bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.reg = true
	f.st.Vote = &fabricVote{Attempt: attempt, OK: ok}
}
func (f *fakeFabricMember) out(s string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.st.Out = &s
}
func (f *fakeFabricMember) sent() ([]string, []string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.verdicts...), append([]string(nil), f.ins...)
}

func quietFabricLog() *logrus.Entry {
	l := logrus.New()
	l.SetOutput(nopWriter{})
	return logrus.NewEntry(l)
}

type nopWriter struct{}

func (nopWriter) Write(p []byte) (int, error) { return len(p), nil }

// eventually polls cond for up to 3 s.
func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
		if cond() {
			return
		}
	}
	t.Fatalf("timed out waiting for %s", what)
}

// doneSet is the per-member "checkpoint returned" flag driveFabric reads.
type doneSet struct {
	mu sync.Mutex
	d  map[int]bool
}

func (d *doneSet) set(i int) { d.mu.Lock(); d.d[i] = true; d.mu.Unlock() }
func (d *doneSet) get(i int) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.d[i]
}

func startDrive(members []fabricMember) (*doneSet, chan fabricOutcome, context.CancelFunc) {
	return startDriveOpts(members, fabricDriveOpts{Vote: true})
}

func startDriveOpts(members []fabricMember, opts fabricDriveOpts) (*doneSet, chan fabricOutcome, context.CancelFunc) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	ds := &doneSet{d: map[int]bool{}}
	res := make(chan fabricOutcome, 1)
	go func() { res <- driveFabric(ctx, members, ds.get, opts, quietFabricLog()) }()
	return ds, res, cancel
}

func TestDriveFabric_GoOnceAllQuiescedThenExchangeInMemberOrder(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	ds, res, cancel := startDrive([]fabricMember{a, b})
	defer cancel()

	a.vote(0, true)
	time.Sleep(3 * fabricPollInterval)
	if v, _ := a.sent(); len(v) != 0 {
		t.Fatalf("a verdict before every member voted: %v", v)
	}
	b.vote(0, true)
	eventually(t, "go to both", func() bool {
		va, _ := a.sent()
		vb, _ := b.sent()
		return len(va) == 1 && len(vb) == 1
	})
	for _, m := range []*fakeFabricMember{a, b} {
		if v, _ := m.sent(); v[0] != "0 go" {
			t.Errorf("%s verdict = %v, want [0 go]", m.name, v)
		}
	}

	b.out("hb1 hb1'\n")
	a.out("ha1 ha1'\nha2 ha2'") // no trailing newline: the merge adds one
	eventually(t, "handle lists", func() bool {
		_, ia := a.sent()
		_, ib := b.sent()
		return len(ia) == 1 && len(ib) == 1
	})
	want := "ha1 ha1'\nha2 ha2'\nhb1 hb1'\n"
	for _, m := range []*fakeFabricMember{a, b} {
		if _, in := m.sent(); in[0] != want {
			t.Errorf("%s in = %q, want %q (member order, one line per handle)", m.name, in[0], want)
		}
	}
	ds.set(0)
	ds.set(1)
	out := <-res
	if !out.Went || !out.Exchanged || out.Attempts != 1 || out.Handles != 3 {
		t.Errorf("outcome = %+v, want went, exchanged, 1 attempt, 3 handles", out)
	}
	if _, in := a.sent(); len(in) != 1 {
		t.Errorf("handle list delivered %d times, want once", len(in))
	}
}

func TestDriveFabric_RetryWhileAnyMemberIsBusy(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	ds, res, cancel := startDrive([]fabricMember{a, b})
	defer cancel()

	a.vote(0, true)
	b.vote(0, false)
	eventually(t, "retry", func() bool { v, _ := b.sent(); return len(v) == 1 })
	a.vote(1, true)
	b.vote(1, true)
	eventually(t, "go", func() bool { v, _ := b.sent(); return len(v) == 2 })
	for _, m := range []*fakeFabricMember{a, b} {
		if v, _ := m.sent(); !reflect.DeepEqual(v, []string{"0 retry", "1 go"}) {
			t.Errorf("%s verdicts = %v, want [0 retry, 1 go]", m.name, v)
		}
	}
	ds.set(0)
	ds.set(1)
	if out := <-res; out.Attempts != 2 || !out.Went {
		t.Errorf("outcome = %+v, want 2 attempts and went", out)
	}
}

func TestDriveFabric_AbortsWhenAMemberEndsBeforeTheGo(t *testing.T) {
	a, b, c := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}, &fakeFabricMember{name: "c"}
	ds, res, cancel := startDrive([]fabricMember{a, b, c})
	defer cancel()

	a.vote(0, true)
	b.vote(0, true)
	ds.set(2) // c's checkpoint failed before it could vote
	eventually(t, "abort", func() bool {
		va, _ := a.sent()
		vb, _ := b.sent()
		return len(va) == 1 && len(vb) == 1
	})
	// The tools keep voting until their own timeout; every vote is aborted.
	a.vote(1, true)
	eventually(t, "second abort", func() bool { v, _ := a.sent(); return len(v) == 2 })
	if v, _ := a.sent(); !reflect.DeepEqual(v, []string{"0 abort", "1 abort"}) {
		t.Errorf("a verdicts = %v, want aborts only", v)
	}
	ds.set(0)
	ds.set(1)
	if out := <-res; out.Went {
		t.Errorf("outcome = %+v: the session must not go without every member", out)
	}
}

// A companion of the group (outside the fabric session) that ended before
// the go loses the capture: the GPU ranks get aborts, not a go to suspend.
func TestDriveFabric_AbortsWhenACompanionEndsBeforeTheGo(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	var lost atomic.Bool
	ds, res, cancel := startDriveOpts([]fabricMember{a, b}, fabricDriveOpts{Vote: true, LostOther: lost.Load})
	defer cancel()
	lost.Store(true)
	a.vote(0, true)
	b.vote(0, true)
	eventually(t, "abort", func() bool {
		va, _ := a.sent()
		vb, _ := b.sent()
		return len(va) == 1 && len(vb) == 1
	})
	for _, m := range []*fakeFabricMember{a, b} {
		if v, _ := m.sent(); !reflect.DeepEqual(v, []string{"0 abort"}) {
			t.Errorf("%s verdicts = %v, want an abort", m.name, v)
		}
	}
	ds.set(0)
	ds.set(1)
	if out := <-res; out.Went {
		t.Errorf("outcome = %+v: the session must not go once a companion ended", out)
	}
}

// OnGo runs once the vote goes, and only once.
func TestDriveFabric_OnGo(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	var gone atomic.Int32
	ds, res, cancel := startDriveOpts([]fabricMember{a, b}, fabricDriveOpts{Vote: true, OnGo: func() { gone.Add(1) }})
	defer cancel()
	a.vote(0, false)
	b.vote(0, true)
	eventually(t, "retry", func() bool { v, _ := a.sent(); return len(v) == 1 })
	if gone.Load() != 0 {
		t.Fatal("OnGo ran on a retry")
	}
	a.vote(1, true)
	b.vote(1, true)
	eventually(t, "go", func() bool { return gone.Load() > 0 })
	time.Sleep(3 * fabricPollInterval)
	ds.set(0)
	ds.set(1)
	<-res
	if n := gone.Load(); n < 1 {
		t.Fatalf("OnGo ran %d times", n)
	}
}

func TestDriveFabric_ExchangeLeavesOutMembersThatEnded(t *testing.T) {
	a, b, c := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}, &fakeFabricMember{name: "c"}
	ds, res, cancel := startDrive([]fabricMember{a, b, c})
	defer cancel()

	a.vote(0, true)
	b.vote(0, true)
	c.vote(0, true)
	eventually(t, "go", func() bool { v, _ := c.sent(); return len(v) == 1 })
	ds.set(2) // c failed after the go and will not resume
	a.out("ha\n")
	b.out("hb\n")
	eventually(t, "exchange", func() bool { _, in := b.sent(); return len(in) == 1 })
	if _, in := a.sent(); in[0] != "ha\nhb\n" {
		t.Errorf("in = %q, want the running members' lists", in[0])
	}
	if _, in := c.sent(); len(in) != 0 {
		t.Errorf("ended member got a list: %v", in)
	}
	ds.set(0)
	ds.set(1)
	<-res
}

func TestParseFabricVote(t *testing.T) {
	for in, want := range map[string]*fabricVote{"0 ok\n": {0, true}, "12 busy": {12, false}} {
		got, err := parseFabricVote(in)
		if err != nil || *got != *want {
			t.Errorf("parseFabricVote(%q) = %+v, %v; want %+v", in, got, err, want)
		}
	}
	for _, bad := range []string{"", "ok", "1 go", "-1 ok", "x ok", "1 ok extra"} {
		if _, err := parseFabricVote(bad); err == nil {
			t.Errorf("parseFabricVote(%q) accepted", bad)
		}
	}
}

func TestFabricSessionNames(t *testing.T) {
	if s := newFabricSession(); !validFabricSession(s) {
		t.Errorf("newFabricSession() = %q is not valid", s)
	}
	for _, bad := range []string{"", "../x", "a/b", "UPPER", strings.Repeat("a", 64)} {
		if validFabricSession(bad) {
			t.Errorf("validFabricSession(%q) = true", bad)
		}
	}
	if got := fabricContainerDir("s1"); got != "/nvsnap-gpushare/.fabric-s1" {
		t.Errorf("fabricContainerDir = %q", got)
	}
}

func TestGPUShareArgs_FabricMap(t *testing.T) {
	got := gpushareSuspendArgs("/nvsnap-gpushare", "/nvsnap-gpushare/.fabric-s1", 0, []int{7, 8})
	want := []string{"--timeout-ms", "120000", "--store", "/nvsnap-gpushare", "--ckpt-dir", "/nvsnap-gpushare",
		"--fabric-map", "/nvsnap-gpushare/.fabric-s1", "suspend", "7", "8"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("suspend args = %v, want %v", got, want)
	}
	if single := gpushareSuspendArgs("/s", "", gpushareSyncOpenWait, []int{7}); strings.Contains(strings.Join(single, " "), "fabric") ||
		slices.Contains(single, "--sync-open") {
		t.Errorf("single-node suspend carries --fabric-map or --sync-open: %v", single)
	}
	got = gpushareResumeArgs("/s/gpus", "/f", false, 0, 0, []int{7})
	want = []string{"--gpu-map", "/s/gpus", "--fabric-map", "/f", "resume", "7"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("resume args = %v, want %v", got, want)
	}
	if plain := gpushareResumeArgs("", "", false, 0, 0, []int{7}); !reflect.DeepEqual(plain, []string{"resume", "7"}) {
		t.Errorf("plain resume args = %v", plain)
	}
	got = gpushareResumeArgs("/s/gpus", "/f", true, 0, 0, []int{7, 8})
	want = []string{"--hold-gate", "--gpu-map", "/s/gpus", "--fabric-map", "/f", "resume", "7", "8"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("held resume args = %v, want %v", got, want)
	}
}

// fabricTestAgent serves the fabric routes over a temp checkpoint dir.
func fabricTestAgent(t *testing.T) (*Agent, *httptest.Server) {
	t.Helper()
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
	r := mux.NewRouter()
	r.HandleFunc("/v1/gpushare/fabric/{session}/{namespace}/{pod}", a.fabricStateHandler).Methods("GET")
	r.HandleFunc("/v1/gpushare/fabric/{session}/{namespace}/{pod}/verdict", a.fabricVerdictHandler).Methods("PUT")
	r.HandleFunc("/v1/gpushare/fabric/{session}/{namespace}/{pod}/in", a.fabricInHandler).Methods("PUT")
	r.HandleFunc("/v1/gpushare/fabric/{session}/{namespace}/{pod}/unlock", a.fabricUnlockHandler).Methods("PUT")
	r.HandleFunc("/v1/gpushare/fabric/{session}/{namespace}/{pod}/open", a.fabricOpenHandler).Methods("PUT")
	srv := httptest.NewServer(r)
	t.Cleanup(srv.Close)
	return a, srv
}

// simulateTool follows nvsnap-gpu-suspend's file protocol in dir: vote
// until "go", then write out and wait for in, as node_vote and
// fabric_exchange do. busyFirst makes its first vote "busy".
func simulateTool(dir, out string, busyFirst bool) (string, error) {
	write := func(name, s string) error {
		if err := os.WriteFile(filepath.Join(dir, name+".tmp"), []byte(s), 0o644); err != nil {
			return err
		}
		return os.Rename(filepath.Join(dir, name+".tmp"), filepath.Join(dir, name))
	}
	deadline := time.Now().Add(5 * time.Second)
	for attempt := 0; ; attempt++ {
		ok := "ok"
		if busyFirst && attempt == 0 {
			ok = "busy"
		}
		if err := write("q", fmt.Sprintf("%d %s\n", attempt, ok)); err != nil {
			return "", err
		}
		for {
			if time.Now().After(deadline) {
				return "", fmt.Errorf("no verdict for attempt %d", attempt)
			}
			var a int
			var v string
			if b, err := os.ReadFile(filepath.Join(dir, "d")); err == nil {
				if _, err := fmt.Sscanf(string(b), "%d %s", &a, &v); err == nil && a == attempt {
					break
				}
			}
			time.Sleep(5 * time.Millisecond)
		}
		b, _ := os.ReadFile(filepath.Join(dir, "d"))
		if strings.Contains(string(b), " go") {
			break
		}
	}
	if err := write("out", out); err != nil {
		return "", err
	}
	for {
		if b, err := os.ReadFile(filepath.Join(dir, "in")); err == nil {
			return string(b), nil
		}
		if time.Now().After(deadline) {
			return "", fmt.Errorf("no handle list")
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// Two nodes' agents, each serving one pod's session, driven over HTTP the
// way groupCheckpoint does, with each tool simulated on its directory.
func TestFabricSession_EndToEndOverHTTP(t *testing.T) {
	type node struct {
		a      *Agent
		srv    *httptest.Server
		dir    string
		closeF func()
	}
	session := newFabricSession()
	nodes := make([]node, 2)
	for i := range nodes {
		a, srv := fabricTestAgent(t)
		cdir, closeF, err := a.openFabricSession(session, "ns", fmt.Sprintf("worker-%d", i), fmt.Sprintf("uid-%d", i))
		if err != nil {
			t.Fatal(err)
		}
		if cdir.container != fabricContainerDir(session) {
			t.Fatalf("container dir = %q", cdir.container)
		}
		nodes[i] = node{a: a, srv: srv, dir: a.fabricHostDir(fmt.Sprintf("uid-%d", i), session), closeF: closeF}
	}

	members := make([]fabricMember, len(nodes))
	for i, n := range nodes {
		members[i] = &httpFabricMember{client: http.DefaultClient, base: n.srv.URL, session: session, ns: "ns", pod: fmt.Sprintf("worker-%d", i)}
	}
	ds, res, cancel := startDrive(members)
	defer cancel()

	ins := make([]string, len(nodes))
	errs := make([]error, len(nodes))
	var wg sync.WaitGroup
	for i, n := range nodes {
		wg.Add(1)
		go func(i int, dir string) {
			defer wg.Done()
			ins[i], errs[i] = simulateTool(dir, fmt.Sprintf("old%d new%d\n", i, i), i == 1)
			ds.set(i)
		}(i, n.dir)
	}
	wg.Wait()
	out := <-res
	for i := range nodes {
		if errs[i] != nil {
			t.Fatalf("tool %d: %v", i, errs[i])
		}
		if ins[i] != "old0 new0\nold1 new1\n" {
			t.Errorf("tool %d got in = %q", i, ins[i])
		}
	}
	if !out.Went || !out.Exchanged || out.Attempts != 2 || out.Handles != 2 {
		t.Errorf("outcome = %+v, want went after a retried vote and 2 handles exchanged", out)
	}

	// Closing a session removes its directory and its route.
	nodes[0].closeF()
	if _, err := os.Stat(nodes[0].dir); !os.IsNotExist(err) {
		t.Errorf("fabric dir survives close: %v", err)
	}
	if _, ok, err := members[0].State(context.Background()); ok || err != nil {
		t.Errorf("closed session still served: ok=%v err=%v", ok, err)
	}
}

func TestFabricHandlers_RejectBadInput(t *testing.T) {
	a, srv := fabricTestAgent(t)
	if _, _, err := a.openFabricSession("s1", "ns", "p", "uid"); err != nil {
		t.Fatal(err)
	}
	if _, _, err := a.openFabricSession("../x", "ns", "p", "uid"); err == nil {
		t.Error("openFabricSession accepted a path as a session")
	}
	if _, _, err := a.openFabricSession("s2", "ns", "p", ""); err == nil {
		t.Error("openFabricSession accepted an empty pod uid")
	}
	for _, q := range []string{"attempt=-1&verdict=go", "attempt=0&verdict=maybe", "verdict=go"} {
		req, _ := http.NewRequest(http.MethodPut, srv.URL+"/v1/gpushare/fabric/s1/ns/p/verdict?"+q, http.NoBody)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Errorf("verdict %q: status %d, want 400", q, resp.StatusCode)
		}
	}
	resp, err := http.Get(srv.URL + "/v1/gpushare/fabric/s1/ns/other")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Errorf("unregistered pod: status %d, want 404", resp.StatusCode)
	}
}

func TestGroupCheckpoint_RejectsUnsafeRequests(t *testing.T) {
	a := &Agent{}
	for name, req := range map[string]GroupCheckpointRequest{
		"one member":     {Members: []CheckpointRequest{{Namespace: "n", PodName: "a"}}, LeaveRunning: true},
		"no kube client": {Members: []CheckpointRequest{{Namespace: "n", PodName: "a"}, {Namespace: "n", PodName: "b"}}},
	} {
		if _, err := a.groupCheckpoint(context.Background(), req, quietFabricLog()); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestDriveFabric_UnlockOnceAllRestoredThenExchange(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	ds, res, cancel := startDriveOpts([]fabricMember{a, b}, fabricDriveOpts{Unlock: true})
	defer cancel()

	a.restored()
	a.out("ha\n") // a list before the unlock must wait for it
	time.Sleep(3 * fabricPollInterval)
	if u := a.unlocked(); len(u) != 0 {
		t.Fatalf("unlocked before every pod was restored: %v", u)
	}
	if _, in := a.sent(); len(in) != 0 {
		t.Fatalf("handle list delivered before the unlock: %v", in)
	}
	b.restored()
	eventually(t, "unlock", func() bool { return len(b.unlocked()) == 1 })
	for _, m := range []*fakeFabricMember{a, b} {
		if u := m.unlocked(); !reflect.DeepEqual(u, []string{"unlock"}) {
			t.Errorf("%s unlocks = %v, want [unlock]", m.name, u)
		}
		if v, _ := m.sent(); len(v) != 0 {
			t.Errorf("%s got a quiesce verdict in a restore: %v", m.name, v)
		}
	}
	b.out("hb\n")
	eventually(t, "exchange", func() bool { _, in := b.sent(); return len(in) == 1 })
	ds.set(0)
	ds.set(1)
	if out := <-res; !out.Unlocked || !out.Exchanged || out.Handles != 2 {
		t.Errorf("outcome = %+v, want unlocked, exchanged, 2 handles", out)
	}
}

func TestDriveFabric_AbortRestoreWhenAMemberFails(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	ds, res, cancel := startDriveOpts([]fabricMember{a, b}, fabricDriveOpts{Unlock: true})
	defer cancel()

	a.restored()
	ds.set(1) // b's CRIU restore failed
	eventually(t, "abort", func() bool { return len(a.unlocked()) == 1 })
	if u := a.unlocked(); u[0] != fabricVerdictAbort {
		t.Errorf("a got %v, want abort", u)
	}
	if u := b.unlocked(); len(u) != 0 {
		t.Errorf("failed member got %v", u)
	}
	ds.set(0)
	if out := <-res; out.Unlocked {
		t.Errorf("outcome = %+v: must not unlock without every member", out)
	}
}

// A target pod that got the address another pod had at capture is named for
// replacement; one that got its own address back is fine.
func TestPlanGroupRestore_AddressCollision(t *testing.T) {
	g := func(i int) *GPUShareGroupInfo { return &GPUShareGroupInfo{Session: "s1", Index: i, Size: 3} }
	_, err := planGroupRestore([]groupRestoreEntry{
		{Name: "ns/frontend", OldIP: "10.1.56.35", NewIP: "10.1.48.132", Group: g(0)},
		{Name: "ns/worker", OldIP: "10.1.48.132", NewIP: "10.1.160.209", Group: g(1)},
		{Name: "ns/etcd", OldIP: "10.1.83.107", NewIP: "10.1.83.107", Group: g(2)},
	})
	var ac *addressCollision
	if !errors.As(err, &ac) || strings.Join(ac.Pods, ",") != "ns/frontend" {
		t.Fatalf("err = %v; want a collision naming ns/frontend only", err)
	}
	if got, err := planGroupRestore([]groupRestoreEntry{
		{Name: "a", OldIP: "10.0.0.1", NewIP: "10.0.0.1", Group: g(0)},
		{Name: "b", OldIP: "10.0.0.2", NewIP: "10.0.0.3", Group: g(1)},
		{Name: "c", OldIP: "10.0.0.4", NewIP: "10.0.0.5", Group: g(2)},
	}); err != nil || got == "" {
		t.Errorf("own address back: %q, %v", got, err)
	}
	// Two pods that swapped addresses collide both ways.
	_, err = planGroupRestore([]groupRestoreEntry{
		{Name: "a", OldIP: "10.0.0.1", NewIP: "10.0.0.2", Group: g(0)},
		{Name: "b", OldIP: "10.0.0.2", NewIP: "10.0.0.1", Group: g(1)},
		{Name: "c", OldIP: "10.0.0.4", NewIP: "10.0.0.5", Group: g(2)},
	})
	if !errors.As(err, &ac) || strings.Join(ac.Pods, ",") != "a,b" {
		t.Errorf("swap: %v", err)
	}
}

func TestPlanGroupRestore(t *testing.T) {
	g := func(i int) *GPUShareGroupInfo { return &GPUShareGroupInfo{Session: "s1", Index: i, Size: 2} }
	got, err := planGroupRestore([]groupRestoreEntry{
		{Name: "b", OldIP: "10.0.0.2", NewIP: "10.1.0.20", Group: g(1)},
		{Name: "a", OldIP: "10.0.0.1", NewIP: "10.1.0.10", Group: g(0)},
	})
	if err != nil || got != "10.0.0.1=10.1.0.10,10.0.0.2=10.1.0.20" {
		t.Fatalf("plan = %q, %v; want both pods, in index order", got, err)
	}
	if got, err := planGroupRestore([]groupRestoreEntry{
		{Name: "a", OldIP: "fd00::1", NewIP: "fd00::a", Group: g(0)},
		{Name: "b", OldIP: "fd00::2", NewIP: "fd00::b", Group: g(1)},
	}); err != nil || got != "fd00::1=fd00::a,fd00::2=fd00::b" {
		t.Errorf("IPv6 plan = %q, %v", got, err)
	}
	for name, entries := range map[string][]groupRestoreEntry{
		"one member":     {{Name: "a", OldIP: "10.0.0.1", NewIP: "10.1.0.1", Group: g(0)}},
		"no group":       {{Name: "a", OldIP: "10.0.0.1", NewIP: "10.1.0.1"}, {Name: "b", OldIP: "10.0.0.2", NewIP: "10.1.0.2", Group: g(1)}},
		"mixed sessions": {{Name: "a", OldIP: "10.0.0.1", NewIP: "10.1.0.1", Group: g(0)}, {Name: "b", OldIP: "10.0.0.2", NewIP: "10.1.0.2", Group: &GPUShareGroupInfo{Session: "s2", Index: 1, Size: 2}}},
		"missing pod":    {{Name: "a", OldIP: "10.0.0.1", NewIP: "10.1.0.1", Group: &GPUShareGroupInfo{Session: "s1", Index: 0, Size: 3}}, {Name: "b", OldIP: "10.0.0.2", NewIP: "10.1.0.2", Group: &GPUShareGroupInfo{Session: "s1", Index: 1, Size: 3}}},
		"same index":     {{Name: "a", OldIP: "10.0.0.1", NewIP: "10.1.0.1", Group: g(0)}, {Name: "b", OldIP: "10.0.0.2", NewIP: "10.1.0.2", Group: g(0)}},
		"no old ip":      {{Name: "a", OldIP: "", NewIP: "10.1.0.1", Group: g(0)}, {Name: "b", OldIP: "10.0.0.2", NewIP: "10.1.0.2", Group: g(1)}},
		"same new ip":    {{Name: "a", OldIP: "10.0.0.1", NewIP: "10.1.0.1", Group: g(0)}, {Name: "b", OldIP: "10.0.0.2", NewIP: "10.1.0.1", Group: g(1)}},
		"mixed family":   {{Name: "a", OldIP: "10.0.0.1", NewIP: "fd00::1", Group: g(0)}, {Name: "b", OldIP: "10.0.0.2", NewIP: "10.1.0.2", Group: g(1)}},
	} {
		if got, err := planGroupRestore(entries); err == nil {
			t.Errorf("%s: accepted, map %q", name, got)
		}
	}
}

func TestNetUnlockArgs(t *testing.T) {
	t.Cleanup(toollog.Configure(t.TempDir(), "n0"))
	work, err := toollog.NewWork(context.Background(), "net-unlock")
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"-t", "42", "-n", "--", "/criu-bundle/criu", "net-unlock", "-D", "/var/lib/nvsnap/checkpoints/c1", "-W", work.Dir(), "-o", "net-unlock.log"}
	if got := netUnlockArgs(42, "/var/lib/nvsnap/checkpoints/c1", work); !reflect.DeepEqual(got, want) {
		t.Errorf("netUnlockArgs = %v, want %v (network namespace only; the agent's CRIU and images, its log in the tool log)", got, want)
	}
	if !criuSupportsNetMigration("  --inet-addr-map OLD=NEW\n  net-unlock  release a kept lock\n") {
		t.Error("probe misses a CRIU with both")
	}
	if criuSupportsNetMigration("  --image-io-mode direct\n") {
		t.Error("probe accepts a CRIU without them")
	}
}

// A restore member reports itself restored, waits, and gets the driver's
// unlock over HTTP; its session lives in the placeholder's work volume,
// where the tool sees it at the work path (the checkpoint is read-only).
func TestRestoreSession_UnlockOverHTTP(t *testing.T) {
	a, srv := fabricTestAgent(t)
	workDir := t.TempDir()
	work, err := openConfinedDir(workDir)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = work.Close() }()
	sess, err := a.openRestoreSession(restoreV2Group{Session: "s1", Namespace: "ns", Pod: "p0"}, work, true)
	if err != nil {
		t.Fatal(err)
	}
	hostDir := filepath.Join(workDir, ".fabric-s1")
	if fi, err := os.Stat(hostDir); err != nil || !fi.IsDir() || sess.containerDir != "/nvsnap-restore-work/.fabric-s1" {
		t.Fatalf("session dir %s (%v), container dir %q", hostDir, err, sess.containerDir)
	}
	if _, err := a.openRestoreSession(restoreV2Group{Session: "../x", Namespace: "ns", Pod: "p1"}, work, true); err == nil {
		t.Error("a path accepted as a session")
	}
	verdict := make(chan string, 1)
	go func() {
		v, err := sess.awaitUnlock(context.Background(), nil, quietFabricLog())
		if err != nil {
			v = "error: " + err.Error()
		}
		verdict <- v
	}()
	m := &httpFabricMember{client: http.DefaultClient, base: srv.URL, session: "s1", ns: "ns", pod: "p0"}
	eventually(t, "restored", func() bool { st, ok, _ := m.State(context.Background()); return ok && st.Restored })
	if err := m.Unlock(context.Background(), "unlock"); err != nil {
		t.Fatal(err)
	}
	if v := <-verdict; v != "unlock" {
		t.Errorf("verdict = %q", v)
	}
	sess.close()
	if _, err := os.Stat(hostDir); !os.IsNotExist(err) {
		t.Errorf("session dir survives close: %v", err)
	}
}

// flakyFabricMember loses the first delivery of each message kind.
type flakyFabricMember struct {
	*fakeFabricMember
	failed map[string]bool
}

func (f *flakyFabricMember) once(kind string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.failed[kind] {
		return nil
	}
	f.failed[kind] = true
	return fmt.Errorf("%s: connection reset", kind)
}

func (f *flakyFabricMember) Verdict(ctx context.Context, attempt int, verdict string) error {
	if err := f.once("verdict"); err != nil {
		return err
	}
	return f.fakeFabricMember.Verdict(ctx, attempt, verdict)
}

func (f *flakyFabricMember) PutIn(ctx context.Context, data []byte) error {
	if err := f.once("in"); err != nil {
		return err
	}
	return f.fakeFabricMember.PutIn(ctx, data)
}

func (f *flakyFabricMember) Unlock(ctx context.Context, verdict string) error {
	if err := f.once("unlock"); err != nil {
		return err
	}
	return f.fakeFabricMember.Unlock(ctx, verdict)
}

// A message lost on the way to one member is sent again until it arrives,
// and its phase completes only then: the member would otherwise wait for
// it until its timeout.
func TestDriveFabric_RetriesLostDeliveries(t *testing.T) {
	t.Run("vote and exchange", func(t *testing.T) {
		a := &fakeFabricMember{name: "a"}
		b := &flakyFabricMember{fakeFabricMember: &fakeFabricMember{name: "b"}, failed: map[string]bool{}}
		ds, res, cancel := startDrive([]fabricMember{a, b})
		defer cancel()
		a.vote(0, true)
		b.vote(0, true)
		eventually(t, "go reaches b", func() bool { v, _ := b.sent(); return len(v) == 1 })
		if v, _ := a.sent(); len(v) != 1 {
			t.Errorf("a must get the go once, got %v", v)
		}
		a.out("ha\n")
		b.out("hb\n")
		eventually(t, "handle list reaches b", func() bool { _, in := b.sent(); return len(in) == 1 })
		ds.set(0)
		ds.set(1)
		if out := <-res; !out.Went || !out.Exchanged || out.Attempts != 1 {
			t.Errorf("outcome = %+v, want went and exchanged after the retries", out)
		}
	})
	t.Run("unlock", func(t *testing.T) {
		a := &fakeFabricMember{name: "a"}
		b := &flakyFabricMember{fakeFabricMember: &fakeFabricMember{name: "b"}, failed: map[string]bool{}}
		ds, res, cancel := startDriveOpts([]fabricMember{a, b}, fabricDriveOpts{Unlock: true})
		defer cancel()
		a.restored()
		b.restored()
		eventually(t, "unlock reaches b", func() bool { return len(b.unlocked()) == 1 })
		if u := a.unlocked(); len(u) != 1 {
			t.Errorf("a must get the unlock once, got %v", u)
		}
		ds.set(0)
		ds.set(1)
		if out := <-res; !out.Unlocked {
			t.Errorf("outcome = %+v, want unlocked after the retry", out)
		}
	})
}

// blockedFabricMember refuses verdicts while block is set, as an agent
// that cannot be reached for a moment.
type blockedFabricMember struct {
	*fakeFabricMember
	block atomic.Bool
}

func (b *blockedFabricMember) Verdict(ctx context.Context, attempt int, verdict string) error {
	if b.block.Load() {
		return errors.New("unreachable")
	}
	return b.fakeFabricMember.Verdict(ctx, attempt, verdict)
}

// A "go" that reached one member is not overtaken by an "abort" when a
// member ends while the go is still on its way to another: a member that
// got "go" releases, so every member must get it.
func TestDriveFabric_GoInFlightIsNotOvertakenByAbort(t *testing.T) {
	a, c := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "c"}
	b := &blockedFabricMember{fakeFabricMember: &fakeFabricMember{name: "b"}}
	b.block.Store(true)
	ds, res, cancel := startDrive([]fabricMember{a, b, c})
	defer cancel()
	a.vote(0, true)
	b.vote(0, true)
	c.vote(0, true)
	eventually(t, "go reaches a", func() bool { v, _ := a.sent(); return len(v) == 1 })
	ds.set(2) // c ends before b has the go
	time.Sleep(3 * fabricPollInterval)
	b.block.Store(false)
	eventually(t, "a verdict reaches b", func() bool { v, _ := b.sent(); return len(v) == 1 })
	if v, _ := b.sent(); !reflect.DeepEqual(v, []string{"0 go"}) {
		t.Errorf("b verdicts = %v, want the go a already has", v)
	}
	if v, _ := a.sent(); !reflect.DeepEqual(v, []string{"0 go"}) {
		t.Errorf("a verdicts = %v, want one go", v)
	}
	ds.set(0)
	ds.set(1)
	if out := <-res; !out.Went {
		t.Errorf("outcome = %+v, want went", out)
	}
}

// A "retry" that reached some members is finished before an abort: the
// others get the same "retry" for that attempt, never "abort", and the
// abort answers the next attempt.
func TestDriveFabric_RetryInFlightIsNotOvertakenByAbort(t *testing.T) {
	a, c := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "c"}
	b := &blockedFabricMember{fakeFabricMember: &fakeFabricMember{name: "b"}}
	b.block.Store(true)
	ds, res, cancel := startDrive([]fabricMember{a, b, c})
	defer cancel()
	a.vote(0, true)
	b.vote(0, false)
	c.vote(0, true)
	eventually(t, "retry reaches a", func() bool { v, _ := a.sent(); return len(v) == 1 })
	ds.set(2) // c ends before b has the retry: later votes are aborted
	time.Sleep(3 * fabricPollInterval)
	b.block.Store(false)
	eventually(t, "a verdict reaches b", func() bool { v, _ := b.sent(); return len(v) == 1 })
	if v, _ := b.sent(); !reflect.DeepEqual(v, []string{"0 retry"}) {
		t.Errorf("b verdicts = %v, want the retry a already has", v)
	}
	a.vote(1, true)
	b.vote(1, true)
	eventually(t, "abort", func() bool {
		va, _ := a.sent()
		vb, _ := b.sent()
		return len(va) == 2 && len(vb) == 2
	})
	for _, m := range []*fakeFabricMember{a, b.fakeFabricMember} {
		if v, _ := m.sent(); !reflect.DeepEqual(v, []string{"0 retry", "1 abort"}) {
			t.Errorf("%s verdicts = %v, want [0 retry, 1 abort]", m.name, v)
		}
	}
	ds.set(0)
	ds.set(1)
	if out := <-res; out.Went {
		t.Errorf("outcome = %+v, want not went", out)
	}
}

// A vote that keeps finding a node busy is aborted at the deadline, for
// every member at its next vote, so all roll back at the same attempt
// instead of retrying for as long as their tools would.
func TestDriveFabric_VoteDeadlineAbortsEveryMember(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	ds, res, cancel := startDriveOpts([]fabricMember{a, b}, fabricDriveOpts{Vote: true, VoteDeadline: 300 * time.Millisecond})
	defer cancel()

	a.vote(0, true)
	b.vote(0, false)
	eventually(t, "retry", func() bool { v, _ := b.sent(); return len(v) == 1 })
	time.Sleep(400 * time.Millisecond)
	a.vote(1, true)
	b.vote(1, false)
	eventually(t, "abort", func() bool {
		va, _ := a.sent()
		vb, _ := b.sent()
		return len(va) == 2 && len(vb) == 2
	})
	for _, m := range []*fakeFabricMember{a, b} {
		if v, _ := m.sent(); !reflect.DeepEqual(v, []string{"0 retry", "1 abort"}) {
			t.Errorf("%s verdicts = %v, want [0 retry, 1 abort]", m.name, v)
		}
	}
	ds.set(0)
	ds.set(1)
	if out := <-res; out.Went {
		t.Errorf("outcome %+v: went after the deadline", out)
	}
}

// Before the deadline a busy vote is retried as before.
func TestDriveFabric_VoteDeadlineLeavesATimelyVote(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	ds, res, cancel := startDriveOpts([]fabricMember{a, b}, fabricDriveOpts{Vote: true, VoteDeadline: time.Minute})
	defer cancel()
	a.vote(0, true)
	b.vote(0, false)
	eventually(t, "retry", func() bool { v, _ := b.sent(); return len(v) == 1 })
	a.vote(1, true)
	b.vote(1, true)
	eventually(t, "go", func() bool { v, _ := b.sent(); return len(v) == 2 })
	ds.set(0)
	ds.set(1)
	if out := <-res; !out.Went || out.Attempts != 2 {
		t.Errorf("outcome %+v, want went at attempt 2", out)
	}
}

// A go that reached one member is delivered to the others even when the
// deadline passes before they have it: an abort to them while the first
// suspends would split the capture.
func TestDriveFabric_GoIsNeverReplacedByAbort(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	b.failVerdicts = 3 // ~3 polls (600 ms), past the 300 ms deadline
	ds, res, cancel := startDriveOpts([]fabricMember{a, b}, fabricDriveOpts{Vote: true, VoteDeadline: 300 * time.Millisecond})
	defer cancel()
	a.vote(0, true)
	b.vote(0, true)
	eventually(t, "go to b", func() bool { v, _ := b.sent(); return len(v) == 1 })
	for _, m := range []*fakeFabricMember{a, b} {
		if v, _ := m.sent(); !slices.Contains(v, "0 go") || slices.Contains(v, "0 abort") {
			t.Errorf("%s verdicts = %v, want go and no abort", m.name, v)
		}
	}
	ds.set(0)
	ds.set(1)
	if out := <-res; !out.Went {
		t.Errorf("outcome %+v, want went", out)
	}
}

// A member that never answers delays a poll by one request timeout, so the
// deadline still aborts the others.
func TestDriveFabric_StalledMemberDoesNotHoldTheAbort(t *testing.T) {
	saved := fabricMemberTimeout
	fabricMemberTimeout = 100 * time.Millisecond
	t.Cleanup(func() { fabricMemberTimeout = saved })
	a, b, c := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}, &fakeFabricMember{name: "c"}
	ds, res, cancel := startDriveOpts([]fabricMember{a, b, c}, fabricDriveOpts{Vote: true, VoteDeadline: 300 * time.Millisecond})
	defer cancel()
	a.vote(0, true)
	b.vote(0, true)
	c.mu.Lock()
	c.stall = true
	c.mu.Unlock()
	eventually(t, "abort to a and b", func() bool {
		va, _ := a.sent()
		vb, _ := b.sent()
		return slices.Contains(va, "0 abort") && slices.Contains(vb, "0 abort")
	})
	ds.set(0)
	ds.set(1)
	ds.set(2)
	if out := <-res; out.Went {
		t.Errorf("outcome %+v: went with a stalled member", out)
	}
}

// openDrive drives the open phase of an in-place group resume.
func openDrive(members []fabricMember, deadline time.Duration) (*doneSet, chan fabricOutcome, context.CancelFunc) {
	return startDriveOpts(members, fabricDriveOpts{Open: true, OpenDeadline: deadline, NoExchange: true})
}

// No member's launches go through until every member that holds them has
// resumed; then each gets "open" for its own token, once.
func TestDriveFabric_OpenOnceEveryMemberResumed(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	a.holds()
	b.holds()
	ds, res, cancel := openDrive([]fabricMember{a, b}, time.Minute)
	defer cancel()
	a.resumed("11-0")
	time.Sleep(5 * fabricPollInterval)
	if o := a.opened(); len(o) != 0 {
		t.Fatalf("a got %v before b resumed: its launches would run into memory b has not bound", o)
	}
	b.resumed("22-0")
	eventually(t, "open reaches both", func() bool { return len(a.opened()) == 1 && len(b.opened()) == 1 })
	time.Sleep(3 * fabricPollInterval)
	if !reflect.DeepEqual(a.opened(), []string{"11-0 open"}) || !reflect.DeepEqual(b.opened(), []string{"22-0 open"}) {
		t.Errorf("a=%v b=%v; want each its own token, once", a.opened(), b.opened())
	}
	ds.set(0)
	ds.set(1)
	if out := <-res; !out.Opened || !out.OpenAborted.IsZero() {
		t.Errorf("outcome = %+v, want opened", out)
	}
}

// A member that does not report resumed by the deadline (counted from the
// first marker) ends the wait: the others get "abort", which their tools
// answer by opening anyway, and the outcome names it.
func TestDriveFabric_OpenAbortsAtTheDeadline(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	a.holds()
	b.holds()
	const deadline = 600 * time.Millisecond
	ds, res, cancel := openDrive([]fabricMember{a, b}, deadline)
	defer cancel()
	time.Sleep(deadline + 2*fabricPollInterval) // the deadline runs from the first marker, not the start
	t0 := time.Now()
	a.resumed("11-0")
	eventually(t, "abort reaches a", func() bool { return len(a.opened()) == 1 })
	if took := time.Since(t0); took < deadline {
		t.Errorf("aborted %s after the first marker, before the %s deadline", took, deadline)
	}
	if o := a.opened(); !reflect.DeepEqual(o, []string{"11-0 abort"}) {
		t.Errorf("a got %v, want an abort for its token", o)
	}
	// b reports late: it gets the abort too, for its own token.
	b.resumed("22-0")
	eventually(t, "abort reaches b", func() bool { return len(b.opened()) == 1 })
	if o := b.opened(); !reflect.DeepEqual(o, []string{"22-0 abort"}) {
		t.Errorf("b got %v", o)
	}
	ds.set(0)
	ds.set(1)
	out := <-res
	if out.Opened || !strings.HasSuffix(out.OpenAborted.String(), ": b") {
		t.Errorf("outcome = %+v, want aborted naming b", out)
	}
}

// A member that holds its launches and ends without reporting resumed (its
// resume failed) aborts the wait at once.
func TestDriveFabric_OpenAbortsWhenAMemberEndsWithoutResuming(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	a.holds()
	b.holds()
	ds, res, cancel := openDrive([]fabricMember{a, b}, time.Minute)
	defer cancel()
	time.Sleep(3 * fabricPollInterval) // the driver sees b hold
	ds.set(1)
	a.resumed("11-0")
	eventually(t, "abort reaches a", func() bool { return len(a.opened()) == 1 })
	if o := a.opened(); !reflect.DeepEqual(o, []string{"11-0 abort"}) {
		t.Errorf("a got %v", o)
	}
	ds.set(0)
	if out := <-res; out.Opened || !strings.HasSuffix(out.OpenAborted.String(), "ended before reporting resumed: b") {
		t.Errorf("outcome = %+v, want aborted naming b", out)
	}
}

// Both members omit HoldsOpen. A's token starts the deadline and b's
// missing token must still prevent an open.
func TestDriveFabric_OpenWaitsWithoutHoldReports(t *testing.T) {
	a := &fakeFabricMember{name: "a", reg: true, st: fabricState{Resumed: "11-0"}}
	b := &fakeFabricMember{name: "b", reg: true}
	ds, res, cancel := openDrive([]fabricMember{a, b}, 2*fabricPollInterval)
	defer cancel()
	eventually(t, "abort reaches a", func() bool { return len(a.opened()) == 1 })
	if o := a.opened(); !reflect.DeepEqual(o, []string{"11-0 abort"}) {
		t.Errorf("a got %v, want abort", o)
	}
	ds.set(1)
	ds.set(0)
	if out := <-res; out.Opened || !strings.HasSuffix(out.OpenAborted.String(), ": b") {
		t.Errorf("outcome = %+v, want aborted naming b", out)
	}
	if o := b.opened(); len(o) != 0 {
		t.Errorf("b got %v without a token", o)
	}
}

// openBlockedMember refuses open verdicts while block is set.
type openBlockedMember struct {
	*fakeFabricMember
	block atomic.Bool
}

func (b *openBlockedMember) Open(ctx context.Context, token, verdict string) error {
	if b.block.Load() {
		return errors.New("unreachable")
	}
	return b.fakeFabricMember.Open(ctx, token, verdict)
}

// An "open" that reached one member is not overtaken by an "abort" when
// that member ends while the open is still on its way to another.
func TestDriveFabric_OpenInFlightIsNotOvertakenByAbort(t *testing.T) {
	a := &fakeFabricMember{name: "a"}
	b := &openBlockedMember{fakeFabricMember: &fakeFabricMember{name: "b"}}
	b.block.Store(true)
	ds, res, cancel := openDrive([]fabricMember{a, b}, 400*time.Millisecond)
	defer cancel()
	a.resumed("11-0")
	b.resumed("22-0")
	eventually(t, "open reaches a", func() bool { return len(a.opened()) == 1 })
	ds.set(0) // a opened and its capture returned
	time.Sleep(600 * time.Millisecond)
	b.block.Store(false)
	eventually(t, "a verdict reaches b", func() bool { return len(b.opened()) == 1 })
	if o := b.opened(); !reflect.DeepEqual(o, []string{"22-0 open"}) {
		t.Errorf("b got %v, want the open a got", o)
	}
	ds.set(1)
	if out := <-res; !out.Opened || !out.OpenAborted.IsZero() {
		t.Errorf("outcome = %+v", out)
	}
}

// The member side over HTTP: the state carries the holds flag and the
// resumed token, and the open verdict lands in DIR/o for the tool.
func TestFabricSession_OpenOverHTTP(t *testing.T) {
	a, srv := fabricTestAgent(t)
	s, closeF, err := a.openFabricSession("s1", "ns", "p", "uid")
	if err != nil {
		t.Fatal(err)
	}
	defer closeF()
	m := &httpFabricMember{client: http.DefaultClient, base: srv.URL, session: "s1", ns: "ns", pod: "p"}
	st, ok, err := m.State(context.Background())
	if err != nil || !ok || st.HoldsOpen || st.Resumed != "" {
		t.Fatalf("fresh session: %+v ok=%v err=%v", st, ok, err)
	}
	s.holdsOpen.Store(true)
	dir := a.fabricHostDir("uid", "s1")
	if err = os.WriteFile(filepath.Join(dir, "resumed"), []byte("1234-0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if st, ok, err = m.State(context.Background()); err != nil || !ok || !st.HoldsOpen || st.Resumed != "1234-0" {
		t.Fatalf("after resume: %+v ok=%v err=%v", st, ok, err)
	}
	if err := m.Open(context.Background(), "1234-0", "open"); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(filepath.Join(dir, "o")); err != nil || string(b) != "1234-0 open\n" {
		t.Errorf("DIR/o = %q, %v", b, err)
	}
	for _, q := range []string{"token=1234-0&verdict=maybe", "token=../x&verdict=open", "verdict=open", "token=1234-0"} {
		req, _ := http.NewRequestWithContext(t.Context(), http.MethodPut, srv.URL+"/v1/gpushare/fabric/s1/ns/p/open?"+q, http.NoBody)
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Errorf("open %q: status %d, want 400", q, resp.StatusCode)
		}
	}
	// A marker the workload garbled is not a report: the member has not
	// resumed, and the rest of its state is still served. It is logged
	// once for the session, however often the driver reads the state.
	hook := &markerWarnings{}
	old := logrus.StandardLogger().ReplaceHooks(make(logrus.LevelHooks))
	defer logrus.StandardLogger().ReplaceHooks(old)
	logrus.AddHook(hook)
	// The marker is the workload's text: none of it is logged.
	if err := os.WriteFile(filepath.Join(dir, "resumed"), []byte("patient reports QzMarkerText chest pain\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	for range 3 {
		if st, ok, err := m.State(context.Background()); err != nil || !ok || st.Resumed != "" || !st.HoldsOpen {
			t.Errorf("garbled marker: %+v ok=%v err=%v; want the state, not resumed", st, ok, err)
		}
	}
	if got := hook.sessions(); len(got) != 1 || !strings.HasSuffix(got[0], "s1") {
		t.Errorf("malformed marker logged for sessions %q; want once, naming the session", got)
	}
	if hook.logged("QzMarkerText") || hook.logged("patient") {
		t.Error("the malformed-marker warning logs the workload's text")
	}
}

// markerWarnings records the session of each malformed-marker warning.
type markerWarnings struct {
	mu   sync.Mutex
	seen []string
	text []string // each warning's message and fields
}

// logged is whether any warning's message or fields hold x.
func (h *markerWarnings) logged(x string) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return slices.ContainsFunc(h.text, func(t string) bool { return strings.Contains(t, x) })
}

func (h *markerWarnings) Levels() []logrus.Level { return []logrus.Level{logrus.WarnLevel} }

func (h *markerWarnings) Fire(e *logrus.Entry) error {
	if strings.Contains(e.Message, "malformed resumed marker") {
		h.mu.Lock()
		h.seen = append(h.seen, fmt.Sprint(e.Data["session"]))
		h.text = append(h.text, fmt.Sprint(e.Message, e.Data))
		h.mu.Unlock()
	}
	return nil
}

func (h *markerWarnings) sessions() []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	return slices.Clone(h.seen)
}

// A late resume cannot turn an abort still on its way to another member
// into an open.
func TestDriveFabric_AbortInFlightIsNotOvertakenByOpen(t *testing.T) {
	a, c := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "c"}
	b := &openBlockedMember{fakeFabricMember: &fakeFabricMember{name: "b"}}
	b.block.Store(true)
	ds, res, cancel := openDrive([]fabricMember{a, b, c}, 300*time.Millisecond)
	defer cancel()
	a.resumed("11-0")
	b.resumed("22-0")
	eventually(t, "abort reaches a", func() bool { return len(a.opened()) == 1 })
	c.resumed("33-0")
	eventually(t, "abort reaches c", func() bool { return len(c.opened()) == 1 })
	b.block.Store(false)
	eventually(t, "a verdict reaches b", func() bool { return len(b.opened()) == 1 })
	for m, want := range map[*fakeFabricMember]string{a: "11-0 abort", b.fakeFabricMember: "22-0 abort", c: "33-0 abort"} {
		if o := m.opened(); !reflect.DeepEqual(o, []string{want}) {
			t.Errorf("%s got %v, want %s", m.name, o, want)
		}
	}
	ds.set(0)
	ds.set(1)
	ds.set(2)
	if out := <-res; out.Opened || !strings.HasSuffix(out.OpenAborted.String(), ": c") {
		t.Errorf("outcome = %+v, want aborted naming c", out)
	}
}

// The session's GPU member count lands in DIR/members (a number and a
// newline), where the tool's memory guard reads it; a driver that does not
// send it writes nothing, and the guard only reports, as before.
func TestWriteFabricMembers(t *testing.T) {
	a, _ := fabricTestAgent(t)
	s, closeFn, err := a.openFabricSession("s1", "ns", "p", "uid")
	if err != nil {
		t.Fatal(err)
	}
	defer closeFn()
	if err := writeFabricMembers(s, 0); err != nil || s.exists(fabricMembersFile) {
		t.Fatalf("no count: err=%v, file written=%v", err, s.exists(fabricMembersFile))
	}
	for _, n := range []int{1, 3} {
		if err := writeFabricMembers(s, n); err != nil {
			t.Fatal(err)
		}
		got, err := s.read(fabricMembersFile, fabricSmallLimit)
		if err != nil || string(got) != fmt.Sprintf("%d\n", n) {
			t.Errorf("members = %q (%v), want %q", got, err, fmt.Sprintf("%d\n", n))
		}
	}
}

// A restored tree that exits during the hold ends the wait then, with the
// exit; a verdict already there wins, for openRestoredOnUnlock to report
// the exit beside it.
func TestRestoreSession_WatchDuringTheHold(t *testing.T) {
	for _, c := range []struct {
		name, verdict, want string
		wantErr             bool
	}{
		{"exit, no verdict", "", "", true},
		{"exit after an abort", "abort", "abort", false},
		{"exit after the unlock", "unlock", "unlock", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			a, _ := fabricTestAgent(t)
			work, err := openConfinedDir(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = work.Close() }()
			sess, err := a.openRestoreSession(restoreV2Group{Session: "s1", Namespace: "ns", Pod: "p0"}, work, true)
			if err != nil {
				t.Fatal(err)
			}
			defer sess.close()
			calls := 0
			watch := func() error {
				calls++
				if calls < 3 {
					return nil
				}
				if c.verdict != "" {
					if err := sess.dir.write("u", []byte(c.verdict+"\n")); err != nil {
						t.Fatal(err)
					}
				}
				return errors.New("criu-v2: the restored tree exited after resume")
			}
			t0 := time.Now()
			v, err := sess.awaitUnlock(t.Context(), watch, quietFabricLog())
			if (err != nil) != c.wantErr || v != c.want {
				t.Fatalf("verdict %q err %v, want %q err %v", v, err, c.want, c.wantErr)
			}
			if err != nil && !strings.Contains(err.Error(), "exited after resume") {
				t.Errorf("err %v, want the exit", err)
			}
			if d := time.Since(t0); d > 5*time.Second {
				t.Errorf("the wait took %s after the exit", d)
			}
		})
	}
}

// A successful move leaves the sources stopped. The first member to
// finish has no resumed marker and must not cause an abort.
func TestDriveFabric_MoveNeedsNoVerdictWithoutResume(t *testing.T) {
	a, b := &fakeFabricMember{name: "a"}, &fakeFabricMember{name: "b"}
	a.holds()
	b.holds()
	ds, res, cancel := openDrive([]fabricMember{a, b}, time.Minute)
	defer cancel()
	time.Sleep(3 * fabricPollInterval)
	ds.set(1)
	time.Sleep(3 * fabricPollInterval)
	ds.set(0)
	if out := <-res; out.Opened || !out.OpenAborted.IsZero() {
		t.Fatalf("unexpected open verdict %+v", out)
	}
}
