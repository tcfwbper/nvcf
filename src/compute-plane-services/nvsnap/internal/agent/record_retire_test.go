// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/criu/mountinfo"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

func recordKeys(t *testing.T, a *Agent) []string {
	t.Helper()
	l, err := a.kubeClient.CoreV1().ConfigMaps("nvsnap-system").List(context.Background(), metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	out := make([]string, 0, len(l.Items))
	for i := range l.Items {
		out = append(out, l.Items[i].Name[len(criuGroupConfigMapPrefix):])
	}
	sort.Strings(out)
	return out
}

func listRecords(t *testing.T, a *Agent) []corev1.ConfigMap {
	t.Helper()
	l, err := a.kubeClient.CoreV1().ConfigMaps("nvsnap-system").List(context.Background(), metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	return l.Items
}

// A record in a final state unused for a week is retired; one restored
// within the week, one still capturing or being verified, and an alias are
// kept. The Kimi capture of an old configuration that held 560 GiB per node
// for days, and the abandoned record that had used its attempts and kept
// its configuration cold, are both retired.
func TestRetireIdleRecords(t *testing.T) {
	now := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
	ago := func(d time.Duration) string { return now.Add(-d).Format(time.RFC3339) }
	week := idleRecordAge
	kc := fake.NewSimpleClientset(
		diskTestRecord("old-complete", map[string]string{"state": criuGroupStateComplete, "startedAt": ago(30 * 24 * time.Hour), "verifiedAt": ago(30 * 24 * time.Hour)}),
		diskTestRecord("restored-lately", map[string]string{"state": criuGroupStateComplete, "startedAt": ago(30 * 24 * time.Hour),
			groupRestoresKey: ago(20*24*time.Hour) + "=100.0=u1 " + ago(24*time.Hour) + "=90.5=u2"}),
		diskTestRecord("old-failed", map[string]string{"state": criuGroupStateFailed, "startedAt": ago(week + time.Hour), "captures": "3"}),
		diskTestRecord("old-abandoned", map[string]string{"state": criuGroupStateAbandoned, "sourceNamespace": "gone", "captures": "3",
			"startedAt": ago(9 * 24 * time.Hour), groupAbandonedKey: ago(8 * 24 * time.Hour)}),
		diskTestRecord("old-verifying", map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "live", "startedAt": ago(30 * 24 * time.Hour)}),
		diskTestRecord("old-capturing", map[string]string{"state": criuGroupStateCapturing, "startedAt": ago(30 * 24 * time.Hour)}),
		diskTestRecord("old-alias", map[string]string{"state": criuGroupStateAlias, "alias": "restored-lately"}),
		diskTestRecord("young-failed", map[string]string{"state": criuGroupStateRestoreFailed, "startedAt": ago(week - time.Hour)}),
	)
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: t.TempDir()}}
	a.retireIdleRecords(context.Background(), listRecords(t, a), now)
	got := recordKeys(t, a)
	want := []string{"old-alias", "old-capturing", "old-verifying", "restored-lately", "young-failed"}
	if len(got) != len(want) {
		t.Fatalf("kept %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("kept %v, want %v", got, want)
		}
	}
}

// A record that changed since it was read (a restore wrote its history)
// is not deleted: the delete names its resourceVersion.
func TestRetireRecordKeepsARecordUsedSinceItWasRead(t *testing.T) {
	now := time.Now()
	old := now.Add(-30 * 24 * time.Hour).Format(time.RFC3339)
	kc := fake.NewSimpleClientset(diskTestRecord("k", map[string]string{"state": criuGroupStateComplete, "startedAt": old}))
	var sawPrecondition bool
	kc.PrependReactor("delete", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		d := act.(k8stesting.DeleteActionImpl)
		sawPrecondition = d.DeleteOptions.Preconditions != nil && d.DeleteOptions.Preconditions.ResourceVersion != nil
		return true, nil, apierrors.NewConflict(schema.GroupResource{Resource: "configmaps"}, d.Name, nil)
	})
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: t.TempDir()}}
	a.retireIdleRecords(context.Background(), listRecords(t, a), now)
	if !sawPrecondition {
		t.Fatal("the delete named no resourceVersion: a record restored since it was read could be deleted")
	}
}

// fillCheckpoint writes n bytes into checkpoint id's directory.
func fillCheckpoint(t *testing.T, dir, id string, created time.Time, n int) {
	t.Helper()
	writeCheckpoint(t, dir, id, created, true)
	if err := os.WriteFile(filepath.Join(dir, id, "pages-1.img"), make([]byte, n), 0o644); err != nil {
		t.Fatal(err)
	}
	// Written out, so the blocks are allocated.
	f, err := os.OpenFile(filepath.Join(dir, id, "pages-1.img"), os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	b := make([]byte, n)
	for i := range b {
		b[i] = 1
	}
	if _, err := f.WriteAt(b, 0); err != nil {
		t.Fatal(err)
	}
	_ = f.Sync()
	_ = f.Close()
}

// A node whose capture preflight came up short retires the complete
// records with checkpoints on it, least recently used first, until their
// checkpoints here cover the shortfall; the reaper then removes those
// checkpoints in the same sweep. A record used within the hour, one a pod
// here restores from, one in another state, and one with nothing on this
// node are kept.
func TestRetireForDiskLeastRecentlyUsedFirst(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	ago := func(d time.Duration) string { return now.Add(-d).Format(time.RFC3339) }
	created := now.Add(-48 * time.Hour)
	for _, id := range []string{"ck-oldest", "ck-older", "ck-old", "ck-recent", "ck-held", "ck-failed"} {
		fillCheckpoint(t, dir, id, created, 1<<20)
	}
	complete := func(ck string, last time.Duration) map[string]string {
		return map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": ck, "startedAt": ago(last)}
	}
	kc := fake.NewSimpleClientset(
		diskTestRecord("oldest", complete("ck-oldest", 72*time.Hour)),
		diskTestRecord("older", complete("ck-older", 48*time.Hour)),
		diskTestRecord("old", complete("ck-old", 24*time.Hour)),
		diskTestRecord("recent", complete("ck-recent", 10*time.Minute)),
		diskTestRecord("held", complete("ck-held", 96*time.Hour)),
		diskTestRecord("elsewhere", complete("ck-not-on-this-node", 100*time.Hour)),
		diskTestRecord("failed", map[string]string{"state": criuGroupStateFailed, "checkpoint.0": "ck-failed", "startedAt": ago(100 * time.Hour)}),
	)
	h := &diskHost{avail: uint64(3 * tib), total: uint64(4 * tib)} // not low: only the noted shortfall counts
	h.install(t)
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: dir, CaptureDiskKeepPercent: 20}}
	// Short by a little more than one checkpoint beyond what the reaper
	// removes anyway (the failed record's, which no usable record names):
	// two are retired.
	//nolint:gosec // test filesystem sizes fit int64
	a.noteDiskWanted(int64(h.avail)+dirBytes(filepath.Join(dir, "ck-failed"))+dirBytes(filepath.Join(dir, "ck-oldest"))+1, now)
	pods := []corev1.Pod{{ObjectMeta: metav1.ObjectMeta{Name: "restoring", Annotations: map[string]string{webhook.CRIURestoreAnnotation: "ck-held"}}}}
	a.reapCheckpoints(context.Background(), pods, now)

	got := recordKeys(t, a)
	want := []string{"elsewhere", "failed", "held", "old", "recent"}
	if len(got) != len(want) {
		t.Fatalf("kept records %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("kept records %v, want %v", got, want)
		}
	}
	for id, kept := range map[string]bool{"ck-oldest": false, "ck-older": false, "ck-old": true, "ck-recent": true, "ck-held": true} {
		if exists(dir, id) != kept {
			t.Errorf("checkpoint %s kept=%v, want %v", id, exists(dir, id), kept)
		}
	}
}

// A record whose age nothing tells (no times, no creation time) is never
// taken as idle.
func TestRetireIdleRecordsKeepsARecordOfUnknownAge(t *testing.T) {
	kc := fake.NewSimpleClientset(diskTestRecord("k", map[string]string{"state": criuGroupStateComplete}))
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: t.TempDir()}}
	a.retireIdleRecords(context.Background(), listRecords(t, a), time.Now())
	if got := recordKeys(t, a); len(got) != 1 {
		t.Fatalf("a record of unknown age was retired: kept %v", got)
	}
}

// Only a shortfall a capture preflight noted, within the hour, retires
// records for disk.
func TestRetireForDiskOnlyWhenShort(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	fillCheckpoint(t, dir, "ck", now.Add(-48*time.Hour), 1<<20)
	kc := fake.NewSimpleClientset(diskTestRecord("k", map[string]string{"state": criuGroupStateComplete, "checkpoint.0": "ck",
		"startedAt": now.Add(-72 * time.Hour).Format(time.RFC3339)}))
	h := &diskHost{avail: uint64(3 * tib), total: uint64(4 * tib)}
	h.install(t)
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: dir, CaptureDiskKeepPercent: 20}}
	if a.retireForDisk(context.Background(), listRecords(t, a), nil, now) {
		t.Fatal("retired a record with no shortfall")
	}
	// A shortfall noted over an hour ago is stale.
	//nolint:gosec // test filesystem sizes fit int64
	a.noteDiskWanted(int64(h.avail)+1<<30, now.Add(-2*time.Hour))
	if a.retireForDisk(context.Background(), listRecords(t, a), nil, now) {
		t.Fatal("retired a record for a stale shortfall")
	}
	// A low filesystem alone is no shortfall: what fills it may not be
	// checkpoints.
	h.avail = 600 << 30
	if a.retireForDisk(context.Background(), listRecords(t, a), nil, now) {
		t.Fatal("a low filesystem with no capture short of room retired a record")
	}
}

// The disk check itself changes nothing (an on-demand report runs it
// too), and a refused member's finding carries its whole estimate, not
// the count dumpBytes stopped at.
func TestDiskFindingsArePureAndCarryTheWholeEstimate(t *testing.T) {
	h := &diskHost{avail: 584 << 30, total: uint64(4 * tib), gpu: 560 << 30, mounts: []mountinfo.MountInfo{{MountPoint: "/", FsType: "overlay"}},
		upperdir: "/upper", upperdirBytes: 300 << 30}
	h.install(t)
	a := diskAgent(t, 20)
	fs := a.diskFindings(diskProc(t, 7, 10<<30, true), 7, []int{7}, "rank-0", "main")
	if len(fs) != 1 || fs[0].Severity != preflightBlock {
		t.Fatalf("findings = %+v, want one disk block", fs)
	}
	if want := int64(10<<30 + 560<<30 + 300<<30); fs[0].DiskBytes != want {
		t.Errorf("estimate %d GiB, want the whole %d GiB (memory, GPU and rootfs diff)", fs[0].DiskBytes>>30, want>>30)
	}
	if a.diskWanted(time.Now()) != 0 {
		t.Error("the disk check noted a need: an on-demand report would make the node retire captures")
	}
}

// Through the member's handler: only a capture's own preflight
// (capture=1) notes the free space it needs, the reserve plus its whole
// estimate; an on-demand report notes nothing.
func TestPodPreflightHandlerNotesOnlyForACapture(t *testing.T) {
	h := &diskHost{avail: 584 << 30, total: uint64(4 * tib)}
	h.install(t)
	orig := hostPreflightOf
	t.Cleanup(func() { hostPreflightOf = orig })
	hostPreflightOf = func(a *Agent, _ context.Context, _, pod, container string) ([]PreflightFinding, error) {
		return []PreflightFinding{{Pod: pod, Container: container, Check: diskCheck, Severity: preflightBlock, Node: a.config.NodeName,
			DiskBytes: 900 << 30, DiskRoom: 584<<30 - 4*tib/5}}, nil
	}
	for _, capture := range []bool{false, true} {
		a := diskAgent(t, 20)
		u := "/v1/capture-preflight/pod/ns/w0?container=main"
		if capture {
			u += "&capture=1"
		}
		req := mux.SetURLVars(httptest.NewRequestWithContext(context.Background(), http.MethodGet, u, http.NoBody), map[string]string{"namespace": "ns", "pod": "w0"})
		rec := httptest.NewRecorder()
		a.podPreflightHandler(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("capture=%v: status %d", capture, rec.Code)
		}
		got, want := a.diskWanted(time.Now()), int64(0)
		if capture {
			want = 4*tib/100*20 + 900<<30
		}
		if got != want {
			t.Errorf("capture=%v: noted %d, want %d", capture, got, want)
		}
	}
}

// A capture's preflight asks each member's node with capture=1; an
// on-demand report does not.
func TestCapturePreflightMarksItsOwnRequests(t *testing.T) {
	var mu sync.Mutex
	var queries []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		queries = append(queries, r.URL.Query().Get("capture"))
		mu.Unlock()
		_ = json.NewEncoder(w).Encode([]PreflightFinding{})
	}))
	defer srv.Close()
	port := srv.URL[strings.LastIndexByte(srv.URL, ':'):]
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1"}, Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: "127.0.0.1"}}}}
	rank := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "w0", Namespace: "ns"}, Spec: corev1.PodSpec{NodeName: "n1", Containers: []corev1.Container{{Name: "main"}}}}
	a := &Agent{kubeClient: fake.NewSimpleClientset(node), log: logrus.New(), config: Config{ListenAddr: port}}
	a.capturePreflight(context.Background(), []*corev1.Pod{rank}, nil, nil, logrus.NewEntry(logrus.New()))
	a.capturePreflight(withCaptureIntent(context.Background()), []*corev1.Pod{rank}, nil, nil, logrus.NewEntry(logrus.New()))
	if len(queries) != 2 || queries[0] != "" || queries[1] != "1" {
		t.Fatalf("capture= on the two requests: %q, want [\"\" \"1\"]", queries)
	}
}

// What the idle pass retired in the same sweep, and what an earlier sweep
// retired and the reaper has not removed yet, count before more is taken.
func TestRetireForDiskCountsWhatIsAlreadyBeingFreed(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	ago := func(d time.Duration) string { return now.Add(-d).Format(time.RFC3339) }
	created := now.Add(-10 * 24 * time.Hour)
	for _, id := range []string{"ck-idle", "ck-lru"} {
		fillCheckpoint(t, dir, id, created, 1<<20)
	}
	kc := fake.NewSimpleClientset(
		diskTestRecord("idle", map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": "ck-idle", "startedAt": ago(10 * 24 * time.Hour)}),
		diskTestRecord("lru", map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": "ck-lru", "startedAt": ago(5 * time.Hour)}),
	)
	h := &diskHost{avail: uint64(3 * tib), total: uint64(4 * tib)}
	h.install(t)
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: dir, CaptureDiskKeepPercent: 20}}
	// Short by about one checkpoint, which the idle record's covers.
	//nolint:gosec // test filesystem sizes fit int64
	a.noteDiskWanted(int64(h.avail)+dirBytes(filepath.Join(dir, "ck-idle"))-1, now)
	a.reapCheckpoints(context.Background(), nil, now)
	if got := recordKeys(t, a); len(got) != 1 || got[0] != "lru" {
		t.Fatalf("kept %v, want [lru]: the idle record's space covers the need", got)
	}
	if !exists(dir, "ck-lru") || exists(dir, "ck-idle") {
		t.Fatalf("ck-lru kept=%v ck-idle kept=%v, want only ck-lru", exists(dir, "ck-lru"), exists(dir, "ck-idle"))
	}
}

func TestRecordLastUse(t *testing.T) {
	created := time.Date(2026, 11, 1, 0, 0, 0, 0, time.UTC)
	r := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{CreationTimestamp: metav1.NewTime(created)}, Data: map[string]string{}}
	if got := recordLastUse(r); !got.Equal(created) {
		t.Fatalf("no times: %v, want the creation %v", got, created)
	}
	r.Data = map[string]string{"startedAt": "2026-11-02T00:00:00Z", "verifiedAt": "2026-11-03T00:00:00Z",
		groupRestoresKey: "2026-11-05T00:00:00Z=12.0=u 2026-11-04T00:00:00Z=11.0", groupAbandonedKey: "bad"}
	if got, want := recordLastUse(r), time.Date(2026, 11, 5, 0, 0, 0, 0, time.UTC); !got.Equal(want) {
		t.Fatalf("lastUse %v, want the newest restore %v", got, want)
	}
}

// Short by more than every capture holds: every eligible record goes, but
// one used within the hour and one a pod here restores from are kept.
func TestRetireForDiskNeverTakesARecentOrHeldCapture(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	ago := func(d time.Duration) string { return now.Add(-d).Format(time.RFC3339) }
	for _, id := range []string{"ck-a", "ck-recent", "ck-held"} {
		fillCheckpoint(t, dir, id, now.Add(-48*time.Hour), 1<<20)
	}
	complete := func(ck string, last time.Duration) map[string]string {
		return map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": ck, "startedAt": ago(last)}
	}
	kc := fake.NewSimpleClientset(
		diskTestRecord("a", complete("ck-a", 5*time.Hour)),
		diskTestRecord("recent", complete("ck-recent", 30*time.Minute)),
		diskTestRecord("held", complete("ck-held", 5*time.Hour)),
	)
	h := &diskHost{avail: uint64(3 * tib), total: uint64(4 * tib)}
	h.install(t)
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: dir, CaptureDiskKeepPercent: 20}}
	//nolint:gosec // test filesystem sizes fit int64
	a.noteDiskWanted(int64(h.avail)+1<<40, now)
	pods := []corev1.Pod{{ObjectMeta: metav1.ObjectMeta{Name: "restoring", Annotations: map[string]string{webhook.CRIURestoreAnnotation: "ck-held"}}}}
	a.retireForDisk(context.Background(), listRecords(t, a), pods, now)
	if got := recordKeys(t, a); len(got) != 2 || got[0] != "held" || got[1] != "recent" {
		t.Fatalf("kept %v, want [held recent]", got)
	}
	if a.diskWanted(now) == 0 {
		t.Error("the need is not met but its note was cleared")
	}
}

// A configuration's identity pool is idle only when every slot is, and is
// then retired whole.
func TestRetireIdleRecordsTreatsAPoolAsOne(t *testing.T) {
	now := time.Now()
	ago := func(d time.Duration) string { return now.Add(-d).Format(time.RFC3339) }
	old := ago(30 * 24 * time.Hour)
	complete := func(last string) map[string]string {
		return map[string]string{"state": criuGroupStateComplete, "size": "1", "startedAt": last}
	}
	kc := fake.NewSimpleClientset(
		diskTestRecord("busy", complete(old)),
		diskTestRecord("busy-s1", complete(ago(time.Hour))), // a slot in use keeps its pool
		diskTestRecord("busy-s2", complete(old)),
		diskTestRecord("gone", complete(old)),
		diskTestRecord("gone-s1", complete(old)),
	)
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: t.TempDir()}}
	a.retireIdleRecords(context.Background(), listRecords(t, a), now)
	if got := recordKeys(t, a); len(got) != 3 || got[0] != "busy" || got[1] != "busy-s1" || got[2] != "busy-s2" {
		t.Fatalf("kept %v, want the busy pool whole", got)
	}
}

// A pool is retired from its highest slot down, and a delete that fails
// stops it there: the slots kept have no gap below them.
func TestRetireUnitLeavesNoGap(t *testing.T) {
	old := time.Now().Add(-30 * 24 * time.Hour).Format(time.RFC3339)
	complete := map[string]string{"state": criuGroupStateComplete, "size": "1", "startedAt": old}
	kc := fake.NewSimpleClientset(diskTestRecord("p", complete), diskTestRecord("p-s1", complete), diskTestRecord("p-s2", complete))
	var order []string
	kc.PrependReactor("delete", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		name := act.(k8stesting.DeleteActionImpl).Name
		order = append(order, name)
		if name == criuGroupConfigMapName("p-s1") {
			return true, nil, apierrors.NewInternalError(os.ErrDeadlineExceeded)
		}
		return false, nil, nil
	})
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: t.TempDir()}}
	a.retireIdleRecords(context.Background(), listRecords(t, a), time.Now())
	if len(order) != 2 || order[0] != criuGroupConfigMapName("p-s2") || order[1] != criuGroupConfigMapName("p-s1") {
		t.Fatalf("deleted in order %v, want p-s2 then p-s1 (and stop)", order)
	}
	if got := recordKeys(t, a); len(got) != 2 || got[0] != "p" || got[1] != "p-s1" {
		t.Fatalf("kept %v, want [p p-s1]", got)
	}
}

// For disk, a pool one of whose slots a pod here restores from is kept
// whole.
func TestRetireForDiskKeepsAPoolInUse(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	old := now.Add(-5 * time.Hour).Format(time.RFC3339)
	for _, id := range []string{"ck-0", "ck-1"} {
		fillCheckpoint(t, dir, id, now.Add(-48*time.Hour), 1<<20)
	}
	kc := fake.NewSimpleClientset(
		diskTestRecord("p", map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": "ck-0", "startedAt": old}),
		diskTestRecord("p-s1", map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": "ck-1", "startedAt": old}),
	)
	h := &diskHost{avail: uint64(3 * tib), total: uint64(4 * tib)}
	h.install(t)
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: dir, CaptureDiskKeepPercent: 20}}
	//nolint:gosec // test filesystem sizes fit int64
	a.noteDiskWanted(int64(h.avail)+1<<40, now)
	pods := []corev1.Pod{{ObjectMeta: metav1.ObjectMeta{Name: "r", Annotations: map[string]string{webhook.CRIURestoreAnnotation: "ck-1"}}}}
	if a.retireForDisk(context.Background(), listRecords(t, a), pods, now) {
		t.Fatal("retired a pool a pod here restores from")
	}
	if got := recordKeys(t, a); len(got) != 2 {
		t.Fatalf("kept %v, want the whole pool", got)
	}
}

// Through the node sweep: a configuration idle for a week is retired and
// its checkpoint on this node removed in the same sweep.
func TestReapCheckpointsRetiresIdleRecords(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	fillCheckpoint(t, dir, "ck-idle", now.Add(-10*24*time.Hour), 1<<16)
	fillCheckpoint(t, dir, "ck-live", now.Add(-10*24*time.Hour), 1<<16)
	kc := fake.NewSimpleClientset(
		diskTestRecord("idle", map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": "ck-idle",
			"startedAt": now.Add(-10 * 24 * time.Hour).Format(time.RFC3339)}),
		diskTestRecord("live", map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": "ck-live",
			"startedAt": now.Add(-10 * 24 * time.Hour).Format(time.RFC3339), groupRestoresKey: now.Add(-2*time.Hour).Format(time.RFC3339) + "=50.0"}),
	)
	h := &diskHost{avail: uint64(3 * tib), total: uint64(4 * tib)}
	h.install(t)
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: dir, CaptureDiskKeepPercent: 20}}
	a.reapCheckpoints(context.Background(), nil, now)
	if got := recordKeys(t, a); len(got) != 1 || got[0] != "live" {
		t.Fatalf("kept %v, want [live]", got)
	}
	if exists(dir, "ck-idle") || !exists(dir, "ck-live") {
		t.Fatalf("checkpoints: idle kept=%v live kept=%v, want idle removed and live kept", exists(dir, "ck-idle"), exists(dir, "ck-live"))
	}
}

// Two member preflights of one node note at once: the larger need is kept,
// even when the smaller one read the note first and writes last.
func TestNoteDiskWantedKeepsTheLargerUnderConcurrency(t *testing.T) {
	a := &Agent{log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: t.TempDir()}}
	now := time.Now()
	orig := diskNoteBetween
	t.Cleanup(func() { diskNoteBetween = orig })
	read := make(chan struct{})
	var first atomic.Bool
	diskNoteBetween = func() {
		// Only the first writer pauses (sync.Once would make the second
		// wait for it, serializing them without the lock).
		if first.CompareAndSwap(false, true) {
			close(read)
			// Give the larger note every chance to land between this
			// read and this write.
			time.Sleep(200 * time.Millisecond)
		}
	}
	done := make(chan struct{})
	go func() { a.noteDiskWanted(100, now); close(done) }()
	<-read
	a.noteDiskWanted(200, now)
	<-done
	if got := a.diskWanted(now); got != 200 {
		t.Fatalf("noted %d, want the larger 200", got)
	}
}

// A pool retired only in part (a later slot's delete failed) frees what
// its retired slots held, and no other capture is taken for that.
func TestRetireForDiskCountsAPartlyRetiredPool(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	ago := func(d time.Duration) string { return now.Add(-d).Format(time.RFC3339) }
	for _, id := range []string{"ck-p0", "ck-p1", "ck-other"} {
		fillCheckpoint(t, dir, id, now.Add(-48*time.Hour), 1<<20)
	}
	complete := func(ck string, last time.Duration) map[string]string {
		return map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": ck, "startedAt": ago(last)}
	}
	kc := fake.NewSimpleClientset(
		diskTestRecord("p", complete("ck-p0", 50*time.Hour)),
		diskTestRecord("p-s1", complete("ck-p1", 50*time.Hour)),
		diskTestRecord("other", complete("ck-other", 10*time.Hour)),
	)
	kc.PrependReactor("delete", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.DeleteActionImpl).Name == criuGroupConfigMapName("p") {
			return true, nil, apierrors.NewInternalError(os.ErrDeadlineExceeded)
		}
		return false, nil, nil
	})
	h := &diskHost{avail: uint64(3 * tib), total: uint64(4 * tib)}
	h.install(t)
	a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: dir, CaptureDiskKeepPercent: 20}}
	//nolint:gosec // test filesystem sizes fit int64
	a.noteDiskWanted(int64(h.avail)+dirBytes(filepath.Join(dir, "ck-p1"))/2, now)
	a.retireForDisk(context.Background(), listRecords(t, a), nil, now)
	if got := recordKeys(t, a); len(got) != 2 || got[0] != "other" || got[1] != "p" {
		t.Fatalf("kept %v, want [other p]: the retired slot covers the need", got)
	}
}

// A met note is removed; one that replaced it since the sweep read it (a
// later capture's need) stays.
func TestClearDiskWantedRemovesOnlyTheNoteItRead(t *testing.T) {
	a := &Agent{log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: t.TempDir()}}
	now := time.Now()
	a.noteDiskWanted(100, now)
	read, ok := a.currentDiskNote(now)
	if !ok {
		t.Fatal("no note")
	}
	a.clearDiskWanted(read)
	if _, ok := a.readDiskNote(); ok {
		t.Fatal("the met note it read was not removed")
	}
	a.noteDiskWanted(100, now.Add(-2*diskWantedTTL)) // read, then expired
	read, _ = a.readDiskNote()
	a.noteDiskWanted(80, now) // a later capture's need replaces it
	a.clearDiskWanted(read)
	if got := a.diskWanted(now); got != 80 {
		t.Fatalf("noted %d after clearing a replaced note, want the later 80 kept", got)
	}
}
