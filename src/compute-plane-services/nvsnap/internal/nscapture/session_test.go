// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// casConfigMaps makes the fake API server refuse a ConfigMap update made
// from a stale read, and a second create of one name, as the real one
// does; the tracker is guarded so concurrent admissions race for real.
func casConfigMaps(kc *fake.Clientset) {
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	var mu sync.Mutex
	kc.PrependReactor("update", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
		mu.Lock()
		defer mu.Unlock()
		cm := action.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap).DeepCopy()
		cur, err := kc.Tracker().Get(gvr, cm.Namespace, cm.Name)
		if err != nil {
			return true, nil, err
		}
		rv := cur.(*corev1.ConfigMap).ResourceVersion
		if cm.ResourceVersion != rv {
			return true, nil, apierrors.NewConflict(gvr.GroupResource(), cm.Name, fmt.Errorf("stale resource version %s, now %s", cm.ResourceVersion, rv))
		}
		n, _ := strconv.Atoi(rv)
		cm.ResourceVersion = strconv.Itoa(n + 1)
		return true, cm, kc.Tracker().Update(gvr, cm, cm.Namespace)
	})
	kc.PrependReactor("create", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
		mu.Lock()
		defer mu.Unlock()
		cm := action.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap).DeepCopy()
		cm.ResourceVersion = "1"
		if err := kc.Tracker().Create(gvr, cm, cm.Namespace); err != nil {
			return true, nil, err
		}
		return true, cm, nil
	})
	kc.PrependReactor("get", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
		mu.Lock()
		defer mu.Unlock()
		g := action.(k8stesting.GetAction)
		obj, err := kc.Tracker().Get(gvr, g.GetNamespace(), g.GetName())
		if err != nil {
			return true, nil, err
		}
		return true, obj.(*corev1.ConfigMap).DeepCopy(), nil
	})
}

// fakeScale answers /scale reads from a map of controller name to
// replicas; a name not in it does not exist.
type fakeScale struct {
	mu       sync.Mutex
	replicas map[string]int32
	err      error
	// errs, while any are left, fail the next reads, in order, before
	// err.
	errs  []error
	reads int
	// ctrls are the namespace's controllers Controllers lists, by
	// resource kind; replicas of a member's own controller come from
	// replicas.
	ctrls []Controller
}

func (f *fakeScale) Controllers(_ context.Context, _, groupKind, _ string) ([]Controller, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []Controller
	for _, c := range f.ctrls {
		if strings.HasSuffix(groupKind, "/"+c.Kind) {
			out = append(out, c)
		}
	}
	return out, nil
}

func (f *fakeScale) Replicas(_ context.Context, _, _, resource, name string) (int32, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.reads++
	if len(f.errs) > 0 {
		err := f.errs[0]
		f.errs = f.errs[1:]
		return 0, err
	}
	if f.err != nil {
		return 0, f.err
	}
	n, ok := f.replicas[name]
	if !ok {
		return 0, apierrors.NewNotFound(schema.GroupResource{Resource: resource}, name)
	}
	return n, nil
}

type sessionBed struct {
	kc    *fake.Clientset
	s     *Sessions
	scale *fakeScale
	mu    sync.Mutex
	now   time.Time
	rec   Record
}

func (b *sessionBed) clock() time.Time {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.now
}

func (b *sessionBed) advance(d time.Duration) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.now = b.now.Add(d)
}

// newSessionBed records a capture of shape sh in namespace sr-src and
// returns sessions for a new namespace.
func newSessionBed(t *testing.T, sh shape) *sessionBed {
	t.Helper()
	c := DefaultConfig()
	p, err := c.Plan("sr-src", fnLabels, sh.pods("sr-src", "1"), nil)
	if err != nil {
		t.Fatal(err)
	}
	b := &sessionBed{kc: fake.NewSimpleClientset(), scale: &fakeScale{replicas: map[string]int32{}}, now: t0.Add(time.Hour)}
	casConfigMaps(b.kc)
	b.s = &Sessions{Client: b.kc, Namespace: "nvsnap-system", Config: c, Scale: b.scale, Now: b.clock}
	ids := make([]string, len(p.Members))
	gpus := make([]bool, len(p.Members))
	for i, m := range p.Members {
		ids[i] = "ckpt-" + strconv.Itoa(i)
		gpus[i] = m.GPU
		ref := metav1.GetControllerOf(m.Pod)
		b.scale.replicas[ref.Name] = int32(p.Controllers[m.Slot.ControllerKey()])
	}
	b.rec = Record{Key: RecordKey(p.Scope, 0), State: StateComplete, Scope: p.Scope, Slots: p.Slots(), Checkpoints: ids, GPU: gpus, Controllers: p.Controllers, ServicesRecorded: true}
	return b
}

// submitted is pod as a controller submits it in a new namespace: no
// name yet for a pod made from a generateName, no status, no stamp.
func submitted(p corev1.Pod, ns string) *corev1.Pod {
	q := p.DeepCopy()
	q.Namespace = ns
	q.Status = corev1.PodStatus{}
	q.Annotations = map[string]string{}
	q.UID = ""
	if _, ok := q.Labels["pod-template-hash"]; ok || strings.HasPrefix(q.Name, "dsv-") {
		q.GenerateName, q.Name = q.Name[:strings.LastIndex(q.Name, "-")+1], ""
	}
	return q
}

// admittedIn is the placeholder admission a made of pod.
func admittedIn(p *corev1.Pod, key string, a Admission, name string) corev1.Pod {
	q := admitted(p, key, a.Slot, name)
	q.Annotations[SessionIDAnnotation] = a.Session
	return q
}

// admitted is the placeholder an admission made of pod for slot.
func admitted(p *corev1.Pod, key string, slot int, name string) corev1.Pod {
	q := p.DeepCopy()
	if q.Name == "" {
		q.Name = name
	}
	if q.UID == "" {
		q.UID = types.UID("uid-" + q.Name) // as the API server gives every pod
	}
	q.Annotations[SessionAnnotation] = key
	q.Annotations[SlotAnnotation] = strconv.Itoa(slot)
	return *q
}

func TestSessionAdmitsEveryShapeOncePerSlot(t *testing.T) {
	for _, sh := range shapes {
		t.Run(sh.name, func(t *testing.T) {
			b := newSessionBed(t, sh)
			ctx := context.Background()
			var live []corev1.Pod
			seen := map[int]bool{}
			for i, p := range sh.pods("sr-new", "9") {
				pod := submitted(p, "sr-new")
				a, err := b.s.Admit(ctx, pod, b.rec, live)
				if err != nil || !a.Restore {
					t.Fatalf("pod %d: %+v %v", i, a, err)
				}
				if seen[a.Slot] || !b.rec.Slots[a.Slot].Matches(mustSlot(t, b.s.Config, pod)) {
					t.Fatalf("pod %d got slot %d (seen %v)", i, a.Slot, seen)
				}
				seen[a.Slot] = true
				live = append(live, admittedIn(pod, b.rec.Key, a, fmt.Sprintf("p%d", i)))
			}
			sess, _ := b.s.Get(ctx, "sr-new")
			if sess.State != SessionPending || len(sess.Claims) != len(b.rec.Slots) {
				t.Fatalf("session %+v", sess)
			}
			// One more pod than the capture: the namespace is not the
			// captured shape, and every pod starts cold.
			extra := submitted(sh.pods("sr-new", "9")[0], "sr-new")
			extra.Labels["apps.kubernetes.io/pod-index"] = "7"
			extra.Labels["grove.io/podclique-pod-index"] = "7"
			extra.Labels["statefulset.kubernetes.io/pod-name"] = "x-7"
			extra.Labels["leaderworkerset.sigs.k8s.io/worker-index"] = "7"
			if a, _ := b.s.Admit(ctx, extra, b.rec, live); a.Restore {
				t.Fatalf("an extra pod restored into slot %d", a.Slot)
			}
			if sess, _ := b.s.Get(ctx, "sr-new"); sess.State != SessionCold {
				t.Fatalf("session %s, want cold", sess.State)
			}
		})
	}
}

func mustSlot(t *testing.T, c Config, p *corev1.Pod) Slot {
	s, err := c.SlotOfSubmitted(p)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// Admissions race: a Deployment's pods are admitted at once by several
// agents' webhooks. Each gets its own slot, never one twice, and the
// session is created once.
func TestSessionConcurrentAdmissions(t *testing.T) {
	b := newSessionBed(t, shapes[2]) // Deployment: a pool of two frontends
	ctx := context.Background()
	fe := shapes[2].pods("sr-new", "9")[0]
	b.scale.replicas[metav1.GetControllerOf(&fe).Name] = 2
	var wg sync.WaitGroup
	results := make([]Admission, 6)
	for i := range results {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			results[i], _ = b.s.Admit(ctx, submitted(fe, "sr-new"), b.rec, nil)
		}(i)
	}
	wg.Wait()
	got := map[int]int{}
	restored := 0
	for _, a := range results {
		if a.Restore {
			restored++
			got[a.Slot]++
		}
	}
	for s, n := range got {
		if n > 1 {
			t.Fatalf("slot %d admitted %d times", s, n)
		}
	}
	if restored != 2 || len(got) != 2 {
		t.Fatalf("%d restores into slots %v for a pool of 2: want both slots admitted, once each", restored, got)
	}
	// Six pods for a pool of two: the third flips the session cold.
	if sess, _ := b.s.Get(ctx, "sr-new"); sess.State != SessionCold {
		t.Fatalf("session %s", sess.State)
	}
	cms, _ := b.kc.CoreV1().ConfigMaps("nvsnap-system").List(ctx, metav1.ListOptions{})
	if len(cms.Items) != 1 {
		t.Fatalf("%d sessions", len(cms.Items))
	}
}

func TestSessionScale(t *testing.T) {
	ctx := context.Background()
	b := newSessionBed(t, shapes[0])
	pods := shapes[0].pods("sr-new", "9")
	// A controller not created yet is pending, not a mismatch.
	delete(b.scale.replicas, "worker")
	if a, err := b.s.Admit(ctx, submitted(pods[0], "sr-new"), b.rec, nil); err != nil || !a.Restore {
		t.Fatalf("pending controller: %+v %v", a, err)
	}
	// Scaled to 3 where the capture has 2: cold, once, stored.
	b.scale.replicas["worker"] = 3
	a, _ := b.s.Admit(ctx, submitted(pods[1], "sr-new"), b.rec, nil)
	if a.Restore || !strings.Contains(a.Reason, "wants 3 pods, the capture has 2") {
		t.Fatalf("mismatch: %+v", a)
	}
	b.scale.replicas["worker"] = 2
	if a, _ := b.s.Admit(ctx, submitted(pods[2], "sr-new"), b.rec, nil); a.Restore || !strings.Contains(a.Reason, "cold") {
		t.Fatalf("decided once: %+v", a)
	}
	// An unreadable /scale fails closed.
	b2 := newSessionBed(t, shapes[0])
	b2.scale.err = fmt.Errorf("forbidden")
	if a, _ := b2.s.Admit(ctx, submitted(pods[0], "sr-other"), b2.rec, nil); a.Restore {
		t.Fatal("unreadable /scale restored")
	}
}

func TestSessionColdCases(t *testing.T) {
	ctx := context.Background()
	b := newSessionBed(t, shapes[0])
	pods := shapes[0].pods("sr-new", "9")

	// A pod whose spec differs from its slot's: no slot matches.
	changed := submitted(pods[0], "sr-new")
	changed.Spec.Containers[0].Image = "registry.example/engine:2.0"
	if a, _ := b.s.Admit(ctx, changed, b.rec, nil); a.Restore || !strings.Contains(a.Reason, "no slot") {
		t.Fatalf("changed spec: %+v", a)
	}

	// The wait ran out.
	b = newSessionBed(t, shapes[0])
	if a, _ := b.s.Admit(ctx, submitted(pods[0], "sr-late"), b.rec, nil); !a.Restore {
		t.Fatal(a.Reason)
	}
	b.advance(b.s.Config.RestoreWait + time.Second)
	if a, _ := b.s.Admit(ctx, submitted(pods[1], "sr-late"), b.rec, nil); a.Restore || !strings.Contains(a.Reason, "no placeholder advanced") {
		t.Fatalf("expired: %+v", a)
	}

	// A controller the capture does not have.
	b = newSessionBed(t, shapes[0])
	other := newPod("sr-x", "sidecar-0", ownedBy("apps/v1", "StatefulSet", "sidecar"))
	if a, _ := b.s.Admit(ctx, other, b.rec, nil); a.Restore || !strings.Contains(a.Reason, "not one of the capture's") {
		t.Fatalf("foreign controller: %+v", a)
	}

	// A pod no controller owns.
	b = newSessionBed(t, shapes[0])
	if a, _ := b.s.Admit(ctx, newPod("sr-y", "bare"), b.rec, nil); a.Restore {
		t.Fatal("bare pod")
	}

	// A session of another record.
	b = newSessionBed(t, shapes[0])
	if _, err := b.s.Begin(ctx, "sr-z", "ns2-other"); err != nil {
		t.Fatal(err)
	}
	if a, _ := b.s.Admit(ctx, submitted(pods[0], "sr-z"), b.rec, nil); a.Restore {
		t.Fatal("another record's session")
	}
}

func TestSessionLivePlaceholderHoldsItsSlot(t *testing.T) {
	ctx := context.Background()
	b := newSessionBed(t, shapes[2])
	fe := shapes[2].pods("sr-new", "9")[0]
	a1, _ := b.s.Admit(ctx, submitted(fe, "sr-new"), b.rec, nil)
	live := []corev1.Pod{admittedIn(submitted(fe, "sr-new"), b.rec.Key, a1, "fe-1")}
	// Past the claim's TTL the live pod still holds the slot.
	b.advance(ClaimTTL + time.Second)
	a2, _ := b.s.Admit(ctx, submitted(fe, "sr-new"), b.rec, live)
	if !a2.Restore || a2.Slot == a1.Slot {
		t.Fatalf("second: %+v (first %d)", a2, a1.Slot)
	}
	// A placeholder deleted before the restore frees its slot for its
	// replacement.
	gone := admittedIn(submitted(fe, "sr-new"), b.rec.Key, a2, "fe-2")
	gone.DeletionTimestamp = &metav1.Time{Time: b.clock()}
	b.advance(ClaimTTL + time.Second)
	a3, _ := b.s.Admit(ctx, submitted(fe, "sr-new"), b.rec, append(live, gone))
	if !a3.Restore || a3.Slot != a2.Slot {
		t.Fatalf("replacement: %+v, want slot %d", a3, a2.Slot)
	}
}

func TestPlaceholders(t *testing.T) {
	b := newSessionBed(t, shapes[0])
	run := func(*corev1.Pod) bool { return true }
	mk := func(slot int, name string) corev1.Pod {
		return admitted(newPod("sr-new", name), b.rec.Key, slot, name)
	}
	pods := []corev1.Pod{mk(0, "a"), mk(2, "c")}
	if _, w, err := Placeholders(pods, b.rec, run); err != nil || !strings.Contains(w, "slot 1") {
		t.Fatalf("missing: %q %v", w, err)
	}
	pods = append(pods, mk(1, "b"))
	if _, w, _ := Placeholders(pods, b.rec, func(p *corev1.Pod) bool { return p.Name != "b" }); !strings.Contains(w, "not running") {
		t.Fatalf("not running: %q", w)
	}
	out, w, err := Placeholders(pods, b.rec, run)
	if err != nil || w != "" || out[0].Name != "a" || out[1].Name != "b" || out[2].Name != "c" {
		t.Fatalf("ready: %v %q %v", out, w, err)
	}
	if _, _, err := Placeholders(append(pods, mk(1, "b2")), b.rec, run); err == nil {
		t.Fatal("a doubled slot")
	}
}

func TestSessionResetAndMark(t *testing.T) {
	ctx := context.Background()
	b := newSessionBed(t, shapes[0])
	if _, err := b.s.Begin(ctx, "sr-a", b.rec.Key); err != nil {
		t.Fatal(err)
	}
	if ok, _ := b.s.FlipCold(ctx, "sr-a", "test"); !ok {
		t.Fatal("flip")
	}
	if ok, _ := b.s.FlipCold(ctx, "sr-a", "again"); ok {
		t.Fatal("a decided session flips once")
	}
	if err := b.s.Reset(ctx, "sr-a", b.rec.Key, "claim-1"); err != nil {
		t.Fatal(err)
	}
	if s, _ := b.s.Get(ctx, "sr-a"); s.State != SessionPending || len(s.Claims) != 0 {
		t.Fatalf("reset: %+v", s)
	}
	if ok, _ := b.s.Mark(ctx, "sr-a", SessionPending, SessionRestoring); !ok {
		t.Fatal("mark")
	}
	if ok, _ := b.s.Mark(ctx, "sr-a", SessionPending, SessionRestoring); ok {
		t.Fatal("two drivers: only one moves it")
	}
	if a, _ := b.s.Admit(ctx, submitted(shapes[0].pods("sr-a", "1")[0], "sr-a"), b.rec, nil); a.Restore {
		t.Fatal("a restoring session admits no new placeholder")
	}
	if s, _ := b.s.Get(ctx, "sr-none"); s != nil {
		t.Fatal("no session")
	}
}

// MembersDeleted keeps an open session as it is, adding when the members
// were first deleted since its reset; a namespace with none gets one,
// cold, so its replacements start cold.
func TestSessionMembersDeleted(t *testing.T) {
	ctx := context.Background()
	b := newSessionBed(t, shapes[0])
	if err := b.s.Reset(ctx, "sr-a", b.rec.Key, "claim-1"); err != nil {
		t.Fatal(err)
	}
	first := b.now
	if err := b.s.MembersDeleted(ctx, "sr-a", Deletion{Record: b.rec.Key}); err != nil {
		t.Fatal(err)
	}
	if s, _ := b.s.Get(ctx, "sr-a"); s.State != SessionPending || !s.MembersDeletedAt.Equal(first) {
		t.Fatalf("open session: %+v", s)
	}
	// A later deletion (the next placeholder of a cold restore) keeps the
	// first time.
	b.advance(time.Minute)
	if err := b.s.MembersDeleted(ctx, "sr-a", Deletion{Record: b.rec.Key}); err != nil {
		t.Fatal(err)
	}
	if s, _ := b.s.Get(ctx, "sr-a"); !s.MembersDeletedAt.Equal(first) {
		t.Fatalf("a later mark moved the first: %+v", s)
	}
	if err := b.s.MembersDeleted(ctx, "sr-b", Deletion{Record: b.rec.Key, Why: "the capture could not open the restore session: boom"}); err != nil {
		t.Fatal(err)
	}
	s, _ := b.s.Get(ctx, "sr-b")
	if s == nil || s.State != SessionCold || s.Record != b.rec.Key || !s.MembersDeletedAt.Equal(b.now) || !strings.Contains(s.Reason, "boom") {
		t.Fatalf("no session: %+v", s)
	}
	if a, _ := b.s.Admit(ctx, submitted(shapes[0].pods("sr-b", "1")[0], "sr-b"), b.rec, nil); a.Restore {
		t.Fatal("a replacement of members deleted with no session open was admitted to restore")
	}
	// A reset (the next capture) starts the session afresh.
	if err := b.s.Reset(ctx, "sr-a", b.rec.Key, "claim-1"); err != nil {
		t.Fatal(err)
	}
	if s, _ := b.s.Get(ctx, "sr-a"); !s.MembersDeletedAt.IsZero() {
		t.Fatalf("reset kept the deletion: %+v", s)
	}
}

// A failed verify restore's reason names every member's error, each
// bounded on its own; the session keeps them all (it cut the whole
// string at 1 KiB, keeping only the first members'), up to
// SessionReasonMax.
func TestFlipColdKeepsEveryMembersReason(t *testing.T) {
	ctx := context.Background()
	b := newSessionBed(t, shapes[0])
	var parts []string
	for i := 0; i < 10; i++ {
		parts = append(parts, "sr-a/member-"+strconv.Itoa(i)+": "+strings.Repeat("x", 700))
	}
	why := "the restore failed: group restore s1: 10 of 10 members failed: " + strings.Join(parts, "; ")
	if _, err := b.s.Begin(ctx, "sr-a", b.rec.Key); err != nil {
		t.Fatal(err)
	}
	if ok, err := b.s.FlipCold(ctx, "sr-a", why); !ok || err != nil {
		t.Fatalf("flip %v %v", ok, err)
	}
	if s, _ := b.s.Get(ctx, "sr-a"); s.Reason != why || !strings.Contains(s.Reason, "member-9: ") {
		t.Fatalf("reason kept %d of %d bytes", len(s.Reason), len(why))
	}
	// Negative: still bounded.
	if _, err := b.s.Begin(ctx, "sr-b", b.rec.Key); err != nil {
		t.Fatal(err)
	}
	if _, err := b.s.FlipCold(ctx, "sr-b", strings.Repeat("y", 2*SessionReasonMax)); err != nil {
		t.Fatal(err)
	}
	if s, _ := b.s.Get(ctx, "sr-b"); len(s.Reason) != SessionReasonMax {
		t.Fatalf("unbounded reason: %d bytes", len(s.Reason))
	}
}

// truncate never splits a rune.
func TestTruncateRuneSafe(t *testing.T) {
	if got := truncate("ab\u00e9cd", 3); got != "ab" {
		t.Fatalf("%q", got)
	}
	if got := truncate("ab\u00e9cd", 4); got != "ab\u00e9" {
		t.Fatalf("%q", got)
	}
}

// A restoring session is past its bound only RestoreTimeout and
// RestoreWait (70 min by default) after its restore started: at 65 min it
// may still run, at 71 min its driver stopped. With no decision time
// recorded, the session's creation counts.
func TestRestoringSessionBound(t *testing.T) {
	b := newSessionBed(t, shapes[0])
	if b.s.Config.RestoreTimeout+b.s.Config.RestoreWait != 70*time.Minute {
		t.Fatalf("bound %s", b.s.Config.RestoreTimeout+b.s.Config.RestoreWait)
	}
	start := b.clock()
	sess := &Session{State: SessionRestoring, CreatedAt: start.Add(-time.Hour), DecidedAt: start}
	b.advance(65 * time.Minute)
	if why := b.s.ExpiredWhy(sess); why != "" {
		t.Fatalf("at 65 min: %s", why)
	}
	b.advance(6 * time.Minute)
	if why := b.s.ExpiredWhy(sess); why == "" {
		t.Fatal("at 71 min: not expired")
	}
	noDecision := &Session{State: SessionRestoring, CreatedAt: b.clock().Add(-65 * time.Minute)}
	if why := b.s.ExpiredWhy(noDecision); why != "" {
		t.Fatalf("no decision time, created 65 min ago: %s (a zero time read as long ago)", why)
	}
	noDecision.CreatedAt = b.clock().Add(-71 * time.Minute)
	if why := b.s.ExpiredWhy(noDecision); why == "" {
		t.Fatal("no decision time, created 71 min ago: not expired")
	}
}

// A capture recorded under an older slot fingerprint rule matches no pod
// admitted now. Admission is served one only when it is not captured
// again: the cold reason says so, not only that no slot matches.
func TestAdmitSaysWhenTheCaptureIsOfAnOlderFingerprintRule(t *testing.T) {
	for _, tc := range []struct{ state, want string }{
		{StateComplete, "not captured again under this rule"},
		{StateVerifying, "captured again while attempts remain"},
	} {
		t.Run(tc.state, func(t *testing.T) {
			b := newSessionBed(t, shapes[0])
			b.rec.State = tc.state
			for i := range b.rec.Slots {
				b.rec.Slots[i].Fingerprint = strings.TrimPrefix(b.rec.Slots[i].Fingerprint, FingerprintRule+"-")
			}
			a, err := b.s.Admit(context.Background(), submitted(shapes[0].pods("sr-new", "9")[0], "sr-new"), b.rec, nil)
			if err != nil || a.Restore {
				t.Fatalf("%+v %v", a, err)
			}
			if !strings.Contains(a.Reason, "no slot of the capture matches") || !strings.Contains(a.Reason, "older slot fingerprint rule") || !strings.Contains(a.Reason, tc.want) {
				t.Fatalf("reason %q", a.Reason)
			}
			if s, _ := b.s.Get(context.Background(), "sr-new"); s.State != SessionCold || s.Reason != a.Reason {
				t.Fatalf("session %+v", s)
			}
		})
	}
	// A capture of the current rule that matches no pod says only that.
	b := newSessionBed(t, shapes[0])
	p := submitted(shapes[0].pods("sr-new", "9")[0], "sr-new")
	p.Spec.Containers[0].Image = "registry.example/engine:9.9"
	if a, _ := b.s.Admit(context.Background(), p, b.rec, nil); a.Restore || strings.Contains(a.Reason, "older") || !strings.Contains(a.Reason, "no slot") {
		t.Fatalf("%+v", a)
	}
}

// progressAtFlip makes the restore driver record progress on namespace
// ns's session right after admission read it (Begin), before admission's
// write: the get after that read lands the progress first.
func progressAtFlip(b *sessionBed, ns string) {
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	gets := 0
	b.kc.PrependReactor("get", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
		if action.(k8stesting.GetAction).GetName() != SessionName(ns) {
			return false, nil, nil
		}
		if gets++; gets != 2 {
			return false, nil, nil
		}
		obj, err := b.kc.Tracker().Get(gvr, "nvsnap-system", SessionName(ns))
		if err != nil {
			return false, nil, nil
		}
		cm := obj.(*corev1.ConfigMap).DeepCopy()
		cm.Data["progressAt"] = b.clock().UTC().Format(time.RFC3339Nano)
		n, _ := strconv.Atoi(cm.ResourceVersion)
		cm.ResourceVersion = strconv.Itoa(n + 1)
		_ = b.kc.Tracker().Update(gvr, cm, "nvsnap-system")
		return false, nil, nil
	})
}

// Admission that read a session past its idle wait does not end it once
// its driver has recorded progress since: the expiry is decided again on
// the session as written. The absolute limit still ends it, however it
// advances.
func TestAdmitRechecksIdleExpiryAtTheFlip(t *testing.T) {
	ctx := context.Background()
	pods := shapes[0].pods("sr-new", "9")

	b := newSessionBed(t, shapes[0])
	if a, _ := b.s.Admit(ctx, submitted(pods[0], "sr-late"), b.rec, nil); !a.Restore {
		t.Fatal(a.Reason)
	}
	b.advance(b.s.Config.RestoreWait + time.Second)
	progressAtFlip(b, "sr-late")
	a, err := b.s.Admit(ctx, submitted(pods[1], "sr-late"), b.rec, nil)
	if sess, _ := b.s.Get(ctx, "sr-late"); sess.State != SessionPending {
		t.Fatalf("a session that advanced after admission read it was ended: %s (%s)", sess.State, sess.Reason)
	}
	if err != nil || !a.Restore {
		t.Fatalf("the pod of a session that advanced was not admitted: %+v %v", a, err)
	}

	// The control: past RestoreLimit, progress does not keep it.
	b = newSessionBed(t, shapes[0])
	if a, _ := b.s.Admit(ctx, submitted(pods[0], "sr-limit"), b.rec, nil); !a.Restore {
		t.Fatal(a.Reason)
	}
	b.advance(b.s.Config.RestoreLimit() + time.Second)
	progressAtFlip(b, "sr-limit")
	if a, _ := b.s.Admit(ctx, submitted(pods[1], "sr-limit"), b.rec, nil); a.Restore {
		t.Fatal("a session past its absolute limit admitted a pod")
	}
	if sess, _ := b.s.Get(ctx, "sr-limit"); sess.State != SessionCold {
		t.Fatalf("a session past its absolute limit is %s", sess.State)
	}
}

// A StatefulSet placeholder that starts terminating seconds after its
// admission is replaced by a pod of the same name, for the same slot: the
// replacement takes its predecessor's reservation rather than ending the
// whole session cold as if the namespace ran too many pods (a pod's name
// is free again only once its predecessor is gone). A different pod is
// still kept out by the reservation while its TTL runs.
func TestSessionReplacementTakesItsPredecessorsReservation(t *testing.T) {
	ctx := context.Background()
	b := newSessionBed(t, shapes[0])
	w0 := shapes[0].pods("sr-new", "9")[0]
	a1, err := b.s.Admit(ctx, submitted(w0, "sr-new"), b.rec, nil)
	if err != nil || !a1.Restore {
		t.Fatalf("first: %+v %v", a1, err)
	}
	gone := admittedIn(submitted(w0, "sr-new"), b.rec.Key, a1, w0.Name)
	gone.DeletionTimestamp = &metav1.Time{Time: b.clock()}
	b.advance(10 * time.Second)

	// Another pod for the same slot (no name yet): the reservation holds.
	other := submitted(w0, "sr-new")
	other.Name = "worker-0-dup"
	if a, _ := b.s.Admit(ctx, other, b.rec, []corev1.Pod{gone}); a.Restore {
		t.Fatalf("another pod took a reserved slot: %+v", a)
	}

	b = newSessionBed(t, shapes[0])
	a1, err = b.s.Admit(ctx, submitted(w0, "sr-new"), b.rec, nil)
	if err != nil || !a1.Restore {
		t.Fatalf("first: %+v %v", a1, err)
	}
	b.advance(10 * time.Second)
	a2, err := b.s.Admit(ctx, submitted(w0, "sr-new"), b.rec, []corev1.Pod{gone})
	if err != nil || !a2.Restore || a2.Slot != a1.Slot {
		t.Fatalf("the replacement of a terminating placeholder: %+v %v, want slot %d", a2, err, a1.Slot)
	}
	if sess, _ := b.s.Get(ctx, "sr-new"); sess.State != SessionPending {
		t.Fatalf("session %s (%s), want pending", sess.State, sess.Reason)
	}
}
