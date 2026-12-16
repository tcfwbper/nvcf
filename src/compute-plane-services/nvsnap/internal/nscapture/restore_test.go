// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	k8stesting "k8s.io/client-go/testing"
)

type fakeRestorer struct {
	// done: pod names whose restore was recorded (Restored).
	done    map[string]bool
	mu      sync.Mutex
	running func(*corev1.Pod) bool
	err     error
	// errs, while any are left, are returned by the next restores, in
	// order, before err.
	errs     []error
	restored [][]string
	// restoredUIDs are the placeholders' UIDs of each restore.
	restoredUIDs [][]types.UID
	deleted      []string
	// onDelete, when set, is called after a delete (outside the lock):
	// the test's controller replacing the pod.
	onDelete func(p *corev1.Pod)
	// deleteErrs, while any are left, fail the next deletes, in order
	// (nil: the delete succeeds); deleteErr fails every later one.
	deleteErrs []error
	deleteErr  error
	// onRestore, when set, runs at the start of a restore (outside the
	// lock): what happens while the restore runs.
	onRestore func()
	// recorded counts RecordRestored calls whose owns held; recordedUIDs
	// are the pods' UIDs the last of them recorded.
	recorded     int
	recordedUIDs []string
	// recordErr, while set, fails RecordRestored's write.
	recordErr error
	// served counts RecordServed calls whose owns held; servedErr fails
	// them.
	served    int
	servedErr error
	// unregistered are the pod names Unregister removed registrations
	// of, while owns held; events, when set, records "unregister" and
	// "delete" in call order.
	unregistered []string
	events       *[]string
	// completeCalls counts every Complete call, owned or not.
	completeCalls int
	// onUnregister, when set, runs as Unregister is called.
	onUnregister func()
	// completed counts Complete calls whose owns held; completeErr fails
	// them.
	completed   int
	completeErr error
}

func (f *fakeRestorer) Running(p *corev1.Pod) bool {
	if f.running == nil {
		return true
	}
	return f.running(p)
}

func (f *fakeRestorer) Restore(_ context.Context, _ Record, ph []*corev1.Pod) error {
	if f.onRestore != nil {
		f.onRestore()
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	var names []string
	var uids []types.UID
	for _, p := range ph {
		names = append(names, p.Name)
		uids = append(uids, p.UID)
	}
	f.restored = append(f.restored, names)
	f.restoredUIDs = append(f.restoredUIDs, uids)
	if len(f.errs) > 0 {
		err := f.errs[0]
		f.errs = f.errs[1:]
		return err
	}
	return f.err
}

func (f *fakeRestorer) RecordServed(ctx context.Context, _ Record, _ []*corev1.Pod, _ time.Duration, owns func(context.Context) (bool, error)) error {
	ok, err := owns(ctx)
	f.mu.Lock()
	defer f.mu.Unlock()
	if err != nil {
		return err
	}
	if !ok {
		return nil
	}
	if f.servedErr != nil {
		return f.servedErr
	}
	f.served++
	return nil
}

func (f *fakeRestorer) RecordRestored(ctx context.Context, _ Record, ph []*corev1.Pod, owns func(context.Context) (bool, error)) error {
	ok, err := owns(ctx)
	f.mu.Lock()
	defer f.mu.Unlock()
	if err != nil {
		return err
	}
	if !ok {
		return nil
	}
	if f.recordErr != nil {
		return f.recordErr
	}
	f.recorded++
	f.recordedUIDs = f.recordedUIDs[:0]
	for _, p := range ph {
		f.recordedUIDs = append(f.recordedUIDs, string(p.UID))
	}
	return nil
}

func (f *fakeRestorer) Complete(ctx context.Context, _ Record, ph []*corev1.Pod, _ time.Time, owns func(context.Context) (bool, error)) error {
	f.mu.Lock()
	f.completeCalls++
	f.mu.Unlock()
	ok, err := owns(ctx)
	f.mu.Lock()
	defer f.mu.Unlock()
	if err != nil || !ok {
		return errors.New("lost the session")
	}
	f.completed++
	if f.completeErr != nil {
		return f.completeErr
	}
	if f.done == nil {
		f.done = map[string]bool{}
	}
	for _, p := range ph {
		f.done[p.Name] = true
	}
	return nil
}

func (f *fakeRestorer) Unregister(ctx context.Context, ph []*corev1.Pod, owns func(context.Context) (bool, error)) error {
	if f.onUnregister != nil {
		f.onUnregister()
	}
	ok, err := owns(ctx)
	if err != nil || !ok {
		return err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, p := range ph {
		f.unregistered = append(f.unregistered, p.Name)
	}
	if f.events != nil {
		*f.events = append(*f.events, "unregister")
	}
	return nil
}

func (f *fakeRestorer) Delete(_ context.Context, p *corev1.Pod) error {
	f.mu.Lock()
	if f.events != nil {
		*f.events = append(*f.events, "delete")
	}
	f.deleted = append(f.deleted, p.Name)
	hook := f.onDelete
	err := f.deleteErr
	if len(f.deleteErrs) > 0 {
		err, f.deleteErrs = f.deleteErrs[0], f.deleteErrs[1:]
	}
	f.mu.Unlock()
	if err != nil {
		return err
	}
	if hook != nil {
		hook(p)
	}
	return nil
}

func (f *fakeRestorer) counts() (restores, deletes int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.restored), len(f.deleted)
}

func driverBed(t *testing.T) (*sessionBed, *RestoreDriver, *fakeRestorer, *[]corev1.Pod) {
	b := newSessionBed(t, shapes[0])
	pods := &[]corev1.Pod{}
	eng := &fakeRestorer{}
	d := &RestoreDriver{Sessions: b.s, Engine: eng, Poll: time.Millisecond,
		Pods: func(context.Context, string) ([]corev1.Pod, error) { return *pods, nil }}
	return b, d, eng, pods
}

func admitAll(t *testing.T, b *sessionBed, ns string, pods *[]corev1.Pod) {
	t.Helper()
	for i, p := range shapes[0].pods(ns, "9") {
		sub := submitted(p, ns)
		a, err := b.s.Admit(context.Background(), sub, b.rec, *pods)
		if err != nil || !a.Restore {
			t.Fatalf("admit %d: %+v %v", i, a, err)
		}
		*pods = append(*pods, admittedIn(sub, b.rec.Key, a, p.Name))
	}
}

func TestDriveRestoresOnceEverySlotRuns(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	if err != nil || out != OutcomeRestored {
		t.Fatalf("%s %s %v", out, detail, err)
	}
	if len(eng.restored) != 1 || len(eng.restored[0]) != 3 {
		t.Fatalf("restored %v", eng.restored)
	}
	if s, _ := b.s.Get(context.Background(), "sr-new"); s.State != SessionRestored {
		t.Fatalf("session %s", s.State)
	}
	// A second driver (an agent restart) does not restore again.
	if out, _, _ := d.Drive(context.Background(), "sr-new", b.rec); out != OutcomeElsewhere || len(eng.restored) != 1 {
		t.Fatalf("second drive %s %v", out, eng.restored)
	}
}

func TestDriveWaitIsBounded(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	*pods = (*pods)[:2] // one slot's pod never comes (unschedulable)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan string)
	go func() {
		out, _, _ := d.Drive(ctx, "sr-new", b.rec)
		done <- out
	}()
	time.Sleep(20 * time.Millisecond)
	b.advance(b.s.Config.RestoreWait + time.Second)
	select {
	case out := <-done:
		if out != OutcomeCold {
			t.Fatalf("outcome %s", out)
		}
	case <-time.After(5 * time.Second):
		cancel()
		t.Fatal("the wait never ended")
	}
	cancel()
	if len(eng.restored) != 0 || len(eng.deleted) != 2 {
		t.Fatalf("restored %v deleted %v: the claimed placeholders are deleted, none restored", eng.restored, eng.deleted)
	}
	s, _ := b.s.Get(context.Background(), "sr-new")
	if s.State != SessionCold || !strings.Contains(s.Reason, "no placeholder advanced") || !strings.Contains(s.Reason, ": no placeholder") {
		t.Fatalf("session %+v", s)
	}
	// The decision is stored: a replacement is admitted cold, no loop.
	if a, _ := b.s.Admit(context.Background(), submitted(shapes[0].pods("sr-new", "9")[0], "sr-new"), b.rec, nil); a.Restore {
		t.Fatal("re-admitted as a placeholder after the cold flip")
	}
}

func TestDriveFailedRestoreGoesColdOnce(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	eng.err = errors.New("member 2: criu restore failed")
	out, detail, _ := d.Drive(context.Background(), "sr-new", b.rec)
	if out != OutcomeCold || !strings.Contains(detail, "criu restore failed") || len(eng.deleted) != 3 {
		t.Fatalf("%s %s deleted %v", out, detail, eng.deleted)
	}
	if s, _ := b.s.Get(context.Background(), "sr-new"); s.State != SessionCold {
		t.Fatalf("session %s", s.State)
	}
}

// collisionBed is a namespace whose placeholders all run, with a
// controller that replaces a deleted placeholder at once: the
// replacement, with a new UID, is admitted through the session, as the
// webhook admits it.
func collisionBed(t *testing.T) (*sessionBed, *RestoreDriver, *fakeRestorer, *[]corev1.Pod) {
	t.Helper()
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	for i := range *pods {
		(*pods)[i].UID = types.UID(fmt.Sprintf("uid-%s-0", (*pods)[i].Name))
	}
	gen := 0
	eng.onDelete = func(p *corev1.Pod) {
		var live []corev1.Pod
		for _, q := range *pods {
			if q.UID != p.UID {
				live = append(live, q)
			}
		}
		*pods = live
		for _, tmpl := range shapes[0].pods("sr-new", "9") {
			if tmpl.Name != p.Name {
				continue
			}
			sub := submitted(tmpl, "sr-new")
			a, err := b.s.Admit(context.Background(), sub, b.rec, *pods)
			if err != nil || !a.Restore {
				// A replacement of a placeholder the driver deleted on
				// replacing it is admitted to restore; one deleted on
				// ending the session cold starts cold.
				if sess, _ := b.s.Get(context.Background(), "sr-new"); sess == nil || sess.State != SessionCold {
					t.Errorf("replacement of %s admitted cold: %+v %v", p.Name, a, err)
				}
				return
			}
			gen++
			q := admittedIn(sub, b.rec.Key, a, tmpl.Name)
			q.UID = types.UID(fmt.Sprintf("uid-%s-%d", tmpl.Name, gen))
			*pods = append(*pods, q)
		}
	}
	return b, d, eng, pods
}

func collision(pods ...string) error {
	return &ReplacePlaceholders{Pods: pods, Cause: fmt.Errorf("target pods %s got addresses other pods of the instance had at capture", strings.Join(pods, ", "))}
}

// A restore that could not start in some placeholders (an address
// collision) replaces only those, waits for their replacements, and
// restores into them: it does not end cold.
func TestDriveReplacesCollidingPlaceholdersThenRestores(t *testing.T) {
	b, d, eng, _ := collisionBed(t)
	var replaced []int
	d.Replaced = func(_ string, _ []string, n int, _ error) { replaced = append(replaced, n) }
	eng.errs = []error{fmt.Errorf("group restore: %w", collision("sr-new/worker-1"))}
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	if err != nil || out != OutcomeRestored {
		t.Fatalf("outcome %s %q %v", out, detail, err)
	}
	if len(eng.deleted) != 1 || eng.deleted[0] != "worker-1" {
		t.Fatalf("deleted %v: only the colliding placeholder is replaced", eng.deleted)
	}
	if len(eng.restoredUIDs) != 2 {
		t.Fatalf("restores %v", eng.restored)
	}
	for _, u := range eng.restoredUIDs[1] {
		if u == "uid-worker-1-0" {
			t.Fatalf("second restore %v used the replaced placeholder", eng.restoredUIDs[1])
		}
	}
	if !slices.Contains(eng.restoredUIDs[1], "uid-worker-1-1") || !slices.Contains(eng.restoredUIDs[1], "uid-worker-0-0") {
		t.Fatalf("second restore %v: the replacement and the kept placeholders", eng.restoredUIDs[1])
	}
	s, _ := b.s.Get(context.Background(), "sr-new")
	if s.State != SessionRestored || s.Replacements != 1 || s.MembersDeletedAt.IsZero() {
		t.Fatalf("session %+v", s)
	}
	if !slices.Equal(replaced, []int{1}) {
		t.Fatalf("Replaced told %v", replaced)
	}
}

// Past MaxReplacements the namespace starts cold, with the collision and
// the count in its reason.
func TestDriveReplacementsAreBounded(t *testing.T) {
	b, d, eng, _ := collisionBed(t)
	for range MaxReplacements + 1 {
		eng.errs = append(eng.errs, collision("sr-new/worker-1"))
	}
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	if err != nil || out != OutcomeCold {
		t.Fatalf("outcome %s %q %v", out, detail, err)
	}
	if len(eng.restored) != MaxReplacements+1 {
		t.Fatalf("restores %d, want %d", len(eng.restored), MaxReplacements+1)
	}
	want := fmt.Sprintf("replaced placeholders %d times", MaxReplacements)
	if !strings.Contains(detail, "got addresses other pods of the instance had at capture") || !strings.Contains(detail, want) {
		t.Fatalf("detail %q: wants the collision and %q", detail, want)
	}
	s, _ := b.s.Get(context.Background(), "sr-new")
	if s.State != SessionCold || s.Reason != detail || s.Replacements != MaxReplacements {
		t.Fatalf("session %+v", s)
	}
	// MaxReplacements replacements of worker-1, then every placeholder
	// deleted cold.
	if n := len(eng.deleted); n != MaxReplacements+shapes[0].members {
		t.Fatalf("deleted %v", eng.deleted)
	}
}

// A ReplacePlaceholders that names a pod the restore was not given is not
// trusted: the namespace starts cold, nothing is replaced.
func TestDriveReplacementOfAnUnknownPodGoesCold(t *testing.T) {
	b, d, eng, _ := collisionBed(t)
	eng.errs = []error{collision("sr-new/worker-1", "sr-new/not-a-placeholder")}
	out, detail, _ := d.Drive(context.Background(), "sr-new", b.rec)
	if out != OutcomeCold || len(eng.restored) != 1 || !strings.Contains(detail, "not all its placeholders") {
		t.Fatalf("outcome %s %q restores %d", out, detail, len(eng.restored))
	}
	if s, _ := b.s.Get(context.Background(), "sr-new"); s.State != SessionCold || s.Replacements != 0 {
		t.Fatalf("session %+v", s)
	}
}

// Only the driver that started the restore moves its session back to
// pending.
func TestSessionReplaceIsTheRestorersOnly(t *testing.T) {
	b, _, _, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	ctx := context.Background()
	if n, moved, err := b.s.Replace(ctx, "sr-new", b.rec.Key, "a", []int{1}, []string{"uid-1"}, "collision", MaxReplacements); err != nil || moved || n != 0 {
		t.Fatalf("pending session replaced: %d %v %v", n, moved, err)
	}
	if ok, err := b.s.BeginRestore(ctx, "sr-new", seenSession(t, b, "sr-new"), "a"); !ok || err != nil {
		t.Fatalf("begin %v %v", ok, err)
	}
	if _, moved, _ := b.s.Replace(ctx, "sr-new", b.rec.Key, "b", []int{1}, []string{"uid-1"}, "collision", MaxReplacements); moved {
		t.Fatal("another driver moved the restore back to pending")
	}
	if _, moved, _ := b.s.Replace(ctx, "sr-new", "other-record", "a", []int{1}, []string{"uid-1"}, "collision", MaxReplacements); moved {
		t.Fatal("moved back for another record")
	}
	n, moved, err := b.s.Replace(ctx, "sr-new", b.rec.Key, "a", []int{1}, []string{"uid-1"}, "collision", MaxReplacements)
	if err != nil || !moved || n != 1 {
		t.Fatalf("replace %d %v %v", n, moved, err)
	}
	s, _ := b.s.Get(ctx, "sr-new")
	if s.State != SessionPending || s.Restorer != "" || s.Replacements != 1 || !slices.Equal(s.Replacing, []string{"uid-1"}) || s.ReplacedWhy != "collision" {
		t.Fatalf("session %+v", s)
	}
	// A driver whose view of the session predates the Replace (no pods
	// being replaced) does not start a restore; one that saw them does,
	// and clears them.
	stale := *s
	stale.Replacing = nil
	if ok, _ := b.s.BeginRestore(ctx, "sr-new", &stale, "c"); ok {
		t.Fatal("a stale view started a restore into the pods being replaced")
	}
	defer func() {
		if ok, _ := b.s.BeginRestore(ctx, "sr-new", s, "c"); !ok {
			t.Error("the restore did not start once the replaced pods were seen gone")
		}
		if s, _ := b.s.Get(ctx, "sr-new"); len(s.Replacing) != 0 {
			t.Errorf("replacing kept: %v", s.Replacing)
		}
	}()
	if _, claimed := s.Claims[1]; claimed {
		t.Fatalf("slot 1 still claimed: %v", s.Claims)
	}
	if _, claimed := s.Claims[0]; !claimed {
		t.Fatalf("slot 0's claim was cleared: %v", s.Claims)
	}
	// A second replace by the same driver, now pending, does nothing.
	if _, moved, _ := b.s.Replace(ctx, "sr-new", b.rec.Key, "a", []int{1}, []string{"uid-1"}, "collision", MaxReplacements); moved {
		t.Fatal("replaced twice")
	}
}

// A driver that finds the session pending while a placeholder being
// replaced is still a live pod (the replacing driver stopped before its
// delete, or the delete failed) deletes it again and does not restore:
// a restore would take that pod, and its replacement would be admitted
// cold into a restoring session.
func TestDriveDoesNotRestoreWhileAReplacedPlaceholderLives(t *testing.T) {
	b, d, eng, pods := collisionBed(t)
	ctx := context.Background()
	if ok, err := b.s.BeginRestore(ctx, "sr-new", seenSession(t, b, "sr-new"), "gone-driver"); !ok || err != nil {
		t.Fatal(ok, err)
	}
	victim := (*pods)[1]
	if _, moved, err := b.s.Replace(ctx, "sr-new", b.rec.Key, "gone-driver", []int{1}, []string{string(victim.UID)}, "collision", MaxReplacements); !moved || err != nil {
		t.Fatal(moved, err)
	}
	eng.deleteErr = errors.New("the API server refused")
	var warned []string
	var mu sync.Mutex
	d.Warn = func(what string, _ error) { mu.Lock(); warned = append(warned, what); mu.Unlock() }
	dctx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	go func() { defer close(done); _, _, _ = d.Drive(dctx, "sr-new", b.rec) }()
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(time.Millisecond) {
		if _, n := eng.counts(); n >= 3 {
			break
		}
		if time.Now().After(deadline) {
			cancel()
			t.Fatal("the live placeholder being replaced was not deleted again")
		}
	}
	cancel()
	<-done
	if r, _ := eng.counts(); r != 0 {
		t.Fatalf("%d restores started while a placeholder being replaced lived", r)
	}
	if s, _ := b.s.Get(ctx, "sr-new"); s.State != SessionPending {
		t.Fatalf("session %+v", s)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(warned) == 0 || !strings.Contains(warned[0], "worker-1") {
		t.Fatalf("failed delete not reported: %v", warned)
	}
	for _, n := range eng.deleted {
		if n != victim.Name {
			t.Fatalf("deleted %v: only the placeholder being replaced", eng.deleted)
		}
	}
}

// A delete of a colliding placeholder that fails is tried again on the
// next pass; once it is gone, its replacement is restored into.
func TestDriveRetriesAFailedReplacementDelete(t *testing.T) {
	b, d, eng, _ := collisionBed(t)
	eng.errs = []error{collision("sr-new/worker-1")}
	eng.deleteErrs = []error{errors.New("the API server refused")}
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	if err != nil || out != OutcomeRestored {
		t.Fatalf("outcome %s %q %v", out, detail, err)
	}
	if !slices.Equal(eng.deleted, []string{"worker-1", "worker-1"}) || len(eng.restored) != 2 {
		t.Fatalf("deleted %v restores %d", eng.deleted, len(eng.restored))
	}
	if !slices.Contains(eng.restoredUIDs[1], "uid-worker-1-1") {
		t.Fatalf("second restore %v", eng.restoredUIDs[1])
	}
}

// A session that replaced placeholders and then waits out its limit ends
// cold with the last replacement's cause in its reason.
func TestDriveColdAfterReplacingKeepsTheCollision(t *testing.T) {
	b, d, eng, pods := collisionBed(t)
	eng.errs = []error{collision("sr-new/worker-1")}
	eng.onDelete = func(p *corev1.Pod) { // the replacement never comes
		var live []corev1.Pod
		for _, q := range *pods {
			if q.UID != p.UID {
				live = append(live, q)
			}
		}
		*pods = live
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	res := make(chan string)
	go func() { _, detail, _ := d.Drive(ctx, "sr-new", b.rec); res <- detail }()
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(time.Millisecond) {
		if _, n := eng.counts(); n >= 1 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("no replacement")
		}
	}
	time.Sleep(20 * time.Millisecond)
	b.advance(b.s.Config.RestoreLimit() + time.Second)
	select {
	case detail := <-res:
		if !strings.Contains(detail, "replaced placeholders 1 times") || !strings.Contains(detail, "got addresses other pods") {
			t.Fatalf("reason %q", detail)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the session never ended")
	}
}

func TestDriveDoubledSlotGoesCold(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	dup := (*pods)[0].DeepCopy()
	dup.Name = "dup"
	*pods = append(*pods, *dup)
	if out, _, _ := d.Drive(context.Background(), "sr-new", b.rec); out != OutcomeCold || len(eng.restored) != 0 {
		t.Fatalf("%s %v", out, eng.restored)
	}
}

// slowBed is a namespace whose placeholders all run but slot 2's, which
// goes through its inits under the test's control.
type slowBed struct {
	*sessionBed
	mu      sync.Mutex
	pods    []corev1.Pod
	reports []string
	out     chan [2]string
}

func newSlowBed(t *testing.T) *slowBed {
	b := &slowBed{sessionBed: newSessionBed(t, shapes[0]), out: make(chan [2]string, 1)}
	admitAll(t, b.sessionBed, "sr-new", &b.pods)
	for i := range b.pods {
		b.pods[i].Spec.NodeName = "node-a"
		b.pods[i].UID = types.UID("uid-" + strconv.Itoa(i))
	}
	slow := &b.pods[2]
	slow.Spec.InitContainers = []corev1.Container{{Name: "fetch-config"}, {Name: "download-ngc-model"}}
	b.setInits(0, corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}, corev1.ContainerState{})
	return b
}

// setInits sets slot 2's init states; an empty state is not started.
func (b *slowBed) setInits(restarts int32, states ...corev1.ContainerState) {
	b.mu.Lock()
	defer b.mu.Unlock()
	slow := &b.pods[2]
	slow.Status.InitContainerStatuses = nil
	for i, st := range states {
		if st == (corev1.ContainerState{}) {
			continue
		}
		slow.Status.InitContainerStatuses = append(slow.Status.InitContainerStatuses,
			corev1.ContainerStatus{Name: slow.Spec.InitContainers[i].Name, State: st, RestartCount: restarts})
	}
}

func (b *slowBed) drive(t *testing.T, ctx context.Context) {
	slowName := b.pods[2].Name
	d := &RestoreDriver{Sessions: b.s, Engine: &fakeRestorer{running: func(p *corev1.Pod) bool { return p.Name != slowName }},
		Poll: time.Millisecond, ReportEvery: time.Minute,
		Pods: func(context.Context, string) ([]corev1.Pod, error) {
			b.mu.Lock()
			defer b.mu.Unlock()
			out := make([]corev1.Pod, len(b.pods))
			for i := range b.pods {
				out[i] = *b.pods[i].DeepCopy()
			}
			return out, nil
		},
		Report: func(waiting string, _ bool) {
			b.mu.Lock()
			defer b.mu.Unlock()
			b.reports = append(b.reports, waiting)
		}}
	go func() {
		out, detail, _ := d.Drive(ctx, "sr-new", b.rec)
		b.out <- [2]string{out, detail}
	}()
}

// waitProgress waits until the driver has recorded progress at the bed's
// current time.
func (b *slowBed) waitProgress(t *testing.T) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if s, _ := b.s.Get(context.Background(), "sr-new"); s != nil && s.ProgressAt.Equal(b.clock()) {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("the driver never recorded the placeholder's progress")
}

func (b *slowBed) stillWaiting(t *testing.T) {
	t.Helper()
	time.Sleep(30 * time.Millisecond)
	select {
	case r := <-b.out:
		t.Fatalf("ended %v while a placeholder advances", r)
	default:
	}
	if s, _ := b.s.Get(context.Background(), "sr-new"); s.State != SessionPending {
		t.Fatalf("session %+v", s)
	}
}

func (b *slowBed) ended(t *testing.T) [2]string {
	t.Helper()
	select {
	case r := <-b.out:
		return r
	case <-time.After(5 * time.Second):
		t.Fatal("the wait never ended")
	}
	return [2]string{}
}

var (
	initRunning = corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}
	initDone    = corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 0}}
	initFailed  = corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error"}}
	initBackoff = corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "CrashLoopBackOff"}}
)

// A placeholder still in its own setup (a long model download) does not
// run the restore's wait out while it advances or its init runs: the wait
// counts from its last step, not from the session's creation. Once
// nothing advances or runs for RestoreWait (the download failed), the
// session goes cold, saying what it waited on.
func TestDriveWaitsWhileAPlaceholderAdvances(t *testing.T) {
	b := newSlowBed(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b.drive(t, ctx)
	wait := b.s.Config.RestoreWait
	b.stillWaiting(t)

	b.advance(time.Minute)
	b.setInits(0, initDone, initRunning) // the download starts
	b.waitProgress(t)
	// The download runs for 1.5*RestoreWait, past RestoreWait from the
	// session's creation and from its own start.
	for i := 0; i < 3; i++ {
		b.advance(wait / 2)
		b.waitProgress(t)
		b.stillWaiting(t)
	}

	b.setInits(1, initDone, initBackoff) // it failed and backs off
	time.Sleep(20 * time.Millisecond)
	b.advance(wait + time.Second)
	r := b.ended(t)
	if r[0] != OutcomeCold || !strings.Contains(r[1], "no placeholder advanced") ||
		!strings.Contains(r[1], "pod "+b.pods[2].Name+": init download-ngc-model (2 of 2) waiting (CrashLoopBackOff)") {
		t.Fatalf("%v", r)
	}
	s, _ := b.s.Get(context.Background(), "sr-new")
	if s.State != SessionCold || !strings.Contains(s.Reason, "download-ngc-model") {
		t.Fatalf("session %+v", s)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.reports) < 2 || !strings.Contains(b.reports[0], "init fetch-config (1 of 2) running") {
		t.Fatalf("reports %q", b.reports)
	}
}

// An init that fails and restarts does not advance: the wait runs out.
func TestDriveCrashLoopDoesNotAdvance(t *testing.T) {
	b := newSlowBed(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b.drive(t, ctx)
	wait := b.s.Config.RestoreWait
	b.stillWaiting(t)
	for i, st := range []corev1.ContainerState{initFailed, initBackoff, initRunning, initFailed} {
		b.setInits(int32(i+1), st, corev1.ContainerState{})
		time.Sleep(10 * time.Millisecond)
		b.advance(wait / 4)
		time.Sleep(5 * time.Millisecond)
	}
	b.advance(time.Second)

	if r := b.ended(t); r[0] != OutcomeCold || !strings.Contains(r[1], "fetch-config (1 of 2) exited 1") {
		t.Fatalf("%v", r)
	}
}

// However it advances, the wait ends at RestoreLimit.
func TestDriveWaitHasALimit(t *testing.T) {
	b := newSlowBed(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b.drive(t, ctx)
	wait, limit := b.s.Config.RestoreWait, b.s.Config.RestoreLimit()
	if limit != b.s.Config.TransientWait || limit <= wait {
		t.Fatalf("limit %s", limit)
	}
	b.stillWaiting(t)
	for i := 0; time.Duration(i+1)*(wait-time.Minute) <= limit; i++ {
		b.advance(wait - time.Minute)
		b.mu.Lock()
		b.pods[2].UID = types.UID("uid-new-" + strconv.Itoa(i)) // a new placeholder each time
		b.mu.Unlock()
		b.waitProgress(t)
		b.stillWaiting(t)
	}
	b.advance(wait - time.Minute)
	if r := b.ended(t); r[0] != OutcomeCold || !strings.Contains(r[1], "its limit") {
		t.Fatalf("%v", r)
	}
}

// A driver that starts late (slot 0's placeholder scheduled last) or
// again (an agent restart) did not see the steps before it: its first look
// counts as one, so it does not end at once a wait that was advancing.
func TestDriveFreshDriverCountsItsFirstLook(t *testing.T) {
	b := newSlowBed(t)
	b.advance(b.s.Config.RestoreWait + time.Minute) // nobody drove meanwhile
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b.setInits(1, initFailed, corev1.ContainerState{}) // not busy: only the first look holds it
	b.drive(t, ctx)
	b.waitProgress(t)
	b.stillWaiting(t)
	b.advance(b.s.Config.RestoreWait + time.Second)
	if r := b.ended(t); r[0] != OutcomeCold {
		t.Fatalf("%v", r)
	}
}

// A driver that stopped in `restoring` (its agent restarted mid-restore)
// leaves the session there. A driver that finds it so waits while the
// restore may still be running, at most RestoreTimeout and RestoreWait
// from the start of the restore, then ends the session cold and deletes
// the placeholders: they never sit idle on their GPUs.
func TestDriveRestoringLeftByAStoppedDriverEndsCold(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	if moved, err := b.s.Mark(context.Background(), "sr-new", SessionPending, SessionRestoring); !moved || err != nil {
		t.Fatalf("mark %v %v", moved, err)
	}
	// Within the bound: the restore may still run; the driver waits.
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if out, detail, err := d.Drive(ctx, "sr-new", b.rec); err == nil || out == OutcomeCold {
		t.Fatalf("%s %s %v: a restore that may still run was ended", out, detail, err)
	}
	b.advance(24 * time.Hour)
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	if err != nil || out != OutcomeCold || len(eng.deleted) != 3 || len(eng.restored) != 0 {
		t.Fatalf("%s %s %v deleted %v restored %v", out, detail, err, eng.deleted, eng.restored)
	}
	if s, _ := b.s.Get(context.Background(), "sr-new"); s.State != SessionCold {
		t.Fatalf("session %s", s.State)
	}
}

// Driver A moves the session to restoring between driver B's read of it
// (pending) and B's expiry check. B's decision was made on a stale view:
// it must not end the restore A started, nor delete A's placeholders.
func TestDriveStalePendingViewDoesNotEndARestore(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	*pods = (*pods)[:2] // slot 2 not running yet: B waits
	calls := 0
	d.Pods = func(context.Context, string) ([]corev1.Pod, error) {
		calls++
		if calls == 2 {
			b.advance(b.s.Config.RestoreLimit() + time.Second)
			if moved, err := b.s.Mark(context.Background(), "sr-new", SessionPending, SessionRestoring); !moved || err != nil {
				t.Errorf("A mark %v %v", moved, err)
			}
		}
		return *pods, nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	out, detail, err := d.Drive(ctx, "sr-new", b.rec)
	s, _ := b.s.Get(context.Background(), "sr-new")
	if s.State != SessionRestoring || len(eng.deleted) != 0 || out == OutcomeCold {
		t.Fatalf("B: %s %q %v; session %s, deleted %v: a stale pending view ended a restore", out, detail, err, s.State, eng.deleted)
	}
}

// A restore that finished, its placeholders marked restored, but whose
// session was never marked (its driver stopped in between, or the mark
// failed): the next driver marks it restored, deletes nothing, and never
// ends it cold, however late it looks.
// A restore left restoring past its bound (its driver stopped) ends cold,
// and every pod of it is deleted, those that carry a restored mark too: a
// pod serves only once its session is restored and completed.
func TestDriveRestoringPastItsBoundDeletesEvenMarkedPods(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	if moved, err := b.s.Mark(context.Background(), "sr-new", SessionPending, SessionRestoring); !moved || err != nil {
		t.Fatalf("mark %v %v", moved, err)
	}
	for i := range *pods {
		(*pods)[i].Annotations["nvsnap.io/criu-restored"] = "marked"
	}
	b.advance(24 * time.Hour)
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	if err != nil || out != OutcomeCold || len(eng.deleted) != len(*pods) {
		t.Fatalf("%s %s %v deleted %v", out, detail, err, eng.deleted)
	}
}

// A driver's looks back off: while nothing advances, the wait doubles from
// Poll up to MaxPoll; while another driver restores, it looks every
// MaxPoll. Every placeholder's node drives, and each look reads the API.
func TestDriveBacksOffItsLooks(t *testing.T) {
	b, d, _, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	*pods = (*pods)[:2] // one slot not running: the driver waits
	d.Poll, d.MaxPoll = time.Second, 8*time.Second
	var slept []time.Duration
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	d.Sleep = func(_ context.Context, t time.Duration) error {
		slept = append(slept, t)
		if len(slept) == 6 {
			cancel()
			return context.Canceled
		}
		return nil
	}
	_, _, _ = d.Drive(ctx, "sr-new", b.rec)
	want := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second, 8 * time.Second, 8 * time.Second, 8 * time.Second}
	if fmt.Sprint(slept) != fmt.Sprint(want) {
		t.Fatalf("waits %v, want %v", slept, want)
	}

	if moved, err := b.s.Mark(context.Background(), "sr-new", SessionPending, SessionRestoring); !moved || err != nil {
		t.Fatalf("mark %v %v", moved, err)
	}
	slept = nil
	ctx, cancel = context.WithCancel(context.Background())
	defer cancel()
	_, _, _ = d.Drive(ctx, "sr-new", b.rec)
	for _, s := range slept {
		if s != 8*time.Second {
			t.Fatalf("restoring: waits %v, want every 8s", slept)
		}
	}
}

// operatorShape is the StatefulSet shape whose pods' init containers wait
// for their namespace's services by name, as an operator writes them.
var operatorShape = shape{name: "StatefulSet with namespace-naming inits", members: 3, indexed: 3, pods: func(ns, salt string) []corev1.Pod {
	pods := shapes[0].pods(ns, salt)
	for i := range pods {
		waitsForPeers(&pods[i])
		pods[i].Annotations[FingerprintAnnotation] = Fingerprint(&pods[i].Spec, pods[i].Namespace)
	}
	return pods
}}

// A capture of a namespace whose pods name it in their init containers'
// args restores into a new namespace: every member is admitted to its slot.
func TestRestoreIntoANewNamespaceWhosePodsNameIt(t *testing.T) {
	b := newSessionBed(t, operatorShape)
	b.rec.Namespace = "sr-src"
	var live []corev1.Pod
	for _, p := range operatorShape.pods("sr-new", "9") {
		sub := submitted(p, "sr-new")
		a, err := b.s.Admit(context.Background(), sub, b.rec, live)
		if err != nil || !a.Restore {
			t.Fatalf("%s: %+v %v", p.Name, a, err)
		}
		live = append(live, admittedIn(sub, b.rec.Key, a, p.Name))
	}
}

// A placeholder that advances on the first look past RestoreLimit does not
// extend the wait: the driver ends the session on that look, without
// recording the progress first.
func TestDriveProgressPastTheLimitEndsTheWaitOnThatLook(t *testing.T) {
	b := newSlowBed(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b.drive(t, ctx)
	wait, limit := b.s.Config.RestoreWait, b.s.Config.RestoreLimit()
	b.stillWaiting(t)
	i := 0
	for ; time.Duration(i+1)*(wait-time.Minute) <= limit; i++ {
		b.advance(wait - time.Minute)
		b.mu.Lock()
		b.pods[2].UID = types.UID("uid-new-" + strconv.Itoa(i))
		b.mu.Unlock()
		b.waitProgress(t)
		b.stillWaiting(t)
	}
	before, _ := b.s.Get(context.Background(), "sr-new")
	b.mu.Lock()
	b.pods[2].UID = types.UID("uid-new-" + strconv.Itoa(i)) // progress on the look past the limit
	b.mu.Unlock()
	b.advance(wait - time.Minute)
	if r := b.ended(t); r[0] != OutcomeCold || !strings.Contains(r[1], "its limit") {
		t.Fatalf("%v", r)
	}
	if s, _ := b.s.Get(context.Background(), "sr-new"); s != nil && before != nil && !s.ProgressAt.Equal(before.ProgressAt) {
		t.Fatalf("progress recorded at %s past the limit, before the session ended", s.ProgressAt)
	}
}

// A driver that read its pending session past its idle wait does not end
// it once admission claimed a slot since (a replacement pod admitted):
// the expiry is decided again on the session as written.
func TestDriveRechecksIdleExpiryAtTheFlip(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	*pods = (*pods)[:2] // slot 2 not running yet: the driver waits
	calls := 0
	d.Pods = func(context.Context, string) ([]corev1.Pod, error) {
		calls++
		if calls == 2 {
			b.advance(b.s.Config.RestoreWait + time.Second)
			at := b.clock().UTC().Format(time.RFC3339Nano)
			if err := b.s.update(context.Background(), "sr-new", func(d map[string]string) (bool, error) {
				d["claim.2"] = at
				return true, nil
			}); err != nil {
				t.Errorf("claim: %v", err)
			}
		}
		return *pods, nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	out, detail, err := d.Drive(ctx, "sr-new", b.rec)
	s, _ := b.s.Get(context.Background(), "sr-new")
	if s.State != SessionPending || len(eng.deleted) != 0 || out == OutcomeCold {
		t.Fatalf("%s %q %v; session %s (%s), deleted %v: a stale idle view ended a session admission had advanced", out, detail, err, s.State, s.Reason, eng.deleted)
	}
}

// A driver that read its session, then saw the namespace's session reset
// for another record or claim before it began the restore, does not move
// the new session to restoring or restore into it with what it read.
func TestDriveBeginRestoreIsFencedOnTheSessionItRead(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	calls := 0
	d.Pods = func(context.Context, string) ([]corev1.Pod, error) {
		calls++
		if calls == 2 {
			if err := b.s.Reset(context.Background(), "sr-new", "ns2-newer", "claim-new"); err != nil {
				t.Errorf("reset: %v", err)
			}
		}
		return *pods, nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	out, detail, err := d.Drive(ctx, "sr-new", b.rec)
	s, _ := b.s.Get(context.Background(), "sr-new")
	if len(eng.restored) != 0 || s.State != SessionPending || s.Record != "ns2-newer" {
		t.Fatalf("%s %q %v; session %s of %s, restored %v: a superseded driver began a restore", out, detail, err, s.State, s.Record, eng.restored)
	}
}

// seenSession is namespace ns's session as a driver reads it.
func seenSession(t *testing.T, b *sessionBed, ns string) *Session {
	t.Helper()
	s, err := b.s.Get(context.Background(), ns)
	if err != nil || s == nil {
		t.Fatalf("session %v %v", s, err)
	}
	return s
}

// A controller scaled after its pods were admitted no longer matches the
// capture: the driver reads /scale again before it restores and ends the
// session cold instead of restoring a shape the capture does not have.
func TestDriveRechecksScaleBeforeTheRestore(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	b.scale.mu.Lock()
	b.scale.replicas["worker"] = 3
	b.scale.mu.Unlock()
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	if out != OutcomeCold || len(eng.restored) != 0 || !strings.Contains(detail, "wants 3 pods, the capture has 2") {
		t.Fatalf("%s %q %v; restored %v: a restore ran for a controller scaled since admission", out, detail, err, eng.restored)
	}
}

// A controller deleted while its placeholders still run has no count to
// match: the restore-time /scale check fails closed, unlike admission's,
// where a controller not created yet is pending.
func TestDriveRestoreScaleCheckFailsClosedOnAMissingController(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	b.scale.mu.Lock()
	delete(b.scale.replicas, "worker")
	b.scale.mu.Unlock()
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	if out != OutcomeCold || len(eng.restored) != 0 {
		t.Fatalf("%s %q %v; restored %v: a restore ran for a controller that is gone", out, detail, err, eng.restored)
	}
}

// An attempt that lost the namespace (its session expired and was ended,
// or was reset, and a newer attempt of the same record has it) changes
// nothing of the newer attempt, whatever it does next. Each row is one of
// the stale attempt's writes or deletes, on its success or failure path;
// ownership moves (the newer attempt's session is opened, and, where it
// restores, begun) right before that write. Every row then checks the
// newer attempt's session, as a whole, its placeholders, and the
// record's restored pods (RecordRestored).
func TestDriveStaleAttemptLeavesTheNewerOneAlone(t *testing.T) {
	const ns = "sr-new"
	bg := context.Background()
	// newer opens the newer attempt's session; begin also starts its
	// restore.
	newer := func(t *testing.T, b *sessionBed, expire, begin bool) {
		if expire {
			if _, err := b.s.FlipCold(bg, ns, "the restore session expired"); err != nil {
				t.Errorf("expire: %v", err)
			}
		}
		if err := b.s.Reset(bg, ns, b.rec.Key, "claim-newer"); err != nil {
			t.Errorf("reset: %v", err)
		}
		if !begin {
			return
		}
		if moved, err := b.s.BeginRestore(bg, ns, seenSession(t, b, ns), "newer"); err != nil || !moved {
			t.Errorf("newer attempt's restore: %v %v", moved, err)
		}
	}
	for _, tc := range []struct {
		name string
		// set arranges the stale attempt's path and when ownership moves
		// (moved); it returns a hook run on each pod list (call n). The
		// first list after the move ends the drive with an error: the
		// stale attempt's write is done, and a later look would drive the
		// newer session as its own.
		set func(t *testing.T, b *sessionBed, eng *fakeRestorer, pods *[]corev1.Pod, moved func()) func(n int)
	}{
		{"success: mark the session restored, record the restored pods", func(t *testing.T, b *sessionBed, eng *fakeRestorer, _ *[]corev1.Pod, moved func()) func(int) {
			eng.onRestore = func() { newer(t, b, true, true); moved() }
			return func(int) {}
		}},
		{"failure: end the session cold, delete its placeholders", func(t *testing.T, b *sessionBed, eng *fakeRestorer, _ *[]corev1.Pod, moved func()) func(int) {
			eng.err = errors.New("restore failed")
			eng.onRestore = func() { newer(t, b, true, true); moved() }
			return func(int) {}
		}},
		{"failure: replace placeholders (session back to pending, deletes)", func(t *testing.T, b *sessionBed, eng *fakeRestorer, pods *[]corev1.Pod, moved func()) func(int) {
			eng.err = &ReplacePlaceholders{Pods: []string{ns + "/" + (*pods)[0].Name}, Cause: errors.New("address collision")}
			eng.onRestore = func() { newer(t, b, true, true); moved() }
			return func(int) {}
		}},
		{"failure: a replacement naming other pods ends cold, delete", func(t *testing.T, b *sessionBed, eng *fakeRestorer, pods *[]corev1.Pod, moved func()) func(int) {
			eng.err = &ReplacePlaceholders{Pods: []string{ns + "/not-a-placeholder"}, Cause: errors.New("address collision")}
			eng.onRestore = func() { newer(t, b, true, true); moved() }
			return func(int) {}
		}},
		{"waiting on placeholders being replaced: delete them", func(t *testing.T, b *sessionBed, _ *fakeRestorer, pods *[]corev1.Pod, moved func()) func(int) {
			if ok, err := b.s.BeginRestore(bg, ns, seenSession(t, b, ns), "old"); err != nil || !ok {
				t.Fatalf("begin: %v %v", ok, err)
			}
			(*pods)[0].UID = "uid-replaced"
			p := (*pods)[0]
			if _, ok, err := b.s.Replace(bg, ns, b.rec.Key, "old", []int{0}, []string{string(p.UID)}, "address collision", MaxReplacements); err != nil || !ok {
				t.Fatalf("replace: %v %v", ok, err)
			}
			return func(n int) {
				if n == 2 { // the first look records progress; the second deletes
					newer(t, b, false, false)
					moved()
				}
			}
		}},
		{"waiting: record progress on the session", func(t *testing.T, b *sessionBed, _ *fakeRestorer, _ *[]corev1.Pod, moved func()) func(int) {
			return func(n int) {
				if n == 1 {
					newer(t, b, false, false)
					moved()
				}
			}
		}},
		{"decided cold before the restore: delete its placeholders", func(t *testing.T, b *sessionBed, _ *fakeRestorer, _ *[]corev1.Pod, moved func()) func(int) {
			b.scale.mu.Lock()
			b.scale.replicas["worker"] = 3
			b.scale.mu.Unlock()
			lists := 0
			return func(int) {
				// The scale check runs on the second look (the first
				// records progress); its cold decision's delete lists
				// the pods once more.
				if lists++; lists == 3 {
					newer(t, b, false, true)
					moved()
				}
			}
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b, d, eng, pods := driverBed(t)
			admitAll(t, b, ns, pods)
			var snap map[string]string
			deletesAt, movedAt, calls := -1, 0, 0
			moved := func() {
				movedAt = calls
				cm, err := b.kc.CoreV1().ConfigMaps(b.s.Namespace).Get(bg, SessionName(ns), metav1.GetOptions{})
				if err != nil {
					t.Fatalf("newer session: %v", err)
				}
				snap = maps.Clone(cm.Data)
				_, deletesAt = eng.counts()
			}
			hook := tc.set(t, b, eng, pods, moved)
			d.Pods = func(context.Context, string) ([]corev1.Pod, error) {
				calls++
				if snap != nil && calls > movedAt {
					return nil, errors.New("the test ends the drive")
				}
				hook(calls)
				return *pods, nil
			}
			ctx, cancel := context.WithTimeout(bg, 2*time.Second)
			defer cancel()
			out, detail, err := d.Drive(ctx, ns, b.rec)
			if snap == nil {
				t.Fatalf("%s %q %v: ownership never moved", out, detail, err)
			}
			cm, gerr := b.kc.CoreV1().ConfigMaps(b.s.Namespace).Get(bg, SessionName(ns), metav1.GetOptions{})
			if gerr != nil {
				t.Fatal(gerr)
			}
			_, deletes := eng.counts()
			eng.mu.Lock()
			recorded := eng.recorded
			eng.mu.Unlock()
			if !maps.Equal(cm.Data, snap) {
				t.Errorf("the newer attempt's session changed:\n was %v\n now %v", snap, cm.Data)
			}
			if deletes != deletesAt {
				t.Errorf("%d placeholders deleted after the newer attempt had them", deletes-deletesAt)
			}
			if recorded != 0 {
				t.Errorf("the stale attempt recorded its restored pods on the record")
			}
			// Its own decision never landed: it reports none.
			if strings.HasPrefix(tc.name, "failure:") && (out == OutcomeCold || out == OutcomeRestored) {
				t.Errorf("the stale attempt reported %s %q for the newer attempt's namespace", out, detail)
			}
		})
	}
}

// A throttled /scale read before the restore (HTTP 429) is read again,
// not taken for a changed controller: the restore runs once it reads.
func TestDriveRetriesAThrottledScaleRead(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	b.scale.mu.Lock()
	b.scale.errs = []error{apierrors.NewTooManyRequests("slow down", 1)}
	b.scale.mu.Unlock()
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	restores, deletes := eng.counts()
	if err != nil || out != OutcomeRestored || restores != 1 || deletes != 0 {
		t.Fatalf("%s %q %v; %d restores, %d deletes: one 429 ended the restore", out, detail, err, restores, deletes)
	}
}

// A driver restores only from the session it started under: a session
// opened again for a newer capture of the same record (Reset) restores
// that capture's checkpoints, which the driver's record does not hold.
// The driver stops, and the record is read again by the next one.
func TestDriveStopsWhenTheSessionIsOpenedAgain(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	looks := 0
	d.Pods = func(context.Context, string) ([]corev1.Pod, error) {
		if looks++; looks == 1 {
			if err := b.s.Reset(context.Background(), "sr-new", b.rec.Key, "claim-newer"); err != nil {
				t.Fatal(err)
			}
		}
		return *pods, nil
	}
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	restores, deletes := eng.counts()
	if err != nil || out != OutcomeElsewhere || restores != 0 || deletes != 0 {
		t.Fatalf("%s %q %v; %d restores, %d deletes: the driver restored a newer session from its older record", out, detail, err, restores, deletes)
	}
	if s, _ := b.s.Get(context.Background(), "sr-new"); s.State != SessionPending || s.Claim != "claim-newer" {
		t.Fatalf("the newer session is %s for claim %q", s.State, s.Claim)
	}
}

// A cold session's pods, restored-marked ones too, are deleted by every
// driver that reads it: a delete that failed once is tried again.
func TestDriveColdSessionDeletesItsMarkedPodsAgain(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	for i := range *pods {
		(*pods)[i].Annotations["nvsnap.io/criu-restored"] = "marked"
	}
	if moved, err := b.s.Mark(context.Background(), "sr-new", SessionPending, SessionCold); !moved || err != nil {
		t.Fatalf("mark %v %v", moved, err)
	}
	for run := 1; run <= 2; run++ {
		out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
		if err != nil || out != OutcomeCold || len(eng.deleted) != run*len(*pods) {
			t.Fatalf("run %d: %s %s %v deleted %v", run, out, detail, err, eng.deleted)
		}
	}
}

// A restored session whose pods were never made to serve (its driver
// stopped between EndRestore and Complete) is completed by the next
// driver, within RestoreWait of the decision.
func TestDriveRestoredButNeverCompletedIsCompletedByTheNextDriver(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	restoredUncompleted(t, b, ns, *pods)
	out, detail, err := d.Drive(context.Background(), ns, b.rec)
	s, _ := b.s.Get(context.Background(), ns)
	if _, deletes := eng.counts(); err != nil || out != OutcomeRestored || eng.completed != 1 || eng.recorded != 1 || deletes != 0 || s.CompletedAt.IsZero() {
		t.Fatalf("%s %q %v; completed %d recorded %d deleted %d; session completed %v", out, detail, err, eng.completed, eng.recorded, deletes, s.CompletedAt)
	}
}

// Past RestoreWait, a restored session nobody completed ends cold, and
// every pod of it, restored ones too, is deleted.
func TestDriveRestoredButNeverCompletedEndsColdPastItsBound(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	restoredUncompleted(t, b, ns, *pods)
	for i := range *pods {
		(*pods)[i].Annotations["nvsnap.io/criu-restored"] = "marked"
	}
	b.advance(b.s.Config.RestoreWait + time.Minute)
	out, detail, err := d.Drive(context.Background(), ns, b.rec)
	if err != nil || out != OutcomeCold || len(eng.deleted) != len(*pods) || eng.completed != 0 {
		t.Fatalf("past its bound: %s %q %v deleted %v completed %d", out, detail, err, eng.deleted, eng.completed)
	}
}

// A Complete that fails for a reason that may pass leaves the session
// restored, its pods kept: the next driver completes it.
func TestDriveTransientCompleteFailureLeavesItForTheNextDriver(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	eng.completeErr = apierrors.NewTooManyRequests("throttled", 1)
	out, _, err := d.Drive(context.Background(), ns, b.rec)
	s, _ := b.s.Get(context.Background(), ns)
	if _, deletes := eng.counts(); err == nil || out != "" || deletes != 0 || s.State != SessionRestored {
		t.Fatalf("%s %v; %d deleted; session %s", out, err, deletes, s.State)
	}
	eng.completeErr = nil
	out, detail, err := d.Drive(context.Background(), ns, b.rec)
	if s, _ := b.s.Get(context.Background(), ns); err != nil || out != OutcomeRestored || s.CompletedAt.IsZero() {
		t.Fatalf("next driver: %s %q %v", out, detail, err)
	}
}

// restoredUncompleted moves ns's session to restored by an attempt that
// then stopped, its restored cohort the pods of pods, by slot.
func restoredUncompleted(t *testing.T, b *sessionBed, ns string, pods []corev1.Pod) {
	t.Helper()
	restoredUncompletedAs(t, b, ns, slotUIDs(pods))
}

// slotUIDs are the UIDs of pods ordered by their slot.
func slotUIDs(pods []corev1.Pod) []string {
	out := make([]string, len(pods))
	for _, p := range pods {
		if i, err := strconv.Atoi(p.Annotations[SlotAnnotation]); err == nil && i < len(out) {
			out[i] = string(p.UID)
		}
	}
	return out
}

// restoredUncompletedAs is restoredUncompleted with the cohort recorded
// as uids.
func restoredUncompletedAs(t *testing.T, b *sessionBed, ns string, uids []string) {
	t.Helper()
	sess := seenSession(t, b, ns)
	if moved, err := b.s.BeginRestore(context.Background(), ns, sess, "stopped"); !moved || err != nil {
		t.Fatalf("begin %v %v", moved, err)
	}
	mine := *sess
	mine.State, mine.Restorer, mine.Restored = SessionRestoring, "stopped", uids
	if moved, err := b.s.EndRestore(context.Background(), ns, &mine, SessionRestored, ""); !moved || err != nil {
		t.Fatalf("end %v %v", moved, err)
	}
}

// A completed restored session is done: no driver touches it.
func TestDriveCompletedSessionIsLeftAlone(t *testing.T) {
	const ns = "sr-new"
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, ns, pods)
	if out, detail, err := d.Drive(context.Background(), ns, b.rec); err != nil || out != OutcomeRestored {
		t.Fatalf("restore: %s %q %v", out, detail, err)
	}
	b.advance(b.s.Config.RestoreWait + time.Hour)
	out, detail, err := d.Drive(context.Background(), ns, b.rec)
	if _, deletes := eng.counts(); err != nil || out != OutcomeElsewhere || deletes != 0 || eng.completed != 1 || eng.recorded != 1 {
		t.Fatalf("%s %q %v; %d deleted, %d completed, %d recorded", out, detail, err, deletes, eng.completed, eng.recorded)
	}
}

// The write that marks the session restored may fail: with its reply lost
// (it landed), or not landed at all once. Either way the restore is
// completed, never reported restored with its pods unserved.
func TestDriveCompletesWhenTheRestoredWriteFails(t *testing.T) {
	for _, landed := range []bool{true, false} {
		t.Run(fmt.Sprintf("landed=%v", landed), func(t *testing.T) {
			const ns = "sr-new"
			b, d, eng, pods := driverBed(t)
			admitAll(t, b, ns, pods)
			failed := false
			b.kc.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
				cm, _ := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
				if failed || cm == nil || cm.Data["state"] != SessionRestored {
					return false, nil, nil
				}
				failed = true
				if landed {
					if err := b.kc.Tracker().Update(corev1.SchemeGroupVersion.WithResource("configmaps"), cm, cm.Namespace); err != nil {
						t.Fatal(err)
					}
				}
				return true, nil, apierrors.NewServiceUnavailable("etcd")
			})
			out, detail, err := d.Drive(context.Background(), ns, b.rec)
			s, _ := b.s.Get(context.Background(), ns)
			if !failed || err != nil || out != OutcomeRestored || eng.completed != 1 || s.State != SessionRestored || s.CompletedAt.IsZero() {
				t.Fatalf("failed %v: %s %q %v; completed %d, session %s completed %v", failed, out, detail, err, eng.completed, s.State, s.CompletedAt)
			}
		})
	}
}

// Every placeholder's own controller is checked before the restore, not
// one per controller key: two ReplicaSet revisions of one Deployment
// share the key (StableName), and the second one's count is the one that
// changed.
func TestDriveChecksTheScaleOfEveryOwner(t *testing.T) {
	b := newSessionBed(t, shapes[2])
	pods := &[]corev1.Pod{}
	eng := &fakeRestorer{}
	d := &RestoreDriver{Sessions: b.s, Engine: eng, Poll: time.Millisecond,
		Pods: func(context.Context, string) ([]corev1.Pod, error) { return *pods, nil }}
	for _, p := range shapes[2].pods("sr-new", "9") {
		ref := metav1.GetControllerOf(&p)
		slot := mustSlot(t, b.s.Config, &p)
		b.scale.replicas[ref.Name] = int32(b.rec.Controllers[slot.ControllerKey()])
	}
	admitAll2 := func() {
		for i, p := range shapes[2].pods("sr-new", "9") {
			sub := submitted(p, "sr-new")
			a, err := b.s.Admit(context.Background(), sub, b.rec, *pods)
			if err != nil || !a.Restore {
				t.Fatalf("admit %d: %+v %v", i, a, err)
			}
			*pods = append(*pods, admittedIn(sub, b.rec.Key, a, p.Name))
		}
	}
	admitAll2()
	// The second frontend placeholder belongs to a newer revision, scaled
	// to one pod: the capture has two.
	moved := false
	for i := range *pods {
		p := &(*pods)[i]
		if strings.HasPrefix(p.Name, "frontend-") && !moved && p.Name != (*pods)[0].Name {
			p.OwnerReferences[0].Name = "frontend-6e9a9"
			p.Labels["pod-template-hash"] = "6e9a9"
			moved = true
		}
	}
	if !moved || !strings.HasPrefix((*pods)[0].Name, "frontend-") {
		t.Fatalf("fixture: no second frontend placeholder in %v", *pods)
	}
	b.scale.replicas["frontend-6e9a9"] = 1
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	if restores, _ := eng.counts(); out != OutcomeCold || restores != 0 || !strings.Contains(detail, "frontend-6e9a9") {
		t.Fatalf("%s %q %v; %d restores: a revision whose count differs from the capture's was not read", out, detail, err, restores)
	}
}

// The write that records the completion may fail once (lost reply, or not
// landed): the restore is still reported restored and recorded, and the
// session is completed, so its bound never ends serving pods cold.
func TestDriveCompletesWhenTheCompletedWriteFails(t *testing.T) {
	for _, landed := range []bool{true, false} {
		t.Run(fmt.Sprintf("landed=%v", landed), func(t *testing.T) {
			b, d, eng, pods := driverBed(t)
			admitAll(t, b, "sr-new", pods)
			failed := false
			b.kc.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
				cm, _ := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
				if failed || cm == nil || cm.Data[completedKey] == "" {
					return false, nil, nil
				}
				failed = true
				if landed {
					if err := b.kc.Tracker().Update(corev1.SchemeGroupVersion.WithResource("configmaps"), cm, cm.Namespace); err != nil {
						t.Fatal(err)
					}
				}
				return true, nil, apierrors.NewTooManyRequests("throttled", 1)
			})
			out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
			s, _ := b.s.Get(context.Background(), "sr-new")
			cm, _ := b.kc.CoreV1().ConfigMaps(b.s.Namespace).Get(context.Background(), SessionName("sr-new"), metav1.GetOptions{})
			t.Logf("%v", cm.Data)
			if !failed || err != nil || out != OutcomeRestored || eng.recorded != 1 || s.CompletedAt.IsZero() {
				t.Fatalf("failed %v: %s %q %v; recorded %d, completed %v", failed, out, detail, err, eng.recorded, s.CompletedAt)
			}
		})
	}
}
