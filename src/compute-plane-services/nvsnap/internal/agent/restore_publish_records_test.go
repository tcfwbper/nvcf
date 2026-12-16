// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	"errors"
	goruntime "runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// homedOnItsAttemptRecord sets up attempt token of leader homed on its
// attempt record (beginAttemptToken), with a group record holding the
// counters a committed restore clears.
func homedOnItsAttemptRecord(t *testing.T) (*criuAutoRestorer, *k8sfake.Clientset, *corev1.Pod, string, string) {
	t.Helper()
	c, kc, leader := groupFixture(t)
	setRecord(t, kc, map[string]string{"stalls": "2", "replacements": "1", groupNodeRefusalsKey: "3"})
	token := newAttemptHead(leader)
	home := attemptRecordName("k1")
	if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Create(context.Background(), &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: home, Namespace: "nvsnap-system"},
		Data:       map[string]string{groupAttemptKey(leader): token},
	}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.begun.Store(token, attemptBegun{home: home})
	return c, kc, leader, token, home
}

// rev4187 review F1. An attempt homed on its attempt record commits on
// that record alone. A commit refused there (a takeover just before its
// compare-and-swap) leaves the group record exactly as it was: no
// restored pods, no history, the counters that stop a failing restore
// untouched. Nothing of the group record is written before the commit.
func TestRestorePublish_AFailedCommitLeavesTheGroupRecordAlone(t *testing.T) {
	c, kc, leader, token, home := homedOnItsAttemptRecord(t)
	before := recordData(kc, criuGroupConfigMapName("k1"))
	// Reactors run last-prepended first: this check runs after the hook
	// below, so the update the hook raced conflicts.
	apiPreconditions(kc)
	var once sync.Once
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap).Name != home {
			return false, nil, nil
		}
		once.Do(func() {
			// Another leader of the instance takes it over on the home
			// record just before this compare-and-swap.
			o, _ := kc.Tracker().Get(gvr, "nvsnap-system", home)
			x := o.(*corev1.ConfigMap).DeepCopy()
			x.Data[groupAttemptKey(leader)] = "fn/uid-newer@" + time.Now().UTC().Format(time.RFC3339) + "#9"
			x.ResourceVersion = "takeover"
			_ = kc.Tracker().Update(gvr, x, "nvsnap-system")
		})
		return false, nil, nil
	})
	apiPreconditions(kc) // ahead of the hook: the first try's own check passes
	err := c.commitGroupRestore(context.Background(), "k1", leader, token)
	if !errors.Is(err, errAttemptSuperseded) {
		t.Fatalf("commit = %v, want superseded", err)
	}
	if d := recordChanged(before, recordData(kc, criuGroupConfigMapName("k1"))); len(d) != 0 {
		t.Errorf("an uncommitted restore changed the group record: %v", d)
	}
}

// After a commit on the attempt record, the group record names the pods
// and records the history, as bookkeeping. A takeover seen there then
// does not undo the committed restore: it is logged, and the group
// record is left to the newer attempt.
func TestRestorePublish_TheGroupRecordIsBookkeepingAfterACommitOnTheAttemptRecord(t *testing.T) {
	ctx := context.Background()
	t.Run("written", func(t *testing.T) {
		c, kc, leader, token, _ := homedOnItsAttemptRecord(t)
		now := time.Now()
		if err := c.commitGroupRestore(ctx, "k1", leader, token); err != nil {
			t.Fatal(err)
		}
		if d := recordData(kc, criuGroupConfigMapName("k1")); d[groupRestoredPodsKey] != "" || d["stalls"] != "2" {
			t.Fatalf("the commit wrote the group record: %v", d)
		}
		if recordErr := c.recordGroupRestore(ctx, "k1", leader, token, "c0", "uid-r0/engine", leader.UID, time.Second, now, logrus.NewEntry(logrus.New())); recordErr != nil {
			t.Fatal(recordErr)
		}
		d := recordData(kc, criuGroupConfigMapName("k1"))
		if d[groupRestoredPodsKey] != "uid-r0/engine" || d[groupRestoresKey] == "" || d["stalls"] != "" {
			t.Errorf("after the commit the group record holds restoredPods=%q restores=%q stalls=%q; want the pods, a history entry, no stalls",
				d[groupRestoredPodsKey], d[groupRestoresKey], d["stalls"])
		}
	})
	t.Run("taken over since", func(t *testing.T) {
		c, kc, leader, token, _ := homedOnItsAttemptRecord(t)
		now := time.Now()
		if err := c.commitGroupRestore(ctx, "k1", leader, token); err != nil {
			t.Fatal(err)
		}
		setRecord(t, kc, map[string]string{groupAttemptKey(leader): "fn/uid-newer@" + now.UTC().Format(time.RFC3339) + "#9"})
		before := recordData(kc, criuGroupConfigMapName("k1"))
		lg := logrus.New()
		buf := &syncBuffer{}
		lg.SetOutput(buf)
		if recordErr := c.recordGroupRestore(ctx, "k1", leader, token, "c0", "uid-r0/engine", leader.UID, time.Second, now, logrus.NewEntry(lg)); recordErr != nil {
			t.Fatal(recordErr)
		}
		if d := recordChanged(before, recordData(kc, criuGroupConfigMapName("k1"))); len(d) != 0 {
			t.Errorf("a group record taken over since was written: %v", d)
		}
		if !strings.Contains(buf.String(), "another restore of the instance holds the capture's record") {
			t.Errorf("the takeover was not logged: %s", buf.String())
		}
	})
	// rev4187 review (round 4): a group record the leader may not act
	// under (groupKeyRefusal: another configuration's) gets nothing of
	// the restore, as endGroup writes nothing there either.
	t.Run("another configuration's", func(t *testing.T) {
		c, kc, leader, token, _ := homedOnItsAttemptRecord(t)
		now := time.Now()
		if err := c.commitGroupRestore(ctx, "k1", leader, token); err != nil {
			t.Fatal(err)
		}
		other := leader.DeepCopy()
		other.Annotations[cacheURIAnnotation] = "cache://another-configuration"
		before := recordData(kc, criuGroupConfigMapName("k1"))
		lg := logrus.New()
		buf := &syncBuffer{}
		lg.SetOutput(buf)
		if recordErr := c.recordGroupRestore(ctx, "k1", other, token, "c0", "uid-r0/engine", other.UID, time.Second, now, logrus.NewEntry(lg)); recordErr != nil {
			t.Fatal(recordErr)
		}
		after := recordData(kc, criuGroupConfigMapName("k1"))
		if d := recordChanged(before, after); len(d) != 0 || after["stalls"] != "2" {
			t.Errorf("another configuration's group record was written: %v stalls=%q", d, after["stalls"])
		}
		if !strings.Contains(buf.String(), "may not act under the capture's record") {
			t.Errorf("the refusal was not logged: %s", buf.String())
		}
	})
	// Homed on the group record, the commit writes its fence alone; the
	// pods, the history and the cleared counters are bookkeeping after it.
	t.Run("homed on the group record", func(t *testing.T) {
		c, kc, leader := groupFixture(t)
		setRecord(t, kc, map[string]string{"stalls": "2", "replacements": "1"})
		ok, token, err := c.beginAttemptToken(ctx, "k1", leader)
		if err != nil || !ok {
			t.Fatalf("begin = %v, %v", ok, err)
		}
		if home := c.attemptHome("k1", token); home != criuGroupConfigMapName("k1") {
			t.Fatalf("homed on %s", home)
		}
		now := time.Now()
		if err := c.commitGroupRestore(ctx, "k1", leader, token); err != nil {
			t.Fatal(err)
		}
		if d := recordData(kc, criuGroupConfigMapName("k1")); d[groupRestoredPodsKey] != "" || d[groupRestoresKey] != "" || d["stalls"] != "2" || d["replacements"] != "1" {
			t.Fatalf("the commit wrote more than its fence: %v", d)
		}
		if recordErr := c.recordGroupRestore(ctx, "k1", leader, token, "c0", "uid-r0/engine", leader.UID, time.Second, now, logrus.NewEntry(logrus.New())); recordErr != nil {
			t.Fatal(recordErr)
		}
		d := recordData(kc, criuGroupConfigMapName("k1"))
		if d[groupRestoredPodsKey] != "uid-r0/engine" || d[groupRestoresKey] == "" || d["stalls"] != "" {
			t.Errorf("after the commit the group record holds restoredPods=%q restores=%q stalls=%q; want the pods, a history entry, no stalls",
				d[groupRestoredPodsKey], d[groupRestoresKey], d["stalls"])
		}
	})
}

// rev4187 review F1b. A lone restore whose commit (the mark) fails after
// its group record step landed leaves no history and no cleared counter:
// the step wrote only restoredPods, and its undo put that back.
func TestRestorePublish_AnUndoneLoneRestoreLeavesNoHistory(t *testing.T) {
	base := runLoneSweep(t, 0, faultError)
	mark := nthWrite(base.writes, isMark)
	r := runLoneSweep(t, mark, faultError)
	if observedRestored(r.logs) {
		t.Fatal("observed restored although its mark failed")
	}
	if r.group[groupRestoresKey] != seededCounters[groupRestoresKey] || r.group[groupRestoredPodsKey] != "" ||
		r.group["replacements"] != "1" || r.group[groupNodeRefusalsKey] != "3" || r.group["stalls"] != "3" {
		t.Errorf("an undone lone restore left restores=%q restoredPods=%q replacements=%q nodeRefusals=%q stalls=%q on the group record; want the seeded history and counters, one stall more",
			r.group[groupRestoresKey], r.group[groupRestoredPodsKey], r.group["replacements"], r.group[groupNodeRefusalsKey], r.group["stalls"])
	}
	if d := recordChanged(r.before, r.group); len(d) != 0 {
		t.Errorf("an undone lone restore changed the group record: %v", d)
	}
}

// An undo that panics does not stop the others nor the restore's end:
// each undo runs under its own recover, and the panic does not escape the
// publication's failure path.
func TestRestorePublish_EachUndoRunsUnderItsOwnRecover(t *testing.T) {
	c := &criuAutoRestorer{a: &Agent{}}
	var ran []string
	var failedWith error
	pub := c.beginPublish(context.Background(), publishEnd{failed: func(cause error) { failedWith = cause }}, logrus.NewEntry(logrus.New()))
	_ = pub.step(func() error { return nil }, func() { ran = append(ran, "first") })
	_ = pub.step(func() error { return nil }, func() { ran = append(ran, "second"); panic("undo fault") })
	_ = pub.step(func() error { return errors.New("third refused") }, func() { ran = append(ran, "third") })
	escaped := func() (v any) {
		defer func() { v = recover() }()
		pub.undoUnlessCommitted()
		return nil
	}()
	if escaped != nil {
		t.Fatalf("an undo's panic escaped the failure path: %v", escaped)
	}
	if want := []string{"third", "second", "first"}; !slices.Equal(ran, want) {
		t.Errorf("undos ran %v, want %v", ran, want)
	}
	if failedWith == nil || failedWith.Error() != "third refused" {
		t.Errorf("the restore ended with %v, want the step's error", failedWith)
	}
}

// rehomeOnTheAttemptRecord moves the running attempt of f's leader, begun
// on the group record, to its key's attempt record, as beginAttemptToken
// homes an attempt whose leader may not act under the group record: its
// entry and lease leave the group record for the attempt record.
func rehomeOnTheAttemptRecord(t *testing.T, f *publishFixture) {
	t.Helper()
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	var token string
	f.c.begun.Range(func(k, _ any) bool { token = k.(string); return false })
	if token == "" {
		t.Fatal("no attempt begun")
	}
	o, err := f.kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
	if err != nil {
		t.Fatal(err)
	}
	grp := o.(*corev1.ConfigMap).DeepCopy()
	k := groupAttemptKey(f.leader)
	rec := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: attemptRecordName("k1"), Namespace: "nvsnap-system",
		Labels: map[string]string{attemptRecordLabel: "true"}},
		Data: map[string]string{k: grp.Data[k], leaseKey(token): grp.Data[leaseKey(token)]}}
	if err := f.kc.Tracker().Add(rec); err != nil {
		t.Fatal(err)
	}
	delete(grp.Data, k)
	delete(grp.Data, leaseKey(token))
	if err := f.kc.Tracker().Update(gvr, grp, "nvsnap-system"); err != nil {
		t.Fatal(err)
	}
	f.c.begun.Store(token, attemptBegun{home: attemptRecordName("k1")})
}

// homedGroupRun is one group restore homed on its attempt record whose
// commit is taken over when takeover is set: the update of the attempt
// record commitGroupRestore sends finds another leader's entry there.
type homedGroupRun struct {
	logs          string
	before, after map[string]string
	homeUpdates   int
}

func runHomedGroupRestore(t *testing.T, takeover bool) homedGroupRun {
	t.Helper()
	shortPublishRetries(t)
	f := newPublishFixture(t, nil, nil)
	uidDeleteKube(f.kc)
	logs := loggedTo(f.c.a)
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	var run homedGroupRun
	var mu sync.Mutex
	armed := false
	apiPreconditions(f.kc)
	f.kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap).Name != attemptRecordName("k1") {
			return false, nil, nil
		}
		mu.Lock()
		defer mu.Unlock()
		if !armed {
			return false, nil, nil
		}
		run.homeUpdates++
		stack := make([]byte, 1<<16)
		stack = stack[:goruntime.Stack(stack, false)]
		if takeover && bytes.Contains(stack, []byte("commitGroupRestore")) {
			takeover = false
			o, _ := f.kc.Tracker().Get(gvr, "nvsnap-system", attemptRecordName("k1"))
			x := o.(*corev1.ConfigMap).DeepCopy()
			x.Data[groupAttemptKey(f.leader)] = "fn/uid-newer@" + time.Now().UTC().Format(time.RFC3339) + "#9"
			x.ResourceVersion = "takeover"
			_ = f.kc.Tracker().Update(gvr, x, "nvsnap-system")
		}
		return false, nil, nil
	})
	apiPreconditions(f.kc)
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		rehomeOnTheAttemptRecord(t, f)
		run.before = recordData(f.kc, criuGroupConfigMapName("k1"))
		mu.Lock()
		armed = true
		mu.Unlock()
		return &GroupRestoreResult{}, nil
	}
	f.run(t)
	run.after = recordData(f.kc, criuGroupConfigMapName("k1"))
	run.logs = logs.String()
	return run
}

// rev4187 review F1, end to end: a group restore homed on its attempt
// record commits there, and names its pods on the group record only
// after. Its commit taken over leaves the group record as it was before
// the publication: nothing of it is written ahead of the compare-and-swap.
func TestRestorePublish_AGroupRestoreHomedOnItsAttemptRecordWritesTheGroupRecordOnlyAfterItsCommit(t *testing.T) {
	base := runHomedGroupRestore(t, false)
	if !observedRestored(base.logs) || base.homeUpdates == 0 {
		t.Fatalf("the unfaulted run: restored=%v after %d updates of its home record; want restored", observedRestored(base.logs), base.homeUpdates)
	}
	if base.after[groupRestoredPodsKey] == "" || base.after[groupRestoresKey] == "" {
		t.Fatalf("the committed restore did not name its pods and history on the group record: %v", base.after)
	}
	run := runHomedGroupRestore(t, true)
	if observedRestored(run.logs) {
		t.Fatalf("its commit taken over, the restore was observed restored")
	}
	if d := recordChanged(run.before, run.after); len(d) != 0 {
		t.Errorf("a restore whose commit was taken over changed the group record: %v", d)
	}
}
