// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
)

// refusedAttempt begins an attempt of f's leader that the group record
// refuses (its checkpoint is not the record's), so it runs on the key's
// attempt record (beginAttemptToken): the leader and its token.
func refusedAttempt(t *testing.T, f *publishFixture) (*corev1.Pod, string, bool) {
	t.Helper()
	l1 := f.leader.DeepCopy()
	delete(l1.Annotations, cacheURIAnnotation)
	l1.Annotations[webhook.CRIURestoreAnnotation] = "a-checkpoint-the-record-does-not-list"
	ok, token, err := f.c.beginAttemptToken(context.Background(), "k1", l1)
	if err != nil {
		t.Fatalf("beginAttemptToken: %v", err)
	}
	return l1, token, ok
}

// otherLeader adds a pod of f's instance with another UID: a leader of
// the instance's earlier or later restore.
func otherLeader(t *testing.T, f *publishFixture, name string) *corev1.Pod {
	t.Helper()
	x := f.leader.DeepCopy()
	x.Name, x.UID, x.ResourceVersion = name, types.UID("uid-"+name), ""
	if err := f.kc.Tracker().Add(x); err != nil {
		t.Fatal(err)
	}
	return x
}

// An attempt running on the attempt record is superseded by a takeover on
// the group record: a new leader of the instance (the first one's pod
// being deleted) begins there. Both cannot be current (invariant 2).
func TestATakeoverOnTheOtherRecordSupersedes(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	l1, t1, ok := refusedAttempt(t, f)
	if !ok {
		t.Fatal("the refused attempt did not begin")
	}
	if _, err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, attemptRecordName("k1"), metav1.GetOptions{}); err != nil {
		t.Fatalf("precondition: the refused attempt is on its attempt record: %v", err)
	}
	b := f.supersede(t, true) // l1's pod being deleted; b begins on the group record
	g, _ := f.kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if _, drv, _ := parseAttempt(g.Data[groupAttemptKey(b)]); drv != b.UID {
		t.Fatalf("precondition: b drives the instance on the group record: %q", g.Data[groupAttemptKey(b)])
	}
	if err := f.c.attemptStillCurrent(ctx, "k1", l1, t1); !errors.Is(err, errAttemptSuperseded) {
		t.Errorf("attemptStillCurrent(first attempt) = %v after another leader took the instance over on the group record; two attempts are current", err)
	}
}

// The entry an earlier, ended restore left on the other record is no
// takeover: the attempt that began after it is current.
func TestAnEndedAttemptsEntryOnTheOtherRecordDoesNotSupersede(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	x := otherLeader(t, f, "kimi-0x")
	startAttempt(t, f.kc, x) // x's restore, on the group record
	if err := f.kc.Tracker().Delete(corev1.SchemeGroupVersion.WithResource("pods"), "fn", x.Name); err != nil {
		t.Fatal(err)
	}
	l1, t1, ok := refusedAttempt(t, f)
	if !ok {
		t.Fatal("the attempt did not begin beside an ended restore's entry")
	}
	if err := f.c.attemptStillCurrent(ctx, "k1", l1, t1); err != nil {
		t.Errorf("attemptStillCurrent = %v: an ended restore's entry on the other record superseded the attempt that began after it", err)
	}
}

// A live leader's attempt on the other record holds the instance: no
// second attempt begins on the attempt record beside it.
func TestALiveAttemptOnTheOtherRecordHoldsTheInstance(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	x := otherLeader(t, f, "kimi-0x")
	startAttempt(t, f.kc, x) // x's restore runs, on the group record
	if _, _, ok := refusedAttempt(t, f); ok {
		t.Error("an attempt began on the attempt record while a live leader's attempt holds the instance on the group record")
	}
}

// attemptOwns: an attempt this agent did not begin, or no longer runs, is
// current on no record; on its home record its entry must be its own; on
// the other record of its key the instance's entry may be none, the one
// there when it began, or its own, and any other is a takeover.
func TestAttemptOwns(t *testing.T) {
	c, kc, leader := groupFixture(t)
	group, other := criuGroupConfigMapName("k1"), attemptRecordName("k1")
	token := startAttempt(t, kc, leader)
	k := groupAttemptKey(leader)
	if c.attemptOwns(map[string]string{k: token}, group, leader, token) {
		t.Error("an attempt this agent never began owns the group record")
	}
	stale := "fn/uid-gone@2026-01-01T00:00:00Z#0"
	c.begun.Store(token, attemptBegun{home: group, seen: stale})
	for _, tc := range []struct {
		rec  string
		d    map[string]string
		want bool
	}{
		{group, map[string]string{k: token}, true},
		{group, map[string]string{k: token + ";uid-r1"}, true}, // its ranks recorded
		{group, map[string]string{}, false},                    // its entry gone
		{group, map[string]string{k: "fn/uid-b@2026-12-13T00:00:00Z#1"}, false},
		{other, map[string]string{}, true},
		{other, map[string]string{k: stale}, true},
		{other, map[string]string{k: stale + ";uid-r1"}, true},
		{other, map[string]string{k: token}, true},
		{other, map[string]string{k: "fn/uid-b@2026-12-13T00:00:00Z#1"}, false}, // a takeover there
	} {
		if got := c.attemptOwns(tc.d, tc.rec, leader, token); got != tc.want {
			t.Errorf("attemptOwns(%v on %s) = %v, want %v", tc.d, tc.rec, got, tc.want)
		}
	}
}

// A running attempt whose entry is gone from its record (evicted, or
// wiped by a capture) counts no replacement and replaces nothing: it is
// no longer its instance's attempt (attemptOwns, as attemptHeld).
func TestReplaceColliding_EntryGoneCountsNothing(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	token := begunAttempt(t, c, kc, leader)
	cm, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	delete(cm.Data, groupAttemptKey(leader))
	if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.replaceColliding(ctx, leader, "k1", token, namedPods(t, kc, "fn", "kimi-0", "kimi-1"), &addressCollision{Pods: []string{"fn/kimi-1"}}, logrus.NewEntry(logrus.New()))
	if d := groupData(t, kc); d["replacements"] != "" {
		t.Errorf("replacements=%q: an attempt whose entry is gone counted a replacement", d["replacements"])
	}
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{}); err != nil {
		t.Errorf("an attempt whose entry is gone replaced a rank (%v)", err)
	}
}

// An attempt's beginning is forgotten when it ends: none is current after.
func TestAnEndedAttemptIsForgotten(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	f.run(t)
	n := 0
	f.c.begun.Range(func(any, any) bool { n++; return true })
	if n != 0 {
		t.Errorf("%d attempts still known as begun after the restore returned", n)
	}
}

// An attempt whose home record is gone is not current, though the key's
// other record is there and holds no entry for the instance.
func TestAnAttemptWhoseHomeRecordIsGoneIsNotCurrent(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	ctx := context.Background()
	l1, t1, ok := refusedAttempt(t, f) // home: the attempt record
	if !ok {
		t.Fatal("the attempt did not begin")
	}
	if err := f.kc.CoreV1().ConfigMaps("nvsnap-system").Delete(ctx, attemptRecordName("k1"), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	if err := f.c.attemptStillCurrent(ctx, "k1", l1, t1); err == nil {
		t.Error("attemptStillCurrent = nil with the attempt's home record gone and only the group record there")
	}
}

// A collision whose record no longer names the restore's checkpoint
// counts nothing and replaces nothing: no record authorizes or bounds
// the replacement.
func TestReplaceColliding_ARecordWithoutTheCheckpointReplacesNothing(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	token := begunAttempt(t, c, kc, leader)
	cm, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for k := range cm.Data {
		if strings.HasPrefix(k, "checkpoint.") {
			cm.Data[k] = "another-capture__20261213-000000"
		}
	}
	if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.attempted.Store("restore/"+string(leader.UID), struct{}{})
	c.replaceColliding(ctx, leader, "k1", token, namedPods(t, kc, "fn", "kimi-0", "kimi-1"), &addressCollision{Pods: []string{"fn/kimi-1"}}, logrus.NewEntry(logrus.New()))
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{}); err != nil {
		t.Errorf("a rank was replaced although the record no longer names the checkpoint (%v)", err)
	}
	if d := groupData(t, kc); d["replacements"] != "" {
		t.Errorf("replacements=%q", d["replacements"])
	}
	if _, held := c.attempted.Load("restore/" + string(leader.UID)); held {
		t.Error("the leader's next event is not let decide again")
	}
}
