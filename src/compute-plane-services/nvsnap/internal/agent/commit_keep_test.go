// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// CodeRabbit on dcc8af711 (DsWdD): a commit entry past committedKeep was
// pruned or retired while a rank of that commit still held its restoring
// claim (its release failed, its agent down longer), and the sweep then
// deleted that committed, serving rank. A commit entry is kept for as
// long as a pod holds its attempt's claim, on every path that drops one:
// a later commit's pruning, the attempt-record sweep, the records'
// retirement. Once no pod holds it, it goes as before.
func TestCommitEntries_KeptWhileARankHoldsItsClaim(t *testing.T) {
	ctx := context.Background()
	expired := func(token string) string {
		return time.Now().Add(-2*committedKeep).UTC().Format(time.RFC3339) + " " + token
	}
	t.Run("a later commit's pruning", func(t *testing.T) {
		c, kc, leader := groupFixture(t)
		old := newAttemptHead(leader)
		p := markedWithClaim(t, kc, leader, old)
		next := newAttemptHead(leader)
		setRecord(t, kc, map[string]string{committedKey(old): expired(old), groupAttemptKey(leader): next})
		c.begun.Store(next, attemptBegun{home: criuGroupConfigMapName("k1")})
		if err := c.commitGroupRestore(ctx, "k1", leader, next); err != nil {
			t.Fatal(err)
		}
		if _, ok := recordData(kc, criuGroupConfigMapName("k1"))[committedKey(old)]; !ok {
			t.Error("a later commit pruned the entry of a commit whose rank still holds its claim")
		}
		if _, tok, err := commitAt(recordData(kc, criuGroupConfigMapName("k1"))[committedKey(next)]); err != nil || tok != next {
			t.Errorf("the commit entry names token %q (%v); want %q, which keeps it while claimed", tok, err, next)
		}
		sweepAsAnotherAgent(t, c, kc, p)
		after, err := kc.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{})
		if err != nil || after.DeletionTimestamp != nil {
			t.Fatalf("the committed rank was deleted by the sweep: %v", err)
		}
		if after.Annotations[restoreClaimAnnotation] != "" || after.Annotations[webhook.CRIURestoredAnnotation] == "" {
			t.Errorf("the committed rank: claim %q restored %q; want restored, its claim released", after.Annotations[restoreClaimAnnotation], after.Annotations[webhook.CRIURestoredAnnotation])
		}
		// Released (the pod now under another attempt's claim): the next
		// commit prunes it.
		markedWithClaim(t, kc, leader, leader.Namespace+"/other@0#0")
		third := newAttemptHead(leader)
		setRecord(t, kc, map[string]string{groupAttemptKey(leader): third})
		c.begun.Store(third, attemptBegun{home: criuGroupConfigMapName("k1")})
		if err := c.commitGroupRestore(ctx, "k1", leader, third); err != nil {
			t.Fatal(err)
		}
		if _, ok := recordData(kc, criuGroupConfigMapName("k1"))[committedKey(old)]; ok {
			t.Error("an expired entry no pod claims was kept")
		}
	})
	t.Run("the attempt-record sweep", func(t *testing.T) {
		c, kc, leader, token, home := homedOnItsAttemptRecord(t)
		p := markedWithClaim(t, kc, leader, token)
		cm, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, home, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		cm.Labels = map[string]string{attemptRecordLabel: "true"}
		cm.Data[committedKey(token)] = expired(token)
		if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		c.retireAttemptRecords(ctx)
		c.retireAttemptRecord(ctx, "k1", logrus.NewEntry(logrus.New()))
		if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, home, metav1.GetOptions{}); err != nil {
			t.Fatalf("the attempt record of a commit whose rank still holds its claim was retired: %v", err)
		}
		sweepAsAnotherAgent(t, c, kc, p)
		if after, err := kc.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{}); err != nil || after.DeletionTimestamp != nil || after.Annotations[restoreClaimAnnotation] != "" {
			t.Fatalf("the committed rank after the sweep: %v; want kept, its claim released", err)
		}
		c.retireAttemptRecords(ctx)
		if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, home, metav1.GetOptions{}); err == nil {
			t.Error("the attempt record was kept once no pod claims its expired commit")
		}
	})
	t.Run("the records' retirement", func(t *testing.T) {
		c, kc, leader := groupFixture(t)
		token := newAttemptHead(leader)
		markedWithClaim(t, kc, leader, token)
		setRecord(t, kc, map[string]string{committedKey(token): expired(token)})
		r, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		if c.a.retireRecord(ctx, r, "idle", nil) {
			t.Error("a group record holding the commit of a rank that still holds its claim was retired")
		}
	})
	t.Run("pods that cannot be listed", func(t *testing.T) {
		c, kc, leader := groupFixture(t)
		token := newAttemptHead(leader)
		setRecord(t, kc, map[string]string{committedKey(token): expired(token)})
		kc.PrependReactor("list", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
			return true, nil, apierrors.NewServiceUnavailable("down")
		})
		r, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		if c.a.retireRecord(ctx, r, "idle", nil) {
			t.Error("a record was retired holding an expired commit whose claims could not be listed")
		}
	})
}
