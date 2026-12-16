// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// External review pass 22 (P1-2, delayed sweep): a group restore homed on
// its own attempt record committed, its leader's claim release failed,
// and the sweep of the attempt records ran late. At 59 minutes the
// recovery released the leader; at 61 (past committedKeep) the attempt
// record was retired with its commit and the recovery deleted the
// committed leader. The commit is kept while the leader holds its claim
// (e1363824a), whatever its age: the leader is released either side of
// committedKeep.
func TestCommitEntries_ADelayedAttemptRecordSweepKeepsTheLeader(t *testing.T) {
	for _, age := range []time.Duration{committedKeep - time.Minute, committedKeep + time.Minute} {
		t.Run(age.String(), func(t *testing.T) {
			ctx := context.Background()
			c, kc, leader, token, home := homedOnItsAttemptRecord(t)
			p := markedWithClaim(t, kc, leader, token)
			cm, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, home, metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			cm.Labels = map[string]string{attemptRecordLabel: "true"}
			cm.Data[committedKey(token)] = commitEntry(time.Now().Add(-age), token)
			if _, err := kc.CoreV1().ConfigMaps("nvsnap-system").Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
				t.Fatal(err)
			}
			c.retireAttemptRecords(ctx)
			c.retireAttemptRecord(ctx, "k1", logrus.NewEntry(logrus.New()))
			sweepAsAnotherAgent(t, c, kc, p)
			after, err := kc.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{})
			if err != nil || after.DeletionTimestamp != nil {
				t.Fatalf("the committed leader was deleted by the sweep at %s: %v", age, err)
			}
			if after.Annotations[restoreClaimAnnotation] != "" {
				t.Errorf("the committed leader's claim %q at %s; want it released", after.Annotations[restoreClaimAnnotation], age)
			}
		})
	}
}
