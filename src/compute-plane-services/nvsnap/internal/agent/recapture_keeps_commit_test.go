// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"testing"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// External review of dcc8af711 (P1, a recapture erases a new commit): a
// group restore committed, its leader's claim release failed, and a
// capture of another process configuration (a changed
// DYN_NAMESPACE_WORKER_SUFFIX) replaced the record past its cooldown. The
// new record dropped the commit entry, and the sweep then deleted the
// committed, serving leader. A record taken over for a new capture keeps
// the commit entries of the one it replaces, by the same rule as every
// retirement (e1363824a): the sweep releases the leader, and the entry
// goes with the next commit's pruning once no pod holds its claim.
func TestClaimGroupRecord_ARecaptureKeepsTheCommitOfARankStillClaimed(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	token := newAttemptHead(leader)
	p := markedWithClaim(t, kc, leader, token)
	verified := time.Now().Add(-31 * time.Minute).UTC().Format(time.RFC3339)
	setRecord(t, kc, map[string]string{"state": "complete", "captures": "1", "verifiedAt": verified, committedKey(token): commitEntry(time.Now(), token)})
	changed := func(map[string]string) bool { return true }
	if cm, err := c.claimGroupRecord(ctx, "k1", 0, leader, 2, changed); err != nil || cm == nil {
		t.Fatalf("a record of another configuration past its cooldown was not taken over: %v, %v", cm, err)
	}
	if _, ok := recordData(kc, criuGroupConfigMapName("k1"))[committedKey(token)]; !ok {
		t.Error("the new capture's record dropped the commit of a rank that still holds its claim")
	}
	sweepAsAnotherAgent(t, c, kc, p)
	after, err := kc.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{})
	if err != nil || after.DeletionTimestamp != nil {
		t.Fatalf("the committed leader was deleted by the sweep: %v", err)
	}
	if after.Annotations[restoreClaimAnnotation] != "" {
		t.Errorf("the committed leader's claim %q; want it released", after.Annotations[restoreClaimAnnotation])
	}
}
