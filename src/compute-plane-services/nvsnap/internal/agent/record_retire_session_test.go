// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// retireTestSession is namespace ns's restore session of record, in state,
// decided at decided (and completed at completed, when not zero).
func retireTestSession(ns, record, state string, decided, completed time.Time) *corev1.ConfigMap {
	d := map[string]string{"namespace": ns, "record": record, "state": state,
		"createdAt": decided.Add(-time.Minute).Format(time.RFC3339Nano), "decidedAt": decided.Format(time.RFC3339Nano)}
	if !completed.IsZero() {
		d["completedAt"] = completed.Format(time.RFC3339Nano)
	}
	return &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: nscapture.SessionName(ns), Namespace: "nvsnap-system",
		Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap", "nvsnap.io/ns-session": "true"}}, Data: d}
}

// An idle record (final, unused past idleRecordAge) that a namespace
// restore session reads now, or is about to (pending, restoring, or
// restored and not completed, within its bound), is kept, by both the idle
// and the disk rule: the restore's own record writes would find it gone
// and end the restore cold. Once the session is completed, cold, or past
// its bound, the record is retired. Round-7 review (P3): a restore
// admitted from a record retired under it failed its record write.
func TestRetirementKeepsARecordARestoreSessionReads(t *testing.T) {
	now := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
	old := now.Add(-30 * 24 * time.Hour).Format(time.RFC3339)
	cfg := nscapture.DefaultConfig()
	for _, tc := range []struct {
		name    string
		session *corev1.ConfigMap
		kept    bool
	}{
		{"no session", nil, false},
		{"pending", retireTestSession("sr-a", "idle", nscapture.SessionPending, now.Add(-time.Minute), time.Time{}), true},
		{"restoring", retireTestSession("sr-a", "idle", nscapture.SessionRestoring, now.Add(-time.Minute), time.Time{}), true},
		{"restored, not completed", retireTestSession("sr-a", "idle", nscapture.SessionRestored, now.Add(-time.Minute), time.Time{}), true},
		{"restored, completed", retireTestSession("sr-a", "idle", nscapture.SessionRestored, now.Add(-time.Minute), now), false},
		{"cold", retireTestSession("sr-a", "idle", nscapture.SessionCold, now.Add(-time.Minute), time.Time{}), false},
		{"restoring, past its bound", retireTestSession("sr-a", "idle", nscapture.SessionRestoring, now.Add(-cfg.RestoreTimeout-cfg.RestoreWait-time.Minute), time.Time{}), false},
		{"restored, past its bound", retireTestSession("sr-a", "idle", nscapture.SessionRestored, now.Add(-cfg.RestoreWait-time.Minute), time.Time{}), false},
		{"another record's", retireTestSession("sr-a", "other", nscapture.SessionRestoring, now.Add(-time.Minute), time.Time{}), false},
	} {
		for _, rule := range []string{"idle", "disk"} {
			t.Run(tc.name+"/"+rule, func(t *testing.T) {
				objs := []runtime.Object{diskTestRecord("idle", map[string]string{"state": criuGroupStateComplete,
					"startedAt": old, "verifiedAt": old, "checkpoint.0": "ck-idle"})}
				if tc.session != nil {
					objs = append(objs, tc.session.DeepCopy())
				}
				kc := fake.NewSimpleClientset(objs...)
				dir := t.TempDir()
				a := &Agent{kubeClient: kc, log: logrus.New(), config: Config{NodeName: "n1", CheckpointDir: dir}}
				if rule == "idle" {
					a.retireIdleRecords(context.Background(), listRecords(t, a), now)
				} else {
					fillCheckpoint(t, dir, "ck-idle", now.Add(-30*24*time.Hour), 4096)
					a.noteDiskWanted(1<<62, now)
					a.retireForDisk(context.Background(), listRecords(t, a), nil, now)
				}
				_, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(context.Background(), criuGroupConfigMapName("idle"), metav1.GetOptions{})
				if kept := err == nil; kept != tc.kept {
					t.Fatalf("record kept %v, want %v (err %v)", kept, tc.kept, err)
				}
			})
		}
	}
}
