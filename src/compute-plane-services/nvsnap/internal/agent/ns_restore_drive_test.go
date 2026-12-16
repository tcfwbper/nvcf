// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// The restore driver ends a session cold for its record only when the
// record is gone (NotFound) or cannot be decoded, and only a pending
// session. A transient error reading the record ends nothing: it is
// tried again, and the next look at a placeholder drives it again.
func TestDriveRecordReadErrors(t *testing.T) {
	key := nscapture.RecordKey("function-version/fv-1", 0)
	for _, tc := range []struct {
		name      string
		getErr    error // returned for the record's Get
		record    map[string]string
		restoring bool
		expired   bool // the restore started past its bound: its driver stopped
		want      string
	}{
		{name: "transient error", getErr: errors.New("etcdserver: request timed out"), want: nscapture.SessionPending},
		{name: "record gone", want: nscapture.SessionCold},
		{name: "record undecodable", record: map[string]string{nscapture.SchemaVersionKey: nscapture.SchemaVersion, "size": "x"}, want: nscapture.SessionCold},
		{name: "record gone while restoring", restoring: true, want: nscapture.SessionRestoring},
		{name: "record gone, restoring past its bound", restoring: true, expired: true, want: nscapture.SessionCold},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			defer func(b []time.Duration) { nsRecordReadBackoff = b }(nsRecordReadBackoff)
			nsRecordReadBackoff = []time.Duration{time.Millisecond, time.Millisecond}
			kc := fake.NewSimpleClientset()
			a := &Agent{kubeClient: kc, log: logrus.New()}
			if tc.record != nil {
				if _, err := kc.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &corev1.ConfigMap{
					ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key)}, Data: tc.record}, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
			}
			gets := 0
			if tc.getErr != nil {
				kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
					if act.(k8stesting.GetAction).GetName() == criuGroupConfigMapName(key) {
						gets++
						return true, nil, tc.getErr
					}
					return false, nil, nil
				})
			}
			cfg := nscapture.DefaultConfig()
			n := &nsCapture{a: a, cfg: cfg, sessions: &nscapture.Sessions{Client: kc, Namespace: a.criuFailedNamespace(), Config: cfg}}
			if err := n.sessions.Reset(ctx, "sr-a", key, "claim-1"); err != nil {
				t.Fatal(err)
			}
			if tc.restoring {
				if _, err := n.sessions.Mark(ctx, "sr-a", nscapture.SessionPending, nscapture.SessionRestoring); err != nil {
					t.Fatal(err)
				}
			}
			if tc.expired {
				later := time.Now().Add(cfg.RestoreTimeout + cfg.RestoreWait + time.Minute)
				n.sessions.Now = func() time.Time { return later }
			}
			leader := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-a", Name: "p"}}
			n.drive(ctx, leader, key)
			s, err := n.sessions.Get(ctx, "sr-a")
			if err != nil || s == nil || s.State != tc.want {
				t.Fatalf("session %+v %v, want %s", s, err, tc.want)
			}
			if tc.getErr != nil && gets < 2 {
				t.Fatalf("the record was read %d times: not tried again", gets)
			}
		})
	}
}
