// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The per-write bound of a lease renewal (restore_claim.go), observed
// through the context each record Update carries: the fake clientset
// ignores contexts, so a ConfigMaps wrapper records every Update's
// deadline (rev4187q). A renewal must carry one no later than its send
// time plus claimLeaseMargin.

import (
	"context"
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	typedcorev1 "k8s.io/client-go/kubernetes/typed/core/v1"
)

type deadlineKube struct {
	kubernetes.Interface
	mu    sync.Mutex
	slack []time.Duration // deadline - send time of each ConfigMap Update
	none  int             // Updates with no deadline
}

func (k *deadlineKube) CoreV1() typedcorev1.CoreV1Interface {
	return deadlineCoreV1{k.Interface.CoreV1(), k}
}

type deadlineCoreV1 struct {
	typedcorev1.CoreV1Interface
	k *deadlineKube
}

func (c deadlineCoreV1) ConfigMaps(ns string) typedcorev1.ConfigMapInterface {
	return deadlineConfigMaps{c.CoreV1Interface.ConfigMaps(ns), c.k}
}

type deadlineConfigMaps struct {
	typedcorev1.ConfigMapInterface
	k *deadlineKube
}

func (c deadlineConfigMaps) Update(ctx context.Context, cm *corev1.ConfigMap, o metav1.UpdateOptions) (*corev1.ConfigMap, error) {
	c.k.mu.Lock()
	if d, ok := ctx.Deadline(); ok {
		c.k.slack = append(c.k.slack, time.Until(d))
	} else {
		c.k.none++
	}
	c.k.mu.Unlock()
	return c.ConfigMapInterface.Update(ctx, cm, o)
}

// A renewal write carries a deadline within claimLeaseMargin, whatever
// the record retry allows: a write that lands later could renew a lease a
// reader has already taken as expired.
func TestRestoreClaim_ARenewalWriteIsBoundedByTheMargin(t *testing.T) {
	shortLease(t, 10*time.Millisecond, 4*time.Second) // margin 1 s
	oldT, oldR := groupRecordWriteTimeout, groupRecordRetry
	t.Cleanup(func() { groupRecordWriteTimeout, groupRecordRetry = oldT, oldR })
	f := newPublishFixture(t, nil, nil)
	groupRecordWriteTimeout = time.Hour
	groupRecordRetry.total = time.Hour
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if ok, err := f.c.beginAttempt(ctx, "k1", f.leader); err != nil || !ok {
		t.Fatalf("beginAttempt = %v, %v", ok, err)
	}
	token := attemptToken(groupData(t, f.kc)[groupAttemptKey(f.leader)])
	dk := &deadlineKube{Interface: f.kc}
	f.c.a.kubeClient = dk
	done := make(chan struct{})
	go func() { defer close(done); f.c.renewLease(ctx, "k1", f.leader, token, f.c.a.log.WithField("t", "k8")) }()
	time.Sleep(100 * time.Millisecond)
	cancel()
	<-done
	dk.mu.Lock()
	defer dk.mu.Unlock()
	t.Logf("slack=%v none=%d", dk.slack, dk.none)
	if len(dk.slack)+dk.none == 0 {
		t.Fatal("no renewal written: the case proves nothing")
	}
	if dk.none > 0 {
		t.Errorf("%d renewal writes had no deadline", dk.none)
	}
	for _, s := range dk.slack {
		if s > claimLeaseMargin() {
			t.Errorf("a renewal write's deadline is %v away, past the margin %v: it may land after a reader took the lease as expired", s, claimLeaseMargin())
		}
	}
}
