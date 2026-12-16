// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Pass-17 review, finding 4: a refusal record keeps one entry per refused
// namespace. Kept for every bundle, the entries grew without bound (7,889
// entries took 1,048,558 bytes) until the record could no longer be
// written, and every refusal then failed for good.

import (
	"context"
	"errors"
	"fmt"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// configMapLimit is the API server's limit on a ConfigMap's data.
const configMapLimit = 1 << 20

func dataBytes(d map[string]string) int {
	n := 0
	for k, v := range d {
		n += len(k) + len(v)
	}
	return n
}

// sizeLimitKube refuses a ConfigMap write past configMapLimit, as the API
// server does.
func sizeLimitKube(cs *fake.Clientset) {
	refuse := func(act k8stesting.Action) (bool, runtime.Object, error) {
		var cm *corev1.ConfigMap
		switch a := act.(type) {
		case k8stesting.CreateAction:
			cm, _ = a.GetObject().(*corev1.ConfigMap)
		case k8stesting.UpdateAction:
			cm, _ = a.GetObject().(*corev1.ConfigMap)
		}
		if cm != nil && dataBytes(cm.Data) > configMapLimit {
			return true, nil, apierrors.NewRequestEntityTooLargeError(fmt.Sprintf("ConfigMap %s: %d bytes", cm.Name, dataBytes(cm.Data)))
		}
		return false, nil, nil
	}
	cs.PrependReactor("create", "configmaps", refuse)
	cs.PrependReactor("update", "configmaps", refuse)
}

// crowdedRefusal is a refusal record with n entries of bundle, each about
// the size the review measured (1,048,558 bytes for 7,889 entries).
func crowdedRefusal(n int, bundle string) corev1.ConfigMap {
	d := map[string]string{"state": criuGroupStateFailed, "reason": preflightRefusalPrefix + "kv-0: MPTCP", "captures": "0", "size": "1"}
	for i := 0; i < n; i++ {
		uid := fmt.Sprintf("%08x-0000-4000-8000-%012x", i, i)
		d[refusalKeyPrefix+uid] = bundle + "/" + fmt.Sprintf("gpu-node-%04d.cluster.example-", i%977) + strings.Repeat("x", 30) + fmt.Sprintf("%011x", i)
	}
	return corev1.ConfigMap{Data: d}
}

func boundRecord(t *testing.T, a *Agent, key string) map[string]string {
	t.Helper()
	return getRecord(t, a, criuGroupConfigMapName(key))
}

// Near the limit with entries of an older bundle: a refusal under this
// bundle is written, and the older entries go.
func TestRefusalRecordNearTheLimitPrunesOtherBundles(t *testing.T) {
	old := crowdedRefusal(7889, "0ld0ld0ld0ld0ld0")
	if n := dataBytes(old.Data); n < 1_040_000 || n > configMapLimit {
		t.Fatalf("fixture is %d bytes, want just under the limit", n)
	}
	a, key := refusalAgent(t, old)
	sizeLimitKube(a.kubeClient.(*fake.Clientset))
	c := &criuAutoRestorer{a: a}
	err := c.recordRefusal(context.Background(), key, "", 0, []string{"cache://cfg"}, 1, leaderIn(pfrOld), pfrOldUID, report.Msg(preflightRefusalPrefix+"kv-0: MPTCP"), logrus.NewEntry(logrus.New()))
	if err != nil {
		t.Fatalf("recordRefusal = %v: a refusal near the limit cannot be written", err)
	}
	d := boundRecord(t, a, key)
	if !refusedIn(d, pfrOldUID, a.currentBundle()) {
		t.Error("the namespace's refusal is not written")
	}
	for k, v := range d {
		if strings.HasPrefix(k, refusalKeyPrefix) && refusalBundle(v) != a.currentBundle() {
			t.Fatalf("an entry of another bundle is kept: %s=%s", k, v)
		}
	}
	if n := dataBytes(d); n > 64<<10 {
		t.Errorf("record is %d bytes after pruning", n)
	}
}

// At the bound with entries of this bundle: the refusal still settles,
// failing closed. The record says it is full under this bundle, so every
// namespace falls back under it rather than be preflighted into a record
// that cannot take its refusal, and the record stays under the limit.
func TestRefusalRecordAtTheBoundFailsClosed(t *testing.T) {
	a, _ := fallbackAgent(t)
	full := crowdedRefusal(7889, a.currentBundle())
	a, key := refusalAgent(t, full)
	sizeLimitKube(a.kubeClient.(*fake.Clientset))
	c := &criuAutoRestorer{a: a}
	var logs strings.Builder
	lg := logrus.New()
	lg.SetOutput(&logs)
	err := c.recordRefusal(context.Background(), key, "", 0, []string{"cache://cfg"}, 1, leaderIn(pfrOld), pfrOldUID, report.Msg(preflightRefusalPrefix+"kv-0: MPTCP"), logrus.NewEntry(lg))
	if err != nil && !errors.Is(err, errRefusalAliasUnwritten) {
		t.Fatalf("recordRefusal = %v: the leader is never settled", err)
	}
	if n := strings.Count(logs.String(), "the refusal record is full"); n != 1 {
		t.Errorf("logged the full record %d times, want once:\n%s", n, logs.String())
	}
	d := boundRecord(t, a, key)
	if n := dataBytes(d); n > configMapLimit {
		t.Fatalf("record is %d bytes", n)
	}
	now := time.Now()
	for _, ns := range []string{pfrOldUID, pfrNewUID, "never-refused-uid"} {
		if criuFallbackReason(d, now, a.currentBundle(), ns) == "" {
			t.Errorf("namespace %s is preflighted again under a bundle whose refusals the record cannot hold", ns)
		}
	}
	if criuFallbackReason(d, now, "an0therbundle000", "never-refused-uid") != "" {
		t.Error("another bundle is held by this bundle's full record")
	}
}

// Refusals under one bundle stay bounded however many namespaces refuse:
// each write stays under the limit.
func TestRefusalRecordStaysBoundedUnderManyNamespaces(t *testing.T) {
	a, _ := fallbackAgent(t)
	base := crowdedRefusal(7600, a.currentBundle())
	a, key := refusalAgent(t, base)
	cs := a.kubeClient.(*fake.Clientset)
	sizeLimitKube(cs)
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	for i := 0; i < 1000; i++ {
		ns := fmt.Sprintf("ns-%d", i)
		uid := fmt.Sprintf("uid-%d", i)
		if _, err := cs.CoreV1().Namespaces().Create(ctx, &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: ns, UID: types.UID(uid)}}, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		d := boundRecord(t, a, key)
		if criuFallbackReason(d, time.Now(), a.currentBundle(), uid) != "" {
			continue // falls back: never preflighted, nothing written
		}
		if err := c.recordRefusal(ctx, key, "", 0, []string{"cache://cfg"}, 1, leaderIn(ns), uid, report.Msg(preflightRefusalPrefix+"kv-0: MPTCP"), logrus.NewEntry(logrus.New())); err != nil && !errors.Is(err, errRefusalAliasUnwritten) {
			t.Fatalf("namespace %d: recordRefusal = %v", i, err)
		}
	}
	if n := dataBytes(boundRecord(t, a, key)); n > configMapLimit {
		t.Errorf("record is %d bytes", n)
	}
}

// A full record's exit (review): once full, no refusal writes it again, so
// a week after its last refusal it is an idle final record and the
// record GC retires it (retireIdleRecords); the configuration's
// namespaces are preflighted again. Within the week it is kept.
func TestRefusalRecordFullIsRetiredWhenIdle(t *testing.T) {
	a, _ := fallbackAgent(t)
	full := crowdedRefusal(7889, a.currentBundle())
	a, key := refusalAgent(t, full)
	c := &criuAutoRestorer{a: a}
	err := c.recordRefusal(context.Background(), key, "", 0, []string{"cache://cfg"}, 1, leaderIn(pfrOld), pfrOldUID, report.Msg(preflightRefusalPrefix+"kv-0: MPTCP"), logrus.NewEntry(logrus.New()))
	if err != nil && !errors.Is(err, errRefusalAliasUnwritten) {
		t.Fatal(err)
	}
	d := boundRecord(t, a, key)
	if d[refusalsFullKey] != a.currentBundle() {
		t.Fatalf("the record is not full: %q", d[refusalsFullKey])
	}
	last, err := time.Parse(time.RFC3339, d["startedAt"])
	if err != nil {
		t.Fatalf("the full record has no last-use time (startedAt %q): the record GC never retires it", d["startedAt"])
	}
	has := func() bool {
		_, err := a.kubeClient.CoreV1().ConfigMaps("nvsnap-system").Get(context.Background(), criuGroupConfigMapName(key), metav1.GetOptions{})
		return err == nil
	}
	a.retireIdleRecords(context.Background(), listRecords(t, a), last.Add(idleRecordAge-time.Hour))
	if !has() {
		t.Fatal("a full record was retired within a week of its last refusal")
	}
	a.retireIdleRecords(context.Background(), listRecords(t, a), last.Add(idleRecordAge+time.Hour))
	if has() {
		t.Fatal("a full record idle for a week was kept: its namespaces fall back for good")
	}
}
