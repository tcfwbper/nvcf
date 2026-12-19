// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/cache"
	k8sevents "k8s.io/client-go/tools/record"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// abandonBed is an agent with namespace capture over a fake cluster, for
// the verifications whose namespace ends before an outcome.
type abandonBed struct {
	c  *criuAutoRestorer
	n  *nsCapture
	e  *nsEngine
	fv string
}

func newAbandonBed(t *testing.T, gpu string) *abandonBed {
	t.Helper()
	c, _ := lifecycleAgent(t, gpu)
	cfg := nscapture.DefaultConfig()
	n := &nsCapture{a: c.a, c: c, cfg: cfg,
		sessions: &nscapture.Sessions{Client: c.a.kubeClient, Namespace: c.a.criuFailedNamespace(), Config: cfg}}
	return &abandonBed{c: c, n: n, e: &nsEngine{n: n, log: quietEntry(), containers: map[string]string{}}, fv: "fv-" + gpu}
}

// key is the v2 record key of the bed's function version.
func (b *abandonBed) key() string { return nscapture.RecordKey("function-version/"+b.fv, 0) }

// namespace creates function namespace name of the bed's function
// version, created at created.
func (b *abandonBed) namespace(t *testing.T, name string, created time.Time) {
	t.Helper()
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: name, CreationTimestamp: metav1.NewTime(created),
		Labels: map[string]string{"function-version-id": b.fv}}}
	if _, err := b.c.a.kubeClient.CoreV1().Namespaces().Create(context.Background(), ns, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
}

// bedClaim is the claim ID record gives a v2 record that names none.
const bedClaim = "claim-1"

// record writes record key: a v2 one when v2, else v1.
func (b *abandonBed) record(t *testing.T, key string, v2 bool, d map[string]string) {
	t.Helper()
	d["size"], d["node.0"], d["checkpoint.0"] = "1", "n0", "ck-0"
	if v2 {
		d[nscapture.SchemaVersionKey], d["slot.0"] = nscapture.SchemaVersion, "apps/StatefulSet/engine/"+nscapture.FingerprintRule+"-fp/0"
		if _, ok := d[nsClaimKey]; !ok {
			d[nsClaimKey] = bedClaim
		}
	}
	cms := b.c.a.kubeClient.CoreV1().ConfigMaps(b.c.a.criuFailedNamespace())
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key),
		Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}}, Data: d}
	_ = cms.Delete(context.Background(), cm.Name, metav1.DeleteOptions{})
	if _, err := cms.Create(context.Background(), cm, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
}

func (b *abandonBed) get(t *testing.T, key string) map[string]string {
	t.Helper()
	cm, err := b.c.a.kubeClient.CoreV1().ConfigMaps(b.c.a.criuFailedNamespace()).Get(context.Background(), criuGroupConfigMapName(key), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	return cm.Data
}

// leader is a pod of a new instance in namespace ns.
func stsLeaderIn(ns string) *corev1.Pod {
	p := stsRank("engine-0", "0", "1", "sts-new", true)
	p.Namespace = ns
	return &p
}

func rfc(t time.Time) string { return t.UTC().Format(time.RFC3339) }

// The 2026-12-07 case: a record at its last capture attempt, marked
// abandoned by an earlier agent (abandonedAt) and still "verifying". A new
// instance of the configuration, in a new namespace, is admitted for a
// capture (held, not left cold), its capture is not refused, and it takes
// the record over: the abandoned attempt is counted apart, not as spent.
func TestAbandonedVerify_NewInstanceCapturesAtLastAttempt(t *testing.T) {
	for _, v2 := range []bool{true, false} {
		t.Run(fmt.Sprintf("v2=%v", v2), func(t *testing.T) {
			b := newAbandonBed(t, fmt.Sprintf("GB300-%v", v2))
			ctx := context.Background()
			key := b.key()
			b.namespace(t, "sr-new", time.Now().Add(-time.Hour))
			b.record(t, key, v2, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-old",
				"captures": strconv.Itoa(criuGroupMaxCaptures), groupAbandonedKey: "2026-12-01T10:00:00Z",
				"startedAt": "2026-12-01T09:30:00Z"})

			if !b.c.recapturesNoNS(ctx, b.get(t, key)) {
				t.Fatal("a capture whose namespace is gone still counts as an attempt spent: the configuration is never captured again")
			}
			if v2 {
				if _, found, err := b.n.record(ctx, "sr-new", map[string]string{"function-version-id": b.fv}); found || err != nil {
					t.Fatalf("admission reads the ended verification as a usable capture (found %v, err %v): the new instance is not held for a capture", found, err)
				}
				if why, busy, err := b.e.RecordBlocks(ctx, key, "sticky"); why != "" || busy || err != nil {
					t.Fatalf("the new instance's capture is refused: %q busy %v err %v", why, busy, err)
				}
			}
			claimed, err := b.c.claimGroupRecord(ctx, key, 0, stsLeaderIn("sr-new"), 1)
			if err != nil || claimed == nil {
				t.Fatalf("claim = %v, %v; want the record taken over", claimed, err)
			}
			if claimed.Data["captures"] != strconv.Itoa(criuGroupMaxCaptures+1) || claimed.Data[groupAbandonedCapturesKey] != "1" {
				t.Errorf("record = %v, want captures %d with 1 abandoned", claimed.Data, criuGroupMaxCaptures+1)
			}
		})
	}
}

// A claim that finds a verification ended with its namespace abandons it
// first, so the attempt is given back and the abandonment counted. When
// that write fails (a transient API error), the claim does not take the
// record over anyway: that would spend the attempt the abandonment gives
// back, and leave the abandonment uncounted. It leaves the record for the
// next attempt or sweep, which abandons it and then claims it.
func TestAbandonedVerify_ClaimWaitsWhenTheAbandonWriteFails(t *testing.T) {
	for _, v2 := range []bool{true, false} {
		t.Run(fmt.Sprintf("v2=%v", v2), func(t *testing.T) {
			b := newAbandonBed(t, fmt.Sprintf("GB300-abandon-write-%v", v2))
			ctx := context.Background()
			key := b.key()
			b.namespace(t, "sr-new", time.Now().Add(-time.Hour))
			b.record(t, key, v2, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-old",
				"captures": "1", "startedAt": "2026-12-01T09:30:00Z"})
			kc := b.c.a.kubeClient.(*fake.Clientset)
			failed := false
			kc.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
				if failed {
					return false, nil, nil
				}
				failed = true
				return true, nil, errWriteRefused()
			})
			claimed, err := b.c.claimGroupRecord(ctx, key, 0, stsLeaderIn("sr-new"), 1)
			if err != nil || claimed != nil {
				t.Fatalf("claim with the abandon write failed = %v, %v; want no claim", claimed, err)
			}
			if d := b.get(t, key); d["state"] != criuGroupStateVerifying || d["captures"] != "1" || d[groupAbandonedCapturesKey] != "" {
				t.Fatalf("the record changed although its abandonment was not written: %v", d)
			}
			claimed, err = b.c.claimGroupRecord(ctx, key, 0, stsLeaderIn("sr-new"), 1)
			if err != nil || claimed == nil {
				t.Fatalf("claim once the write succeeds = %v, %v; want the record taken over", claimed, err)
			}
			if claimed.Data["captures"] != "2" || claimed.Data[groupAbandonedCapturesKey] != "1" {
				t.Errorf("record = %v, want captures 2 with 1 abandoned", claimed.Data)
			}
		})
	}
}

// A namespace deleted and created again under the same name is another
// instance: the verification of the deleted one ended with it. The new
// namespace is held for a capture rather than restored from a capture
// only its predecessor could verify, and the sweep ends the record. A
// namespace that existed before the capture is still its verifier.
func TestAbandonedVerify_SameNamedNamespace(t *testing.T) {
	b := newAbandonBed(t, "GB300-same-name")
	ctx := context.Background()
	key := b.key()
	started := time.Now().Add(-30 * time.Minute)
	b.namespace(t, "sr-a", time.Now().Add(-5*time.Minute)) // recreated after the capture started
	b.record(t, key, true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-a",
		"captures": "1", "startedAt": rfc(started)})
	b.record(t, "k-v1", false, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-a",
		"captures": "1", "startedAt": rfc(started)})

	if !b.c.recapturesNoNS(ctx, b.get(t, key)) {
		t.Error("the recreated namespace's instance may not capture: the old verification still blocks it")
	}
	if _, found, err := b.n.record(ctx, "sr-a", map[string]string{"function-version-id": b.fv}); found || err != nil {
		t.Errorf("admission restores the recreated namespace from its predecessor's unverified capture (found %v, err %v)", found, err)
	}
	if why, _, err := b.e.RecordBlocks(ctx, key, "sticky"); why != "" || err != nil {
		t.Errorf("the recreated namespace's capture is refused: %q, %v", why, err)
	}
	if _, ok := b.c.a.lookupCRIUGroup(ctx, "k-v1"); ok {
		t.Error("v1 admission restores the recreated namespace from its predecessor's unverified capture")
	}
	b.c.resolveAbandonedVerifies(ctx, time.Now())
	for _, k := range []string{key, "k-v1"} {
		if d := b.get(t, k); d["state"] != criuGroupStateAbandoned || d[groupAbandonedCapturesKey] != "1" {
			t.Errorf("%s: not ended by the sweep: %v", k, d)
		}
	}

	// The control: the namespace the capture was taken in.
	b.namespace(t, "sr-b", started.Add(-time.Hour))
	b.record(t, key, true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-b",
		"captures": "1", "startedAt": rfc(started)})
	if b.c.recapturesNoNS(ctx, b.get(t, key)) {
		t.Error("a verification whose namespace still exists was released")
	}
	b.c.resolveAbandonedVerifies(ctx, time.Now())
	if d := b.get(t, key); d["state"] != criuGroupStateVerifying || d[groupAbandonedKey] != "" {
		t.Errorf("a verification whose namespace still exists was ended: %v", d)
	}
}

// A restore that failed while its namespace existed is a failure, counted
// against the attempts, even when the namespace is gone by the time the
// sweep looks: the freeze protection (criuGroupMaxCaptures) holds.
func TestAbandonedVerify_RealFailureStillCounts(t *testing.T) {
	b := newAbandonBed(t, "GB300-real-failure")
	ctx := context.Background()
	key := b.key()
	b.namespace(t, "sr-c", time.Now().Add(-time.Hour))
	b.record(t, key, true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-c",
		"captures": strconv.Itoa(criuGroupMaxCaptures), "startedAt": rfc(time.Now().Add(-time.Minute))})
	if err := b.n.sessions.Reset(ctx, "sr-c", key, bedClaim); err != nil {
		t.Fatal(err)
	}
	if _, err := b.n.sessions.FlipCold(ctx, "sr-c", "the restored engine never served"); err != nil {
		t.Fatal(err)
	}
	if err := b.c.a.kubeClient.CoreV1().Namespaces().Delete(ctx, "sr-c", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	b.c.a.nsCapture = b.n
	b.c.a.nsCaptureOnce.Do(func() {})
	b.c.resolveAbandonedVerifies(ctx, time.Now())
	d := b.get(t, key)
	if d["state"] != criuGroupStateRestoreFailed || d[groupAbandonedCapturesKey] != "" || d[groupAbandonedKey] != "" {
		t.Fatalf("a verify restore that ended cold was taken for abandoned: %v", d)
	}
	if b.c.recapturesNoNS(ctx, d) {
		t.Error("a configuration whose attempts failed is captured again")
	}
	if why, _, _ := b.e.RecordBlocks(ctx, key, "sticky"); why == "" {
		t.Error("a configuration whose attempts failed is not refused")
	}
}

// Abandoned captures do not spend the capture attempts, but they are
// bounded on their own: a configuration whose namespaces keep vanishing
// mid-verify is captured criuGroupMaxAbandoned times, then no more until
// its record is retired. Ended by the sweep or by the next claim, the
// count is the same. Real failures and abandoned captures add up apart.
func TestAbandonedVerify_NoLoop(t *testing.T) {
	b := newAbandonBed(t, "GB300-no-loop")
	ctx := context.Background()
	key := b.key()
	claims := 0
	for i := range 10 {
		ns := fmt.Sprintf("sr-%d", i)
		b.namespace(t, ns, time.Now().Add(-time.Hour))
		claimed, err := b.c.claimGroupRecord(ctx, key, 0, stsLeaderIn(ns), 1)
		if err != nil {
			t.Fatal(err)
		}
		if claimed == nil {
			break
		}
		claims++
		// Captured, then the namespace goes before its restore serves.
		if err := b.c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
			d["state"], d["sourceNamespace"] = criuGroupStateVerifying, ns
			return true
		}); err != nil {
			t.Fatal(err)
		}
		if err := b.c.a.kubeClient.CoreV1().Namespaces().Delete(ctx, ns, metav1.DeleteOptions{}); err != nil {
			t.Fatal(err)
		}
		if i%2 == 0 {
			b.c.resolveAbandonedVerifies(ctx, time.Now())
		}
	}
	if claims != criuGroupMaxAbandoned {
		t.Fatalf("captured %d times while every namespace vanished, want %d", claims, criuGroupMaxAbandoned)
	}
	b.c.resolveAbandonedVerifies(ctx, time.Now())
	d := b.get(t, key)
	if d["state"] != criuGroupStateAbandoned || d[groupAbandonedCapturesKey] != strconv.Itoa(criuGroupMaxAbandoned) {
		t.Fatalf("record = %v, want abandoned %d times", d, criuGroupMaxAbandoned)
	}
	if why, _, _ := b.e.RecordBlocks(ctx, key, "sticky"); why == "" {
		t.Error("past its abandoned bound the configuration is not refused")
	}

	// Apart: two abandoned and two failed captures leave one attempt.
	mixed := map[string]string{"state": criuGroupStateRestoreFailed, "captures": "4", groupAbandonedCapturesKey: "2"}
	if !criuGroupRecaptures(mixed, time.Now(), "b") {
		t.Error("abandoned captures spent the attempts of real failures")
	}
	mixed["captures"] = "5"
	if criuGroupRecaptures(mixed, time.Now(), "b") {
		t.Error("three real failures did not stop the captures")
	}
}

// Records left "verifying" by earlier agents with their namespace gone,
// marked abandoned or not, end in one sweep: state abandoned, final (so
// they retire once idle), and no longer blocking. The outcome is counted
// once: not again for a record an earlier agent already counted.
func TestAbandonedVerify_StuckRecordsResolveInOneSweep(t *testing.T) {
	b := newAbandonBed(t, "GB300-stuck")
	ctx := context.Background()
	b.record(t, "stuck-marked", true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "gone-1",
		"captures": strconv.Itoa(criuGroupMaxCaptures), groupAbandonedKey: "2026-12-01T10:00:00Z", "startedAt": "2026-12-01T09:00:00Z"})
	b.record(t, "stuck-unmarked", false, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "gone-2",
		"captures": "1", "startedAt": "2026-12-02T09:00:00Z"})
	labels := map[string]string{"outcome": metrics.CaptureAbandoned, "gpu": "GB300-stuck", "ranks": "1"}
	before := metricValue(t, metrics.CaptureOutcomes, labels)
	b.c.resolveAbandonedVerifies(ctx, time.Now())
	if got := metricValue(t, metrics.CaptureOutcomes, labels) - before; got != 1 {
		t.Errorf("abandoned outcomes counted %v, want 1 (the record no agent counted)", got)
	}
	var cms []corev1.ConfigMap
	for _, k := range []string{"stuck-marked", "stuck-unmarked"} {
		cm, err := b.c.a.kubeClient.CoreV1().ConfigMaps(b.c.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(k), metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		cms = append(cms, *cm)
		d := cm.Data
		if d["state"] != criuGroupStateAbandoned || d[groupAbandonedCapturesKey] != "1" || !recordFinal(d) {
			t.Errorf("%s: not ended in one sweep: %v", k, d)
		}
		if !b.c.recapturesNoNS(ctx, d) {
			t.Errorf("%s: still blocks the configuration's next capture", k)
		}
	}
	if got := b.get(t, "stuck-marked")[groupAbandonedKey]; got != "2026-12-01T10:00:00Z" {
		t.Errorf("the first abandonment's time was rewritten: %q", got)
	}
	tally := tallyCaptureRecords(cms, time.Now())
	if n := tally.records[[2]string{captureRecordAbandoned, "unknown"}]; n != 2 {
		t.Errorf("inventory counts %d abandoned records, want 2: %v", n, tally.records)
	}
}

// slotOf is a v2 slot of the bed's engine.
func slotOf(t *testing.T) nscapture.Slot {
	t.Helper()
	s, err := nscapture.ParseSlot("apps/StatefulSet/engine/" + nscapture.FingerprintRule + "-fp/0")
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// The real v2 path, capture after capture: claim, commit (CommitRecord
// rewrites the record), the namespace goes, the sweep. The abandoned
// count survives every commit, so after two abandoned captures and a
// verify restore that ends cold (a real failure) the configuration has
// spent one attempt and is captured again.
func TestAbandonedVerify_V2CommitKeepsTheAbandonedCount(t *testing.T) {
	b := newAbandonBed(t, "GB300-v2-commit")
	ctx := context.Background()
	key := b.key()
	b.c.a.nsCapture = b.n
	b.c.a.nsCaptureOnce.Do(func() {})
	capture := func(ns string) {
		t.Helper()
		b.namespace(t, ns, time.Now().Add(-time.Hour))
		plan := &nscapture.Plan{Namespace: ns, Scope: "function-version/" + b.fv,
			Members: []nscapture.Member{{Pod: stsLeaderIn(ns), Slot: slotOf(t), GPU: true}}}
		ok, started, err := b.e.ClaimRecord(ctx, key, plan)
		if err != nil || !ok {
			t.Fatalf("%s: claim = %v, %v; want the record", ns, ok, err)
		}
		claimed := b.get(t, key)[groupAbandonedCapturesKey]
		rec := nscapture.Record{Key: key, State: nscapture.StateVerifying, Scope: plan.Scope, Slots: plan.Slots(),
			Checkpoints: []string{"ck-" + ns}, SourceNamespace: ns, Namespace: ns}
		if written, err := b.e.CommitRecord(ctx, key, started, rec, nil); err != nil || !written {
			t.Fatalf("%s: commit = %v, %v", ns, written, err)
		}
		if got := b.get(t, key)[groupAbandonedCapturesKey]; got != claimed {
			t.Fatalf("%s: the commit changed abandonedCaptures from %q to %q", ns, claimed, got)
		}
	}
	for i, ns := range []string{"sr-a0", "sr-a1"} {
		capture(ns)
		if err := b.c.a.kubeClient.CoreV1().Namespaces().Delete(ctx, ns, metav1.DeleteOptions{}); err != nil {
			t.Fatal(err)
		}
		b.c.resolveAbandonedVerifies(ctx, time.Now())
		if d := b.get(t, key); d["state"] != criuGroupStateAbandoned || d[groupAbandonedCapturesKey] != strconv.Itoa(i+1) {
			t.Fatalf("after abandoned capture %d: %v", i+1, d)
		}
	}
	// The third capture's verify restore ends cold: a real failure.
	capture("sr-f")
	if err := b.n.sessions.Reset(ctx, "sr-f", key, b.get(t, key)[nsClaimKey]); err != nil {
		t.Fatal(err)
	}
	if _, err := b.n.sessions.FlipCold(ctx, "sr-f", "the restored engine never served"); err != nil {
		t.Fatal(err)
	}
	why, _, err := b.e.RecordBlocks(ctx, key, "sticky")
	if d := b.get(t, key); d["state"] != criuGroupStateRestoreFailed || d["captures"] != "3" || d[groupAbandonedCapturesKey] != "2" {
		t.Fatalf("after the failed verify: %v", d)
	}
	if why != "" || err != nil {
		t.Fatalf("one attempt spent, and the configuration is refused: %q, %v", why, err)
	}
	b.namespace(t, "sr-next", time.Now().Add(-time.Hour))
	if claimed, err := b.c.claimGroupRecord(ctx, key, 0, stsLeaderIn("sr-next"), 1); err != nil || claimed == nil {
		t.Fatalf("claim = %v, %v; want the configuration captured again", claimed, err)
	}
}

// The same through the v1 path: claim, commitCapture, the namespace goes,
// the sweep; then a restore failure (recordFailure).
func TestAbandonedVerify_V1CommitKeepsTheAbandonedCount(t *testing.T) {
	b := newAbandonBed(t, "GB300-v1-commit")
	ctx := context.Background()
	const key = "k-v1-commit"
	capture := func(ns string) {
		t.Helper()
		b.namespace(t, ns, time.Now().Add(-time.Hour))
		claimed, err := b.c.claimGroupRecord(ctx, key, 0, stsLeaderIn(ns), 1)
		if err != nil || claimed == nil {
			t.Fatalf("%s: claim = %v, %v; want the record", ns, claimed, err)
		}
		data := make(map[string]string, len(claimed.Data)+4)
		for k, v := range claimed.Data {
			data[k] = v
		}
		data["state"], data["sourceNamespace"], data["checkpoint.0"], data["node.0"] = criuGroupStateVerifying, ns, "ck-"+ns, "n0"
		b.c.commitCapture(ctx, key, claimed.Data["startedAt"], data, nil, nil, false, func() {}, quietEntry())
		if got := b.get(t, key)[groupAbandonedCapturesKey]; got != claimed.Data[groupAbandonedCapturesKey] {
			t.Fatalf("%s: the commit changed abandonedCaptures from %q to %q", ns, claimed.Data[groupAbandonedCapturesKey], got)
		}
	}
	for i, ns := range []string{"v1-a0", "v1-a1"} {
		capture(ns)
		if err := b.c.a.kubeClient.CoreV1().Namespaces().Delete(ctx, ns, metav1.DeleteOptions{}); err != nil {
			t.Fatal(err)
		}
		b.c.resolveAbandonedVerifies(ctx, time.Now())
		if d := b.get(t, key); d["state"] != criuGroupStateAbandoned || d[groupAbandonedCapturesKey] != strconv.Itoa(i+1) {
			t.Fatalf("after abandoned capture %d: %v", i+1, d)
		}
	}
	capture("v1-f")
	if err := b.c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		return recordFailure(d, "ck-v1-f", true, fmt.Errorf("criu restore: exit status 1"))
	}); err != nil {
		t.Fatal(err)
	}
	if d := b.get(t, key); d["state"] != criuGroupStateRestoreFailed || d["captures"] != "3" || d[groupAbandonedCapturesKey] != "2" {
		t.Fatalf("after the failed restore: %v", d)
	}
	b.namespace(t, "v1-next", time.Now().Add(-time.Hour))
	if claimed, err := b.c.claimGroupRecord(ctx, key, 0, stsLeaderIn("v1-next"), 1); err != nil || claimed == nil {
		t.Fatalf("claim = %v, %v; want the configuration captured again", claimed, err)
	}
}

// A sweep that read a record before a newer capture took it over must not
// abandon the newer one: a capture of a namespace created again under the
// same name, now verifying there. The stale read (the old capture's
// startedAt, before the namespace's creation) says ended; the record as
// written says live.
func TestAbandonedVerify_StaleReadKeepsANewerVerify(t *testing.T) {
	b := newAbandonBed(t, "GB300-stale")
	ctx := context.Background()
	const key = "k-stale"
	created := time.Now().Add(-10 * time.Minute)
	b.namespace(t, "sr-r", created)
	newer := rfc(created.Add(5 * time.Minute))
	b.record(t, key, false, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-r",
		"captures": "2", "startedAt": newer})
	stale := map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-r", "captures": "1",
		"startedAt": rfc(created.Add(-time.Hour))}
	kc := b.c.a.kubeClient.(*fake.Clientset)
	kc.PrependReactor("list", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, &corev1.ConfigMapList{Items: []corev1.ConfigMap{{ObjectMeta: metav1.ObjectMeta{
			Name: criuGroupConfigMapName(key), Namespace: b.c.a.criuFailedNamespace(),
			Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}}, Data: stale}}}, nil
	})
	if !b.c.verifyEnded(ctx, stale) {
		t.Fatal("the stale read does not say ended: the test proves nothing")
	}
	b.c.resolveAbandonedVerifies(ctx, time.Now())
	if d := b.get(t, key); d["state"] != criuGroupStateVerifying || d[groupAbandonedKey] != "" || d["startedAt"] != newer {
		t.Fatalf("a stale read abandoned the newer verification: %v", d)
	}
}

// The capture checks admission's hold instead of trusting it: an edge pod
// admitted without the capture-hold gate (an agent of another build in a
// rollout, a namespace admitted while its record still read as a capture)
// that is Ready serves, and MarkCapturing names it, so the capturer
// refuses the edge hold (ReasonEdgeNotHeld) instead of freezing it. A
// gated edge pod is marked as before; an ungated one not Ready serves
// nothing.
func TestMarkCapturingNamesAnUngatedServingEdge(t *testing.T) {
	b := newAbandonBed(t, "GB300-ungated")
	ctx := context.Background()
	kc := b.c.a.kubeClient
	mk := func(name string, gated, ready bool) *corev1.Pod {
		p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "sr-new", UID: "u-" + types.UID(name)}}
		if gated {
			p.Spec.ReadinessGates = []corev1.PodReadinessGate{{ConditionType: capturehold.Condition}}
			p.Status.Conditions = append(p.Status.Conditions, corev1.PodCondition{Type: capturehold.Condition, Status: corev1.ConditionFalse, Reason: capturehold.AwaitingReason})
		}
		st := corev1.ConditionFalse
		if ready {
			st = corev1.ConditionTrue
		}
		p.Status.Conditions = append(p.Status.Conditions, corev1.PodCondition{Type: corev1.PodReady, Status: st})
		if _, err := kc.CoreV1().Pods("sr-new").Create(ctx, p, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		return p
	}
	gated, idle, serving := mk("fe-gated", true, false), mk("fe-idle", false, false), mk("fe-serving", false, true)
	if s, err := b.e.MarkCapturing(ctx, []*corev1.Pod{gated, idle}); s != "" || err != nil {
		t.Fatalf("a gated edge and an ungated one not Ready: serving %q, %v; want none", s, err)
	}
	if s, err := b.e.MarkCapturing(ctx, []*corev1.Pod{gated, idle, serving}); s != "fe-serving" || err != nil {
		t.Fatalf("an ungated Ready edge pod: serving %q, %v; want fe-serving (it serves unheld)", s, err)
	}
	gone := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "fe-gone", Namespace: "sr-new"}}
	if s, _ := b.e.MarkCapturing(ctx, []*corev1.Pod{gone}); s != "fe-gone" {
		t.Fatalf("an ungated edge pod that cannot be read: serving %q; want it counted as serving", s)
	}
}

// A capture bound to a namespace that has ended, recorded by another
// build, is captured again (boundToEndedNamespace). Admission must read it
// as no capture, so the new namespace is held for that capture: otherwise
// the namespace is admitted serving (nothing held) and the recapture
// freezes a namespace NVCF already routes to. A capture this build bound
// stays a capture: admitted without a hold, and its capture is not
// attempted again.
func TestBoundCaptureOfAnEndedNamespace_AdmissionHolds(t *testing.T) {
	b := newAbandonBed(t, "GB300-bound-admit")
	ctx := context.Background()
	key := b.key()
	started := time.Now().Add(-30 * time.Minute)
	b.namespace(t, "sr-new", time.Now())
	bound := func(bundle string) {
		b.record(t, key, true, map[string]string{"state": criuGroupStateComplete, "namespace": "sr-gone", nscapture.ServicesKey: "none",
			"boundNamespace": "sr-gone", "captures": "1", "startedAt": rfc(started), groupAgentBundleKey: bundle})
	}
	labels := map[string]string{"function-version-id": b.fv}

	bound("v-older")
	if _, found, err := b.n.record(ctx, "sr-new", labels); found || err != nil {
		t.Errorf("admission reads a bound capture of an ended namespace, to be captured again, as a capture (found %v, err %v): the new namespace would serve unheld", found, err)
	}
	if why, _, err := b.e.RecordBlocks(ctx, key, "sticky"); why != "" || err != nil {
		t.Errorf("its capture is refused: %q, %v", why, err)
	}

	bound(b.c.a.currentBundle())
	if _, found, err := b.n.record(ctx, "sr-new", labels); !found || err != nil {
		t.Errorf("a capture this build bound is no longer read as a capture (found %v, err %v)", found, err)
	}
	if why, _, _ := b.e.RecordBlocks(ctx, key, "sticky"); why == "" {
		t.Error("a capture this build bound is captured again: it would bind again")
	}
}

// A complete capture recorded under an older rule whose attempts are all
// spent (captures=4: its last recapture was for an earlier rule) is
// captured again once for the current rule: a rule change says nothing
// bad about the capture. Admission holds the namespace for it. The
// recapture records the rule, so the same record is not captured again
// for it, and a recapture that fails falls back to the attempt budget,
// which is spent: no loop.
func TestOlderRuleRecapture_OncePerRuleWhateverTheBudget(t *testing.T) {
	b := newAbandonBed(t, "GB300-rule")
	ctx := context.Background()
	key := b.key()
	b.c.a.nsCapture = b.n
	b.c.a.nsCaptureOnce.Do(func() {})
	labels := map[string]string{"function-version-id": b.fv}
	b.namespace(t, "sr-new", time.Now())
	older := func(extra map[string]string) {
		d := map[string]string{"state": criuGroupStateComplete, "namespace": "sr-gone", nscapture.ServicesKey: "none", "captures": "4",
			"startedAt": rfc(time.Now().Add(-48 * time.Hour))}
		maps.Copy(d, extra)
		b.record(t, key, true, d)
		cm, _ := b.c.a.kubeClient.CoreV1().ConfigMaps(b.c.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
		cm.Data["slot.0"] = "apps/StatefulSet/engine/01b2b0956e538ebe/0" // before the fingerprint rule
		if _, err := b.c.a.kubeClient.CoreV1().ConfigMaps(b.c.a.criuFailedNamespace()).Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
	}

	older(nil)
	d := b.get(t, key)
	if !nscapture.RecordedUnderOlderRule(d) || captureBudgetLeft(d, true) {
		t.Fatalf("the bed is not an older-rule record with its budget spent: %v", d)
	}
	if !criuGroupRecaptures(d, time.Now(), b.c.a.currentBundle()) {
		t.Fatal("an older-rule record with its attempts spent is not captured again for the new rule")
	}
	if _, found, err := b.n.record(ctx, "sr-new", labels); found || err != nil {
		t.Fatalf("admission served the older-rule record (found %v, err %v): every namespace would start cold", found, err)
	}
	plan := &nscapture.Plan{Namespace: "sr-new", Scope: "function-version/" + b.fv,
		Members: []nscapture.Member{{Pod: stsLeaderIn("sr-new"), Slot: slotOf(t), GPU: true}}}
	ok, started, err := b.e.ClaimRecord(ctx, key, plan)
	if err != nil || !ok {
		t.Fatalf("claim = %v, %v", ok, err)
	}
	if got := b.get(t, key)[nscapture.RuleRecaptureKey]; got != nscapture.RecordRule {
		t.Fatalf("the claim did not record its rule: %q", got)
	}

	// It fails: the attempt budget decides, and it is spent.
	b.e.EndCapture(ctx, key, started, "the capture failed")
	if d := b.get(t, key); criuGroupRecaptures(d, time.Now(), b.c.a.currentBundle()) || d[nscapture.RuleRecaptureKey] != nscapture.RecordRule {
		t.Fatalf("a failed rule recapture is captured again, or forgot its rule: %v", d)
	}

	// It succeeds: the record is of the current rule, its rule kept.
	ok, _, err = b.e.ClaimRecord(ctx, key, plan)
	if ok || err != nil {
		t.Fatalf("a failed rule recapture with its budget spent was claimed again: %v %v", ok, err)
	}
	older(nil)
	if ok, started, err = b.e.ClaimRecord(ctx, key, plan); err != nil || !ok {
		t.Fatalf("claim = %v, %v", ok, err)
	}
	rec := nscapture.Record{Key: key, State: nscapture.StateComplete, Scope: plan.Scope, Slots: plan.Slots(),
		Checkpoints: []string{"ck-new"}, Namespace: "sr-new", ServicesRecorded: true}
	if written, err := b.e.CommitRecord(ctx, key, started, rec, nil); err != nil || !written {
		t.Fatalf("commit = %v, %v", written, err)
	}
	d = b.get(t, key)
	if nscapture.RecordedUnderOlderRule(d) || d[nscapture.RuleRecaptureKey] != nscapture.RecordRule || criuGroupRecaptures(d, time.Now(), b.c.a.currentBundle()) {
		t.Fatalf("after its rule recapture: %v", d)
	}

	// A record still of an older rule after its recapture for this rule
	// is not captured again for it.
	older(map[string]string{nscapture.RuleRecaptureKey: nscapture.RecordRule})
	if criuGroupRecaptures(b.get(t, key), time.Now(), b.c.a.currentBundle()) {
		t.Fatal("captured again for a rule it was already captured again for")
	}
	if _, found, _ := b.n.record(ctx, "sr-new", labels); !found {
		t.Fatal("admission holds for a recapture that will not come")
	}
	// One recorded for an earlier rule is due again.
	older(map[string]string{nscapture.RuleRecaptureKey: "namespace"})
	if !criuGroupRecaptures(b.get(t, key), time.Now(), b.c.a.currentBundle()) {
		t.Fatal("a recapture for an earlier rule stops the current rule's")
	}
	// The abandoned-capture limit still holds.
	older(map[string]string{groupAbandonedCapturesKey: strconv.Itoa(criuGroupMaxAbandoned)})
	if criuGroupRecaptures(b.get(t, key), time.Now(), b.c.a.currentBundle()) {
		t.Fatal("captured again past the abandoned-capture limit")
	}
}

// A capture of a configuration whose older-rule record is due its rule
// recapture is refused before the claim. Admission says why it holds a
// namespace: for the recapture (record() reports HeldForRule, which the
// webhook stamps on the held pods), and only those namespaces count. On
// the rollout that makes the record due, the namespaces already serving
// (no hold) and those held for the capture the record is of (a gate, no
// stamp) are refused as often as the agents decide them again, and must
// not spend it; nor one stamped for an older rule. A held namespace
// counts once, however often it is refused; agents-unsettled never
// counts. A structural refusal of a held namespace spends it at once, and
// transient refusals of nscapture.MaxRuleRecaptureRefusals held
// namespaces spend it: the next namespace is served the record (it
// restores nowhere and says so) instead of held, and the spending is said
// by an event.
func TestOlderRuleRecapture_RefusalsEndTheHolds(t *testing.T) {
	edgeServes := &nscapture.Refusal{Reason: nscapture.ReasonEdgeNotHeld, Detail: "edge pod e already serves"}
	restarted := &nscapture.Refusal{Reason: nscapture.ReasonNotWarm, Detail: "member m restarted before the capture"}
	structural := &nscapture.Refusal{Reason: nscapture.ReasonTransport, Detail: "process 7 holds RDMA devices"}
	transient := &nscapture.Refusal{Reason: nscapture.ReasonPreflight, Detail: "a peer is not reachable"}
	unsettled := &nscapture.Refusal{Reason: nscapture.ReasonAgentsUnsettled, Detail: "an agent is not settled"}
	type refusal struct {
		a nscapture.NamespaceAdmission
		r *nscapture.Refusal
	}
	heldFor := func(ns, rule string) nscapture.NamespaceAdmission {
		a := nscapture.NamespaceAdmission{Namespace: ns, HeldForRule: rule}
		if rule != "" {
			a.Pod = &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "edge-0"}}
		}
		return a
	}
	held := func(ns string) nscapture.NamespaceAdmission { return heldFor(ns, nscapture.RecordRule) }
	// Admitted with no hold, or held with no stamp (for the capture the
	// record is of): the same to the count.
	unstamped := func(ns string) nscapture.NamespaceAdmission { return heldFor(ns, "") }
	repeat := func(n int, f func(i int) []refusal) []refusal {
		var out []refusal
		for i := 0; i < n; i++ {
			out = append(out, f(i)...)
		}
		return out
	}
	for _, tc := range []struct {
		name     string
		refusals []refusal
		spent    bool
	}{
		{"held for the original capture, refused again and again", repeat(nscapture.MaxRuleRecaptureRefusals, func(int) []refusal {
			return []refusal{{unstamped("sr-h1"), edgeServes}, {unstamped("sr-h2"), restarted}, {unstamped("sr-h3"), structural}}
		}), false},
		{"serving unheld namespaces refused again and again", repeat(20, func(i int) []refusal {
			return []refusal{{unstamped("sr-s" + strconv.Itoa(i%4)), edgeServes}, {unstamped("sr-s" + strconv.Itoa(i%4)), transient}}
		}), false},
		{"stamped for an older rule", repeat(nscapture.MaxRuleRecaptureRefusals, func(i int) []refusal {
			return []refusal{{heldFor("sr-o"+strconv.Itoa(i), "namespace"), structural}}
		}), false},
		{"one held namespace refused after restarts", repeat(nscapture.MaxRuleRecaptureRefusals, func(int) []refusal {
			return []refusal{{held("sr-h"), transient}}
		}), false},
		{"agents-unsettled", repeat(nscapture.MaxRuleRecaptureRefusals, func(i int) []refusal {
			return []refusal{{held("sr-h" + strconv.Itoa(i)), unsettled}}
		}), false},
		{"held namespaces, transient", repeat(nscapture.MaxRuleRecaptureRefusals, func(i int) []refusal {
			return []refusal{{held("sr-h" + strconv.Itoa(i)), transient}}
		}), true},
		{"held namespace, structural", []refusal{{held("sr-h"), structural}}, true},
		// Unheld namespaces refused first and between the held ones (older
		// webhooks, a webhook that could not read the record) take nothing
		// from the held ones' count.
		{"held namespaces among many unheld refusals", repeat(nscapture.MaxRuleRecaptureRefusals, func(i int) []refusal {
			out := repeat(7, func(j int) []refusal { return []refusal{{unstamped("sr-u" + strconv.Itoa(i*7+j)), edgeServes}} })
			return append(out, refusal{held("sr-h" + strconv.Itoa(i)), transient})
		}), true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newAbandonBed(t, "GB300-refused-"+strconv.Itoa(len(tc.name)))
			ctx := context.Background()
			key := b.key()
			labels := map[string]string{"function-version-id": b.fv}
			b.namespace(t, "sr-new", time.Now())
			b.record(t, key, true, map[string]string{"state": criuGroupStateComplete, "namespace": "sr-gone", nscapture.ServicesKey: "none", "captures": "4",
				"startedAt": rfc(time.Now().Add(-48 * time.Hour))})
			cms := b.c.a.kubeClient.CoreV1().ConfigMaps(b.c.a.criuFailedNamespace())
			cm, _ := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
			cm.Data["slot.0"] = "apps/StatefulSet/engine/01b2b0956e538ebe/0"
			if _, err := cms.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
				t.Fatal(err)
			}
			for i, r := range tc.refusals {
				// Held for the rule recapture while it is due, and admission
				// says so (the webhook stamps the held pods with it).
				if rec, found, _ := b.n.record(ctx, "sr-new", labels); found || rec.HeldForRule != nscapture.RecordRule {
					t.Fatalf("refusal %d: not held for the rule recapture while it is due: %v %q", i, found, rec.HeldForRule)
				}
				if err := b.e.RefusedBeforeClaim(ctx, key, r.a, r.r); err != nil {
					t.Fatal(err)
				}
			}
			_, found, err := b.n.record(ctx, "sr-new", labels)
			d := b.get(t, key)
			if err != nil || found != tc.spent || nscapture.RuleRecaptureDue(d) == tc.spent || d["state"] != criuGroupStateComplete {
				t.Fatalf("spent %v: next namespace served %v (%v), record %v", tc.spent, found, err, d)
			}
			if tc.name == "one held namespace refused after restarts" && d[nscapture.RuleRecaptureRefusalsKey] != nscapture.RecordRule+"=sr-h" {
				t.Fatalf("one held namespace refused %d times did not count once: %v", nscapture.MaxRuleRecaptureRefusals, d)
			}
			ev := ""
			for e := event(b.c.a.events.(*k8sevents.FakeRecorder)); e != ""; e = event(b.c.a.events.(*k8sevents.FakeRecorder)) {
				if strings.Contains(e, eventRuleRecaptureSpent.String()) {
					ev = e
				}
			}
			if (ev != "") != tc.spent {
				t.Fatalf("spent %v, event %q", tc.spent, ev)
			}
		})
	}
}

// Admission holds a namespace for the rule recapture (HeldForRule) only
// while it is due: once it is made (or spent) the record is served, and
// nothing says the namespace was held for it.
func TestOlderRuleRecapture_AdmissionSaysWhyItHolds(t *testing.T) {
	b := newAbandonBed(t, "GB300-held-for")
	ctx := context.Background()
	key := b.key()
	labels := map[string]string{"function-version-id": b.fv}
	b.namespace(t, "sr-new", time.Now())
	b.record(t, key, true, map[string]string{"state": criuGroupStateComplete, "namespace": "sr-gone", nscapture.ServicesKey: "none", "captures": "1",
		"startedAt": rfc(time.Now().Add(-48 * time.Hour))})
	cms := b.c.a.kubeClient.CoreV1().ConfigMaps(b.c.a.criuFailedNamespace())
	cm, _ := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	cm.Data["slot.0"] = "apps/StatefulSet/engine/01b2b0956e538ebe/0"
	if _, err := cms.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if rec, found, err := b.n.record(ctx, "sr-new", labels); found || err != nil || rec.HeldForRule != nscapture.RecordRule {
		t.Fatalf("due: %v %v %q", found, err, rec.HeldForRule)
	}
	cm, _ = cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	cm.Data[nscapture.RuleRecaptureKey] = nscapture.RecordRule
	if _, err := cms.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	rec, found, err := b.n.record(ctx, "sr-new", labels)
	if err != nil || !found || rec.HeldForRule != "" {
		t.Fatalf("made: %v %v %q", found, err, rec.HeldForRule)
	}
}

// A namespace held for a due rule recapture whose capture is never
// decided (the leader's agent gone, a driver gate or a plan that keeps
// waiting) gets no refusal: its hold expires (considerHold, HoldExpired).
// That expiry counts as a transient refusal of the namespace, once
// however many of its pods expire, so the holds end after
// nscapture.MaxRuleRecaptureRefusals such namespaces instead of every
// scale-up waiting out the hold limit for good. An expired hold of a
// namespace not stamped for the current rule never counts.
func TestOlderRuleRecapture_ExpiredHoldsEndTheHolds(t *testing.T) {
	for _, tc := range []struct {
		name  string
		stamp string
		spent bool
	}{
		{"stamped for the current rule", nscapture.RecordRule, true},
		{"unstamped", "", false},
		{"stamped for an older rule", "namespace", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newAbandonBed(t, "GB300-expired-"+strconv.Itoa(len(tc.name)))
			ctx := context.Background()
			key := b.key()
			labels := map[string]string{"function-version-id": b.fv}
			b.record(t, key, true, map[string]string{"state": criuGroupStateComplete, "namespace": "sr-gone", nscapture.ServicesKey: "none", "captures": "4",
				"startedAt": rfc(time.Now().Add(-48 * time.Hour))})
			cms := b.c.a.kubeClient.CoreV1().ConfigMaps(b.c.a.criuFailedNamespace())
			cm, _ := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
			cm.Data["slot.0"] = "apps/StatefulSet/engine/01b2b0956e538ebe/0"
			if _, err := cms.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
				t.Fatal(err)
			}
			b.namespace(t, "sr-new", time.Now())
			for i := 0; i < nscapture.MaxRuleRecaptureRefusals; i++ {
				if rec, found, _ := b.n.record(ctx, "sr-new", labels); found || rec.HeldForRule != nscapture.RecordRule {
					t.Fatalf("namespace %d: not held for the rule recapture while it is due: %v %q", i, found, rec.HeldForRule)
				}
				ns := "sr-h" + strconv.Itoa(i)
				b.namespace(t, ns, time.Now())
				// Two held pods of the namespace expire: it counts once.
				for _, name := range []string{"engine-0", "engine-1"} {
					p := held(stsRank(name, "0", "1", types.UID("sts-"+ns), false), time.Now().Add(-captureHoldLimit-time.Minute))
					p.Namespace = ns
					if tc.stamp != "" {
						p.Annotations[nscapture.HeldForRuleAnnotation] = tc.stamp
					}
					createPods(t, b.c.a.kubeClient, p)
					cur, err := b.c.a.kubeClient.CoreV1().Pods(ns).Get(ctx, name, metav1.GetOptions{})
					if err != nil {
						t.Fatal(err)
					}
					b.n.considerHold(ctx, cur)
					if !settled(t, b.c.a.kubeClient, p) {
						t.Fatalf("%s/%s: an expired hold was not released", ns, name)
					}
				}
				d := b.get(t, key)
				if tc.spent && i < nscapture.MaxRuleRecaptureRefusals-1 && !strings.HasSuffix(d[nscapture.RuleRecaptureRefusalsKey], ns) {
					t.Fatalf("namespace %d: its expired hold did not count once: %v", i, d)
				}
			}
			_, found, err := b.n.record(ctx, "sr-new", labels)
			d := b.get(t, key)
			if err != nil || found != tc.spent || nscapture.RuleRecaptureDue(d) == tc.spent || d["state"] != criuGroupStateComplete {
				t.Fatalf("spent %v: next namespace served %v (%v), record %v", tc.spent, found, err, d)
			}
			if !tc.spent && d[nscapture.RuleRecaptureRefusalsKey] != "" {
				t.Fatalf("expired holds not stamped for the current rule counted: %v", d)
			}
			ev := ""
			for e := event(b.c.a.events.(*k8sevents.FakeRecorder)); e != ""; e = event(b.c.a.events.(*k8sevents.FakeRecorder)) {
				if strings.Contains(e, eventRuleRecaptureSpent.String()) {
					ev = e
				}
			}
			if (ev != "") != tc.spent {
				t.Fatalf("spent %v, event %q", tc.spent, ev)
			}
		})
	}
}

// In worker hold mode the edge's gate expiring is not the end of the
// capture: the workers stay held (renewed up to nsWorkerHoldLimit), and a
// slow cold start can still be decided and captured. So the gate's
// expiry does not count toward spending the rule recapture while a worker
// hold is live; the worker hold lapsing undecided does, once per
// namespace. An unstamped lapse never counts.
func TestOlderRuleRecapture_WorkerModeCountsTheLapseNotTheGate(t *testing.T) {
	b := newAbandonBed(t, "GB300-worker-lapse")
	ctx := context.Background()
	key := b.key()
	b.c.a.nsCapture = b.n
	b.c.a.nsCaptureOnce.Do(func() {})
	b.record(t, key, true, map[string]string{"state": criuGroupStateComplete, "namespace": "sr-gone", nscapture.ServicesKey: "none", "captures": "4",
		"startedAt": rfc(time.Now().Add(-48 * time.Hour))})
	cms := b.c.a.kubeClient.CoreV1().ConfigMaps(b.c.a.criuFailedNamespace())
	cm, _ := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	cm.Data["slot.0"] = "apps/StatefulSet/engine/01b2b0956e538ebe/0"
	if _, err := cms.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	pods := b.c.a.kubeClient.CoreV1()
	// A held worker-mode edge: its gate past captureHoldLimit, its worker
	// hold live (renewed), stamped when stamp.
	worker := func(ns, stamp string) {
		b.namespace(t, ns, time.Now())
		b.n.next.Store(ns, time.Now().Add(time.Hour)) // no attempt runs
		p := held(stsRank("engine-0", "0", "1", types.UID("sts-"+ns), false), time.Now().Add(-captureHoldLimit-time.Minute))
		p.Namespace, p.UID = ns, types.UID(ns+"-engine-0")
		p.CreationTimestamp = metav1.NewTime(time.Now().Add(-captureHoldLimit - 10*time.Minute))
		p.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i-" + ns}}
		p.Annotations[nscapture.HoldAnnotation] = nscapture.FormatHold(time.Now().Add(nscapture.HoldLease))
		if stamp != "" {
			p.Annotations[nscapture.HeldForRuleAnnotation] = stamp
		}
		createPods(t, b.c.a.kubeClient, p)
	}
	consider := func(ns string) {
		cur, err := pods.Pods(ns).Get(ctx, "engine-0", metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		b.c.considerNamespace(ctx, cur)
	}
	// lapse makes ns's worker hold lapse undecided: past nsWorkerHoldLimit,
	// its deadline passed and nothing cleared it.
	lapse := func(ns string) {
		cur, err := pods.Pods(ns).Get(ctx, "engine-0", metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		cur.CreationTimestamp = metav1.NewTime(time.Now().Add(-nsWorkerHoldLimit - time.Minute))
		cur.Annotations[nscapture.HoldAnnotation] = nscapture.FormatHold(time.Now().Add(-time.Minute))
		if _, err := pods.Pods(ns).Update(ctx, cur, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	counted := func() string { return b.get(t, key)[nscapture.RuleRecaptureRefusalsKey] }

	for i := 0; i < nscapture.MaxRuleRecaptureRefusals; i++ {
		ns := "sr-w" + strconv.Itoa(i)
		worker(ns, nscapture.RecordRule)
		consider(ns)
		if cur, _ := pods.Pods(ns).Get(ctx, "engine-0", metav1.GetOptions{}); !capturehold.Settled(cur) {
			t.Fatalf("%s: the expired gate was not released", ns)
		}
		if c := counted(); c != "" {
			t.Fatalf("%s: the edge gate's expiry counted with its worker hold live: %q", ns, c)
		}
	}
	if !nscapture.RuleRecaptureDue(b.get(t, key)) {
		t.Fatal("gate expiries with live worker holds spent the recapture")
	}

	// An unstamped worker hold lapsing never counts.
	worker("sr-u", "")
	lapse("sr-u")
	consider("sr-u")
	if c := counted(); c != "" {
		t.Fatalf("an unstamped lapse counted: %q", c)
	}

	// The stamped worker holds lapse undecided: each namespace counts
	// once, however often it is seen, and the last spends it.
	for i := 0; i < nscapture.MaxRuleRecaptureRefusals; i++ {
		ns := "sr-w" + strconv.Itoa(i)
		lapse(ns)
		consider(ns)
		consider(ns)
		if i < nscapture.MaxRuleRecaptureRefusals-1 && !strings.HasSuffix(counted(), ns) {
			t.Fatalf("%s: its lapsed worker hold did not count: %q", ns, counted())
		}
	}
	d := b.get(t, key)
	if nscapture.RuleRecaptureDue(d) || d["state"] != criuGroupStateComplete {
		t.Fatalf("three lapsed stamped worker holds did not spend the recapture: %v", d)
	}
	ev := ""
	for e := event(b.c.a.events.(*k8sevents.FakeRecorder)); e != ""; e = event(b.c.a.events.(*k8sevents.FakeRecorder)) {
		if strings.Contains(e, eventRuleRecaptureSpent.String()) {
			ev = e
		}
	}
	if ev == "" {
		t.Fatal("no spent event")
	}
}

// lapsedWorkerBed is a bed whose record is due its rule recapture, with a
// stamped worker pod of namespace ns whose worker hold lapsed undecided
// (past nsWorkerHoldLimit, deadline passed), no attempt running.
func lapsedWorkerBed(t *testing.T, gpu, ns string) (*abandonBed, *corev1.Pod) {
	t.Helper()
	b := newAbandonBed(t, gpu)
	ctx := context.Background()
	key := b.key()
	b.c.a.nsCapture = b.n
	b.c.a.nsCaptureOnce.Do(func() {})
	b.record(t, key, true, map[string]string{"state": criuGroupStateComplete, "namespace": "sr-gone", nscapture.ServicesKey: "none", "captures": "4",
		"startedAt": rfc(time.Now().Add(-48 * time.Hour))})
	cms := b.c.a.kubeClient.CoreV1().ConfigMaps(b.c.a.criuFailedNamespace())
	cm, _ := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	cm.Data["slot.0"] = "apps/StatefulSet/engine/01b2b0956e538ebe/0"
	if _, err := cms.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	b.namespace(t, ns, time.Now())
	b.n.next.Store(ns, time.Now().Add(time.Hour)) // no attempt runs
	p := stsRank("engine-0", "0", "1", types.UID("sts-"+ns), false)
	p.Namespace, p.UID = ns, types.UID(ns+"-engine-0")
	p.CreationTimestamp = metav1.NewTime(time.Now().Add(-nsWorkerHoldLimit - time.Minute))
	p.Spec.Containers[0].Env = []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i-" + ns}}
	p.Annotations[nscapture.HoldAnnotation] = nscapture.FormatHold(time.Now().Add(-time.Minute))
	p.Annotations[nscapture.HeldForRuleAnnotation] = nscapture.RecordRule
	createPods(t, b.c.a.kubeClient, &p)
	cur, err := b.c.a.kubeClient.CoreV1().Pods(ns).Get(ctx, "engine-0", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	return b, cur
}

// The informer's periodic resync delivers UpdateFunc(old, new) with the
// same object: a lapsed worker hold gets no other event, so the handler
// must not filter unchanged objects, and the resync alone counts it.
func TestOlderRuleRecapture_ResyncCountsALapsedWorkerHold(t *testing.T) {
	b, pod := lapsedWorkerBed(t, "GB300-resync", "sr-r")
	b.c.podEvents(context.Background()).OnUpdate(pod, pod)
	if got := b.get(t, b.key())[nscapture.RuleRecaptureRefusalsKey]; got != nscapture.RecordRule+"=sr-r" {
		t.Fatalf("a resync of a lapsed stamped worker pod did not count it: %q", got)
	}
}

// A pod deleted (a force delete included: only DeleteFunc, maybe as a
// tombstone) is forgotten: its lapsed-hold entry goes with it.
func TestOlderRuleRecapture_ForgetPodClearsLapsed(t *testing.T) {
	for _, tombstone := range []bool{false, true} {
		b, pod := lapsedWorkerBed(t, "GB300-forget-"+strconv.FormatBool(tombstone), "sr-f")
		h := b.c.podEvents(context.Background())
		h.OnUpdate(pod, pod)
		if _, ok := b.n.lapsed.Load(pod.UID); !ok {
			t.Fatal("the lapsed hold was not recorded")
		}
		var obj any = pod
		if tombstone {
			obj = cache.DeletedFinalStateUnknown{Key: pod.Namespace + "/" + pod.Name, Obj: pod}
		}
		h.OnDelete(obj)
		if _, ok := b.n.lapsed.Load(pod.UID); ok {
			t.Fatalf("tombstone %v: a deleted pod's lapsed entry was kept", tombstone)
		}
	}
}

// ClaimRecord claims the record, then marks it v2. When the mark cannot
// be written, the claim is ended (restore-failed, captured again while
// attempts remain) rather than left capturing without its mark until it
// is stale; and when the record no longer carries this claim (another
// capture took it between the two writes), the claim is not reported.
func TestNSClaimRecordEndsAClaimItCannotMark(t *testing.T) {
	plan := func(b *abandonBed) *nscapture.Plan {
		return &nscapture.Plan{Namespace: "sr-new", Scope: "function-version/" + b.fv,
			Members: []nscapture.Member{{Pod: stsLeaderIn("sr-new"), Slot: slotOf(t), GPU: true}}}
	}
	t.Run("mark write fails", func(t *testing.T) {
		b := newAbandonBed(t, "GB300-claim-mark-fails")
		ctx := context.Background()
		key := b.key()
		b.namespace(t, "sr-new", time.Now().Add(-time.Hour))
		kc := b.c.a.kubeClient.(*fake.Clientset)
		failed := false
		kc.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
			if failed {
				return false, nil, nil
			}
			failed = true
			return true, nil, errWriteRefused()
		})
		ok, _, err := b.e.ClaimRecord(ctx, key, plan(b))
		if ok || err == nil {
			t.Fatalf("claim with its mark unwritten = %v, %v; want not claimed, with the error", ok, err)
		}
		if d := b.get(t, key); d["state"] != criuGroupStateRestoreFailed {
			t.Fatalf("the unmarked claim stays %q: it blocks the configuration until it is stale: %v", d["state"], d)
		}
	})
	t.Run("record taken between the writes", func(t *testing.T) {
		b := newAbandonBed(t, "GB300-claim-taken")
		ctx := context.Background()
		key := b.key()
		b.namespace(t, "sr-new", time.Now().Add(-time.Hour))
		kc := b.c.a.kubeClient.(*fake.Clientset)
		kc.PrependReactor("get", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
			if a.(k8stesting.GetAction).GetName() != criuGroupConfigMapName(key) {
				return false, nil, nil
			}
			obj, err := kc.Tracker().Get(a.GetResource(), a.GetNamespace(), criuGroupConfigMapName(key))
			if err != nil {
				return true, nil, err
			}
			cm := obj.(*corev1.ConfigMap).DeepCopy()
			cm.Data[nsClaimKey] = "another-claim" // another capture's claim
			return true, cm, nil
		})
		if ok, _, err := b.e.ClaimRecord(ctx, key, plan(b)); ok || err != nil {
			t.Fatalf("claim of a record another capture took = %v, %v; want not claimed", ok, err)
		}
	})
}

// A restore records the pods it made; verification reads only them. When
// that write fails, the error is returned and the record is left as it
// is: the driver does not complete the session on it, so the next driver
// records the pods, or the session's bound ends it cold, which fails a
// capture being verified (resolveColdVerify). Ending the capture here
// instead would end one whose session another driver still completes.
func TestNSRestoreReportsRestoredPodsItCannotRecord(t *testing.T) {
	for _, tc := range []struct{ state, want string }{
		{criuGroupStateVerifying, criuGroupStateVerifying},
		{criuGroupStateComplete, criuGroupStateComplete},
	} {
		t.Run(tc.state, func(t *testing.T) {
			b := newAbandonBed(t, "GB300-restored-pods-"+tc.state)
			key := b.key()
			b.record(t, key, true, map[string]string{"state": tc.state, "sourceNamespace": "sr-a", "captures": "1",
				"startedAt": time.Now().Add(-time.Hour).UTC().Format(time.RFC3339)})
			kc := b.c.a.kubeClient.(*fake.Clientset)
			failed := false
			kc.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
				if failed {
					return false, nil, nil
				}
				failed = true
				return true, nil, errWriteRefused()
			})
			err := (&nsRestoreEngine{n: b.n, log: quietEntry()}).recordRestoredPods(context.Background(), key, "ck-0", []string{"u0/main"}, func(context.Context) (bool, error) { return true, nil })
			if d := b.get(t, key); err == nil || d["state"] != tc.want || d[groupRestoredPodsKey] != "" {
				t.Fatalf("err %v, record %q after the restored pods could not be recorded, want an error and %q: %v", err, d["state"], tc.want, d)
			}
		})
	}
}

// A restore attempt that lost the namespace (owns false, or the session
// unreadable) records nothing on the record: neither its restored pods
// on success nor, when that write fails, the end of the capture being
// verified. The control (owns true) records them.
func TestNSRestoreRecordsNothingOnceItLostTheNamespace(t *testing.T) {
	for _, tc := range []struct {
		name      string
		owns      func(context.Context) (bool, error)
		writeFail bool
		recorded  bool
		err       bool
	}{
		{"owns: records", func(context.Context) (bool, error) { return true, nil }, false, true, false},
		{"lost: success writes nothing", func(context.Context) (bool, error) { return false, nil }, false, false, false},
		{"session unreadable: writes nothing", func(context.Context) (bool, error) { return false, errors.New("timeout") }, false, false, true},
		{"lost: failure ends nothing", func(context.Context) (bool, error) { return false, nil }, true, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newAbandonBed(t, "GB300-stale-record-"+strings.ReplaceAll(tc.name, " ", "-"))
			key := b.key()
			b.record(t, key, true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-a", "captures": "1",
				"startedAt": time.Now().Add(-time.Hour).UTC().Format(time.RFC3339)})
			before := b.get(t, key)
			if tc.writeFail {
				// The first write (the restored pods) fails; the end of
				// the capture would be the next.
				kc := b.c.a.kubeClient.(*fake.Clientset)
				failed := false
				kc.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
					if failed {
						return false, nil, nil
					}
					failed = true
					return true, nil, errWriteRefused()
				})
			}
			owns := tc.owns
			if tc.writeFail {
				// Owned at the first write, lost before the second.
				n := 0
				owns = func(ctx context.Context) (bool, error) {
					if n++; n == 1 {
						return true, nil
					}
					return tc.owns(ctx)
				}
			}
			err := (&nsRestoreEngine{n: b.n, log: quietEntry()}).recordRestoredPods(context.Background(), key, "ck-0", []string{"u0/main"}, owns)
			if (err != nil) != tc.err {
				t.Fatalf("err %v, want an error: %v", err, tc.err)
			}
			after := b.get(t, key)
			if got := after[groupRestoredPodsKey] != ""; got != tc.recorded {
				t.Fatalf("restored pods recorded %v, want %v: %v", got, tc.recorded, after)
			}
			if !tc.recorded && !maps.Equal(before, after) {
				t.Fatalf("a stale attempt changed the record:\n was %v\n now %v", before, after)
			}
		})
	}
}

// A capture being verified in a namespace that still exists, which
// nothing can verify any more because a write failed or an agent stopped
// between two writes, is ended by the recovery sweep (restore-failed,
// captured again while attempts remain) once it is past the time a
// capture can still be committing. Each crash point leaves one of these:
// the record published verifying before its session was opened (the
// agent stopped between the two); the session reset and the end both
// failed (an older capture's session, or none, is left); the verify
// restore's pods were not recorded and the end failed too (the session is
// restored, the record has no restored pods). A record whose verification
// can still run is left alone.
func TestOrphanedVerifyIsEndedByRecovery(t *testing.T) {
	now := time.Now()
	old := now.Add(-2 * time.Hour)
	for _, tc := range []struct {
		name    string
		started time.Time
		session func(b *abandonBed, key string) // nil: no session
		pods    string
		want    string
	}{
		{"published before its session", old, nil, "", criuGroupStateRestoreFailed},
		{"session reset and end both failed", old, func(b *abandonBed, key string) {
			b.n.sessions.Now = func() time.Time { return old.Add(-time.Hour) } // an older capture's session
			defer func() { b.n.sessions.Now = nil }()
			if err := b.n.sessions.Reset(context.Background(), "sr-a", key, "claim-0"); err != nil {
				panic(err)
			}
		}, "", criuGroupStateRestoreFailed},
		{"an older capture's cold session", old, func(b *abandonBed, key string) {
			b.n.sessions.Now = func() time.Time { return old.Add(-time.Hour) }
			defer func() { b.n.sessions.Now = nil }()
			if err := b.n.sessions.Reset(context.Background(), "sr-a", key, "claim-0"); err != nil {
				panic(err)
			}
			if ok, err := b.n.sessions.FlipCold(context.Background(), "sr-a", "an older capture's restore ended cold"); !ok || err != nil {
				panic(fmt.Sprint(ok, err))
			}
		}, "", criuGroupStateRestoreFailed},
		{"completed with its restored pods unrecorded", old, func(b *abandonBed, key string) {
			ctx := context.Background()
			if err := b.n.sessions.Reset(ctx, "sr-a", key, bedClaim); err != nil {
				panic(err)
			}
			if ok, err := b.n.sessions.Mark(ctx, "sr-a", nscapture.SessionPending, nscapture.SessionRestored); !ok || err != nil {
				panic(fmt.Sprint(ok, err))
			}
			sess, err := b.n.sessions.Get(ctx, "sr-a")
			if err != nil {
				panic(err)
			}
			if ok, err := b.n.sessions.MarkCompleted(ctx, "sr-a", sess); !ok || err != nil {
				panic(fmt.Sprint(ok, err))
			}
		}, "", criuGroupStateRestoreFailed},
		{"restored, not completed, within its wait: still being completed", old, func(b *abandonBed, key string) {
			// A driver records the pods before it completes the session.
			ctx := context.Background()
			if err := b.n.sessions.Reset(ctx, "sr-a", key, bedClaim); err != nil {
				panic(err)
			}
			if ok, err := b.n.sessions.Mark(ctx, "sr-a", nscapture.SessionPending, nscapture.SessionRestored); !ok || err != nil {
				panic(fmt.Sprint(ok, err))
			}
		}, "", criuGroupStateVerifying},
		{"restored, not completed, past its wait", old, func(b *abandonBed, key string) {
			ctx := context.Background()
			b.n.sessions.Now = func() time.Time { return old.Add(time.Minute) }
			defer func() { b.n.sessions.Now = nil }()
			if err := b.n.sessions.Reset(ctx, "sr-a", key, bedClaim); err != nil {
				panic(err)
			}
			if ok, err := b.n.sessions.Mark(ctx, "sr-a", nscapture.SessionPending, nscapture.SessionRestored); !ok || err != nil {
				panic(fmt.Sprint(ok, err))
			}
		}, "", criuGroupStateRestoreFailed},
		{"session of this capture still pending", old, func(b *abandonBed, key string) {
			if err := b.n.sessions.Reset(context.Background(), "sr-a", key, bedClaim); err != nil {
				panic(err)
			}
		}, "", criuGroupStateVerifying},
		{"restored with its pods recorded", old, func(b *abandonBed, key string) {
			ctx := context.Background()
			if err := b.n.sessions.Reset(ctx, "sr-a", key, bedClaim); err != nil {
				panic(err)
			}
			if ok, err := b.n.sessions.Mark(ctx, "sr-a", nscapture.SessionPending, nscapture.SessionRestored); !ok || err != nil {
				panic(fmt.Sprint(ok, err))
			}
		}, "u0/main", criuGroupStateVerifying},
		{"pending session of this capture expired", old, func(b *abandonBed, key string) {
			// The agent stopped after the session reset and before the
			// members were deleted: they run on, nothing is admitted.
			b.n.sessions.Now = func() time.Time { return old.Add(time.Minute) }
			defer func() { b.n.sessions.Now = nil }()
			if err := b.n.sessions.Reset(context.Background(), "sr-a", key, bedClaim); err != nil {
				panic(err)
			}
		}, "", criuGroupStateRestoreFailed},
		{"restoring session of this capture expired", old, func(b *abandonBed, key string) {
			// The restored pods and the session's move to restored were
			// both unrecorded: the session stays restoring past its bound.
			ctx := context.Background()
			b.n.sessions.Now = func() time.Time { return old.Add(time.Minute) }
			defer func() { b.n.sessions.Now = nil }()
			if err := b.n.sessions.Reset(ctx, "sr-a", key, bedClaim); err != nil {
				panic(err)
			}
			if ok, err := b.n.sessions.Mark(ctx, "sr-a", nscapture.SessionPending, nscapture.SessionRestoring); !ok || err != nil {
				panic(fmt.Sprint(ok, err))
			}
		}, "", criuGroupStateRestoreFailed},
		{"restoring session of this capture within its bound", old, func(b *abandonBed, key string) {
			ctx := context.Background()
			if err := b.n.sessions.Reset(ctx, "sr-a", key, bedClaim); err != nil {
				panic(err)
			}
			if ok, err := b.n.sessions.Mark(ctx, "sr-a", nscapture.SessionPending, nscapture.SessionRestoring); !ok || err != nil {
				panic(fmt.Sprint(ok, err))
			}
		}, "", criuGroupStateVerifying},
		{"too young to be orphaned", now.Add(-5 * time.Minute), nil, "", criuGroupStateVerifying},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newAbandonBed(t, "GB300-orphan-"+strings.ReplaceAll(tc.name, " ", "-"))
			ctx := context.Background()
			key := b.key()
			b.namespace(t, "sr-a", now.Add(-3*time.Hour))
			d := map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-a", "captures": "1",
				"startedAt": tc.started.UTC().Format(time.RFC3339)}
			if tc.pods != "" {
				d[groupRestoredPodsKey] = tc.pods
			}
			b.record(t, key, true, d)
			if tc.session != nil {
				tc.session(b, key)
			}
			b.c.resolveAbandonedVerifies(ctx, now)
			if got := b.get(t, key); got["state"] != tc.want {
				t.Fatalf("record is %q after the recovery sweep, want %q: %v", got["state"], tc.want, got)
			}
		})
	}
}

// A structural refusal found after the claim (a quiesce refused by name)
// is committed over the claim, sticky, with the attempt given back. When
// that write fails, the recovery sweep writes it again as the refusal; it
// is not left capturing until stale and then captured again as an
// ordinary attempt (freezing the next instance for a known refusal).
func TestStructuralRefusalThatFailsToPersistIsWrittenAgainAsARefusal(t *testing.T) {
	b := newAbandonBed(t, "GB300-refusal-persist")
	ctx := context.Background()
	key := b.key()
	b.namespace(t, "sr-new", time.Now().Add(-time.Hour))
	plan := &nscapture.Plan{Namespace: "sr-new", Scope: "function-version/" + b.fv,
		Members: []nscapture.Member{{Pod: stsLeaderIn("sr-new"), Slot: slotOf(t), GPU: true}}}
	ok, started, err := b.e.ClaimRecord(ctx, key, plan)
	if err != nil || !ok {
		t.Fatalf("claim = %v, %v", ok, err)
	}
	kc := b.c.a.kubeClient.(*fake.Clientset)
	failed := false
	// ClaimRecord starts an asynchronous identity read. Serialize the
	// reactor installation with the fake client's concurrent Invokes.
	kc.Lock()
	kc.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		if failed {
			return false, nil, nil
		}
		failed = true
		return true, nil, errWriteRefused()
	})
	kc.Unlock()
	q := &nscapture.Refusal{Reason: nscapture.ReasonQuiesceRefused, Detail: "a process holds a device the dump cannot save"}
	if _, err := b.e.CommitRecord(ctx, key, started, nscapture.Record{Key: key, State: nscapture.StateFailed, Scope: plan.Scope, Slots: plan.Slots()}, q); err == nil {
		t.Fatal("the commit did not fail: the test proves nothing")
	}
	if d := b.get(t, key); d["state"] != criuGroupStateCapturing {
		t.Fatalf("the failed commit changed the record: %v", d)
	}
	b.c.resolveAbandonedVerifies(ctx, time.Now())
	d := b.get(t, key)
	if d["state"] != criuGroupStateFailed || d[nsRefusalClassKey] != string(nscapture.Structural) || d["captures"] != "0" {
		t.Fatalf("after the recovery sweep the record is not the structural refusal with its attempt given back: %v", d)
	}
}

// The sweep decides on a session it read; a driver may renew that session
// (progress) or begin its restore before the sweep writes. The end of a
// capture whose session expired is fenced on the session as it is at the
// write: a session renewed, or moved to restoring, since the read is not
// failed by it, and the capture stays verifying.
func TestOrphanedVerifyExpiryIsFencedOnTheSessionAtTheWrite(t *testing.T) {
	now := time.Now()
	old := now.Add(-2 * time.Hour)
	for _, tc := range []struct {
		name  string
		renew func(d map[string]string)
	}{
		{"progress renewed", func(d map[string]string) { d["progressAt"] = time.Now().UTC().Format(time.RFC3339Nano) }},
		{"restore begun", func(d map[string]string) {
			d["state"], d["decidedAt"] = nscapture.SessionRestoring, time.Now().UTC().Format(time.RFC3339Nano)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newAbandonBed(t, "GB300-orphan-fence-"+strings.ReplaceAll(tc.name, " ", "-"))
			ctx := context.Background()
			key := b.key()
			b.namespace(t, "sr-a", now.Add(-3*time.Hour))
			b.record(t, key, true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-a", "captures": "1",
				"startedAt": old.UTC().Format(time.RFC3339)})
			// Idle past RestoreWait, within RestoreLimit: expired only by
			// its idleness, which a renewal lifts.
			b.n.sessions.Now = func() time.Time { return now.Add(-20 * time.Minute) }
			if err := b.n.sessions.Reset(ctx, "sr-a", key, bedClaim); err != nil {
				t.Fatal(err)
			}
			b.n.sessions.Now = nil
			kc := b.c.a.kubeClient.(*fake.Clientset)
			sessionGets, renewed := 0, false
			renew := func(a k8stesting.Action) error {
				if renewed {
					return nil
				}
				renewed = true
				obj, err := kc.Tracker().Get(a.GetResource(), b.c.a.criuFailedNamespace(), nscapture.SessionName("sr-a"))
				if err != nil {
					return err
				}
				cm := obj.(*corev1.ConfigMap).DeepCopy()
				tc.renew(cm.Data)
				return kc.Tracker().Update(a.GetResource(), cm, b.c.a.criuFailedNamespace())
			}
			// The renewal lands at the first step after the sweep's read of
			// the session: a later read of it, or the record's write.
			kc.PrependReactor("get", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
				if a.(k8stesting.GetAction).GetName() == nscapture.SessionName("sr-a") {
					if sessionGets++; sessionGets == 2 {
						return false, nil, renew(a)
					}
				}
				return false, nil, nil
			})
			kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
				if cm, _ := a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap); cm != nil && cm.Name == criuGroupConfigMapName(key) {
					return false, nil, renew(a)
				}
				return false, nil, nil
			})
			b.c.resolveAbandonedVerifies(ctx, now)
			if !renewed {
				t.Fatal("the session was not renewed between the sweep's read and its write: the test proves nothing")
			}
			if d := b.get(t, key); d["state"] != criuGroupStateVerifying {
				t.Fatalf("a session renewed after the sweep's read failed its capture: %v", d)
			}
		})
	}
}

// The sweep flips a capture's expired session cold, then fails the
// capture (resolveColdVerify). When that record write fails, the session
// is cold and no longer expired: the next sweep still fails the capture
// from its cold session, rather than leave it verifying.
func TestOrphanedVerifyColdSessionIsResolvedByTheNextSweep(t *testing.T) {
	now := time.Now()
	old := now.Add(-2 * time.Hour)
	b := newAbandonBed(t, "GB300-orphan-cold-retry")
	ctx := context.Background()
	key := b.key()
	b.namespace(t, "sr-a", now.Add(-3*time.Hour))
	b.record(t, key, true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-a", "captures": "1",
		"startedAt": old.UTC().Format(time.RFC3339)})
	b.n.sessions.Now = func() time.Time { return old.Add(time.Minute) }
	if err := b.n.sessions.Reset(ctx, "sr-a", key, bedClaim); err != nil {
		t.Fatal(err)
	}
	b.n.sessions.Now = nil
	kc := b.c.a.kubeClient.(*fake.Clientset)
	failed := false
	kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if cm, _ := a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap); failed || cm == nil || cm.Name != criuGroupConfigMapName(key) {
			return false, nil, nil
		}
		failed = true
		return true, nil, errWriteRefused()
	})
	b.c.resolveAbandonedVerifies(ctx, now)
	if sess, err := b.n.sessions.Get(ctx, "sr-a"); err != nil || sess == nil || sess.State != nscapture.SessionCold || !failed {
		t.Fatalf("the first sweep did not flip the session cold and fail the record write (session %+v, err %v, write failed %v): the test proves nothing", sess, err, failed)
	}
	if d := b.get(t, key); d["state"] != criuGroupStateVerifying {
		t.Fatalf("the record changed although its write failed: %v", d)
	}
	b.c.resolveAbandonedVerifies(ctx, now.Add(10*time.Minute))
	if d := b.get(t, key); d["state"] != criuGroupStateRestoreFailed {
		t.Fatalf("the next sweep left the capture %q with its session cold: nothing else ends it: %v", d["state"], d)
	}
}

// The sweep looks the session up, finds none (404), and would end the
// capture; admission may open the capture's pending session between that
// lookup and the write. The end is fenced on the session: the capture
// stays verifying, its session as admission opened it.
func TestOrphanedVerifyWithNoSessionIsFencedOnTheSessionAtTheWrite(t *testing.T) {
	now := time.Now()
	b := newAbandonBed(t, "GB300-orphan-404-fence")
	ctx := context.Background()
	key := b.key()
	b.namespace(t, "sr-a", now.Add(-3*time.Hour))
	b.record(t, key, true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-a", "captures": "1",
		"startedAt": now.Add(-2 * time.Hour).UTC().Format(time.RFC3339)})
	kc := b.c.a.kubeClient.(*fake.Clientset)
	opened := false
	kc.PrependReactor("get", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if opened || a.(k8stesting.GetAction).GetName() != nscapture.SessionName("sr-a") {
			return false, nil, nil
		}
		// The sweep's lookup answers 404; admission opens the session
		// right after.
		opened = true
		cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: nscapture.SessionName("sr-a"), Namespace: b.c.a.criuFailedNamespace()},
			Data: map[string]string{"namespace": "sr-a", "record": key, "state": nscapture.SessionPending, "claim": bedClaim,
				"createdAt": time.Now().UTC().Format(time.RFC3339Nano)}}
		if err := kc.Tracker().Add(cm); err != nil {
			return true, nil, err
		}
		return true, nil, apierrors.NewNotFound(a.GetResource().GroupResource(), nscapture.SessionName("sr-a"))
	})
	b.c.resolveAbandonedVerifies(ctx, now)
	if !opened {
		t.Fatal("the sweep never looked the session up: the test proves nothing")
	}
	if d := b.get(t, key); d["state"] != criuGroupStateVerifying {
		t.Fatalf("a session opened after the sweep's 404 lookup did not keep the verification: %v", d)
	}
	if sess, err := b.n.sessions.Get(ctx, "sr-a"); err != nil || sess == nil || sess.State != nscapture.SessionPending || sess.Claim != bedClaim {
		t.Fatalf("the session admission opened is %+v (%v), want it pending, of the verified claim", sess, err)
	}
}

// TestSweepColdSessionOfAnOlderClaimNeverFailsANewerOne: the sweep finds a
// verification with no session and opens one cold for it, but the record
// was claimed again (and committed, verifying) between its read and that
// create. The cold session, created after the newer claim started, read as
// that claim's own: with the create's reply lost the sweep returned on the
// error, and the next sweep failed the newer claim with it. A session is
// tied to the claim it was opened for (Session.Claim): an older claim's
// session never counts as a newer claim's, however the writes interleave,
// and the newer capture's own Reset replaces it.
func TestSweepColdSessionOfAnOlderClaimNeverFailsANewerOne(t *testing.T) {
	for _, tc := range []struct {
		name             string
		lostReply, reset bool
	}{
		{name: "create reply received"},
		{name: "create reply lost", lostReply: true},
		{name: "create reply received, newer capture resets", reset: true},
		{name: "create reply lost, newer capture resets", lostReply: true, reset: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			now := time.Now()
			b := newAbandonBed(t, "GB300-orphan-claim-gen")
			ctx := context.Background()
			key := b.key()
			b.namespace(t, "sr-a", now.Add(-3*time.Hour))
			b.record(t, key, true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-a", "captures": "1",
				"startedAt": now.Add(-2 * time.Hour).UTC().Format(time.RFC3339), nsClaimKey: "claim-old"})
			newer := time.Now().Add(-time.Minute).UTC().Format(time.RFC3339)
			kc := b.c.a.kubeClient.(*fake.Clientset)
			gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
			reclaimed := false
			kc.PrependReactor("create", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
				cm := a.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
				if reclaimed || cm.Name != nscapture.SessionName("sr-a") || cm.Data["state"] != nscapture.SessionCold {
					return false, nil, nil
				}
				reclaimed = true
				// The record is claimed again (and verifying again) after
				// the sweep's read, before its create lands.
				obj, err := kc.Tracker().Get(gvr, b.c.a.criuFailedNamespace(), criuGroupConfigMapName(key))
				if err != nil {
					return true, nil, err
				}
				rec := obj.(*corev1.ConfigMap).DeepCopy()
				rec.Data["startedAt"], rec.Data["captures"], rec.Data[nsClaimKey] = newer, "2", "claim-new"
				if err := kc.Tracker().Update(gvr, rec, rec.Namespace); err != nil {
					return true, nil, err
				}
				if !tc.lostReply {
					return false, nil, nil
				}
				// The create commits; its reply is lost.
				cm = cm.DeepCopy()
				cm.Namespace = b.c.a.criuFailedNamespace()
				if err := kc.Tracker().Create(gvr, cm, cm.Namespace); err != nil {
					return true, nil, err
				}
				return true, nil, apierrors.NewTimeoutError("the create's reply was lost", 1)
			})
			b.c.resolveAbandonedVerifies(ctx, now)
			if !reclaimed {
				t.Fatal("the sweep never opened a cold session: the test proves nothing")
			}
			if sess, err := b.n.sessions.Get(ctx, "sr-a"); err != nil || sess == nil || sess.Claim != "claim-old" {
				t.Fatalf("the sweep's cold session is %+v (%v), want the older claim's", sess, err)
			}
			if tc.reset {
				if err := b.n.sessions.Reset(ctx, "sr-a", key, "claim-new"); err != nil {
					t.Fatal(err)
				}
			}
			for i := 0; i < 3; i++ {
				b.c.resolveAbandonedVerifies(ctx, now)
			}
			if d := b.get(t, key); d["state"] != criuGroupStateVerifying || d[nsClaimKey] != "claim-new" {
				t.Fatalf("the newer claim's verification was failed by the older claim's cold session: %v", d)
			}
			sess, err := b.n.sessions.Get(ctx, "sr-a")
			switch {
			case err != nil:
				t.Fatal(err)
			case tc.reset && (sess == nil || sess.State != nscapture.SessionPending || sess.Claim != "claim-new"):
				t.Fatalf("the newer capture's reset session is %+v", sess)
			case sess != nil && sess.State == nscapture.SessionCold && sess.Claim == "claim-new":
				t.Fatalf("a cold session of the newer claim was made from the older claim's: %+v", sess)
			}
		})
	}
}

// Admission refuses a capture being verified when its namespace cannot be
// read: it cannot tell the namespace is still the capture's own, not a
// same-named replacement, so the pod starts cold (v1: no group restore;
// v2: an error, which admission takes for a cold start). The control,
// with the read answered, restores from the capture in its own namespace.
func TestAdmission_VerifyingRecordRefusedWhenNamespaceUnreadable(t *testing.T) {
	b := newAbandonBed(t, "GB300-ns-unreadable")
	ctx := context.Background()
	key := b.key()
	started := time.Now().Add(-30 * time.Minute)
	b.namespace(t, "sr-u", started.Add(-time.Hour))
	b.record(t, key, true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-u",
		"captures": "1", "startedAt": rfc(started)})
	b.record(t, "k-v1-unreadable", false, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-u",
		"captures": "1", "startedAt": rfc(started), "nodes": "n0", "checkpoints": "ck-0"})
	labels := map[string]string{"function-version-id": b.fv}

	// The control: the namespace reads, and is the capture's own.
	if _, found, err := b.n.record(ctx, "sr-u", labels); !found || err != nil {
		t.Fatalf("control: v2 admission in the capture's own namespace = found %v, err %v; want the capture", found, err)
	}
	if _, ok := b.c.a.lookupCRIUGroup(ctx, "k-v1-unreadable"); !ok {
		t.Fatal("control: v1 admission in the capture's own namespace does not find the capture")
	}

	kc := b.c.a.kubeClient.(*fake.Clientset)
	kc.PrependReactor("get", "namespaces", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewServiceUnavailable("the API server is unavailable")
	})
	if _, found, err := b.n.record(ctx, "sr-u", labels); err == nil {
		t.Errorf("v2 admission with the namespace unreadable = found %v, err nil; want an error (cold start)", found)
	}
	if _, ok := b.c.a.lookupCRIUGroup(ctx, "k-v1-unreadable"); ok {
		t.Error("v1 admission with the namespace unreadable restores from an unverified capture")
	}
}

// A restore into another namespace that ended unfilled counts against the
// capture it restored from, not one that replaced it in the record
// meanwhile: the replacement's failure budget is its own. A view that
// left slot 0 out (Record.For) still names the capture.
func TestUnfilledElsewhere_CountsOnlyAgainstTheCaptureRestored(t *testing.T) {
	b := newAbandonBed(t, "GB300-unfilled")
	ctx := context.Background()
	key := b.key()
	b.record(t, key, true, map[string]string{"state": criuGroupStateComplete, "captures": "2", "namespace": "sr-src"})
	if err := b.c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		d["size"], d["checkpoint.0"], d["checkpoint.1"], d["node.1"] = "2", "ck-B0", "ck-B1", "n1"
		return true
	}); err != nil {
		t.Fatal(err)
	}
	log := quietEntry()

	b.n.unfilledElsewhere(ctx, key, "sr-other", nscapture.Record{Namespace: "sr-src", Checkpoints: []string{"ck-A0"}}, "a slot never ran", ownsAlways, log)
	if d := b.get(t, key); d[groupRestoreFailuresKey] != "" || d["state"] != criuGroupStateComplete {
		t.Fatalf("a restore of the replaced capture was counted against its replacement: %v", d)
	}

	// An attempt that lost the namespace since it ended cold counts
	// nothing, whether the session moved on or cannot be read.
	for _, owns := range []func(context.Context) (bool, error){
		func(context.Context) (bool, error) { return false, nil },
		func(context.Context) (bool, error) { return false, errors.New("timeout") },
	} {
		b.n.unfilledElsewhere(ctx, key, "sr-other", nscapture.Record{Namespace: "sr-src", Checkpoints: []string{"ck-B1"}}, "a slot never ran", owns, log)
		if d := b.get(t, key); d[groupRestoreFailuresKey] != "" {
			t.Fatalf("a stale attempt's cold end was counted against the capture: %v", d)
		}
	}

	// The control: a view of the current capture without its slot 0.
	b.n.unfilledElsewhere(ctx, key, "sr-other", nscapture.Record{Namespace: "sr-src", Checkpoints: []string{"ck-B1"}}, "a slot never ran", ownsAlways, log)
	if d := b.get(t, key); d[groupRestoreFailuresKey] != "1" {
		t.Fatalf("a restore of the current capture was not counted: %v", d)
	}
}

// A driver whose record does not restore here ends only a session of
// that record: one reset for a newer record since keeps its restore. The
// control: the driver's own pending session ends cold.
func TestDrive_UnusableRecordEndsOnlyItsOwnSession(t *testing.T) {
	b := newAbandonBed(t, "GB300-drive-own")
	ctx := context.Background()
	if err := b.n.sessions.Reset(ctx, "sr-d", "ns2-newer", "claim-new"); err != nil {
		t.Fatal(err)
	}
	b.n.drive(ctx, stsLeaderIn("sr-d"), "ns2-gone")
	if sess, _ := b.n.sessions.Get(ctx, "sr-d"); sess.State != nscapture.SessionPending {
		t.Fatalf("an old driver ended the session of a newer record: %s (%s)", sess.State, sess.Reason)
	}

	if err := b.n.sessions.Reset(ctx, "sr-d", "ns2-gone", "claim-old"); err != nil {
		t.Fatal(err)
	}
	b.n.drive(ctx, stsLeaderIn("sr-d"), "ns2-gone")
	if sess, _ := b.n.sessions.Get(ctx, "sr-d"); sess.State != nscapture.SessionCold {
		t.Fatalf("the driver's own pending session is %s, want cold", sess.State)
	}
}

// An A/B rollout: a bound capture of an ended namespace is captured again
// once per build, not once per change of build. B recaptures A's bound
// capture, A then recaptures B's (A's first retry), and B does not hold
// another instance for a second retry of its own.
func TestBoundRecapture_OncePerBuildAcrossARollout(t *testing.T) {
	b := newAbandonBed(t, "GB300-bound-ab")
	ctx := context.Background()
	key := b.key()
	root := t.TempDir()
	for _, v := range []string{"v-a", "v-b"} {
		if err := os.MkdirAll(filepath.Join(root, "versions", v), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	b.c.a.config.Webhook.HostBundleRoot = root
	use := func(v string) {
		if err := os.WriteFile(filepath.Join(root, "current-bundle"), []byte(v), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	started := time.Now().Add(-time.Hour)
	// commit is a claimed recapture completing bound to an ended
	// namespace: what the commit keeps of the claim (nsKeptKeys), and
	// the capture.
	commit := func(claimed *corev1.ConfigMap) {
		d := map[string]string{}
		for _, k := range nsKeptKeys {
			if v, ok := claimed.Data[k]; ok {
				d[k] = v
			}
		}
		d["state"], d["namespace"], d["boundNamespace"], d[nscapture.ServicesKey] = criuGroupStateComplete, "sr-gone", "sr-gone", "none"
		d["startedAt"] = rfc(started)
		b.record(t, key, true, d)
	}
	b.record(t, key, true, map[string]string{"state": criuGroupStateComplete, "namespace": "sr-gone", nscapture.ServicesKey: "none",
		"boundNamespace": "sr-gone", "captures": "1", "startedAt": rfc(started), groupAgentBundleKey: "v-a"})

	use("v-b")
	claimed, err := b.c.claimGroupRecord(ctx, key, 0, stsLeaderIn("sr-new"), 1)
	if err != nil || claimed == nil {
		t.Fatalf("B's first recapture of A's bound capture: %v, %v", claimed, err)
	}
	commit(claimed)
	use("v-a")
	claimed, err = b.c.claimGroupRecord(ctx, key, 0, stsLeaderIn("sr-new"), 1)
	if err != nil || claimed == nil {
		t.Fatalf("A's first recapture of B's bound capture: %v, %v", claimed, err)
	}
	commit(claimed)
	use("v-b")
	if b.c.boundToEndedNamespace(ctx, b.get(t, key)) {
		t.Fatalf("B recaptures a bound capture a second time: %v", b.get(t, key))
	}
	if claimed, _ := b.c.claimGroupRecord(ctx, key, 0, stsLeaderIn("sr-new"), 1); claimed != nil {
		t.Fatalf("B took the record over for a second bound recapture: %v", claimed.Data)
	}
}

// A verify restore that ended cold in a namespace since gone is a failure.
// When the sweep cannot write that failure (a transient API error), it
// does not abandon the capture instead, which would give the attempt back;
// the next sweep writes the failure.
func TestSweepDefersAbandonWhenTheColdOutcomeCannotBeWritten(t *testing.T) {
	b := newAbandonBed(t, "GB300-cold-write")
	ctx := context.Background()
	key := b.key()
	b.namespace(t, "sr-c", time.Now().Add(-time.Hour))
	b.record(t, key, true, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-c",
		"captures": strconv.Itoa(criuGroupMaxCaptures), "startedAt": rfc(time.Now().Add(-time.Minute))})
	if err := b.n.sessions.Reset(ctx, "sr-c", key, bedClaim); err != nil {
		t.Fatal(err)
	}
	if _, err := b.n.sessions.FlipCold(ctx, "sr-c", "the restored engine never served"); err != nil {
		t.Fatal(err)
	}
	if err := b.c.a.kubeClient.CoreV1().Namespaces().Delete(ctx, "sr-c", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	b.c.a.nsCapture = b.n
	b.c.a.nsCaptureOnce.Do(func() {})
	kc := b.c.a.kubeClient.(*fake.Clientset)
	failed := false
	kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if cm, _ := a.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap); failed || cm == nil || cm.Name != criuGroupConfigMapName(key) {
			return false, nil, nil
		}
		failed = true
		return true, nil, errWriteRefused()
	})
	b.c.resolveAbandonedVerifies(ctx, time.Now())
	if d := b.get(t, key); !failed || d["state"] != criuGroupStateVerifying || d[groupAbandonedCapturesKey] != "" {
		t.Fatalf("with the failure's write refused, the sweep abandoned the capture (write failed %v): %v", failed, d)
	}
	b.c.resolveAbandonedVerifies(ctx, time.Now())
	if d := b.get(t, key); d["state"] != criuGroupStateRestoreFailed || d[groupAbandonedCapturesKey] != "" {
		t.Fatalf("the next sweep did not write the failure: %v", d)
	}
}

// recapturesNoNS is groupRecaptures for no namespace, which reads none
// and so returns no error.
func (c *criuAutoRestorer) recapturesNoNS(ctx context.Context, d map[string]string) bool {
	again, _ := c.groupRecaptures(ctx, d, "")
	return again
}

// errWriteRefused fails a ConfigMap write for good: updateGroupRecord
// retries an error the API server may not give again (retriableAPIError),
// so a test of a write that fails injects one it does not.
func errWriteRefused() error {
	return apierrors.NewForbidden(schema.GroupResource{Resource: "configmaps"}, "record", errors.New("the write is refused"))
}

// ownsAlways is an owns check of an attempt that still has its namespace.
func ownsAlways(context.Context) (bool, error) { return true, nil }

// A driver whose record does not restore here ends a restored session
// nobody completed once it is past its bound; a completed one is left.
func TestDrive_UnusableRecordExpiresAnUncompletedRestoredSession(t *testing.T) {
	for _, completed := range []bool{false, true} {
		t.Run(fmt.Sprintf("completed=%v", completed), func(t *testing.T) {
			b := newAbandonBed(t, "GB300-drive-restored")
			ctx := context.Background()
			if err := b.n.sessions.Reset(ctx, "sr-d", "ns2-gone", "claim-old"); err != nil {
				t.Fatal(err)
			}
			sess, _ := b.n.sessions.Get(ctx, "sr-d")
			if moved, err := b.n.sessions.BeginRestore(ctx, "sr-d", sess, "stopped"); !moved || err != nil {
				t.Fatalf("begin %v %v", moved, err)
			}
			mine := *sess
			mine.State, mine.Restorer = nscapture.SessionRestoring, "stopped"
			if moved, err := b.n.sessions.EndRestore(ctx, "sr-d", &mine, nscapture.SessionRestored, ""); !moved || err != nil {
				t.Fatalf("end %v %v", moved, err)
			}
			if completed {
				mine.State = nscapture.SessionRestored
				if moved, err := b.n.sessions.MarkCompleted(ctx, "sr-d", &mine); !moved || err != nil {
					t.Fatalf("complete %v %v", moved, err)
				}
			}
			later := time.Now().Add(b.n.cfg.RestoreWait + time.Hour)
			b.n.sessions.Now = func() time.Time { return later }
			b.n.drive(ctx, stsLeaderIn("sr-d"), "ns2-gone")
			want := nscapture.SessionCold
			if completed {
				want = nscapture.SessionRestored
			}
			if s, _ := b.n.sessions.Get(ctx, "sr-d"); s.State != want {
				t.Fatalf("session %s (%s), want %s", s.State, s.Reason, want)
			}
		})
	}
}
