// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8sfake "k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// The v2 record keeps a member's registration under the key a v1 group
// record keeps a rank's: one writer (writeRegistrations) reads both.
func TestNamespaceRecordKeepsRegistrationsUnderTheV1Key(t *testing.T) {
	if fmt.Sprintf(kubeRegistrationKey, 3) != nscapture.RegistrationsKey+"3" {
		t.Fatalf("%q vs %q", kubeRegistrationKey, nscapture.RegistrationsKey)
	}
}

// A worker that registers through Kubernetes from its restored process,
// captured in namespace a and restored into namespace b: the restore
// writes its registration in b, named after and owned by its placeholder,
// at the placeholder's address. A member whose registration the capture
// did not keep is not written for.
func TestNamespaceRestoreWritesRegistrationsInTheNewNamespace(t *testing.T) {
	ctx := context.Background()
	src := &Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.1")))}
	regs, err := src.registrationsOf(ctx, kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes"), nil)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(regs)
	rec := nscapture.Record{Key: "ns2-x", State: nscapture.StateComplete, Namespace: "a", ServicesRecorded: true,
		Slots:         []nscapture.Slot{{Group: "apps", Kind: "StatefulSet", Name: "etcd", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"}, {Group: "apps", Kind: "StatefulSet", Name: "w", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"}},
		Checkpoints:   []string{"ck-etcd", "ck-w"},
		GPU:           []bool{false, true}, // etcd a companion, as a capture records it
		Registrations: []string{"", string(b)}}
	d := map[string]string{}
	rec.Encode(d)
	back, _, err := nscapture.DecodeRecord(rec.Key, d)
	if err != nil {
		t.Fatal(err)
	}
	view, ok, why := back.For("b")
	if !ok {
		t.Fatal(why)
	}
	dyn := fakeDyn()
	dst := &Agent{dynClient: dyn, kubeClient: k8sfake.NewSimpleClientset()}
	etcd := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "etcd-0", UID: "u-etcd"}, Status: corev1.PodStatus{PodIP: "10.0.0.9"}}
	ph := kubeRank("b", "w-new", "u-new", "10.0.0.2", "kubernetes")
	later, err := dst.writeNamespaceRegistrations(ctx, view, []*corev1.Pod{etcd, ph})
	if err != nil {
		t.Fatal(err)
	}
	// Nothing before the restore succeeded (writeRegistrations).
	if list, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").List(ctx, metav1.ListOptions{}); err != nil || len(list.Items) != 0 {
		t.Fatalf("written before the restore: %v %v", list, err)
	}
	if err := dst.writeRestoredRegistrations(ctx, later); err != nil {
		t.Fatal(err)
	}
	got, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "w-new", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("the restored worker's registration is not in the new namespace: %v", err)
	}
	if refs := got.GetOwnerReferences(); len(refs) != 1 || refs[0].UID != "u-new" {
		t.Fatalf("owner %+v", refs)
	}
	spec, _ := json.Marshal(got.Object["spec"])
	if !strings.Contains(string(spec), "10.0.0.2:44325") || strings.Contains(string(spec), "10.0.0.1") {
		t.Fatalf("not at the placeholder's address: %s", spec)
	}
	list, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").List(ctx, metav1.ListOptions{})
	if err != nil || len(list.Items) != 1 {
		t.Fatalf("objects in b: %v %v", list, err)
	}
	// None kept: nothing to write, nothing asked of the API.
	none := &Agent{}
	if _, err := none.writeNamespaceRegistrations(ctx, nscapture.Record{Registrations: []string{""}}, []*corev1.Pod{etcd}); err != nil {
		t.Fatal(err)
	}
	// Not writable: the restore does not run (it starts cold).
	if _, err := (&Agent{}).writeNamespaceRegistrations(ctx, view, []*corev1.Pod{etcd, ph}); err == nil {
		t.Fatal("written without a client")
	}
}

// A2: a complete namespace capture recorded before captures kept their
// members' namespace dependence restores nowhere; its configuration is
// captured again, also when its attempts are spent (MINOR 6), once for the
// current rule (its claim records ruleRecapture), and not after that one.
// A v1 record, or a v2 record that knows its namespace, is not.
func TestOlderRuleNamespaceRecordIsCapturedAgain(t *testing.T) {
	older := func(captures int, extra map[string]string) map[string]string {
		d := map[string]string{nscapture.SchemaVersionKey: nscapture.SchemaVersion, "state": criuGroupStateComplete,
			"captures": fmt.Sprint(captures), "boundNamespace": "sr-a"}
		for k, v := range extra {
			d[k] = v
		}
		return d
	}
	now := time.Now()
	if !criuGroupRecaptures(older(1, nil), now, "b") {
		t.Fatal("an older-rule record is not captured again")
	}
	if !criuGroupRecaptures(older(criuGroupMaxCaptures, nil), now, "b") {
		t.Fatal("an older-rule record whose attempts are spent is stuck: it restores nowhere and is never captured again")
	}
	if criuGroupRecaptures(older(criuGroupMaxCaptures+1, map[string]string{nscapture.RuleRecaptureKey: nscapture.RecordRule}), now, "b") {
		t.Fatal("captured again past its one recapture for this rule")
	}
	if criuGroupRecaptures(older(1, map[string]string{"namespace": "sr-a", nscapture.ServicesKey: "none"}), now, "b") {
		t.Fatal("a record that knows its namespace is captured again")
	}
	if criuGroupRecaptures(map[string]string{"state": criuGroupStateComplete, "captures": "1"}, now, "b") {
		t.Fatal("a complete v1 record is captured again")
	}
}

// A namespace capture the earlier timing rule failed as an ordered start
// (a pod replaced late read as one) is captured again once, under the
// same bundle and even with its attempts spent; not past that one, and
// not when the spec rule refused it (a refusal class).
func TestTimingRuleOrderedStartIsCapturedAgainOnce(t *testing.T) {
	rec := func(captures int, extra map[string]string) map[string]string {
		d := map[string]string{nscapture.SchemaVersionKey: nscapture.SchemaVersion, "state": criuGroupStateFailed,
			"captures": fmt.Sprint(captures), "orderedStart": "true", groupAgentBundleKey: "b",
			"reason": "ordered-start: captured, no restore offered: pod d-1 was created after pod p-0 became Ready"}
		for k, v := range extra {
			d[k] = v
		}
		return d
	}
	now := time.Now()
	if !criuGroupRecaptures(rec(1, nil), now, "b") {
		t.Fatal("a timing-rule ordered start is not captured again under the same bundle")
	}
	if !criuGroupRecaptures(rec(criuGroupMaxCaptures, nil), now, "b") {
		t.Fatal("a timing-rule ordered start whose attempts are spent is stuck")
	}
	if criuGroupRecaptures(rec(criuGroupMaxCaptures+1, nil), now, "b") {
		t.Fatal("captured again past its one recapture outside the attempts")
	}
	if criuGroupRecaptures(rec(1, map[string]string{nsRefusalClassKey: string(nscapture.Structural)}), now, "b") {
		t.Fatal("a spec-rule ordered-start refusal is captured again")
	}
	if criuGroupRecaptures(rec(1, map[string]string{"orderedStart": ""}), now, "b") {
		t.Fatal("any failed capture is captured again under the same bundle")
	}
}
