// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// rdmaMemberError is a GPU member's failure whose quiesce counted RDMA
// device files outside NCCL's verbs library: a count a scan took at one
// moment (NCCL opening its first context during it read as another
// user's files).
const rdmaMemberError = "gpushare suspend: nvsnap-gpu-suspend suspend: exit status 1: " +
	"pid=1 quiesce: err 2 RDMA device file(s) open, 1 mapped, outside NCCL's verbs library: CRIU cannot dump them | " +
	"pid=1 resume: ok resumed"

// nsAttempt is one capture attempt of a one-member namespace by engine
// calls, its member's agent answering the checkpoint with body: it claims
// the record, checkpoints, and commits the outcome as the Capturer does.
// It returns the checkpoint's error.
type nsAttemptBed struct {
	t     *testing.T
	kc    *fake.Clientset
	a     *Agent
	key   string
	plan  *nscapture.Plan
	scope string
	slot  nscapture.Slot
}

func newNSAttemptBed(t *testing.T, body string) *nsAttemptBed {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/checkpoint" {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		writeFailure(w, http.StatusInternalServerError, testQuiesceFailure(body))
	}))
	t.Cleanup(srv.Close)
	u, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "versions", "b2"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "current-bundle"), []byte("b2"), 0o644); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	labels := map[string]string{"function-version-id": "fv-r"}
	p := memberPod("decode-0", true, 0)
	p.Namespace, p.Spec.NodeName = "sr-a", "n1"
	p.Spec.Volumes = []corev1.Volume{{Name: "nvsnap-gpushare-lib",
		VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{Path: root + "/versions/b2"}}}}
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1"},
		Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: "InternalIP", Address: u.Hostname()}}}}
	kc := fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "sr-a", Labels: labels}}, node, p)
	a := newTestAgent(t, t.TempDir())
	a.kubeClient = kc
	a.config.ListenAddr = ":" + u.Port()
	a.config.Webhook.HostBundleRoot = root
	n := a.namespaceCapture()
	scope, _ := n.cfg.Scope(labels)
	key := nscapture.RecordKey(scope, a.keyDriver(ctx))
	slot := nscapture.Slot{Group: "apps", Kind: "StatefulSet", Name: "decode", Fingerprint: nscapture.FingerprintRule + "-f", Index: "0"}
	plan := &nscapture.Plan{Namespace: "sr-a", Scope: scope, Members: []nscapture.Member{{Pod: p, GPU: true, Slot: slot}}}
	return &nsAttemptBed{t: t, kc: kc, a: a, key: key, plan: plan, scope: scope, slot: slot}
}

// attempt runs one attempt with a fresh engine, as each capture has.
func (b *nsAttemptBed) attempt() (*nsEngine, error) {
	b.t.Helper()
	ctx := context.Background()
	e := &nsEngine{n: b.a.namespaceCapture(), log: quietEntry(), containers: map[string]string{}}
	claimed, started, err := e.ClaimRecord(ctx, b.key, b.plan)
	if err != nil || !claimed {
		b.t.Fatalf("claim: %v %v (%v)", claimed, err, b.data())
	}
	_, _, cerr := e.Checkpoint(ctx, b.plan)
	if cerr == nil {
		b.t.Fatal("the checkpoint did not fail")
	}
	var f *nscapture.Refusal
	if !errors.As(cerr, &f) || f.Class() != nscapture.Structural {
		f = &nscapture.Refusal{Reason: nscapture.ReasonCaptureFailed, Detail: cerr.Error()}
	}
	if _, err := e.CommitRecord(ctx, b.key, started, nscapture.Record{Key: b.key, State: nscapture.StateFailed, Scope: b.scope, Slots: []nscapture.Slot{b.slot}}, f); err != nil {
		b.t.Fatal(err)
	}
	return e, cerr
}

func (b *nsAttemptBed) data() map[string]string {
	b.t.Helper()
	cm, err := b.kc.CoreV1().ConfigMaps(b.a.criuFailedNamespace()).Get(context.Background(), criuGroupConfigMapName(b.key), metav1.GetOptions{})
	if err != nil {
		b.t.Fatal(err)
	}
	return cm.Data
}

// A quiesce refused for RDMA device files a scan counted is a count of a
// moment: NCCL opening its first context during the scan made it once. The
// first such refusal is a failed capture, counted and tried again, never a
// refusal recorded for the configuration (which would keep every later,
// healthy capture from running). Only the same refusal again, on the next
// attempt, is the configuration's.
func TestNSRacyQuiesceRefusalIsStickyOnlyWhenItRepeats(t *testing.T) {
	b := newNSAttemptBed(t, rdmaMemberError)
	ctx := context.Background()

	e, err := b.attempt()
	var r *nscapture.Refusal
	if errors.As(err, &r) && r.Class() == nscapture.Structural {
		t.Fatalf("the first RDMA-count refusal was classed structural: %v", err)
	}
	d := b.data()
	if d[nsRefusalClassKey] != "" {
		t.Fatalf("the first RDMA-count refusal was recorded as the configuration's: %v", d)
	}
	if why, _, err := e.RecordBlocks(ctx, b.key, e.Sticky(b.key)); why != "" || err != nil {
		t.Fatalf("the first RDMA-count refusal blocks the next capture: %q %v", why, err)
	}

	// The same refusal on the next attempt: stable, so the configuration's.
	e, err = b.attempt()
	if !errors.As(err, &r) || r.Class() != nscapture.Structural {
		t.Fatalf("the repeated RDMA-count refusal is not structural: %v", err)
	}
	d = b.data()
	if d[nsRefusalClassKey] != string(nscapture.Structural) || d[nsRefusedStickyKey] != e.Sticky(b.key) {
		t.Fatalf("the repeated refusal is not recorded sticky: %v", d)
	}
	if why, _, _ := e.RecordBlocks(ctx, b.key, e.Sticky(b.key)); why == "" {
		t.Fatal("the repeated refusal does not block the next capture")
	}
}

// A refusal that names what the code holds (not a scan's count) is the
// configuration's at once, as before.
func TestNSNamedQuiesceRefusalIsStickyAtOnce(t *testing.T) {
	b := newNSAttemptBed(t, ucxMemberError)
	_, err := b.attempt()
	var r *nscapture.Refusal
	if !errors.As(err, &r) || r.Class() != nscapture.Structural {
		t.Fatalf("a named refusal is not structural at once: %v", err)
	}
	if d := b.data(); d[nsRefusalClassKey] != string(nscapture.Structural) {
		t.Fatalf("a named refusal is not recorded: %v", d)
	}
}

// scanChurnMemberError is a GPU member's failure whose quiesce found
// NCCL's list of its RDMA files changing through every scan: busy, a
// moment's, not what the process holds.
const scanChurnMemberError = "gpushare suspend: nvsnap-gpu-suspend suspend: exit status 1: " +
	"pid=1 quiesce: err busy (NCCL RDMA files changed during the scan) | pid=1 resume: ok resumed"

// A quiesce busy because NCCL's RDMA files changed through every scan is a
// failed capture that the same bundle tries again, within the attempts:
// never a refusal of the configuration, however often it repeats, and
// never past criuGroupMaxCaptures.
func TestNSScanChurnIsRetriedUnderTheSameBundle(t *testing.T) {
	b := newNSAttemptBed(t, scanChurnMemberError)
	bundle := b.a.currentBundle()
	for i := 1; i <= criuGroupMaxCaptures; i++ {
		_, err := b.attempt()
		var r *nscapture.Refusal
		if errors.As(err, &r) && r.Class() == nscapture.Structural {
			t.Fatalf("attempt %d: scan churn was classed structural: %v", i, err)
		}
		d := b.data()
		if d[nsRefusalClassKey] != "" {
			t.Fatalf("attempt %d: scan churn was recorded as the configuration's: %v", i, d)
		}
		want := i < criuGroupMaxCaptures
		if got := criuGroupRecaptures(d, time.Now(), bundle); got != want {
			t.Fatalf("attempt %d: same-bundle recapture %v, want %v: %v", i, got, want, d)
		}
	}
}
