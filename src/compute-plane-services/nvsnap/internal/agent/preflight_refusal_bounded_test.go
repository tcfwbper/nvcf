// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"

	"context"
	"errors"
	"maps"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// otherBundle is a second agent bundle, as on the nodes not yet upgraded
// during a rollout.
const otherBundle = "9bc1e862d2071388"

// setBundle makes bundle the agent's current one; "" leaves it unknown.
func setBundle(t *testing.T, a *Agent, bundle string) {
	t.Helper()
	p := filepath.Join(a.bundleRoot(), "current-bundle")
	if bundle == "" {
		if err := os.Remove(p); err != nil && !os.IsNotExist(err) {
			t.Fatal(err)
		}
		return
	}
	if err := os.WriteFile(p, []byte(bundle+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
}

// During a rollout, agents of two bundles see the same refused namespace.
// Each new bundle may preflight it again, but a re-refusal of a namespace
// already refused under any bundle spends an attempt: the refusal settles
// within criuGroupMaxCaptures re-preflights however the bundles
// alternate, and another namespace's refusal under the other bundle is
// kept, not wiped.
func TestRefusalBoundedAcrossAlternatingBundles(t *testing.T) {
	b := newRefusalBed(t, pfrOld, pfrNew)
	stageVersion(t, b.a, otherBundle, 0)
	if !b.deliver(b.newLeader(pfrNew)) {
		t.Fatal("pfr-new's capture was left to be tried again")
	}
	if b.preflighted(pfrNew) != 1 || !b.fallsBack(pfrNew) {
		t.Fatalf("pfr-new: preflighted %d, falls back %v", b.preflighted(pfrNew), b.fallsBack(pfrNew))
	}
	settledAt := -1
	for round := 0; round < 10; round++ {
		bundle := fbBundle
		if round%2 == 1 {
			bundle = otherBundle
		}
		setBundle(t, b.a, bundle)
		before := b.preflighted(pfrOld)
		if !b.deliver(b.newLeader(pfrOld)) {
			t.Fatalf("round %d: the capture was left to be tried again", round)
		}
		if b.preflighted(pfrOld) == before {
			if settledAt < 0 {
				settledAt = round
			}
			continue
		}
		if settledAt >= 0 {
			t.Errorf("round %d (bundle %s): preflighted again after settling in round %d", round, bundle, settledAt)
		}
	}
	if n := b.preflighted(pfrOld); n > criuGroupMaxCaptures+1 {
		t.Errorf("pfr-old was preflighted %d times over 10 alternating rounds, want at most %d", n, criuGroupMaxCaptures+1)
	}
	if settledAt < 0 {
		t.Error("the refusal never settled")
	}
	for _, bundle := range []string{fbBundle, otherBundle} {
		setBundle(t, b.a, bundle)
		if !b.fallsBack(pfrOld) {
			t.Errorf("bundle %s: pfr-old does not fall back on its settled refusal", bundle)
		}
	}
	setBundle(t, b.a, fbBundle)
	if !b.fallsBack(pfrNew) {
		t.Error("pfr-new's refusal was wiped by pfr-old's under another bundle")
	}
}

// An agent whose bundle is unknown ("") refuses under that bundle: the
// refusal settles its namespace, which is not preflighted on every pod.
func TestRefusalUnderAnUnknownBundleIsSettled(t *testing.T) {
	a, key := refusalAgent(t)
	setBundle(t, a, "")
	if a.currentBundle() != "" {
		t.Fatal("the bundle is known: the test proves nothing")
	}
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	if err := c.recordRefusal(ctx, key, "", 0, []string{"cache://cfg"}, 1, leaderIn(pfrOld), pfrOldUID, report.Msg("preflight: kv-0: MPTCP"),
		logrus.NewEntry(logrus.New())); err != nil {
		t.Fatal(err)
	}
	d := getRecord(t, a, criuGroupConfigMapName(key))
	if again, err := c.groupRecaptures(ctx, d, pfrOld); err != nil || again {
		t.Errorf("the refused namespace is preflighted again under the unknown bundle: %v %v (record %v)", again, err, d)
	}
	if again, err := c.groupRecaptures(ctx, d, pfrNew); err != nil || !again {
		t.Errorf("another namespace is not preflighted: %v %v", again, err)
	}
	// Admission agrees: the refused namespace falls back to the cachedir,
	// another namespace is admitted for CRIU.
	if fb, ok := a.criuFallbackFor(ctx, pfrOld, "cache://cfg", 0, ""); !ok || fb.Reason != criuGroupStateFailed {
		t.Errorf("the refused namespace does not fall back under the unknown bundle: %+v %v", fb, ok)
	}
	if fb, ok := a.criuFallbackFor(ctx, pfrNew, "cache://cfg", 0, ""); ok {
		t.Errorf("another namespace falls back on the refusal: %+v", fb)
	}
}

// A capture's claim abandoned at the attempt limit falls back as a failed
// capture at the limit does: under every bundle, since no attempt is left
// for a new bundle to try (CRIU-CAPTURE-FALLBACK.md 2.2).
func TestAbandonedClaimAtTheLimitFallsBackUnderEveryBundle(t *testing.T) {
	long := time.Now().Add(-criuGroupCaptureTimeout - time.Hour).UTC().Format(time.RFC3339)
	d := map[string]string{"state": criuGroupStateCapturing, "captures": "3", "startedAt": long, groupAgentBundleKey: "older"}
	failed := map[string]string{"state": criuGroupStateFailed, "captures": "3", groupAgentBundleKey: "older"}
	for _, bundle := range []string{"older", fbBundle} {
		if got, want := criuFallbackReason(d, time.Now(), bundle, ""), criuFallbackReason(failed, time.Now(), bundle, ""); got != criuGroupStateFailed || got != want {
			t.Errorf("bundle %s: abandoned claim %q, failed capture at the limit %q, want both %q", bundle, got, want, criuGroupStateFailed)
		}
		if criuGroupRecaptures(d, time.Now(), bundle) {
			t.Errorf("bundle %s: an abandoned claim at the limit is taken over", bundle)
		}
	}
}

// An agent whose read of the record is stale (another agent wrote it
// between its read and its compare-and-swap: a refusal under another
// bundle, or a capture's claim) changes nothing of the new owner's
// record. Its failed try (the conflict) writes nothing; its next try
// merges into the new owner's refusal, keeping that owner's entry, token
// and attempt count, or leaves the new owner's capture alone.
func TestRefusalStaleWriterKeepsTheNewOwnersRecord(t *testing.T) {
	for name, owner := range map[string]map[string]string{
		"a refusal under another bundle": {"state": criuGroupStateFailed, "reason": "preflight: other bundle", "captures": "2",
			"source": pfrOld + "/engine-0", groupAgentBundleKey: otherBundle, refusalKeyPrefix + pfrOldUID: otherBundle + "/n1-x"},
		"a capture's claim": {"state": criuGroupStateCapturing, "captures": "2", "source": pfrOld + "/engine-0",
			"startedAt": time.Now().UTC().Format(time.RFC3339), groupAgentBundleKey: otherBundle},
	} {
		a, key := refusalAgent(t, refusalRecord("1", pfrOldUID))
		c := &criuAutoRestorer{a: a}
		cs := a.kubeClient.(*fake.Clientset)
		cmName := criuGroupConfigMapName(key)
		raced := false
		cs.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
			cm := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
			if cm.Name != cmName || raced {
				return false, nil, nil
			}
			raced = true
			cur, err := cs.Tracker().Get(corev1.SchemeGroupVersion.WithResource("configmaps"), act.GetNamespace(), cmName)
			if err != nil {
				t.Fatal(err)
			}
			won := cur.(*corev1.ConfigMap).DeepCopy()
			won.Data = maps.Clone(owner)
			if err := cs.Tracker().Update(corev1.SchemeGroupVersion.WithResource("configmaps"), won, act.GetNamespace()); err != nil {
				t.Fatal(err)
			}
			return true, nil, apierrors.NewConflict(corev1.Resource("configmaps"), cmName, errors.New("injected"))
		})
		log := logrus.NewEntry(logrus.New())
		refuse := func() error {
			return c.recordRefusal(context.Background(), key, "", 0, []string{"cache://cfg"}, 1, leaderIn(pfrNew), pfrNewUID, report.Msg("preflight: stale"), log)
		}
		err := refuse()
		if !raced {
			t.Fatalf("%s: the record was never written: the test proves nothing", name)
		}
		if d := getRecord(t, a, cmName); !maps.Equal(d, owner) {
			t.Errorf("%s: the stale try changed the new owner's record: %v, want %v", name, d, owner)
		}
		if isRefusal(owner) != (err != nil) {
			t.Errorf("%s: the stale try's error %v (a lost race with a refusal is tried again; a capture's claim settles)", name, err)
		}
		if err := refuse(); err != nil {
			t.Fatalf("%s: the next try: %v", name, err)
		}
		d := getRecord(t, a, cmName)
		if !isRefusal(owner) {
			if !maps.Equal(d, owner) {
				t.Errorf("%s: the next try changed the new owner's capture: %v", name, d)
			}
			continue
		}
		if d[refusalKeyPrefix+pfrOldUID] != owner[refusalKeyPrefix+pfrOldUID] || d["captures"] != owner["captures"] || !refusedIn(d, pfrNewUID, fbBundle) {
			t.Errorf("%s: the next try did not merge into the new owner's refusal: %v", name, d)
		}
	}
}
