// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// seedOutcome runs the real helper binary as the webhook's seed init does
// for a pod admitted with generation gen ("" when the record named none),
// into a fresh cachedir, and returns what its engine reads at
// cache/torchinductor/a.py ("" when the seed made nothing current).
func seedOutcome(t *testing.T, helper string, a *Agent, id, gen string) string {
	t.Helper()
	dir := filepath.Join(a.config.CheckpointDir, id)
	to := filepath.Join(t.TempDir(), "cachedir")
	out, err := exec.CommandContext(t.Context(), helper, "seed", "--from", filepath.Join(dir, webhook.FallbackCaptureTree), "--to", to, //nolint:gosec // the test's own helper
		"--label", "fb", "--index", ".nvsnap-seeded", "--marker", filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile),
		"--deadline", "1", "--links", filepath.Join(dir, cachedirManifestFile), "--generation", gen).CombinedOutput()
	if err != nil {
		t.Fatalf("seed: %v\n%s", err, out)
	}
	if _, err := os.Lstat(filepath.Join(to, ".nvsnap-seed", "current")); err != nil {
		return ""
	}
	b, err := os.ReadFile(filepath.Join(to, "cache", "torchinductor", "a.py"))
	if err != nil {
		t.Fatalf("seeded, but the engine cannot read its module: %v\n%s", err, out)
	}
	return string(b)
}

// markedGen is the generation capture id's ready marker marks on a's node,
// "" for no marker.
func markedGen(t *testing.T, a *Agent, id string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile))
	if errors.Is(err, os.ErrNotExist) {
		return ""
	}
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// The review's P2-2 reproduction (b3fc0b64b). Node X holds generation A,
// marked ready. The rank is then being captured again (the record names
// no generation), or the record cannot be read. The seed's gate is the
// generation each pod was admitted with, never the marker alone:
//   - recapture: X withdraws A's marker; a pod admitted now gets no
//     generation and starts cold, and one admitted with A before the
//     claim waits for a marker of A and starts cold;
//   - API error: the marker stays, unjudged, and decides nothing: a pod
//     admitted now got no generation (its admission read failed too) and
//     starts cold; one admitted with A while A was recorded is seeded A;
//     one admitted with another generation is not seeded.
func TestS3SupersededMarkerSurvivesAnUnrecordedRank(t *testing.T) {
	helper := seedHelper(t)
	for name, tc := range map[string]struct {
		recErr     error
		markerLeft bool
		outcome    map[string]string // admitted with -> engine reads
	}{
		"recapture in progress": {errNoRecordedGeneration, false, map[string]string{"": "", "A": "", "other": ""}},
		"api error":             {errors.New("etcdserver: request timed out"), true, map[string]string{"": "", "A": "codeA", "other": ""}},
	} {
		t.Run(name, func(t *testing.T) {
			x := newTestAgent(t, t.TempDir())
			id := webhook.FallbackCaptureID("k", 0)
			if _, err := x.captureCachedir(genTree(t, "codeA", "kernelA"), "/opt/nvsnap", id, nil); err != nil {
				t.Fatal(err)
			}
			genA, err := cachedirGeneration(filepath.Join(x.config.CheckpointDir, id))
			if err != nil {
				t.Fatal(err)
			}
			if markedGen(t, x, id) != genA {
				t.Fatalf("A is not marked with its generation: %q", markedGen(t, x, id))
			}
			x.recordedGen = func(context.Context, string) (string, error) { return "", tc.recErr }
			if err := x.fetchCachedirCapture(context.Background(), id); err == nil {
				t.Fatal("a fetch with no recorded generation succeeded")
			}
			if got := markedGen(t, x, id); (got == genA) != tc.markerLeft || got != "" && got != genA {
				t.Errorf("the marker marks %q after the fetch; A is %q, want it left: %v", got, genA, tc.markerLeft)
			}
			for admitted, want := range tc.outcome {
				gen := map[string]string{"": "", "A": genA, "other": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}[admitted]
				if got := seedOutcome(t, helper, x, id, gen); got != want {
					t.Errorf("a pod admitted with %q reads %q, want %q", admitted, got, want)
				}
			}
		})
	}
}

// fallbackCapturePod is a Ready fallback pod of rank 1 whose cachedir
// volume holds cacheTree, for captureFallbackRank.
func fallbackCapturePod(t *testing.T) *corev1.Pod {
	t.Helper()
	pods := t.TempDir()
	w, s, r := cachedirWarmup, cachedirSettle, cachedirPodsRoot
	t.Cleanup(func() { cachedirWarmup, cachedirSettle, cachedirPodsRoot = w, s, r })
	cachedirWarmup, cachedirSettle, cachedirPodsRoot = 0, 0, pods
	pod := ready(enginePod(1))
	pod.Annotations[webhook.FallbackReasonAnnotation] = "failed"
	pod.Spec.Volumes = []corev1.Volume{{Name: webhook.CacheDirVolumeName, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}}}
	vol := filepath.Join(pods, string(pod.UID), "volumes", "kubernetes.io~empty-dir", webhook.CacheDirVolumeName)
	if err := os.MkdirAll(filepath.Dir(vol), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(cacheTree(t), vol); err != nil {
		t.Fatal(err)
	}
	return pod
}

// The capturer records the generation before it marks the capture ready:
// at the record no marker exists, and the marker then marks the
// generation recorded. A pod admitted with it is seeded.
func TestS3CaptureRecordsBeforeItMarks(t *testing.T) {
	helper := seedHelper(t)
	a, _ := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	pod := fallbackCapturePod(t)
	servePod(t, a, pod)
	key := fnKey(t, a)
	id := webhook.FallbackCaptureID(key, 1)
	// The generation is read right before the record.
	defer func(g func(string) error) { beforeCachedirRecord = g }(beforeCachedirRecord)
	reached := false
	beforeCachedirRecord = func(string) error {
		reached = true
		if got := markedGen(t, a, id); got != "" {
			t.Errorf("marked %q before its generation was recorded", got)
		}
		return nil
	}
	if retry, err := c.captureFallbackRank(context.Background(), pod); err != nil || retry {
		t.Fatalf("capture: %v retry %v", err, retry)
	}
	if !reached {
		t.Fatal("the capture never reached its record")
	}
	gen := getRecord(t, a, cachedirRecordName(key))["gen.1"]
	if gen == "" || markedGen(t, a, id) != gen {
		t.Fatalf("recorded %q, marked %q", gen, markedGen(t, a, id))
	}
	if got := seedOutcome(t, helper, a, id, gen); got != "code" {
		t.Errorf("a pod admitted with the recorded generation reads %q", got)
	}
}

// A rank taken over between the capture's write and its record (another
// node's claim once this one went stale) never gets this capture marked:
// nothing is recorded of it, its marker is never written, and its files
// leave the node. A pod admitted now gets no generation; one given the
// capture's generation anyway is not seeded.
func TestS3TakeoverBetweenWriteAndRecordIsNeverMarked(t *testing.T) {
	helper := seedHelper(t)
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	pod := fallbackCapturePod(t)
	servePod(t, a, pod)
	key := fnKey(t, a)
	id := webhook.FallbackCaptureID(key, 1)
	var written string
	// Once the capture is written, right before the record, the rank is
	// taken over.
	defer func(g func(string) error) { beforeCachedirRecord = g }(beforeCachedirRecord)
	beforeCachedirRecord = func(string) error {
		written, _ = cachedirGeneration(filepath.Join(a.config.CheckpointDir, id))
		cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
		rec, err := cms.Get(context.Background(), cachedirRecordName(key), metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		rec.Data["node.1"], rec.Data["startedAt.1"], rec.Data["claim.1"] = "n1", time.Now().UTC().Format(time.RFC3339), "n1-claim"
		if _, err := cms.Update(context.Background(), rec, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		return nil
	}
	if retry, err := c.captureFallbackRank(context.Background(), pod); err != nil || retry {
		t.Fatalf("capture: %v retry %v", err, retry)
	}
	if written == "" {
		t.Fatal("no capture was written before the record")
	}
	d := getRecord(t, a, cachedirRecordName(key))
	if d["node.1"] != "n1" || d["rank.1"] != cachedirCapturing || d["gen.1"] != "" {
		t.Errorf("the record of the node that took over changed: %v", d)
	}
	if got := markedGen(t, a, id); got != "" {
		t.Errorf("a capture of a rank taken over is marked %q", got)
	}
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, id, cachedirManifestFile)); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("the capture's manifest stays on the node: %v", err)
	}
	admitGroup(t, a, cs, key, "2")
	if fb, ok := a.criuFallbackFor(context.Background(), "fn", "cache://cfg", 1, ""); !ok || fb.Capture != "" || fb.Generation != "" {
		t.Errorf("a pod admitted now is given %+v %v; want the fallback, with no capture", fb, ok)
	}
	if got := seedOutcome(t, helper, a, id, written); got != "" {
		t.Errorf("a pod given the dropped capture's generation reads %q", got)
	}
}

// An API timeout reading the rank record at admission gives the pod no
// capture and no generation: it starts cold, though the node holds a
// capture marked ready.
func TestS3AdmissionAPITimeoutStartsCold(t *testing.T) {
	helper := seedHelper(t)
	a, cs := fallbackAgent(t)
	own := fnKey(t, a)
	for _, r := range []corev1.ConfigMap{
		record(criuGroupConfigMapName(own), map[string]string{"state": "failed", "captures": "1", groupAgentBundleKey: fbBundle}),
	} {
		if _, err := cs.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(context.Background(), &r, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	id := webhook.FallbackCaptureID(own, 0)
	if _, err := a.captureCachedir(genTree(t, "codeA", "kernelA"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	gen, err := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id))
	if err != nil {
		t.Fatal(err)
	}
	rec := record(cachedirRecordName(own), map[string]string{"rank.0": cachedirComplete, "format.0": cachedirFormat, "gen.0": gen})
	if _, err := cs.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(context.Background(), &rec, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if fb, ok := a.criuFallbackFor(context.Background(), "fn", "cache://cfg", 0, ""); !ok || fb.Generation != gen {
		t.Fatalf("with the record read, the pod is given %+v %v", fb, ok)
	}
	cs.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.GetAction).GetName() == cachedirRecordName(own) {
			return true, nil, context.DeadlineExceeded
		}
		return false, nil, nil
	})
	fb, ok := a.criuFallbackFor(context.Background(), "fn", "cache://cfg", 0, "")
	if !ok || fb.Reason == "" || fb.Capture != "" || fb.Generation != "" {
		t.Fatalf("on a timeout the pod is given %+v %v; want the fallback, cold", fb, ok)
	}
	if markedGen(t, a, id) != gen {
		t.Fatalf("the node's marker changed: %q", markedGen(t, a, id))
	}
	if got := seedOutcome(t, helper, a, id, fb.Generation); got != "" {
		t.Errorf("a pod admitted on a timeout reads %q", got)
	}
}

// The withdrawal on "no generation recorded" takes only the marker it
// judged: one a writer put there after the record was read (a capture
// recorded and marked meanwhile) stays.
func TestS3WithdrawalKeepsAMarkerWrittenSinceTheRead(t *testing.T) {
	x := newTestAgent(t, t.TempDir())
	id := webhook.FallbackCaptureID("k", 0)
	if _, err := x.captureCachedir(genTree(t, "codeA", "kernelA"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	x.recordedGen = func(context.Context, string) (string, error) {
		if _, err := x.captureCachedir(genTree(t, "codeB", "kernelB"), "/opt/nvsnap", id, nil); err != nil {
			t.Fatal(err)
		}
		return "", errNoRecordedGeneration
	}
	if err := x.fetchCachedirCapture(context.Background(), id); err == nil {
		t.Fatal("a fetch with no recorded generation succeeded")
	}
	genB, err := cachedirGeneration(filepath.Join(x.config.CheckpointDir, id))
	if err != nil {
		t.Fatal(err)
	}
	if got := markedGen(t, x, id); got != genB {
		t.Errorf("the marker of B, written after the read, is %q; want %q", got, genB)
	}
}

// The review of 699fba7f4 (P2): a fetch on the capturer's node, past its
// record re-read (the released generation G0, still recorded complete),
// installs its staged G0 between the writer's write and its record. The
// writer records and marks only the generation it wrote, carried from its
// write: the directory now holds G0, so it marks nothing, and the rank
// recorded with what it wrote is released for a recapture. G0 is never
// recorded, and a pod admitted now is not seeded from it.
func TestS3WriterRecordsOnlyTheGenerationItWrote(t *testing.T) {
	helper := seedHelper(t)
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	pod := fallbackCapturePod(t)
	servePod(t, a, pod)
	key := fnKey(t, a)
	id := webhook.FallbackCaptureID(key, 1)
	// G0: the generation the fetch downloaded (staged), from another node.
	y := newTestAgent(t, t.TempDir())
	if _, err := y.captureCachedir(genTree(t, "code0", "kernel0"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	staged := filepath.Join(y.config.CheckpointDir, id)
	g0, err := cachedirGeneration(staged)
	if err != nil {
		t.Fatal(err)
	}
	var written string
	defer func(g func(string) error) { beforeCachedirRecord = g }(beforeCachedirRecord)
	beforeCachedirRecord = func(string) error {
		written, _ = cachedirGeneration(filepath.Join(a.config.CheckpointDir, id))
		// The fetch, past its record re-read (G0), takes the lock now.
		if err := a.installStagedCachedir(id, staged, g0, recordNames(g0)); err != nil {
			t.Fatalf("install: %v", err)
		}
		return nil
	}
	_, _ = c.captureFallbackRank(context.Background(), pod)
	if written == "" || written == g0 {
		t.Fatalf("the writer wrote %q (G0 %q)", written, g0)
	}
	rec := getRecord(t, a, cachedirRecordName(key))
	if rec["gen.1"] == g0 {
		t.Errorf("the writer recorded G0 %.12s, not the generation it wrote %.12s", g0, written)
	}
	if rec["rank.1"] == cachedirComplete {
		t.Errorf("the rank stays complete (gen %.12s) though its capture is not on the node: %v", rec["gen.1"], rec)
	}
	if got := markedGen(t, a, id); got == written {
		t.Errorf("marked the generation it wrote, %.12s, which the directory no longer holds", got)
	}
	admitGroup(t, a, cs, key, "2")
	if fb, ok := a.criuFallbackFor(context.Background(), "fn", "cache://cfg", 1, ""); !ok || fb.Generation != "" {
		t.Errorf("a pod admitted now is given %+v %v (wrote %.12s, G0 %.12s); want the fallback, with no generation", fb, ok, written, g0)
	}
	// A pod admitted while the record named G0 is seeded G0, its own; one
	// given what the writer wrote gets nothing: it is not on the node.
	if got := seedOutcome(t, helper, a, id, written); got != "" {
		t.Errorf("a pod given the written generation %.12s reads %q", written, got)
	}
}

// At the record write itself (the update that makes the rank complete)
// no marker of the capture exists on the node: the capturer marks only
// after its record.
func TestS3NoMarkerAtTheRecordWrite(t *testing.T) {
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	pod := fallbackCapturePod(t)
	servePod(t, a, pod)
	key := fnKey(t, a)
	id := webhook.FallbackCaptureID(key, 1)
	seen := false
	cs.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		if ok && cm.Name == cachedirRecordName(key) && cm.Data["rank.1"] == cachedirComplete {
			seen = true
			if got := markedGen(t, a, id); got != "" {
				t.Errorf("marked %.12s when the rank is recorded complete", got)
			}
		}
		return false, nil, nil
	})
	if retry, err := c.captureFallbackRank(context.Background(), pod); err != nil || retry {
		t.Fatalf("capture: %v retry %v", err, retry)
	}
	if !seen {
		t.Fatal("the rank was never recorded complete")
	}
	if got, rec := markedGen(t, a, id), getRecord(t, a, cachedirRecordName(key)); got == "" || got != rec["gen.1"] {
		t.Errorf("marked %.12s after the record (gen.1 %.12s)", got, rec["gen.1"])
	}
}

// A takeover after a fetch installed another generation between the
// write and the record: the capturer drops only what it wrote, by the
// generation it carried, so the fetch's installed and marked capture
// stays.
func TestS3TakeoverDropsOnlyWhatTheWriterWrote(t *testing.T) {
	a, _ := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	pod := fallbackCapturePod(t)
	servePod(t, a, pod)
	key := fnKey(t, a)
	id := webhook.FallbackCaptureID(key, 1)
	y := newTestAgent(t, t.TempDir())
	if _, err := y.captureCachedir(genTree(t, "code0", "kernel0"), "/opt/nvsnap", id, nil); err != nil {
		t.Fatal(err)
	}
	staged := filepath.Join(y.config.CheckpointDir, id)
	g0, err := cachedirGeneration(staged)
	if err != nil {
		t.Fatal(err)
	}
	defer func(g func(string) error) { beforeCachedirRecord = g }(beforeCachedirRecord)
	beforeCachedirRecord = func(string) error {
		if err := a.installStagedCachedir(id, staged, g0, recordNames(g0)); err != nil {
			t.Fatalf("install: %v", err)
		}
		cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
		rec, err := cms.Get(context.Background(), cachedirRecordName(key), metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		rec.Data["node.1"], rec.Data["startedAt.1"], rec.Data["claim.1"] = "n1", time.Now().UTC().Format(time.RFC3339), "n1-claim"
		if _, err := cms.Update(context.Background(), rec, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		return nil
	}
	if _, err := c.captureFallbackRank(context.Background(), pod); err != nil {
		t.Fatalf("capture: %v", err)
	}
	if got, err := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id)); err != nil || got != g0 {
		t.Errorf("the fetch's capture %.12s was dropped: the directory holds %q (%v)", g0, got, err)
	}
	if got := markedGen(t, a, id); got != g0 {
		t.Errorf("the fetch's marker of %.12s was withdrawn: %q", g0, got)
	}
}
