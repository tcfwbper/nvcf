// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// errLost is a write whose response never came back: the API server may
// or may not have committed it.
var errLost = errors.New("http2: client connection lost")

var configMapsGVR = corev1.SchemeGroupVersion.WithResource("configmaps")

// admitGroup creates the group record of configuration cache://cfg with
// captures ranks, so that criuFallbackFor admits a pod of it (ok=true).
func admitGroup(t *testing.T, a *Agent, cs *fake.Clientset, key string, captures string) {
	t.Helper()
	grp := record(criuGroupConfigMapName(key), map[string]string{"state": "failed", "captures": captures, groupAgentBundleKey: fbBundle})
	grp.Namespace = a.criuFailedNamespace()
	if _, err := cs.CoreV1().ConfigMaps(grp.Namespace).Create(context.Background(), &grp, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
}

// fastRecordWrites makes the record writes' backoff and the capturer's
// settle interval short for a test.
func fastRecordWrites(t *testing.T) {
	t.Helper()
	b, m, s := cachedirWriteBackoff, cachedirWriteBackoffMax, cachedirSettleEvery
	t.Cleanup(func() { cachedirWriteBackoff, cachedirWriteBackoffMax, cachedirSettleEvery = b, m, s })
	cachedirWriteBackoff, cachedirWriteBackoffMax, cachedirSettleEvery = 0, 0, 0
}

// The review of 63c0ec0e4 (P2-1): the update that records the rank
// complete is committed by the API server, and its response is lost.
// The capturer settles the write by reading the record back: it landed,
// so the capture is marked with the generation recorded, and a pod
// admitted now is seeded from it.
func TestS3LostRecordResponseIsSettledByReadingBack(t *testing.T) {
	fastRecordWrites(t)
	helper := seedHelper(t)
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	pod := fallbackCapturePod(t)
	servePod(t, a, pod)
	key := fnKey(t, a)
	id := webhook.FallbackCaptureID(key, 1)
	lost := 0
	cs.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		if ok && cm.Name == cachedirRecordName(key) && cm.Data["rank.1"] == cachedirComplete && lost == 0 {
			lost++
			if err := cs.Tracker().Update(configMapsGVR, cm, cm.Namespace); err != nil {
				t.Fatalf("commit: %v", err)
			}
			return true, nil, errLost
		}
		return false, nil, nil
	})
	if again, err := c.captureFallbackRank(context.Background(), pod); err != nil || again {
		t.Fatalf("capture: again=%v err=%v", again, err)
	}
	if lost != 1 {
		t.Fatalf("the record write's response was lost %d times, want 1", lost)
	}
	rec := getRecord(t, a, cachedirRecordName(key))
	gen := rec["gen.1"]
	if rec["rank.1"] != cachedirComplete || gen == "" || rec["node.1"] != "n0" {
		t.Fatalf("the record is %v", rec)
	}
	if held, err := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id)); err != nil || held != gen {
		t.Fatalf("the rank is recorded complete with %.12s; the node holds %.12s (%v)", gen, held, err)
	}
	if got := markedGen(t, a, id); got != gen {
		t.Fatalf("marked %.12q, recorded %.12s", got, gen)
	}
	admitGroup(t, a, cs, key, "2")
	fb, ok := a.criuFallbackFor(context.Background(), "fn", "cache://cfg", 1, "")
	if !ok || fb.Generation != gen {
		t.Fatalf("a pod admitted now is given %+v %v; want generation %.12s", fb, ok, gen)
	}
	if got := seedOutcome(t, helper, a, id, fb.Generation); got != "code" {
		t.Errorf("a pod admitted with the recorded generation reads %q", got)
	}
}

// captureAt is a capturer's setup: an agent of node n0 with a Ready
// fallback pod of rank 1, the pod's record key and capture id.
func captureAt(t *testing.T) (*Agent, *fake.Clientset, *criuAutoRestorer, *corev1.Pod, string, string) {
	t.Helper()
	a, cs := fallbackAgent(t)
	pod := fallbackCapturePod(t)
	servePod(t, a, pod)
	key := fnKey(t, a)
	return a, cs, &criuAutoRestorer{a: a}, pod, key, webhook.FallbackCaptureID(key, 1)
}

// takeOver makes node n1 the capturer of rank n of record name, now.
func takeOver(t *testing.T, cs *fake.Clientset, ns, name, n string) {
	t.Helper()
	obj, err := cs.Tracker().Get(configMapsGVR, ns, name)
	if err != nil {
		t.Fatalf("takeover read: %v", err)
	}
	cm := obj.(*corev1.ConfigMap).DeepCopy()
	if cm.Data == nil {
		cm.Data = map[string]string{}
	}
	for _, f := range []string{"bytes.", "format.", "gen."} {
		delete(cm.Data, f+n)
	}
	// As node n1's claim writes it, its own claim token included.
	cm.Data["rank."+n], cm.Data["node."+n], cm.Data["startedAt."+n], cm.Data["claim."+n] = cachedirCapturing, "n1", time.Now().UTC().Format(time.RFC3339), "n1-claim"
	if err := cs.Tracker().Update(configMapsGVR, cm, ns); err != nil {
		t.Fatalf("takeover: %v", err)
	}
}

// The record write that makes the rank complete fails and is not
// committed: the read-back finds the rank still capturing on this node,
// the write is tried again and lands, and the capture is marked.
func TestS3UncommittedRecordErrorIsWrittenAgain(t *testing.T) {
	fastRecordWrites(t)
	a, cs, c, pod, key, id := captureAt(t)
	failed, writes := 0, 0
	cs.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		if ok && cm.Name == cachedirRecordName(key) && cm.Data["rank.1"] == cachedirComplete {
			writes++
			if failed == 0 {
				failed++
				return true, nil, errLost // never committed
			}
		}
		return false, nil, nil
	})
	if again, err := c.captureFallbackRank(context.Background(), pod); err != nil || again {
		t.Fatalf("capture: again=%v err=%v", again, err)
	}
	if writes != 2 {
		t.Errorf("the rank was written complete %d times, want 2", writes)
	}
	rec := getRecord(t, a, cachedirRecordName(key))
	if rec["rank.1"] != cachedirComplete || rec["node.1"] != "n0" || rec["gen.1"] == "" {
		t.Fatalf("the record is %v", rec)
	}
	if got := markedGen(t, a, id); got != rec["gen.1"] {
		t.Errorf("marked %.12q, recorded %.12s", got, rec["gen.1"])
	}
}

// The update is committed, another node takes the rank over, and only
// then does the error reach the capturer: the read-back finds the rank
// another node's, so the capture is dropped and the other node's state is
// left as it is.
func TestS3CommittedThenTakenOverThenErrorDrops(t *testing.T) {
	fastRecordWrites(t)
	a, cs, c, pod, key, id := captureAt(t)
	done := false
	cs.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		if ok && cm.Name == cachedirRecordName(key) && cm.Data["rank.1"] == cachedirComplete && !done {
			done = true
			if err := cs.Tracker().Update(configMapsGVR, cm, cm.Namespace); err != nil {
				t.Fatalf("commit: %v", err)
			}
			takeOver(t, cs, cm.Namespace, cm.Name, "1")
			return true, nil, errLost
		}
		return false, nil, nil
	})
	taken := map[string]string{}
	if again, err := c.captureFallbackRank(context.Background(), pod); err != nil || again {
		t.Fatalf("capture: again=%v err=%v", again, err)
	}
	if !done {
		t.Fatal("the rank was never written complete")
	}
	rec := getRecord(t, a, cachedirRecordName(key))
	for _, f := range []string{"rank.1", "node.1", "startedAt.1", "gen.1", "bytes.1", "format.1"} {
		taken[f] = rec[f]
	}
	if taken["rank.1"] != cachedirCapturing || taken["node.1"] != "n1" || taken["gen.1"] != "" || taken["bytes.1"] != "" || taken["format.1"] != "" {
		t.Errorf("the record of the node that took over changed: %v", taken)
	}
	if got := markedGen(t, a, id); got != "" {
		t.Errorf("a capture of a rank taken over is marked %.12q", got)
	}
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, id, cachedirManifestFile)); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("the capture's manifest stays on the node: %v", err)
	}
}

// The record write fails and so does every read-back, past the bound:
// the outcome is unknown. The capture is kept, unmarked, and the
// capturer asks again. Meanwhile, once the record can be read, the held
// path of this node (a pod admitted here: fetchCachedirCapture, through
// publishHeldCachedir) marks it if the record names its generation, and
// marks nothing if it does not; the capturer then settles: it publishes
// the capture whose record landed, and drops the one whose rank another
// node holds.
func TestS3UnsettledRecordWriteKeepsTheCaptureForTheHeldPath(t *testing.T) {
	for name, committed := range map[string]bool{"committed": true, "not committed": false} {
		t.Run(name, func(t *testing.T) {
			fastRecordWrites(t)
			a, cs, c, pod, key, id := captureAt(t)
			down, wrote := false, false
			cs.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
				cm, ok := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
				if ok && cm.Name == cachedirRecordName(key) && cm.Data["rank.1"] == cachedirComplete && !wrote {
					wrote, down = true, true
					if committed {
						if err := cs.Tracker().Update(configMapsGVR, cm, cm.Namespace); err != nil {
							t.Fatalf("commit: %v", err)
						}
					}
					return true, nil, errLost
				}
				return false, nil, nil
			})
			gets := 0
			cs.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
				if down && act.(k8stesting.GetAction).GetName() == cachedirRecordName(key) {
					gets++
					return true, nil, errLost
				}
				return false, nil, nil
			})
			var gen string
			unsettled := 0
			defer func(f func(string, string)) { cachedirRecordUnsettled = f }(cachedirRecordUnsettled)
			cachedirRecordUnsettled = func(cid, g string) {
				unsettled++
				if cid != id {
					t.Errorf("unsettled %s, want %s", cid, id)
				}
				gen = g
				if gets >= cachedirWriteAttempts {
					t.Errorf("%d reads of the record in one settle: more than the bound %d", gets, cachedirWriteAttempts)
				}
				if unsettled > 1 {
					return
				}
				// Kept, unmarked.
				if held, err := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id)); err != nil || held != g {
					t.Errorf("the capture of an unknown record write is not kept: holds %.12q (%v), wrote %.12s", held, err, g)
				}
				if m := markedGen(t, a, id); m != "" {
					t.Errorf("a capture of an unknown record write is marked %.12q", m)
				}
				// The record can be read again; it is not this node's any more
				// when the write never landed.
				down = false
				if !committed {
					takeOver(t, cs, a.criuFailedNamespace(), cachedirRecordName(key), "1")
				}
				err := a.fetchCachedirCapture(context.Background(), id)
				switch m := markedGen(t, a, id); {
				case committed && (err != nil || m != g):
					t.Errorf("the held path did not mark the recorded generation %.12s: marked %.12q, %v", g, m, err)
				case !committed && (err == nil || m != ""):
					t.Errorf("the held path marked %.12q of a rank another node holds (%v)", m, err)
				}
			}
			if again, err := c.captureFallbackRank(context.Background(), pod); err != nil || again {
				t.Fatalf("capture: again=%v err=%v", again, err)
			}
			if unsettled != 1 {
				t.Fatalf("the record write was unknown %d times, want 1", unsettled)
			}
			rec := getRecord(t, a, cachedirRecordName(key))
			held, herr := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id))
			if committed {
				if rec["rank.1"] != cachedirComplete || rec["gen.1"] != gen || held != gen || markedGen(t, a, id) != gen {
					t.Errorf("record %v; holds %.12q (%v); marked %.12q; wrote %.12s", rec, held, herr, markedGen(t, a, id), gen)
				}
				return
			}
			if rec["rank.1"] != cachedirCapturing || rec["node.1"] != "n1" || rec["gen.1"] != "" {
				t.Errorf("the record of the node that took over changed: %v", rec)
			}
			if herr == nil || markedGen(t, a, id) != "" {
				t.Errorf("a capture of a rank another node holds stays: holds %.12q, marked %.12q", held, markedGen(t, a, id))
			}
		})
	}
}

// recordSite is one write of the cachedir rank record, called directly.
type recordSite struct {
	start map[string]string                                // the record before the write; nil for none
	write func(c *criuAutoRestorer) (cachedirWrite, error) // the write
	want  map[string]string                                // rank 0 once the write landed
	taken cachedirWrite                                    // the outcome when the rank was taken over after the commit
}

func recordSites(t *testing.T) map[string]recordSite {
	stale := time.Now().Add(-2 * cachedirCaptureStale).UTC().Format(time.RFC3339)
	now := time.Now()
	asBool := func(ok bool, err error) (cachedirWrite, error) {
		switch {
		case err != nil:
			return cachedirUnknown, err
		case ok:
			return cachedirLanded, nil
		}
		return cachedirOther, nil
	}
	asToken := func(tok string, err error) (cachedirWrite, error) { return asBool(tok != "", err) }
	mine := map[string]string{"rank.0": cachedirCapturing, "node.0": "n0", "startedAt.0": now.UTC().Format(time.RFC3339), "claim.0": "tok0"}
	return map[string]recordSite{
		"claim, creating the record": {
			start: nil,
			write: func(c *criuAutoRestorer) (cachedirWrite, error) {
				return asToken(c.claimCachedirRank(context.Background(), "k", 0, now))
			},
			want:  map[string]string{"rank.0": cachedirCapturing, "node.0": "n0", "startedAt.0": now.UTC().Format(time.RFC3339)},
			taken: cachedirOther,
		},
		"claim, taking a stale rank over": {
			start: map[string]string{"rank.0": cachedirCapturing, "node.0": "n2", "startedAt.0": stale},
			write: func(c *criuAutoRestorer) (cachedirWrite, error) {
				return asToken(c.claimCachedirRank(context.Background(), "k", 0, now))
			},
			want:  map[string]string{"rank.0": cachedirCapturing, "node.0": "n0", "startedAt.0": now.UTC().Format(time.RFC3339)},
			taken: cachedirOther,
		},
		"end, complete": {
			start: mine,
			write: func(c *criuAutoRestorer) (cachedirWrite, error) {
				return c.endCachedirRank(context.Background(), "k", 0, "tok0", 5, "g1", true)
			},
			want:  map[string]string{"rank.0": cachedirComplete, "node.0": "n0", "gen.0": "g1", "bytes.0": "5", "format.0": cachedirFormat},
			taken: cachedirOther,
		},
		"end, released": {
			start: mine,
			write: func(c *criuAutoRestorer) (cachedirWrite, error) {
				return c.endCachedirRank(context.Background(), "k", 0, "tok0", 0, "", false)
			},
			want: map[string]string{"rank.0": "", "node.0": ""},
			// Released, then claimed by another node: the rank no longer
			// names this node, which is what a release is.
			taken: cachedirLanded,
		},
		"release of a complete generation (invalidateCachedirCapture)": {
			start: map[string]string{"rank.0": cachedirComplete, "node.0": "n0", "gen.0": "g1", "bytes.0": "5", "format.0": cachedirFormat},
			write: func(c *criuAutoRestorer) (cachedirWrite, error) {
				return asBool(c.a.releaseCachedirRank(context.Background(), webhook.FallbackCaptureID("k", 0), "g1"))
			},
			want:  map[string]string{"rank.0": "", "node.0": "", "gen.0": ""},
			taken: cachedirOther,
		},
	}
}

// Every write of the cachedir rank record is settled by reading the
// record back, the same way (writeCachedirRecord):
//   - lost: committed, the response lost: landed, written once;
//   - uncommitted: failed, not committed: written again, and landed;
//   - taken over: committed, another node takes the rank, then the error:
//     the other node's state is left as it is;
//   - conflict: the write conflicts (not committed): read again and
//     written again, and landed;
//   - before: the rank another node's before any write: nothing written;
//   - unknown: failed, and every read-back fails past the bound: unknown,
//     with an error, and nothing written after the failed write.
func TestCachedirRecordWritesSettleByReadingBack(t *testing.T) {
	for site, s := range recordSites(t) {
		for _, scenario := range []string{"lost", "uncommitted", "conflict", "taken over", "before", "unknown"} {
			t.Run(site+"/"+scenario, func(t *testing.T) {
				fastRecordWrites(t)
				var objs []corev1.ConfigMap
				if s.start != nil {
					d := map[string]string{}
					for k, v := range s.start {
						d[k] = v
					}
					objs = append(objs, record(cachedirRecordName("k"), d))
				}
				a, cs := fallbackAgent(t, objs...)
				c := &criuAutoRestorer{a: a}
				ns, name := a.criuFailedNamespace(), cachedirRecordName("k")
				if scenario == "before" {
					if s.start == nil {
						rec := record(name, map[string]string{})
						if _, err := cs.CoreV1().ConfigMaps(ns).Create(context.Background(), &rec, metav1.CreateOptions{}); err != nil {
							t.Fatal(err)
						}
					}
					takeOver(t, cs, ns, name, "0")
				}
				writes, down := 0, false
				write := func(act k8stesting.Action) (bool, runtime.Object, error) {
					var cm *corev1.ConfigMap
					switch w := act.(type) {
					case k8stesting.CreateAction:
						cm, _ = w.GetObject().(*corev1.ConfigMap)
					case k8stesting.UpdateAction:
						cm, _ = w.GetObject().(*corev1.ConfigMap)
					}
					if cm == nil || cm.Name != name {
						return false, nil, nil
					}
					writes++
					if writes > 1 {
						return false, nil, nil
					}
					commit := func() {
						var err error
						if act.GetVerb() == "create" {
							err = cs.Tracker().Create(configMapsGVR, cm, ns)
						} else {
							err = cs.Tracker().Update(configMapsGVR, cm, ns)
						}
						if err != nil {
							t.Fatalf("commit: %v", err)
						}
					}
					switch scenario {
					case "conflict":
						return true, nil, apierrors.NewConflict(configMapsGVR.GroupResource(), name, errLost)
					case "lost":
						commit()
					case "taken over":
						commit()
						takeOver(t, cs, ns, name, "0")
					case "unknown":
						down = true
					}
					return true, nil, errLost
				}
				cs.PrependReactor("create", "configmaps", write)
				cs.PrependReactor("update", "configmaps", write)
				gets := 0
				cs.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
					if down && act.(k8stesting.GetAction).GetName() == name {
						gets++
						return true, nil, errLost
					}
					return false, nil, nil
				})
				before := map[string]string{}
				if obj, err := cs.Tracker().Get(configMapsGVR, ns, name); err == nil {
					before = obj.(*corev1.ConfigMap).Data
				}
				out, err := s.write(c)
				after := map[string]string{}
				if obj, gerr := cs.Tracker().Get(configMapsGVR, ns, name); gerr == nil {
					after = obj.(*corev1.ConfigMap).Data
				}
				switch scenario {
				case "lost", "uncommitted", "conflict":
					if out != cachedirLanded || err != nil {
						t.Fatalf("%s: got %v %v, want landed", scenario, out, err)
					}
					if want := map[string]int{"lost": 1, "uncommitted": 2, "conflict": 2}[scenario]; writes != want {
						t.Errorf("written %d times, want %d", writes, want)
					}
					for k, v := range s.want {
						if after[k] != v {
							t.Errorf("%s = %q, want %q (record %v)", k, after[k], v, after)
						}
					}
				case "taken over":
					if out != s.taken || err != nil {
						t.Fatalf("got %v %v, want %v", out, err, s.taken)
					}
					if writes != 1 || after["node.0"] != "n1" || after["rank.0"] != cachedirCapturing || after["gen.0"] != "" {
						t.Errorf("written %d times; the other node's record changed: %v", writes, after)
					}
				case "before":
					if out != cachedirOther || err != nil {
						t.Fatalf("got %v %v, want other", out, err)
					}
					if writes != 0 || after["node.0"] != "n1" || after["rank.0"] != cachedirCapturing {
						t.Errorf("written %d times; the other node's record changed: %v", writes, after)
					}
				case "unknown":
					if out != cachedirUnknown || err == nil {
						t.Fatalf("got %v %v, want unknown with an error", out, err)
					}
					if writes != 1 || gets != cachedirWriteAttempts-1 {
						t.Errorf("written %d times, read back %d times; want 1 and %d", writes, gets, cachedirWriteAttempts-1)
					}
					if len(after) != len(before) {
						t.Errorf("the record changed: %v -> %v", before, after)
					}
				}
			})
		}
	}
}

// A release (invalidateCachedirCapture) of a generation the record does
// not name complete, or of a rank absent before any write, releases
// nothing: only a write of this release makes an absent rank "released".
func TestCachedirReleaseOfNothingIsNotLanded(t *testing.T) {
	fastRecordWrites(t)
	a, _ := fallbackAgent(t, record(cachedirRecordName("k"), map[string]string{"rank.1": cachedirComplete, "gen.1": "g2", "format.1": cachedirFormat}))
	for _, ord := range []int{0, 1} {
		if released, err := a.releaseCachedirRank(context.Background(), webhook.FallbackCaptureID("k", ord), "g1"); released || err != nil {
			t.Errorf("rank %d: released %v %v", ord, released, err)
		}
	}
	if d := getRecord(t, a, cachedirRecordName("k")); d["rank.1"] != cachedirComplete || d["gen.1"] != "g2" {
		t.Errorf("the record changed: %v", d)
	}
}

// A write that fails waits before it reads the record back, doubling the
// wait up to its ceiling, and stops waiting when its context ends: the
// outcome is then unknown, with the context's error.
func TestCachedirRecordWriteBacksOffAndStopsWithItsContext(t *testing.T) {
	b, m := cachedirWriteBackoff, cachedirWriteBackoffMax
	t.Cleanup(func() { cachedirWriteBackoff, cachedirWriteBackoffMax = b, m })
	cachedirWriteBackoff, cachedirWriteBackoffMax = 10*time.Millisecond, 40*time.Millisecond
	failing := func(t *testing.T) *criuAutoRestorer {
		a, cs := fallbackAgent(t, record(cachedirRecordName("k"), map[string]string{"rank.0": cachedirCapturing, "node.0": "n0", "claim.0": "tok0", "startedAt.0": time.Now().UTC().Format(time.RFC3339)}))
		cs.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) { return true, nil, errLost })
		return &criuAutoRestorer{a: a}
	}
	// 10+20+40+40+40 ms between six attempts.
	start := time.Now()
	if out, err := failing(t).endCachedirRank(context.Background(), "k", 0, "tok0", 5, "g1", true); out != cachedirUnknown || err == nil {
		t.Fatalf("got %v %v, want unknown", out, err)
	}
	if took := time.Since(start); took < 150*time.Millisecond {
		t.Errorf("six failed writes took %v; with the backoff they take at least 150ms", took)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	out, err := failing(t).endCachedirRank(ctx, "k", 0, "tok0", 5, "g1", true)
	if out != cachedirUnknown || !errors.Is(err, context.Canceled) || !errors.Is(err, errLost) {
		t.Errorf("with its context ended: %v %v; want unknown with the write's and the context's errors", out, err)
	}
}

// A capturer whose record write stays unknown until its context ends
// (the agent stops) returns an error and keeps the capture, unmarked: on
// this node the held path marks it if the record names it.
func TestS3UnknownRecordWriteAtShutdownKeepsTheCapture(t *testing.T) {
	fastRecordWrites(t)
	a, cs, c, pod, key, id := captureAt(t)
	down := false
	cs.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		if ok && cm.Name == cachedirRecordName(key) && cm.Data["rank.1"] == cachedirComplete {
			down = true
			return true, nil, errLost
		}
		return false, nil, nil
	})
	cs.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if down && act.(k8stesting.GetAction).GetName() == cachedirRecordName(key) {
			return true, nil, errLost
		}
		return false, nil, nil
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var gen string
	defer func(f func(string, string)) { cachedirRecordUnsettled = f }(cachedirRecordUnsettled)
	cachedirRecordUnsettled = func(_, g string) { gen = g; cancel() }
	again, err := c.captureFallbackRank(ctx, pod)
	if again || !errors.Is(err, errLost) || !errors.Is(err, context.Canceled) {
		t.Fatalf("capture: again=%v err=%v; want the write's and the context's errors", again, err)
	}
	if held, herr := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id)); gen == "" || herr != nil || held != gen {
		t.Errorf("the capture is not kept: holds %.12q (%v), wrote %.12q", held, herr, gen)
	}
	if m := markedGen(t, a, id); m != "" {
		t.Errorf("marked %.12q with its record write unknown", m)
	}
}

// Conflicts are not errors: tens of ranks share one record, and a write
// that conflicts with another rank's is read and written again, on its
// own budget, well past the bound on errors. Endless conflicts end as
// unknown at that budget, having written nothing.
func TestCachedirRecordWriteConflictsHaveTheirOwnBudget(t *testing.T) {
	fastRecordWrites(t)
	cw := cachedirConflictWait
	t.Cleanup(func() { cachedirConflictWait = cw })
	cachedirConflictWait = 0
	for _, tc := range []struct {
		conflicts int
		want      cachedirWrite
	}{{3 * cachedirWriteAttempts, cachedirLanded}, {1 << 30, cachedirUnknown}} {
		a, cs := fallbackAgent(t, record(cachedirRecordName("k"), map[string]string{"rank.0": cachedirCapturing, "node.0": "n0", "claim.0": "tok0", "startedAt.0": time.Now().UTC().Format(time.RFC3339)}))
		writes := 0
		cs.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
			if writes++; writes <= tc.conflicts {
				return true, nil, apierrors.NewConflict(configMapsGVR.GroupResource(), cachedirRecordName("k"), errors.New("another rank wrote"))
			}
			return false, nil, nil
		})
		out, err := (&criuAutoRestorer{a: a}).endCachedirRank(context.Background(), "k", 0, "tok0", 5, "g1", true)
		if out != tc.want {
			t.Errorf("%d conflicts: %v %v, want %v", tc.conflicts, out, err, tc.want)
		}
		switch d := getRecord(t, a, cachedirRecordName("k")); tc.want {
		case cachedirLanded:
			if d["rank.0"] != cachedirComplete || writes != tc.conflicts+1 {
				t.Errorf("%d conflicts: written %d times, record %v", tc.conflicts, writes, d)
			}
		default:
			if d["rank.0"] != cachedirCapturing || writes != cachedirConflictAttempts || err == nil {
				t.Errorf("endless conflicts: written %d times (budget %d), record %v, err %v", writes, cachedirConflictAttempts, d, err)
			}
		}
	}
}
