// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime"
)

// A capture's end names its own claim. The rank was claimed by capture A
// of this node, A went stale, and capture B of the same node claimed it
// again. A's delayed end, complete or released, is not B's: it is judged
// another's and writes nothing, and B's claim is kept capturing for B.
func TestCachedirDelayedEndNeverWritesThroughALaterClaim(t *testing.T) {
	for _, complete := range []bool{true, false} {
		t.Run(map[bool]string{true: "complete", false: "release"}[complete], func(t *testing.T) {
			a, _ := fallbackAgent(t)
			c := &criuAutoRestorer{a: a}
			ctx := context.Background()
			now := time.Now()
			first := mustClaimRank(t, c, ctx, "k", 0, now.Add(-2*cachedirCaptureStale))
			second := mustClaimRank(t, c, ctx, "k", 0, now)
			if first == second {
				t.Fatal("two claims share a token")
			}
			before := getRecord(t, a, cachedirRecordName("k"))
			out, err := c.endCachedirRank(ctx, "k", 0, first, 5, "gA", complete)
			if err != nil || out != cachedirOther {
				t.Errorf("the delayed end of the first claim: %v %v, want %v", out, err, cachedirOther)
			}
			after := getRecord(t, a, cachedirRecordName("k"))
			for _, f := range []string{"rank.0", "node.0", "claim.0", "gen.0", "bytes.0", "format.0", "startedAt.0"} {
				if before[f] != after[f] {
					t.Errorf("%s changed under the later claim: %q -> %q", f, before[f], after[f])
				}
			}
			if after["claim.0"] != second || after["rank.0"] != cachedirCapturing {
				t.Fatalf("the later claim is not kept: %v", after)
			}
			// The later claim still ends its own capture.
			if out, err := c.endCachedirRank(ctx, "k", 0, second, 7, "gB", true); err != nil || out != cachedirLanded {
				t.Fatalf("the later claim's end: %v %v", out, err)
			}
			if d := getRecord(t, a, cachedirRecordName("k")); d["rank.0"] != cachedirComplete || d["gen.0"] != "gB" {
				t.Fatalf("record %v", d)
			}
		})
	}
}

// The last write a claim's conflict budget allows is committed and
// answered with a conflict (client-go's retry of a PUT answered 5xx
// meets its own first commit). The claim reads the record once more
// before calling the write contended: its token is there, so the claim
// is this capture's. Asked again instead, the next claim would carry a
// new token, find the rank capturing under the first, and leave it to
// go stale. With no write committed, the claim is still contended and
// asked again. With another node's claim committed last, the rank is
// that node's: not this claim's, and not asked again.
func TestCachedirLastConflictCommittedIsOurs(t *testing.T) {
	for _, last := range []string{"ours", "none", "another's"} {
		t.Run(last, func(t *testing.T) {
			fastRecordWrites(t)
			cw := cachedirConflictWait
			t.Cleanup(func() { cachedirConflictWait = cw })
			cachedirConflictWait = 0
			a, cs := fallbackAgent(t, record(cachedirRecordName("k"), map[string]string{"rank.1": cachedirComplete, "node.1": "n1"}))
			writes := 0
			cs.PrependReactor("*", "configmaps", recordWrites("k", func(cm *corev1.ConfigMap) (bool, runtime.Object, error) {
				if writes++; writes == cachedirConflictAttempts && last != "none" {
					c := cm.DeepCopy()
					if last == "another's" {
						c.Data["node.0"], c.Data["claim.0"] = "n1", "n1-claim"
					}
					if err := cs.Tracker().Update(configMapsGVR, c, a.criuFailedNamespace()); err != nil {
						t.Fatalf("commit: %v", err)
					}
				}
				return true, nil, apierrors.NewConflict(configMapsGVR.GroupResource(), cachedirRecordName("k"), errors.New("another rank wrote"))
			}))
			tok, err := (&criuAutoRestorer{a: a}).claimCachedirRank(context.Background(), "k", 0, time.Now())
			if writes != cachedirConflictAttempts {
				t.Fatalf("%d writes, want %d", writes, cachedirConflictAttempts)
			}
			d := getRecord(t, a, cachedirRecordName("k"))
			switch last {
			case "none":
				if tok != "" || !cachedirClaimAgain(err) || d["rank.0"] != "" {
					t.Fatalf("no write committed: %q %v, record %v; want contended and asked again", tok, err, d)
				}
			case "another's":
				if tok != "" || err != nil || d["claim.0"] != "n1-claim" {
					t.Fatalf("another node's claim committed: %q %v, record %v; want not claimed, no error", tok, err, d)
				}
			default:
				if err != nil || tok == "" || d["claim.0"] != tok || d["rank.0"] != cachedirCapturing {
					t.Fatalf("the committed claim: %q %v, record %v; want it this capture's", tok, err, d)
				}
			}
		})
	}
}

// A capture recorded complete whose ready marker cannot be written, and
// never can be (the ready directory is read-only), is released and not
// asked again: further events of the pod write no capture, and the
// invalidations kept stay at one. Asked again (again=true), every event
// released, reclaimed and rewrote the whole cachedir under a new
// generation, one more invalidation each time. Events are driven as the
// watcher drives them (considerFallbackCapture): the pod is asked again
// only when again is true.
func TestCachedirUnmarkableCaptureIsNotRecapturedOnEveryEvent(t *testing.T) {
	fastRecordWrites(t)
	defer func(w, s time.Duration) { cachedirWarmup, cachedirSettle = w, s }(cachedirWarmup, cachedirSettle)
	cachedirWarmup, cachedirSettle = 0, 0
	a, _, c, pod, key, id := captureAt(t)
	ready := a.cachedirReadyDir(id)
	if err := os.MkdirAll(ready, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(ready, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(ready, 0o755) })
	if f, err := os.CreateTemp(ready, "probe"); err == nil {
		_ = f.Close()
		t.Skip("the ready directory is writable despite its mode (running as root)")
	}
	invalidated := func() int {
		n := 0
		cachedirInvalidated.Range(func(k, _ any) bool {
			if strings.HasPrefix(k.(string), id+"@") {
				n++
			}
			return true
		})
		return n
	}
	before := invalidated()
	writes := 0
	defer func(f func(string) error) { beforeCachedirRecord = f }(beforeCachedirRecord)
	beforeCachedirRecord = func(string) error { writes++; return nil }
	asked := true
	for ev := 1; ev <= 8; ev++ {
		if !asked {
			continue // the watcher keeps the pod's attempt
		}
		again, err := c.captureFallbackRank(context.Background(), pod)
		if err == nil {
			t.Fatalf("event %d: an unmarkable capture reported no error", ev)
		}
		asked = again
	}
	if writes != 1 {
		t.Errorf("8 events after a lasting mark failure wrote %d captures, want 1", writes)
	}
	if got := invalidated() - before; got > 1 {
		t.Errorf("8 events kept %d invalidations of the capture, want at most 1", got)
	}
	if d := getRecord(t, a, cachedirRecordName(key)); d["rank.1"] != "" {
		t.Errorf("an unmarkable capture kept its rank: %v", d)
	}
}
