// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// slowConfigMaps adds lat to every ConfigMap call of the fake clientset.
// The fake serializes its calls: with casConfigMaps, a pessimistic model
// of tens of ranks writing one record through the API server.
func slowConfigMaps(cs *fake.Clientset, lat time.Duration) {
	cs.PrependReactor("*", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		time.Sleep(lat)
		return false, nil, nil
	})
}

// The review of 23099bf47 (P2-2): a conflict storm on the shared rank
// record. 128 ranks, one agent each, claim at once and record their
// capture complete through a compare-and-swap API. A claim that ran out
// of its conflict budget wrote nothing and is asked again
// (cachedirClaimAgain), as the pod's next event does; a completion not
// settled is asked again, as the capturer does every minute. Every rank
// ends complete with its own generation, and no claim ends unknown for
// good.
func TestCachedirConflictStormEndsWithEveryRankComplete(t *testing.T) {
	fastRecordWrites(t)
	const ranks = 128
	base, cs := fallbackAgent(t)
	// Compare-and-swap on the resource version, as the API server does
	// (the fake tracker alone lets concurrent writes overwrite each
	// other, so no conflict ever happens), then the latency.
	casConfigMaps(cs)
	slowConfigMaps(cs, 200*time.Microsecond)
	agents := make([]*Agent, ranks)
	for i := range agents {
		agents[i], _ = fallbackAgent(t)
		agents[i].kubeClient = cs
		agents[i].config.NodeName = "n" + strconv.Itoa(i)
	}
	var mu sync.Mutex
	outs := map[string]int{}
	count := func(k string) { mu.Lock(); outs[k]++; mu.Unlock() }
	var wg sync.WaitGroup
	now := time.Now()
	for i := range ranks {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			c := &criuAutoRestorer{a: agents[i]}
			tok, err := c.claimCachedirRank(context.Background(), "k", i, now)
			for asked := 0; err != nil && cachedirClaimAgain(err) && asked < 20; asked++ {
				count("claim:again")
				tok, err = c.claimCachedirRank(context.Background(), "k", i, now)
			}
			if err != nil {
				count("claim:unknown")
				return
			}
			if tok == "" {
				count("claim:other")
				return
			}
			end, _ := c.endCachedirRank(context.Background(), "k", i, tok, 1, "g"+strconv.Itoa(i), true)
			for asked := 0; end == cachedirUnknown && asked < 20; asked++ {
				count("end:again")
				end, _ = c.endCachedirRank(context.Background(), "k", i, tok, 1, "g"+strconv.Itoa(i), true)
			}
			count("end:" + end.String())
		}(i)
	}
	wg.Wait()
	d := getRecord(t, base, cachedirRecordName("k"))
	complete := 0
	for i := range ranks {
		n := strconv.Itoa(i)
		if d["rank."+n] == cachedirComplete && d["gen."+n] == "g"+n && d["node."+n] == "n"+n {
			complete++
		}
	}
	t.Logf("%d ranks: %v; %d complete", ranks, outs, complete)
	if complete != ranks || outs["claim:unknown"] > 0 || outs["claim:other"] > 0 {
		t.Errorf("after a conflict storm %d of %d ranks are complete with their own generation: %v", complete, ranks, outs)
	}
}

// A pod whose claim ran out of its conflict budget, its token never in
// the record, is asked again (again=true), and on the next event claims
// and captures: whether a write of it failed first (an error that is not
// a conflict, not committed) or not.
func TestCachedirContendedClaimIsAskedAgain(t *testing.T) {
	for _, failedFirst := range []bool{false, true} {
		t.Run(map[bool]string{false: "conflicts only", true: "after a write that failed"}[failedFirst], func(t *testing.T) {
			fastRecordWrites(t)
			cw := cachedirConflictWait
			t.Cleanup(func() { cachedirConflictWait = cw })
			cachedirConflictWait = 0
			a, cs, c, pod, key, id := captureAt(t)
			storm, writes := true, 0
			cs.PrependReactor("*", "configmaps", recordWrites(key, func(*corev1.ConfigMap) (bool, runtime.Object, error) {
				if !storm {
					return false, nil, nil
				}
				if writes++; failedFirst && writes == 1 {
					return true, nil, errLost
				}
				return true, nil, apierrors.NewConflict(configMapsGVR.GroupResource(), cachedirRecordName(key), errors.New("another rank wrote"))
			}))
			again, err := c.captureFallbackRank(context.Background(), pod)
			if !again || !cachedirClaimAgain(err) {
				t.Fatalf("claim in a storm: again=%v err=%v, want asked again", again, err)
			}
			storm = false
			if again, err := c.captureFallbackRank(context.Background(), pod); again || err != nil {
				t.Fatalf("asked again: again=%v err=%v", again, err)
			}
			assertCaptured(t, a, key, id)
		})
	}
}

// The review of 9c982e5be (P2-3). The claim's write is committed, and the
// answer the agent gets is a conflict: the API server answered the
// commit 500 ServerTimeout with Retry-After, client-go sent the same PUT
// again, and that retry met the first one's commit. The claim is known by
// its token in the record: it is this pod's, and the capture runs to the
// end. Also a commit answered 500 to the agent itself, and a claim's
// create answered AlreadyExists after its commit.
func TestCachedirCommittedClaimAnsweredWithAnErrorIsOurs(t *testing.T) {
	for name, answer := range map[string]func(key string) error{
		"409 after the commit (client-go's retry)": func(key string) error {
			return apierrors.NewConflict(configMapsGVR.GroupResource(), cachedirRecordName(key), errors.New("the object has been modified"))
		},
		"500 after the commit": func(string) error {
			return apierrors.NewServerTimeout(configMapsGVR.GroupResource(), "update", 2)
		},
	} {
		for _, create := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/create=%v", name, create), func(t *testing.T) {
				fastRecordWrites(t)
				a, cs, c, pod, key, id := captureAt(t)
				if !create {
					// A stale claim of another node: the claim takes it over.
					stale := record(cachedirRecordName(key), map[string]string{"rank.1": cachedirCapturing, "node.1": "n1",
						"startedAt.1": time.Now().Add(-2 * cachedirCaptureStale).UTC().Format(time.RFC3339)})
					if err := cs.Tracker().Create(configMapsGVR, &stale, a.criuFailedNamespace()); err != nil {
						t.Fatal(err)
					}
				}
				casConfigMaps(cs)
				first := true
				cs.PrependReactor("*", "configmaps", recordWrites(key, func(cm *corev1.ConfigMap) (bool, runtime.Object, error) {
					if !first || cm.Data["rank.1"] != cachedirCapturing {
						return false, nil, nil
					}
					first = false
					// Committed, as casConfigMaps would, then answered with an error.
					var err error
					if create {
						err = cs.Tracker().Create(configMapsGVR, cm.DeepCopy(), a.criuFailedNamespace())
					} else {
						err = cs.Tracker().Update(configMapsGVR, cm.DeepCopy(), a.criuFailedNamespace())
					}
					if err != nil {
						t.Fatalf("commit: %v", err)
					}
					e := answer(key)
					if create && apierrors.IsConflict(e) {
						e = apierrors.NewAlreadyExists(configMapsGVR.GroupResource(), cachedirRecordName(key))
					}
					return true, nil, e
				}))
				again, err := c.captureFallbackRank(context.Background(), pod)
				if again || err != nil || first {
					t.Fatalf("capture: again=%v err=%v (committed %v)", again, err, !first)
				}
				assertCaptured(t, a, key, id)
			})
		}
	}
}

// recordWrites runs f on every create and update of key's rank record.
func recordWrites(key string, f func(*corev1.ConfigMap) (bool, runtime.Object, error)) k8stesting.ReactionFunc {
	return func(act k8stesting.Action) (bool, runtime.Object, error) {
		if v := act.GetVerb(); v != "create" && v != "update" {
			return false, nil, nil
		}
		o, ok := act.(interface{ GetObject() runtime.Object })
		if !ok {
			return false, nil, nil
		}
		cm, ok := o.GetObject().(*corev1.ConfigMap)
		if !ok || cm.Name != cachedirRecordName(key) {
			return false, nil, nil
		}
		return f(cm)
	}
}

// assertCaptured: rank 1 of key is recorded complete by this node, with a
// generation, and marked ready here.
func assertCaptured(t *testing.T, a *Agent, key, id string) {
	t.Helper()
	rec := getRecord(t, a, cachedirRecordName(key))
	if rec["rank.1"] != cachedirComplete || rec["node.1"] != a.config.NodeName || rec["gen.1"] == "" || markedGen(t, a, id) != rec["gen.1"] {
		t.Errorf("the rank is not captured here: record %v, marked %.12q", rec, markedGen(t, a, id))
	}
}
