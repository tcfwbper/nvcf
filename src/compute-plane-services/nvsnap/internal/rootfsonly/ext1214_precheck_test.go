// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package rootfsonly

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
)

// External review of 6cc251d25 (P1): the watcher's capture runs its
// Precheck before anything is captured. A refusal captures nothing and
// holds for the pod: over 50 events of a pod refused, nothing is captured
// and the pod is judged once. A judgement to make again (again) captures
// nothing now and is asked on each later event, one judgement per event.
func TestWatcher_PrecheckRefusalCapturesNothing(t *testing.T) {
	for _, again := range []bool{false, true} {
		t.Run(map[bool]string{false: "refused", true: "asked again"}[again], func(t *testing.T) {
			env := newWatcherEnv(t)
			env.addProc(t, env.upperdirMountinfo())
			env.addUpperdirContent(t)
			count := &countingBackend{Backend: env.backend}
			capturer := env.capturer()
			capturer.Backend = count
			w := env.watcher()
			w.Capturer = capturer
			w.sem = make(chan struct{}, w.concurrency())
			w.WarmupDelay = 0
			var asked int32
			w.Precheck = func(context.Context, *corev1.Pod) (bool, error) {
				atomic.AddInt32(&asked, 1)
				return again, errors.New("the pod points env into the cachedir")
			}
			done := make(chan bool, 1)
			w.captureDone = func(_ types.UID, committed bool) { done <- committed }
			pod := fakePod(types.UID(env.podUID), "p", map[string]string{DefaultCaptureLabel: "true"}, true)
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()
			events := 0
			for range 50 {
				w.HandlePodEvent(ctx, pod)
				select {
				case committed := <-done:
					events++
					if committed {
						t.Fatal("a refused pod was captured")
					}
				case <-time.After(50 * time.Millisecond): // not scheduled: the pod is held
				}
			}
			want := int32(1)
			if again {
				want = 50
			}
			if p := atomic.LoadInt32(&count.put); p != 0 {
				t.Errorf("%d captures written, want 0", p)
			}
			if n := atomic.LoadInt32(&asked); n != want {
				t.Errorf("judged %d times over 50 events (%d ran), want %d", n, events, want)
			}
		})
	}
}
