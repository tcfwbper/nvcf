// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
)

// Every path that ends a session cold and deletes its pods removes the
// pods' registrations first, while the session is cold: a delete that
// fails leaves a pod, and a registration left with it would keep traffic
// routed to a cohort that is no longer a restore. The next driver that
// reads the session cold removes them again before it retries the
// deletes. External review pass 22, P1-3.
func TestColdCohortIsUnregisteredBeforeItsDeletes(t *testing.T) {
	const ns = "sr-new"
	ctx := context.Background()
	check := func(t *testing.T, b *sessionBed, eng *fakeRestorer, events []string, at string, want int) {
		t.Helper()
		if s := seenSession(t, b, ns); s.State != SessionCold {
			t.Fatalf("session %s, want cold", s.State)
		}
		if len(eng.unregistered) != want || len(events) == 0 || events[0] != "unregister" || at != SessionCold {
			t.Fatalf("unregistered %v, events %v, session at the removal %q; want %d pods unregistered first, the session cold", eng.unregistered, events, at, want)
		}
		if slices.Index(events, "delete") < 1 {
			t.Fatalf("events %v: no delete after the removal", events)
		}
	}
	t.Run("expired after every completion write failed", func(t *testing.T) {
		b, d, eng, pods := driverBed(t)
		admitAll(t, b, ns, pods)
		eng.completeErr = apierrors.NewServiceUnavailable("completion write failed")
		for i := 0; i < 5; i++ {
			if out, _, err := d.Drive(ctx, ns, b.rec); err == nil || out != "" {
				t.Fatalf("completion write %d: %s %v; want it left restored", i, out, err)
			}
		}
		if s := seenSession(t, b, ns); s.State != SessionRestored || !s.CompletedAt.IsZero() {
			t.Fatalf("session %s completed %v", s.State, s.CompletedAt)
		}
		b.advance(b.s.Config.RestoreWait + time.Minute)
		var events []string
		eng.events = &events
		at := ""
		eng.onUnregister = func() { at = seenSession(t, b, ns).State }
		eng.deleteErr = errors.New("the API server refused")
		out, detail, err := d.Drive(ctx, ns, b.rec)
		if err != nil || out != OutcomeCold {
			t.Fatalf("%s %q %v", out, detail, err)
		}
		check(t, b, eng, events, at, len(*pods))

		// The next driver reads it cold with every pod still live.
		events, eng.unregistered = nil, nil
		out, detail, err = d.Drive(ctx, ns, b.rec)
		if err != nil || out != OutcomeCold {
			t.Fatalf("next driver: %s %q %v", out, detail, err)
		}
		check(t, b, eng, events, at, len(*pods))
	})
	t.Run("the restore failed", func(t *testing.T) {
		b, d, eng, pods := driverBed(t)
		admitAll(t, b, ns, pods)
		var events []string
		eng.events = &events
		at := ""
		eng.onUnregister = func() { at = seenSession(t, b, ns).State }
		eng.err = errors.New("the restore died halfway")
		eng.deleteErr = errors.New("the API server refused")
		out, detail, err := d.Drive(ctx, ns, b.rec)
		if err != nil || out != OutcomeCold {
			t.Fatalf("%s %q %v", out, detail, err)
		}
		check(t, b, eng, events, at, len(*pods))
	})
	t.Run("a newer session took the namespace before the removal", func(t *testing.T) {
		b, d, eng, pods := driverBed(t)
		admitAll(t, b, ns, pods)
		eng.err = errors.New("the restore died halfway")
		eng.onUnregister = func() {
			if err := b.s.Reset(ctx, ns, b.rec.Key, "claim-newer"); err != nil {
				t.Errorf("reset: %v", err)
			}
		}
		out, detail, err := d.Drive(ctx, ns, b.rec)
		if err != nil || out != OutcomeCold {
			t.Fatalf("%s %q %v", out, detail, err)
		}
		if _, deletes := eng.counts(); len(eng.unregistered) != 0 || deletes != 0 {
			t.Fatalf("unregistered %v, %d deletes; want nothing removed once a newer session has the namespace", eng.unregistered, deletes)
		}
	})
}
