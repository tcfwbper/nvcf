// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"testing"
)

// A driver given the session as read before its record (Session) stops
// on its first look when the session was opened again since.
func TestDriveStopsOnASessionOpenedAgainBeforeItsFirstLook(t *testing.T) {
	b, d, eng, pods := driverBed(t)
	admitAll(t, b, "sr-new", pods)
	d.Session = seenSession(t, b, "sr-new")
	if err := b.s.Reset(context.Background(), "sr-new", b.rec.Key, "claim-newer"); err != nil {
		t.Fatal(err)
	}
	out, detail, err := d.Drive(context.Background(), "sr-new", b.rec)
	if restores, _ := eng.counts(); err != nil || out != OutcomeElsewhere || restores != 0 {
		t.Fatalf("%s %q %v; %d restores", out, detail, err, restores)
	}
}
