// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"maps"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// End to end over a fake cluster, the same code path for every shape:
// capture the namespace, delete its members, admit the controllers'
// replacements through the restore session, restore them as one group;
// then a later deploy of the function in a new namespace restores from
// the verified capture.

// redeploy admits the pods a controller creates for shape sh in ns
// (deploy salt) against rec, and returns the placeholders it made.
func redeploy(t *testing.T, s *Sessions, sh shape, ns, salt string, rec Record) []corev1.Pod {
	t.Helper()
	// The deploy's controllers exist, with as many pods as it creates:
	// the restore reads their /scale again.
	if fs, ok := s.Scale.(*fakeScale); ok {
		fs.mu.Lock()
		n := map[string]int32{}
		for _, p := range sh.pods(ns, salt) {
			if ref := metav1.GetControllerOf(&p); ref != nil {
				n[ref.Name]++
			}
		}
		maps.Copy(fs.replicas, n)
		fs.mu.Unlock()
	}
	var live []corev1.Pod
	for i, p := range sh.pods(ns, salt) {
		sub := submitted(p, ns)
		a, err := s.Admit(context.Background(), sub, rec, live)
		if err != nil || !a.Restore {
			t.Fatalf("admit member %d (%s): %+v %v", i, p.Name, a, err)
		}
		live = append(live, admittedIn(sub, rec.Key, a, p.Name))
	}
	return live
}

func driveRestore(t *testing.T, s *Sessions, ns string, rec Record, pods []corev1.Pod) (*fakeRestorer, string) {
	t.Helper()
	eng := &fakeRestorer{}
	d := &RestoreDriver{Sessions: s, Engine: eng, Poll: time.Millisecond,
		Pods: func(context.Context, string) ([]corev1.Pod, error) { return pods, nil }}
	out, detail, err := d.Drive(context.Background(), ns, rec)
	if err != nil {
		t.Fatal(err)
	}
	if out != OutcomeRestored {
		t.Fatalf("restore %s: %s", out, detail)
	}
	return eng, out
}

func TestEndToEndCaptureDeleteRestore(t *testing.T) {
	for _, sh := range shapes[:3] { // StatefulSet, Grove, Deployment
		t.Run(sh.name, func(t *testing.T) {
			ctx := context.Background()
			b := newCaptureBed(t, sh, "sr-a")
			res := b.cap.Attempt(ctx, "sr-a")
			if res.Outcome != CaptureCaptured {
				t.Fatalf("capture %+v", res)
			}
			if len(b.eng.pods) != 0 {
				t.Fatalf("members not deleted: %d left", len(b.eng.pods))
			}
			rec := b.eng.records[res.Key]
			if ok, why := rec.Restorable("sr-a"); !ok {
				t.Fatalf("own namespace may not restore: %s", why)
			}
			// The controllers replace the deleted members in place.
			pods := redeploy(t, b.sessions, sh, "sr-a", "1", rec)
			eng, _ := driveRestore(t, b.sessions, "sr-a", rec, pods)
			if len(eng.restored) != 1 || len(eng.restored[0]) != sh.members || len(eng.deleted) != 0 {
				t.Fatalf("restored %v deleted %v", eng.restored, eng.deleted)
			}
			// Each placeholder holds its own slot.
			slots := map[string]bool{}
			for _, p := range pods {
				slots[p.Annotations[SlotAnnotation]] = true
			}
			if len(slots) != sh.members || slots[""] {
				t.Fatalf("slots %v", slots)
			}
			if ok, _ := rec.Restorable("sr-b"); ok {
				t.Fatal("a capture being verified restored into another namespace")
			}
			// Verified, a later deploy in a new namespace (new random
			// names and template hashes) restores from it too.
			rec.State, rec.SourceNamespace = StateComplete, ""
			pods = redeploy(t, b.sessions, sh, "sr-b", "2", rec)
			if eng, _ = driveRestore(t, b.sessions, "sr-b", rec, pods); len(eng.restored) != 1 || len(eng.restored[0]) != sh.members {
				t.Fatalf("new namespace restored %v", eng.restored)
			}
		})
	}
}

// A controller whose /scale no longer matches the capture ends the
// restore session cold, once: every later member starts cold too, and
// nothing restores.
func TestEndToEndScaleMismatchGoesColdOnce(t *testing.T) {
	ctx := context.Background()
	b := newCaptureBed(t, shapes[0], "sr-a")
	res := b.cap.Attempt(ctx, "sr-a")
	if res.Outcome != CaptureCaptured {
		t.Fatalf("capture %+v", res)
	}
	rec := b.eng.records[res.Key]
	b.scale.replicas["worker"] = 3 // scaled up after the capture
	var reasons []string
	for _, p := range shapes[0].pods("sr-a", "1") {
		a, err := b.sessions.Admit(ctx, submitted(p, "sr-a"), rec, nil)
		if err != nil || a.Restore {
			t.Fatalf("admitted %+v %v", a, err)
		}
		reasons = append(reasons, a.Reason)
	}
	s, _ := b.sessions.Get(ctx, "sr-a")
	if s.State != SessionCold || !strings.Contains(s.Reason, "3") {
		t.Fatalf("session %+v", s)
	}
	// Decided once: later members are told the stored decision.
	for _, r := range reasons[1:] {
		if !strings.Contains(r, "restore session is cold") {
			t.Fatalf("reasons %q", reasons)
		}
	}
	d := &RestoreDriver{Sessions: b.sessions, Engine: &fakeRestorer{}, Poll: time.Millisecond,
		Pods: func(context.Context, string) ([]corev1.Pod, error) { return nil, nil }}
	if out, _, _ := d.Drive(ctx, "sr-a", rec); out != OutcomeCold {
		t.Fatalf("drive %s", out)
	}
}

// The negative cases of the capture, end to end: nothing is stopped,
// nothing restores, and the edge serves again.
func TestEndToEndCaptureAborts(t *testing.T) {
	for _, tc := range []struct {
		name   string
		set    func(b *captureBed)
		reason string
	}{
		{"no controller", func(b *captureBed) { b.eng.pods[2].OwnerReferences = nil }, ReasonNoController},
		{"edge inbound traffic", func(b *captureBed) {
			b.eng.inbound[b.eng.pods[0].Name] = [][]Conn{nil, {{Local: "10.0.0.2:8000", Remote: "10.9.9.9:5555", Inbound: true, BytesReceived: 10}}}
		}, ReasonEdgeNotHeld},
		{"member restart mid-attempt", func(b *captureBed) {
			b.eng.onRead = func(n int, pods []corev1.Pod) {
				if n >= 2 {
					pods[0].Status.ContainerStatuses[0].RestartCount = 2
				}
			}
		}, ReasonMemberChanged},
		{"ordered start", func(b *captureBed) {
			b.cap.Scale = dynScale(ctrlObj("apps/v1", "StatefulSet", "worker", 2, nil), ctrlObj("apps/v1", "StatefulSet", "etcd", 1, nil))
		}, ReasonOrderedStart},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := newCaptureBed(t, shapes[0], "sr-a")
			tc.set(b)
			res := b.cap.Attempt(context.Background(), "sr-a")
			if res.Outcome != CaptureRefused || res.Refusal.Reason != tc.reason {
				t.Fatalf("%+v", res)
			}
			if len(b.eng.checkpoints) != 0 || len(b.eng.deleted) != 0 || len(b.eng.released) != 1 || len(b.eng.resets) != 0 {
				t.Fatalf("checkpoints %v deleted %v released %v resets %v", b.eng.checkpoints, b.eng.deleted, b.eng.released, b.eng.resets)
			}
			if s, _ := b.sessions.Get(context.Background(), "sr-a"); s != nil {
				t.Fatalf("a session after an abort: %+v", s)
			}
		})
	}
}
