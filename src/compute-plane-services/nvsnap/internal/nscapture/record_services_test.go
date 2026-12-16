// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// completeRecord is a complete capture of namespace sr-a that depends on
// no namespace by any rule NamespaceDependence knows: a worker that reads
// its namespace from the service-account namespace file (which every pod
// mounts) and keeps backend.sr-a.svc in memory looks like this.
func completeRecord(t *testing.T, extra map[string]string) Record {
	t.Helper()
	c := DefaultConfig()
	p, err := c.Plan("sr-a", fnLabels, shapes[2].pods("sr-a", "1"), nil)
	if err != nil {
		t.Fatal(err)
	}
	r := Record{Key: RecordKey(p.Scope, 580), State: StateComplete, Scope: p.Scope, Slots: p.Slots(),
		Checkpoints: []string{"c0", "c1", "c2", "c3"}, Nodes: []string{"n0", "n1", "n2", "n3"},
		GPU: []bool{false, false, false, true}, Controllers: p.Controllers, Namespace: "sr-a", Edge: "held"}
	d := map[string]string{}
	r.Encode(d)
	for k, v := range extra {
		d[k] = v
	}
	got, ok, err := DecodeRecord(r.Key, d)
	if !ok || err != nil {
		t.Fatal(ok, err)
	}
	return got
}

// A capture that did not record its namespace's Services cannot point
// their names at another namespace's: restored there, a worker that built
// backend.sr-a.svc from its service-account namespace file would send
// requests into the captured instance. It restores only into its own
// namespace, refused elsewhere by name, and is captured again under the
// current rule.
func TestRecordWithoutServicesRestoresOnlyIntoItsNamespace(t *testing.T) {
	r := completeRecord(t, nil)
	if ok, why := r.Restorable("sr-b"); ok || !strings.Contains(why, "Services") {
		t.Fatalf("a record without its namespace's Services restores elsewhere: %v %q", ok, why)
	}
	if ok, why := r.Restorable("sr-a"); !ok {
		t.Fatalf("its own namespace: %q", why)
	}
	d := map[string]string{}
	r.Encode(d)
	if !RecordedUnderOlderRule(d) {
		t.Fatal("a record without its namespace's Services is not captured again")
	}

	r = completeRecord(t, map[string]string{ServicesKey: "backend=10.96.0.10/fd00::10"})
	if ok, why := r.Restorable("sr-b"); !ok {
		t.Fatalf("a record with its Services: %q", why)
	}
	if len(r.Services) != 1 || r.Services[0] != "backend=10.96.0.10/fd00::10" {
		t.Fatalf("services %v", r.Services)
	}
	d = map[string]string{}
	r.Encode(d)
	if d[ServicesKey] != "backend=10.96.0.10/fd00::10" || RecordedUnderOlderRule(d) {
		t.Fatalf("encoded %q, older rule %v", d[ServicesKey], RecordedUnderOlderRule(d))
	}
	// A namespace with no Service records that it had none.
	r = completeRecord(t, map[string]string{ServicesKey: "none"})
	if ok, _ := r.Restorable("sr-b"); !ok || len(r.Services) != 0 {
		t.Fatalf("no Services: %v %v", ok, r.Services)
	}
}

// namespaceServices are Services a namespace can have beside its members':
// a dual-stack one, a headless one and an ExternalName one, none selecting
// a member (so the plan's edge is the shape's).
func namespaceServices(ns string) []corev1.Service {
	sel := map[string]string{"app": "elsewhere"}
	return []corev1.Service{
		{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "backend"}, Spec: corev1.ServiceSpec{Selector: sel,
			ClusterIP: "10.96.0.10", ClusterIPs: []string{"10.96.0.10", "fd00::10"}}},
		{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "workers"}, Spec: corev1.ServiceSpec{Selector: sel, ClusterIP: corev1.ClusterIPNone}},
		{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "ext"}, Spec: corev1.ServiceSpec{Type: corev1.ServiceTypeExternalName, ExternalName: "example.org"}},
	}
}

// A capture records every Service of its namespace a restore elsewhere
// must point at the new namespace's: each cluster address of a dual-stack
// Service, and a headless one by name. An ExternalName Service
// is recorded as name=ExternalName, and the record then restores only into
// its own namespace.
func TestCaptureRecordsEveryServiceOfItsNamespace(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.svcs = namespaceServices("sr-a")
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome != CaptureCaptured {
		t.Fatalf("%+v", res)
	}
	rec, ok := b.eng.records[res.Key]
	if !ok {
		t.Fatalf("no record %s", res.Key)
	}
	want := []string{"backend=10.96.0.10/fd00::10", "ext=ExternalName", "workers=None"}
	if !rec.ServicesRecorded || !reflect.DeepEqual(rec.Services, want) {
		t.Fatalf("recorded %v (%v), want %v", rec.Services, rec.ServicesRecorded, want)
	}
}

// A Service added during the attempt, after the read the record is made
// of, could be a name a member holds that the record would not name. The
// attempt is refused before any member is dumped and tried again.
func TestCaptureServiceAddedMidAttemptAborts(t *testing.T) {
	b := newCaptureBed(t, shapes[0], "sr-a")
	all := namespaceServices("sr-a")
	b.eng.svcsAt = func(n int) []corev1.Service {
		if n >= 2 {
			return all
		}
		return all[1:]
	}
	res := b.cap.Attempt(context.Background(), "sr-a")
	if res.Outcome == CaptureCaptured || res.Refusal == nil || res.Refusal.Reason != ReasonMemberChanged || !strings.Contains(res.Detail, "Services") {
		t.Fatalf("%+v", res)
	}
	if len(b.eng.checkpoints) != 0 {
		t.Fatalf("members dumped: %v", b.eng.checkpoints)
	}
}

// Records written before ExternalName Services were recorded carry their
// Services under "serviceRoutes" and leave an ExternalName one out: a
// name of it a process holds (ext.sr-a.svc) would still resolve through
// the captured namespace when restored elsewhere. Such a record restores
// only into its own namespace and is captured again, whatever it lists.
func TestRecordFromBeforeExternalNameServicesRestoresOnlyIntoItsNamespace(t *testing.T) {
	for _, v := range []string{"backend=10.96.0.10", "none"} {
		r := completeRecord(t, map[string]string{"serviceRoutes": v})
		if ok, why := r.Restorable("sr-b"); ok || !strings.Contains(why, "Services") {
			t.Errorf("serviceRoutes=%s: restores elsewhere (%v %q)", v, ok, why)
		}
		if ok, why := r.Restorable("sr-a"); !ok {
			t.Errorf("serviceRoutes=%s: its own namespace: %q", v, why)
		}
		d := map[string]string{}
		r.Encode(d)
		d["serviceRoutes"] = v
		if !RecordedUnderOlderRule(d) {
			t.Errorf("serviceRoutes=%s: not captured again", v)
		}
	}
	if ServicesKey == "serviceRoutes" || !strings.Contains(RecordRule, ServicesKey) {
		t.Errorf("ServicesKey %q, RecordRule %q: the rule does not name the current key", ServicesKey, RecordRule)
	}
}

// A Service added after the attempt's second read, while the members are
// still running (their references read, their dumps prepared), may be a
// name a member holds that the record does not name. The capture reads the
// Services again once the members are dumped; a change, or a read that
// fails, binds the capture to its namespace: it restores there, never
// elsewhere.
func TestCaptureServiceAddedAfterTheSecondReadBindsTheCapture(t *testing.T) {
	readFails := errors.New("the API server is unavailable")
	for _, tc := range []struct {
		name string
		at   func(n int, all []corev1.Service) []corev1.Service
		err  func(n int) error
		why  string
	}{
		{"added after the second read", func(n int, all []corev1.Service) []corev1.Service {
			if n >= 3 {
				return all
			}
			return all[1:]
		}, nil, "changed"},
		{"removed after the second read", func(n int, all []corev1.Service) []corev1.Service {
			if n >= 3 {
				return all[1:]
			}
			return all
		}, nil, "changed"},
		{"cluster address changed after the second read", func(n int, all []corev1.Service) []corev1.Service {
			if n < 3 {
				return all
			}
			moved := make([]corev1.Service, len(all))
			for i := range all {
				moved[i] = *all[i].DeepCopy()
			}
			moved[0].Spec.ClusterIP, moved[0].Spec.ClusterIPs = "10.96.0.11", []string{"10.96.0.11", "fd00::11"}
			return moved
		}, nil, "changed"},
		{"third read fails", func(_ int, all []corev1.Service) []corev1.Service { return all }, func(n int) error {
			if n == 3 {
				return readFails
			}
			return nil
		}, "could not be read"},
	} {
		b := newCaptureBed(t, shapes[0], "sr-a")
		all := namespaceServices("sr-a")
		b.eng.svcsAt = func(n int) []corev1.Service { return tc.at(n, all) }
		b.eng.readErrAt = tc.err
		res := b.cap.Attempt(context.Background(), "sr-a")
		if res.Outcome != CaptureCaptured {
			t.Fatalf("%s: %+v", tc.name, res)
		}
		rec := b.eng.records[res.Key]
		if rec.BoundNamespace != "sr-a" || !strings.Contains(rec.BoundBy, "Services") || !strings.Contains(rec.BoundBy, tc.why) {
			t.Fatalf("%s: bound %q by %q, want bound to sr-a by its Services", tc.name, rec.BoundNamespace, rec.BoundBy)
		}
		rec.State = StateComplete
		if ok, _ := rec.Restorable("sr-b"); ok {
			t.Fatalf("%s: complete, it restores elsewhere", tc.name)
		}
	}
	// Unchanged Services leave the capture free to restore elsewhere.
	b := newCaptureBed(t, shapes[0], "sr-a")
	b.eng.svcs = namespaceServices("sr-a")
	res := b.cap.Attempt(context.Background(), "sr-a")
	if rec := b.eng.records[res.Key]; res.Outcome != CaptureCaptured || rec.BoundNamespace != "" {
		t.Fatalf("unchanged Services: %+v bound %q", res, rec.BoundNamespace)
	}
}
