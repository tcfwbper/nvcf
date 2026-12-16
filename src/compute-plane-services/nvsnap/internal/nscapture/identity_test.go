// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
)

// identityShape is the StatefulSet shape whose members carry their
// admission identity, as the webhook stamps it.
var identityShape = shape{name: "StatefulSet+identity", members: 3, pods: func(ns, salt string) []corev1.Pod {
	pods := shapes[0].pods(ns, salt)
	for i := range pods {
		pods[i].Annotations["nvsnap.io/admitted-config"] = "cache://" + pods[i].Labels["app"]
		pods[i].Annotations["nvsnap.io/process-config"] = "v1 main/args=1"
	}
	return pods
}}

// The capture records each member's admission identity; the verify
// restore of placeholders that carry it restores. One that lacks it (the
// admission gave it none), or carries another value, ends the session
// cold: the drift is never restored, so never verified.
func TestVerifyRestoreRefusesAPlaceholderWithoutItsAdmissionIdentity(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(p *corev1.Pod)
		want   string
	}{
		{"identity kept", func(*corev1.Pod) {}, OutcomeRestored},
		{"admitted-config missing", func(p *corev1.Pod) { delete(p.Annotations, "nvsnap.io/admitted-config") }, OutcomeCold},
		{"process-config differs", func(p *corev1.Pod) { p.Annotations["nvsnap.io/process-config"] = "v1 main/args=2" }, OutcomeCold},
		// Its value folds in the tenant, which admission reads from the
		// API; a failed read takes the namespace. Presence is what is
		// required of it.
		{"admitted-config differs", func(p *corev1.Pod) { p.Annotations["nvsnap.io/admitted-config"] = "cache://other" }, OutcomeRestored},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			b := newCaptureBed(t, identityShape, "sr-a")
			res := b.cap.Attempt(ctx, "sr-a")
			if res.Outcome != CaptureCaptured {
				t.Fatalf("capture %+v", res)
			}
			rec := b.eng.records[res.Key]
			if len(rec.Identity) != 3 || rec.Identity[0]["nvsnap.io/admitted-config"] == "" || rec.Identity[0]["nvsnap.io/process-config"] == "" {
				t.Fatalf("identity not recorded: %v", rec.Identity)
			}
			d := map[string]string{}
			rec.Encode(d)
			back, _, err := DecodeRecord(rec.Key, d)
			if err != nil || len(back.Identity) != 3 || back.Identity[2]["nvsnap.io/admitted-config"] != rec.Identity[2]["nvsnap.io/admitted-config"] {
				t.Fatalf("identity does not round-trip: %v %v", back.Identity, err)
			}
			pods := redeploy(t, b.sessions, identityShape, "sr-a", "1", rec)
			// The admission stamps each placeholder's identity, as it did
			// the captured member's (webhook admissionIdentityPatches).
			for i, src := range identityShape.pods("sr-a", "1") {
				for _, k := range DefaultIdentityAnnotations {
					pods[i].Annotations[k] = src.Annotations[k]
				}
			}
			tc.change(&pods[0])
			eng := &fakeRestorer{}
			drv := &RestoreDriver{Sessions: b.sessions, Engine: eng, Poll: time.Millisecond,
				Pods: func(context.Context, string) ([]corev1.Pod, error) { return pods, nil }}
			out, detail, err := drv.Drive(ctx, "sr-a", rec)
			if err != nil || out != tc.want {
				t.Fatalf("drive %s (%s) %v, want %s", out, detail, err, tc.want)
			}
			if tc.want == OutcomeCold && (len(eng.restored) != 0 || !strings.Contains(detail, "admission identity drift")) {
				t.Fatalf("restored %v detail %q", eng.restored, detail)
			}
		})
	}
}

// In another namespace a value may differ (it may hold the namespace);
// a missing annotation is drift there too.
func TestIdentityDriftOutsideTheVerify(t *testing.T) {
	rec := Record{State: StateComplete, Identity: []map[string]string{{"nvsnap.io/admitted-config": "cache://a"}}}
	p := &corev1.Pod{}
	p.Name, p.Annotations = "w-0", map[string]string{"nvsnap.io/admitted-config": "cache://b"}
	if why := IdentityDrift(rec, "sr-b", DefaultIdentityValues, []*corev1.Pod{p}); why != "" {
		t.Fatalf("a differing value outside the verify: %s", why)
	}
	delete(p.Annotations, "nvsnap.io/admitted-config")
	if why := IdentityDrift(rec, "sr-b", DefaultIdentityValues, []*corev1.Pod{p}); !strings.Contains(why, "lacks nvsnap.io/admitted-config") {
		t.Fatalf("a missing annotation: %q", why)
	}
}
