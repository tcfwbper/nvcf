// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import "testing"

// External review of dcc8af711 (P2, foreign hosts rewritten): the
// namespace was substituted wherever ".<namespace>" ended a host, so a
// restore from namespace "local" turned another namespace's
// broker.shared.svc.cluster.local into broker.shared.svc.cluster.target,
// and one from namespace "42" turned 10.28.99.42 into 10.28.99.target. A
// host names a namespace only at the label right before "svc" (or as the
// last label of <name>.<namespace>, no "svc" before it), and an IP
// literal names none.
func TestSourceServiceAt_OnlyTheNamespaceLabelOfAServiceName(t *testing.T) {
	for _, tc := range []struct{ from, value, want string }{
		{"local", "tcp://broker.shared.svc.cluster.local:5555", "tcp://broker.shared.svc.cluster.local:5555"},
		{"local", "broker.shared.svc.cluster.local", "broker.shared.svc.cluster.local"},
		{"cluster", "tcp://broker.shared.svc.cluster.local:5555", "tcp://broker.shared.svc.cluster.local:5555"},
		{"42", "tcp://10.28.99.42:5555", "tcp://10.28.99.42:5555"},
		{"42", "10.28.99.42", "10.28.99.42"},
		// The DNS suffix begins after a service and a namespace.
		{"local", "svc.local", "svc.target"},
		{"local", "pod.svc.local.svc.cluster.local", "pod.svc.target.svc.cluster.local"},
		{"local", "svc.shared.svc.cluster.local", "svc.shared.svc.cluster.local"},
		{"svc", "broker.shared.svc", "broker.shared.svc"},
		{"svc", "broker.svc.svc", "broker.target.svc"},
		// The namespace label itself still moves, in every form.
		{"local", "tcp://broker.local.svc.cluster.local:5555", "tcp://broker.target.svc.cluster.local:5555"},
		{"local", "tcp://broker.local:5555", "tcp://broker.target:5555"},
		{"local", "broker.local.svc", "broker.target.svc"},
		{"42", "tcp://broker.42.svc:5555", "tcp://broker.target.svc:5555"},
	} {
		from := podIdentity{IPs: []string{"10.0.0.5"}, Hostname: "w", Namespace: tc.from}
		to := podIdentity{IPs: []string{"10.0.1.5"}, Hostname: "w", Namespace: "target"}
		got, err := moveService(tc.value, from, to)
		if err != nil || got != tc.want {
			t.Errorf("from %s: %s moved to %q (%v), want %q", tc.from, tc.value, got, err, tc.want)
		}
	}
	// Copied data is refused only for a name of the namespace.
	for _, tc := range []struct {
		from, value string
		refused     bool
	}{
		{"local", "broker.shared.svc.cluster.local", false},
		{"42", "10.28.99.42", false},
		{"local", "broker.local.svc.cluster.local", true},
		{"local", "tcp://svc.local.svc.cluster.local:5555", true},
		{"svc", "broker.shared.svc", false},
	} {
		from := podIdentity{Namespace: tc.from}
		to := podIdentity{Namespace: "target"}
		if err := checkSourceService(tc.value, "data", from, to); (err != nil) != tc.refused {
			t.Errorf("from %s: data %q refused=%v (%v), want %v", tc.from, tc.value, err != nil, err, tc.refused)
		}
	}
}
