// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"reflect"
	"strings"
	"testing"
)

func TestInstanceNATRules(t *testing.T) {
	v4, v6 := instanceNATRules("10.1.181.139=10.1.124.29, 10.1.38.3=10.1.70.240,10.1.38.3=10.1.70.240,10.1.5.5=10.1.5.5,bad=10.1.1.1,fd00::1=fd00::2,10.1.9.9=fd00::9")
	want4 := [][]string{
		{"-t", "nat", "-A", "OUTPUT", "-d", "10.1.181.139/32", "-j", "DNAT", "--to-destination", "10.1.124.29"},
		{"-t", "nat", "-A", "OUTPUT", "-d", "10.1.38.3/32", "-j", "DNAT", "--to-destination", "10.1.70.240"},
	}
	want6 := [][]string{{"-t", "nat", "-A", "OUTPUT", "-d", "fd00::1/128", "-j", "DNAT", "--to-destination", "fd00::2"}}
	if !reflect.DeepEqual(v4, want4) {
		t.Errorf("v4 = %v, want %v", v4, want4)
	}
	if !reflect.DeepEqual(v6, want6) {
		t.Errorf("v6 = %v, want %v", v6, want6)
	}
	if v4, v6 := instanceNATRules(""); v4 != nil || v6 != nil {
		t.Errorf("empty map = %v %v", v4, v6)
	}
}

// A restored pod's old address can be another member's new one (pod IPs are
// reused): here the worker had 10.1.48.132 and the new frontend got it. The
// map moves the worker's own address, so the worker gets no loopback alias
// for it; with one, its traffic to the frontend was delivered to itself.
func TestInetAddrMapMoves(t *testing.T) {
	m := "10.1.48.132=10.1.160.209,10.1.56.35=10.1.48.132,172.20.151.38=10.1.48.132,fd00::1=fd00::2"
	for ip, want := range map[string]bool{
		"10.1.48.132":  true,  // the worker's old address, now the frontend's
		"10.1.56.35":   true,  // the frontend's old address
		"10.1.160.209": false, // only a new address
		"fd00::1":      true,
		"10.9.9.9":     false,
		"":             false,
		"not-an-ip":    false,
	} {
		if got := inetAddrMapMoves(m, ip); got != want {
			t.Errorf("inetAddrMapMoves(%q) = %v, want %v", ip, got, want)
		}
	}
	if inetAddrMapMoves("", "10.1.48.132") {
		t.Error("an empty map moves nothing")
	}
}

// A Service's cluster address in the map gets no rule; the pods' moves
// keep theirs.
func TestInstanceNATRulesLeaveServiceAddressesOut(t *testing.T) {
	v4, _ := instanceNATRules("10.96.0.10=10.96.1.10,10.0.0.6=10.1.0.6", "10.96.0.10")
	if len(v4) != 1 || v4[0][5] != "10.0.0.6/32" {
		t.Fatalf("rules %v, want only the pod's", v4)
	}
}

// KNOWN LIMIT (pinned, decided on #3989): after a cross-namespace restore
// no DNAT rule leads a Service cluster address anywhere, neither a moved
// one (serviceMoves) nor a single-backend alias (ServiceAddrs). The
// restored sockets are rewritten once (the inet address map), and names
// follow the new instance; but a process that reconnects to a cached
// single-backend VIP without resolving again reaches the source instance
// while it lives. A rule would outlive its premise (the VIP may be
// reassigned); the full fix needs a watcher, after the scope freeze. The
// pod addresses keep their rules. Built as the group restore builds them.
func TestKnownLimitNoNATOnServiceAddressesAfterACrossNamespaceRestore(t *testing.T) {
	pods := "10.0.0.6=10.1.0.6,10.0.0.7=10.1.0.7"
	moves := "10.96.0.10=10.96.1.10" // the Service moved to its counterpart's address
	aliases := "10.96.0.20=10.0.0.7" // a single-backend Service of a restored pod
	addrMap := aliasAddrMap(moveAddrs(pods, moves), aliases)
	for _, vip := range []string{"10.96.0.10", "10.96.0.20"} {
		if !inetAddrMapMoves(addrMap, vip) {
			t.Fatalf("%s is not in the inet address map %q: its sockets are not rewritten", vip, addrMap)
		}
	}
	req := RestoreRequest{InetAddrMap: addrMap, ServiceAddresses: serviceAddresses(moves, aliases)}
	v4, v6 := memberNATRules(req)
	var got []string
	for _, r := range v4 {
		got = append(got, r[5])
	}
	if want := []string{"10.0.0.6/32", "10.0.0.7/32"}; len(v6) != 0 || strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("NAT rules %v (v6 %v), want only the pods' %v: a Service address must have no rule", got, v6, want)
	}
}
