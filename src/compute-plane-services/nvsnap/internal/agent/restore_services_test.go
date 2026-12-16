// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"reflect"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

func clusterIPService(ns, name, ip string) corev1.Service {
	return corev1.Service{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: name}, Spec: corev1.ServiceSpec{ClusterIP: ip}}
}

// Restored into another namespace, each captured ClusterIP Service maps
// to the same-named Service of the new namespace (a captured Service the
// new namespace lacks refuses the restore). No /etc/hosts line is written
// for a ClusterIP Service's name: it goes to cluster DNS (known limit,
// TestNSRestoreElsewhereWritesNoHostsLineForAClusterIPServiceName).
func TestCrossNamespaceServicesFollowTheNewNamespace(t *testing.T) {
	captured := []string{"backend=10.96.0.10", "frontend=10.96.0.11"}
	target := []corev1.Service{clusterIPService("sr-b", "backend", "10.96.1.10"), clusterIPService("sr-b", "frontend", "10.96.1.11"),
		{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-b", Name: "workers"}, Spec: corev1.ServiceSpec{ClusterIP: corev1.ClusterIPNone}}}
	moves, names, err := crossNamespaceServices("sr-a", "sr-b", captured, target, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if moves != "10.96.0.10=10.96.1.10,10.96.0.11=10.96.1.11" {
		t.Errorf("address moves %q: the captured cluster addresses do not lead to the new namespace's", moves)
	}
	if len(names) != 0 {
		t.Errorf("names %+v: a ClusterIP Service's name is pinned in /etc/hosts", names)
	}

	// A captured Service the new namespace lacks: its name would resolve to
	// the captured instance. The restore is refused, named.
	if _, _, err := crossNamespaceServices("sr-a", "sr-b", append(captured, "router=10.96.0.12"), target, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "router") {
		t.Errorf("a captured Service missing in the new namespace: %v, want a refusal naming it", err)
	}
	// Into the captured namespace: nothing moves.
	if moves, names, err := crossNamespaceServices("sr-a", "sr-a", captured, target, nil, nil, nil); moves != "" || names != nil || err != nil {
		t.Errorf("same namespace: %q %v %v", moves, names, err)
	}

	// The captured namespace is gone and its addresses were given out
	// again: the new namespace's backend and frontend got each other's
	// captured cluster addresses, so a captured address now serves the
	// other Service. The restore is refused, naming the address, before
	// anything is restored (crossNamespaceServices runs first,
	// ns_capture.go).
	swapped := []corev1.Service{clusterIPService("sr-b", "backend", "10.96.0.11"), clusterIPService("sr-b", "frontend", "10.96.0.10")}
	if _, _, err := crossNamespaceServices("sr-a", "sr-b", captured, swapped, nil, nil, nil); err == nil ||
		!strings.Contains(err.Error(), "10.96.0.1") || !strings.Contains(err.Error(), "refused") {
		t.Errorf("swapped addresses: %v, want a refusal naming the address", err)
	}
}

// A dual-stack Service's process may hold either address. Both captured
// addresses move to the counterpart's of their family; a counterpart
// without one of them refuses the restore, naming the family, since the
// captured address would still reach the captured instance.
func TestCrossNamespaceServicesMoveEveryAddressFamily(t *testing.T) {
	dual := func(ns string, ips ...string) corev1.Service {
		return corev1.Service{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: "backend"}, Spec: corev1.ServiceSpec{ClusterIP: ips[0], ClusterIPs: ips}}
	}
	captured := []string{"backend=10.96.0.10/fd00::10"}
	moves, names, err := crossNamespaceServices("sr-a", "sr-b", captured, []corev1.Service{dual("sr-b", "fd00::20", "10.96.1.10")}, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if moves != "10.96.0.10=10.96.1.10,fd00::10=fd00::20" {
		t.Errorf("moves %q: the IPv6 address is not moved to the counterpart's", moves)
	}
	if len(names) != 0 {
		t.Errorf("names %+v: a ClusterIP Service's name is pinned in /etc/hosts", names)
	}
	if _, _, err := crossNamespaceServices("sr-a", "sr-b", captured, []corev1.Service{dual("sr-b", "10.96.1.10")}, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "IPv6") {
		t.Errorf("a single-stack counterpart of a dual-stack Service: %v, want a refusal naming IPv6", err)
	}
}

// A headless Service's own name (workers.sr-a.svc) resolves to its
// endpoints. Restored elsewhere it follows the restore's own pods the
// same-named headless Service selects there (as v1's names follow pods),
// never an address the cluster can hand to another pod: a counterpart that
// selects a pod the restore does not restore, has no selector, lists an
// endpoint that is no pod of the restore, or selects none of them refuses
// the restore, naming why.
func TestCrossNamespaceServicesPointAHeadlessNameAtTheRestoresOwnPods(t *testing.T) {
	sel := map[string]string{"app": "workers"}
	headless := corev1.Service{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-b", Name: "workers"}, Spec: corev1.ServiceSpec{ClusterIP: corev1.ClusterIPNone, Selector: sel}}
	pod := func(name, ip string, l map[string]string) corev1.Pod {
		return corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-b", Name: name, Labels: l}, Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: ip}}
	}
	yes := true
	gone := pod("w-old", "10.1.0.9", sel)
	now := metav1.Now()
	gone.DeletionTimestamp = &now
	pods := []corev1.Pod{pod("ph-w0", "10.1.0.7", sel), pod("ph-w1", "10.1.0.6", sel), pod("ph-fe", "10.1.0.4", nil), gone}
	own := map[string]bool{"ph-w0": true, "ph-w1": true, "ph-fe": true}
	slices := []discoveryv1.EndpointSlice{{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-b", Name: "workers-x", Labels: map[string]string{discoveryv1.LabelServiceName: "workers"}},
		Endpoints: []discoveryv1.Endpoint{{Addresses: []string{"10.1.0.6"}}, {Addresses: []string{"10.1.0.9"}, Conditions: discoveryv1.EndpointConditions{Terminating: &yes}}}}}
	moves, names, err := crossNamespaceServices("sr-a", "sr-b", []string{"workers=None"}, []corev1.Service{headless}, slices, pods, own)
	if err != nil {
		t.Fatal(err)
	}
	if moves != "" || len(names) != 1 || names[0].Base != "workers.sr-a" || !reflect.DeepEqual(names[0].IPs, []string{"10.1.0.6", "10.1.0.7"}) {
		t.Fatalf("moves %q names %+v: workers.sr-a.svc does not follow the restore's own pods", moves, names)
	}
	refused := func(what string, svc corev1.Service, sl []discoveryv1.EndpointSlice, ps []corev1.Pod, want string) {
		t.Helper()
		if _, _, err := crossNamespaceServices("sr-a", "sr-b", []string{"workers=None"}, []corev1.Service{svc}, sl, ps, own); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v, want a refusal containing %q", what, err, want)
		}
	}
	refused("a selected pod the restore does not restore", headless, slices, append(pods, pod("backend-1", "10.2.0.1", sel)), "backend-1")
	refused("an endpoint that is no pod of the restore", headless, append(slices, discoveryv1.EndpointSlice{
		ObjectMeta: metav1.ObjectMeta{Namespace: "sr-b", Name: "workers-y", Labels: map[string]string{discoveryv1.LabelServiceName: "workers"}},
		Endpoints:  []discoveryv1.Endpoint{{Addresses: []string{"10.2.0.5"}}}}), pods, "10.2.0.5")
	noSel := headless
	noSel.Spec.Selector = nil
	refused("no selector", noSel, slices, pods, "no selector")
	refused("no pod of the restore selected", headless, nil, pods[2:], "selects a pod of the restore")
	refused("a counterpart with a cluster address", clusterIPService("sr-b", "workers", "10.96.1.5"), slices, pods, "headless")
}

// The cluster domain is the one kubelet's lines carry in the captured
// names. When none says, it is never guessed: the Service's name under the
// domain is left to the restoring agent (InClusterDomain).
func TestRestoreClusterDomain(t *testing.T) {
	if d := restoreClusterDomain([][]string{nil, {"ldr-0.dsv-0.sr-a.svc.example.org", "ldr-0"}}); d != "example.org" {
		t.Errorf("domain %q", d)
	}
	if d := restoreClusterDomain([][]string{{"fe-0"}}); d != "" {
		t.Errorf("a domain %q read from names that carry none", d)
	}
	got := serviceHostAliases([]serviceName{{IPs: []string{"10.96.1.10"}, Base: "backend.sr-a"}}, "")
	if len(got) != 1 || !reflect.DeepEqual(got[0].Names, []string{"backend.sr-a", "backend.sr-a.svc"}) || !reflect.DeepEqual(got[0].InClusterDomain, []string{"backend.sr-a.svc"}) {
		t.Errorf("aliases %+v: the name under an unknown domain is not left to the restoring agent", got)
	}
}

// An ExternalName Service's name (ext.sr-a.svc) resolves only through the
// captured namespace's DNS record, which goes with that namespace (NVCF
// tears it down), and /etc/hosts cannot point a name at another name. A
// restore elsewhere is refused, naming it; into its own namespace nothing
// changes.
func TestCrossNamespaceServicesRefuseAnExternalNameService(t *testing.T) {
	ext := corev1.Service{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-b", Name: "ext"}, Spec: corev1.ServiceSpec{Type: corev1.ServiceTypeExternalName, ExternalName: "example.org"}}
	if _, _, err := crossNamespaceServices("sr-a", "sr-b", []string{"ext=ExternalName"}, []corev1.Service{ext}, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "Service ext of the captured namespace sr-a is an ExternalName Service") || !strings.Contains(err.Error(), "DNS record") {
		t.Errorf("an ExternalName Service: %v, want a refusal naming it", err)
	}
	if moves, names, err := crossNamespaceServices("sr-a", "sr-a", []string{"ext=ExternalName"}, nil, nil, nil, nil); moves != "" || names != nil || err != nil {
		t.Errorf("same namespace: %q %v %v", moves, names, err)
	}
}

// A dual-stack headless Service lists each selected pod's address of
// every family (one EndpointSlice per family). The pod's secondary
// address is its own, not a pod outside the restore: the name follows
// the pod in both families. A single-stack Service keeps only its family.
func TestCrossNamespaceServicesPointADualStackHeadlessNameAtBothAddresses(t *testing.T) {
	sel := map[string]string{"app": "workers"}
	headless := corev1.Service{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-b", Name: "workers"}, Spec: corev1.ServiceSpec{
		ClusterIP: corev1.ClusterIPNone, Selector: sel, IPFamilies: []corev1.IPFamily{corev1.IPv4Protocol, corev1.IPv6Protocol}}}
	pod := corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-b", Name: "ph-w0", Labels: sel}, Status: corev1.PodStatus{
		Phase: corev1.PodRunning, PodIP: "10.1.0.7", PodIPs: []corev1.PodIP{{IP: "10.1.0.7"}, {IP: "fd00::7"}}}}
	own := map[string]bool{"ph-w0": true}
	slice := func(name, ip string) discoveryv1.EndpointSlice {
		return discoveryv1.EndpointSlice{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-b", Name: name, Labels: map[string]string{discoveryv1.LabelServiceName: "workers"}},
			Endpoints: []discoveryv1.Endpoint{{Addresses: []string{ip}}}}
	}
	slices := []discoveryv1.EndpointSlice{slice("workers-v4", "10.1.0.7"), slice("workers-v6", "fd00::7")}
	_, names, err := crossNamespaceServices("sr-a", "sr-b", []string{"workers=None"}, []corev1.Service{headless}, slices, []corev1.Pod{pod}, own)
	if err != nil {
		t.Fatalf("a dual-stack headless Service of the restore's own pod is refused: %v", err)
	}
	if len(names) != 1 || !reflect.DeepEqual(names[0].IPs, []string{"10.1.0.7", "fd00::7"}) {
		t.Fatalf("names %+v, want workers.sr-a at both of the pod's addresses", names)
	}
	v4 := headless
	v4.Spec.IPFamilies = []corev1.IPFamily{corev1.IPv4Protocol}
	_, names, err = crossNamespaceServices("sr-a", "sr-b", []string{"workers=None"}, []corev1.Service{v4}, slices[:1], []corev1.Pod{pod}, own)
	if err != nil || len(names) != 1 || !reflect.DeepEqual(names[0].IPs, []string{"10.1.0.7"}) {
		t.Fatalf("single-stack: names %+v err %v, want only the IPv4 address", names, err)
	}
	if _, _, err := crossNamespaceServices("sr-a", "sr-b", []string{"workers=None"}, []corev1.Service{headless}, append(slices, slice("workers-v6b", "fd00::21")), []corev1.Pod{pod}, own); err == nil || !strings.Contains(err.Error(), "fd00::21") {
		t.Errorf("an IPv6 endpoint of no pod of the restore: %v, want a refusal naming it", err)
	}
}

// The captured namespace is gone, and the new namespace's Services A and B
// got each other's old cluster addresses. The NAT that moves A's captured
// address to its counterpart's would also catch B's new address (the same
// one), and send what is looked up as B to A's counterpart. A move whose
// old address is the new address of a restored name is refused before
// anything is restored; the restore starts cold.
func TestCrossNamespaceServicesRefuseSwappedClusterAddresses(t *testing.T) {
	captured := []string{"a=10.96.0.1", "b=10.96.0.2"}
	swapped := []corev1.Service{clusterIPService("sr-b", "a", "10.96.0.2"), clusterIPService("sr-b", "b", "10.96.0.1")}
	moves, names, err := crossNamespaceServices("sr-a", "sr-b", captured, swapped, nil, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "10.96.0.") {
		t.Fatalf("swapped addresses: moves %q names %+v err %v; want a refusal naming the address", moves, names, err)
	}
	// One Service took the other's old address, the other a fresh one.
	taken := []corev1.Service{clusterIPService("sr-b", "a", "10.96.0.2"), clusterIPService("sr-b", "b", "10.96.0.9")}
	if _, _, err := crossNamespaceServices("sr-a", "sr-b", captured, taken, nil, nil, nil); err == nil {
		t.Fatal("a's new address is b's captured one, which the NAT moves: not refused")
	}
	// A Service of the new namespace that the capture did not record holds
	// a's captured address: what is looked up as it would reach a's
	// counterpart.
	other := append([]corev1.Service{clusterIPService("sr-b", "c", "10.96.0.1")}, clusterIPService("sr-b", "a", "10.96.0.7"), clusterIPService("sr-b", "b", "10.96.0.2"))
	if _, _, err := crossNamespaceServices("sr-a", "sr-b", captured, other, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "Service c") {
		t.Fatalf("an unrecorded Service at a moved address: %v, want a refusal naming it", err)
	}
	// Distinct addresses, and an unchanged one, still restore.
	fresh := []corev1.Service{clusterIPService("sr-b", "a", "10.96.0.7"), clusterIPService("sr-b", "b", "10.96.0.2")}
	moves, _, err = crossNamespaceServices("sr-a", "sr-b", captured, fresh, nil, nil, nil)
	if err != nil || moves != "10.96.0.1=10.96.0.7" {
		t.Fatalf("fresh addresses: moves %q err %v", moves, err)
	}
}

// The NAT a restore installs catches every packet to a moved address, in
// whatever namespace the Service that holds it now is. The captured
// Service was deleted and its address given to a Service of a third
// namespace: what the restored pods send to that Service would reach the
// moved one's counterpart. The restore is refused, naming it. The
// captured Service itself, still in the captured namespace, is the one
// holder a move may leave behind.
func TestCrossNamespaceServicesRefuseAMovedAddressAnotherNamespaceHolds(t *testing.T) {
	captured := []string{"backend=10.96.0.10"}
	dest := clusterIPService("sr-b", "backend", "10.96.1.10")
	third := clusterIPService("team-c", "metrics", "10.96.0.10")
	if _, _, err := crossNamespaceServices("sr-a", "sr-b", captured, []corev1.Service{dest, third}, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "metrics") || !strings.Contains(err.Error(), "team-c") {
		t.Fatalf("a third namespace's Service at the moved address: %v, want a refusal naming it", err)
	}
	source := clusterIPService("sr-a", "backend", "10.96.0.10")
	moves, _, err := crossNamespaceServices("sr-a", "sr-b", captured, []corev1.Service{dest, source}, nil, nil, nil)
	if err != nil || moves != "10.96.0.10=10.96.1.10" {
		t.Fatalf("the captured Service still in its namespace: moves %q err %v", moves, err)
	}
	// Only the new namespace's same-named Service is the counterpart.
	if _, _, err := crossNamespaceServices("sr-a", "sr-b", captured, []corev1.Service{clusterIPService("team-c", "backend", "10.96.2.10")}, nil, nil, nil); err == nil {
		t.Fatal("another namespace's backend taken as the counterpart")
	}
}

// The captured backend and frontend were recreated in the captured
// namespace with each other's addresses. The holder left out of the check
// is a captured Service at its own recorded address only: frontend there
// now holds backend's captured address, which the move sends to the new
// namespace's backend, so the restore is refused.
func TestCrossNamespaceServicesExemptOnlyASourceServicesOwnAddress(t *testing.T) {
	captured := []string{"backend=10.96.0.10", "frontend=10.96.0.11"}
	dest := []corev1.Service{clusterIPService("sr-b", "backend", "10.96.1.10"), clusterIPService("sr-b", "frontend", "10.96.1.11")}
	swappedSource := append(dest, clusterIPService("sr-a", "backend", "10.96.0.11"), clusterIPService("sr-a", "frontend", "10.96.0.10"))
	if _, _, err := crossNamespaceServices("sr-a", "sr-b", captured, swappedSource, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "of namespace sr-a") {
		t.Fatalf("source Services that swapped addresses: %v, want a refusal naming one", err)
	}
	sameSource := append(dest, clusterIPService("sr-a", "backend", "10.96.0.10"), clusterIPService("sr-a", "frontend", "10.96.0.11"))
	if moves, _, err := crossNamespaceServices("sr-a", "sr-b", captured, sameSource, nil, nil, nil); err != nil || moves != "10.96.0.10=10.96.1.10,10.96.0.11=10.96.1.11" {
		t.Fatalf("source Services at their own addresses: moves %q err %v", moves, err)
	}
}

// Every relation a captured Service's old cluster address (VIP) can have
// to the cluster at a restore elsewhere, through the generated /etc/hosts
// lines and DNAT rules and then kube-proxy (a VIP reaches its Service's
// endpoints). The rule: the restore is refused, before any rule is
// installed, when an old VIP is held by any Service other than its own
// counterpart in the new namespace or the captured Service itself at
// that recorded address.
func TestCrossNamespaceServicesOldVIPRelations(t *testing.T) {
	captured := []string{"a=10.96.0.1", "b=10.96.0.2"}
	type svc struct{ ns, name, ip string }
	cases := []struct {
		name     string
		services []svc
		refused  string            // a refusal containing this, or "" when restored
		reach    map[string]string // restored cases: the captured Services whose VIPs are checked
	}{
		{"fresh VIPs, nothing holds the old ones",
			[]svc{{"sr-b", "a", "10.96.1.1"}, {"sr-b", "b", "10.96.1.2"}}, "",
			map[string]string{"a": "sr-b/a", "b": "sr-b/b"}},
		{"a counterpart kept its own old VIP (no move, no rule)",
			[]svc{{"sr-b", "a", "10.96.0.1"}, {"sr-b", "b", "10.96.1.2"}}, "",
			map[string]string{"a": "sr-b/a", "b": "sr-b/b"}},
		{"the captured Services still at their own VIPs in the captured namespace",
			[]svc{{"sr-b", "a", "10.96.1.1"}, {"sr-b", "b", "10.96.1.2"}, {"sr-a", "a", "10.96.0.1"}, {"sr-a", "b", "10.96.0.2"}}, "",
			map[string]string{"a": "sr-b/a", "b": "sr-b/b"}},
		{"the new namespace's Services swapped the old VIPs",
			[]svc{{"sr-b", "a", "10.96.0.2"}, {"sr-b", "b", "10.96.0.1"}}, "refused", nil},
		{"captured b, recreated in the captured namespace at a's old VIP",
			[]svc{{"sr-b", "a", "10.96.1.1"}, {"sr-b", "b", "10.96.1.2"}, {"sr-a", "b", "10.96.0.1"}}, "Service b of namespace sr-a", nil},
		{"an uncaptured Service of the new namespace at an old VIP",
			[]svc{{"sr-b", "a", "10.96.1.1"}, {"sr-b", "b", "10.96.1.2"}, {"sr-b", "c", "10.96.0.2"}}, "Service c of namespace sr-b", nil},
		{"a third namespace's Service at an old VIP",
			[]svc{{"sr-b", "a", "10.96.1.1"}, {"sr-b", "b", "10.96.1.2"}, {"team-c", "m", "10.96.0.1"}}, "Service m of namespace team-c", nil},
	}
	for _, tc := range cases {
		var target []corev1.Service
		for _, s := range tc.services {
			target = append(target, clusterIPService(s.ns, s.name, s.ip))
		}
		moves, names, err := crossNamespaceServices("sr-a", "sr-b", captured, target, nil, nil, nil)
		if tc.refused != "" {
			if err == nil || !strings.Contains(err.Error(), tc.refused) {
				t.Errorf("%s: moves %q, err %v; want a refusal containing %q", tc.name, moves, err, tc.refused)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: refused: %v", tc.name, err)
			continue
		}
		// No /etc/hosts line for a ClusterIP name: it goes to cluster DNS
		// (known limit), never to an address pinned at restore.
		if len(names) != 0 {
			t.Errorf("%s: names %+v pinned in /etc/hosts", tc.name, names)
		}
		for n := range tc.reach {
			// No rule outlives the restore on a captured VIP: a new
			// connection to it reaches whatever holds it then (CRIU moved
			// the sockets the capture had open to it).
			old := map[string]string{"a": "10.96.0.1", "b": "10.96.0.2"}[n]
			if got := natDestination(old, moves); got != old {
				t.Errorf("%s: a rule sends %s's captured VIP %s to %s", tc.name, n, old, got)
			}
		}
	}
}

// A replicated Service of the new namespace that kept its own old VIP:
// nothing moves it and no rule catches it, so a new connection goes to
// the VIP and kube-proxy spreads it over both replicas.
func TestCrossNamespaceServicesReplicatedCounterpartAtItsOwnVIPReachesBothReplicas(t *testing.T) {
	captured := []string{"backend=10.96.0.10"}
	dest := clusterIPService("sr-b", "backend", "10.96.0.10")
	moves, _, err := crossNamespaceServices("sr-a", "sr-b", captured, []corev1.Service{dest}, nil, nil, nil)
	if err != nil || moves != "" {
		t.Fatalf("moves %q err %v; want none", moves, err)
	}
	ip := natDestination("10.96.0.10", moves)                                  // a cached VIP
	endpoints := map[string][]string{"10.96.0.10": {"10.1.0.21", "10.1.0.22"}} // kube-proxy's view of the VIP
	if got := endpoints[ip]; len(got) != 2 {
		t.Fatalf("the cached VIP reaches %s, which serves %v; want the VIP and both replicas", ip, got)
	}
	if v4, v6 := instanceNATRules(moves, serviceAddresses(moves, "")...); len(v4)+len(v6) != 0 {
		t.Fatalf("a rule catches the VIP: %v %v", v4, v6)
	}
}

// natDestination is where the DNAT rules a member restore installs for
// moves (instanceNATRules, with the Service addresses exempt) send a
// connection to ip.
func natDestination(ip, moves string) string {
	v4, v6 := instanceNATRules(moves, serviceAddresses(moves, "")...)
	for _, r := range append(v4, v6...) {
		var dst, to string
		for i := 0; i+1 < len(r); i++ {
			switch r[i] {
			case "-d":
				dst = r[i+1]
			case "--to-destination":
				to = r[i+1]
			}
		}
		if d, _, _ := strings.Cut(dst, "/"); d == ip {
			return to
		}
	}
	return ip
}

// crossRestoreRequests runs a group restore of the cross bed's record rec
// into namespace b and returns the member restore requests it sent.
func crossRestoreRequests(t *testing.T, b *crossBed, rec nscapture.Record) []RestoreRequest {
	t.Helper()
	view, ph, h := b.groupBed(t, rec, "b", "10.1.0.6")
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	_ = (&nsRestoreEngine{n: n, log: quietEntry()}).Restore(ctx, view, ph)
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) != len(view.Checkpoints) {
		t.Fatalf("%d member restores for %d members", len(h.requests), len(view.Checkpoints))
	}
	return append([]RestoreRequest(nil), h.requests...)
}

// natTo is where the NAT rules member restore req installs send a new
// connection to ip.
func natTo(req RestoreRequest, ip string) string {
	v4, v6 := memberNATRules(req)
	for _, r := range append(v4, v6...) {
		var dst, to string
		for i := 0; i+1 < len(r); i++ {
			switch r[i] {
			case "-d":
				dst = r[i+1]
			case "--to-destination":
				to = r[i+1]
			}
		}
		if d, _, _ := strings.Cut(dst, "/"); d == ip {
			return to
		}
	}
	return ip
}

// A restore elsewhere while the captured Service still exists; then the
// captured Service is deleted and its VIP given to an unrelated Service.
// A new connection from a restored pod to that VIP must reach whatever
// holds it now: no rule installed at the restore may still send it to the
// restored namespace's Service.
func TestNSRestoreElsewhereLeavesNoRuleOnAVIPReassignedLater(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	rec := b.rec
	rec.Services = []string{"backend=10.96.0.10"}
	for _, s := range []*corev1.Service{
		{ObjectMeta: metav1.ObjectMeta{Namespace: "a", Name: "backend"}, Spec: corev1.ServiceSpec{ClusterIP: "10.96.0.10"}},
		{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "backend"}, Spec: corev1.ServiceSpec{ClusterIP: "10.96.1.10"}},
	} {
		if _, err := b.kc.CoreV1().Services(s.Namespace).Create(ctx, s, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	reqs := crossRestoreRequests(t, b, rec)
	// After the restore: a/backend is deleted, and 10.96.0.10 now serves
	// team-c/metrics.
	if err := b.kc.CoreV1().Services("a").Delete(ctx, "backend", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	for _, req := range reqs {
		if got := natTo(req, "10.96.0.10"); got != "10.96.0.10" {
			t.Errorf("%s: a new connection to 10.96.0.10 (now team-c/metrics) goes to %s", req.PlaceholderPodName, got)
		}
		if !strings.Contains(req.InetAddrMap, "10.96.0.10=10.96.1.10") {
			t.Errorf("%s: inet address map %q: the captured connections to backend do not move", req.PlaceholderPodName, req.InetAddrMap)
		}
	}
}

// A counterpart that kept the captured VIP, with two replicas, and a
// capture that recorded the single-backend alias (ServiceAddrs: the VIP
// led to the worker). New connections to the VIP must go to the VIP, which
// kube-proxy balances over both replicas, never to one pod.
func TestNSRestoreElsewhereKeepsAnUnchangedVIPBalancedOverItsReplicas(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	rec := b.rec
	rec.Services = []string{"backend=10.96.0.10"}
	rec.ServiceAddrs = "10.96.0.10=10.0.0.6"
	if _, err := b.kc.CoreV1().Services("b").Create(ctx, &corev1.Service{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "backend"},
		Spec: corev1.ServiceSpec{ClusterIP: "10.96.0.10"}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	replicas := map[string][]string{"10.96.0.10": {"10.1.0.6", "10.1.0.7"}} // kube-proxy's view of the VIP
	for _, req := range crossRestoreRequests(t, b, rec) {
		if got := replicas[natTo(req, "10.96.0.10")]; len(got) != 2 {
			t.Errorf("%s: a new connection to the VIP goes to %s, not the VIP and its two replicas", req.PlaceholderPodName, natTo(req, "10.96.0.10"))
		}
	}
}

// A restore elsewhere; then the destination Service is recreated (a new
// VIP) and its old VIP given to an unrelated Service. A fresh lookup of
// the captured-namespace-qualified name (backend.a.svc) from a restored
// pod must not reach the unrelated Service: no /etc/hosts line pins a
// ClusterIP Service's name to an address, which would outlive the
// Service it was read from. The name goes to cluster DNS.
//
// KNOWN LIMIT (pinned, decided on #3989): through DNS that qualified
// name, like a cached VIP, reaches the captured namespace's Service, so
// the source instance while it lives. Headless names still follow the
// restore's own pods (TestCrossNamespaceServicesPointAHeadlessNameAtTheRestoresOwnPods).
func TestNSRestoreElsewhereWritesNoHostsLineForAClusterIPServiceName(t *testing.T) {
	b := newCrossBed(t)
	ctx := context.Background()
	rec := b.rec
	rec.Services = []string{"backend=10.96.0.10"}
	for _, s := range []*corev1.Service{
		{ObjectMeta: metav1.ObjectMeta{Namespace: "a", Name: "backend"}, Spec: corev1.ServiceSpec{ClusterIP: "10.96.0.10"}},
		{ObjectMeta: metav1.ObjectMeta{Namespace: "b", Name: "backend"}, Spec: corev1.ServiceSpec{ClusterIP: "10.96.1.10"}},
	} {
		if _, err := b.kc.CoreV1().Services(s.Namespace).Create(ctx, s, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	reqs := crossRestoreRequests(t, b, rec)
	// After the restore: b/backend is recreated at 10.96.1.11, and
	// 10.96.1.10 now serves team-c/metrics.
	unrelated := "10.96.1.10"
	for _, req := range reqs {
		for _, a := range req.HostAliases {
			for _, n := range append(append([]string(nil), a.Names...), a.InClusterDomain...) {
				if strings.HasPrefix(n, "backend.a") {
					t.Errorf("%s: /etc/hosts pins %s to %s; once that VIP is reassigned, a fresh lookup reaches the unrelated Service at %s",
						req.PlaceholderPodName, n, a.IP, unrelated)
				}
			}
		}
		// The known limit, pinned: no rule catches the captured VIP, so a
		// cached one reaches a/backend, the source instance.
		if got := natTo(req, "10.96.0.10"); got != "10.96.0.10" {
			t.Errorf("%s: a rule sends the captured VIP to %s; the known limit changed, update NAMESPACE-CAPTURE-V2.md", req.PlaceholderPodName, got)
		}
	}
}
