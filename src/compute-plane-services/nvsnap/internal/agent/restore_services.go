// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Services of the captured namespace map to the new namespace's (pod names
// and addresses: restore_hostnames.go, instance_nat.go). A restored process keeps the
// namespace it read at startup, from its env or from the service-account
// namespace file every pod mounts, and the names it built from it: a
// worker that caches backend.<namespace>.svc would, restored into another
// namespace, send its requests to the captured instance, which still runs.
// So the capture records every Service of its namespace
// (nscapture.Record.Services), and a restore into another namespace maps
// each one to the same-named Service of the new namespace. A Service with
// cluster addresses has each captured address (a dual-stack Service's
// both) moved to the counterpart's of its family in the pods' network
// namespaces, and no /etc/hosts line: its name goes to cluster DNS, so a
// captured-namespace-qualified one reaches the source instance while it
// lives (known limit, NAMESPACE-CAPTURE-V2.md). A headless Service's names
// (<service>.<captured namespace>[.svc[.<domain>]]) go into every restored
// pod's /etc/hosts. They resolve to its endpoints, addresses a rollout
// changes, and /etc/hosts holds addresses, not names: they follow the new namespace
// only as v1's names follow pods, to the restore's own pods, the ones its
// counterpart selects. A counterpart that selects any other pod (a backend
// that can roll) refuses the restore, as a captured Service the new
// namespace does not have, or has without an address its names could
// point at, does: its names would reach the captured instance, or an
// address the cluster gives another pod.

import (
	"fmt"
	"net"
	"sort"
	"strings"

	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	"k8s.io/apimachinery/pkg/labels"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// serviceName is a Service of the captured namespace, as
// <service>.<captured namespace> (Base), and the addresses its names lead
// to in the namespace restored into (IPs): a headless counterpart's
// endpoints (those returned), or its counterpart's cluster addresses
// (kept only for the swap check, never written to /etc/hosts).
type serviceName struct {
	IPs  []string
	Base string
}

// crossNamespaceServices returns, for a restore of a capture of namespace
// from into namespace to, the captured Services' cluster addresses moved
// to their counterparts' ("OLD=NEW,...", for the inet address map) and
// the headless Services' names. captured is the record's Services
// (nscapture.RecordedServices); target the cluster's Services (the
// counterparts are those of to; any namespace's may hold an address a
// move would catch), slices to's EndpointSlices, pods its pods and own the
// names of the pods this restore restores. Into from itself, nothing.
func crossNamespaceServices(from, to string, captured []string, target []corev1.Service, slices []discoveryv1.EndpointSlice, pods []corev1.Pod, own map[string]bool) (string, []serviceName, error) {
	if from == "" || from == to {
		return "", nil, nil
	}
	now := map[string]corev1.Service{}
	for _, s := range target {
		if s.Namespace == to {
			now[s.Name] = s
		}
	}
	var moves []string
	var names, clusterNames []serviceName
	for _, c := range captured {
		name, olds, ok := strings.Cut(c, "=")
		if !ok || name == "" || olds == "" {
			return "", nil, fmt.Errorf("the capture's Service %q cannot be read", c)
		}
		lost := func(what string) error {
			return fmt.Errorf("Service %s of the captured namespace %s has no counterpart %s in %s: "+
				"a name of it the restored processes hold (%s.%s.svc) would reach the captured instance", name, from, what, to, name, from)
		}
		if olds == nscapture.ExternalNameService {
			return "", nil, fmt.Errorf("Service %s of the captured namespace %s is an ExternalName Service: its name (%s.%s.svc) resolves "+
				"only through that namespace's DNS record, which goes with the namespace, and /etc/hosts cannot point a name at another name; "+
				"the capture restores only into %s", name, from, name, from, from)
		}
		nw, ok := now[name]
		if !ok {
			return "", nil, lost("")
		}
		if olds == corev1.ClusterIPNone {
			if nw.Spec.ClusterIP != corev1.ClusterIPNone {
				return "", nil, lost("that is headless")
			}
			ips, err := ownEndpoints(nw, slices, pods, own)
			if err != nil {
				return "", nil, fmt.Errorf("Service %s of the captured namespace %s is headless, and its counterpart in %s %v: "+
					"its names (%s.%s.svc) can follow only the restore's own pods; pointed at another pod's address, they would reach "+
					"whatever holds it after that pod is replaced (a rollout)", name, from, to, err, name, from)
			}
			if len(ips) == 0 {
				return "", nil, lost("that selects a pod of the restore")
			}
			names = append(names, serviceName{IPs: ips, Base: name + "." + from})
			continue
		}
		cur := nscapture.ServiceClusterIPs(nw)
		var ips []string
		for _, old := range strings.Split(olds, "/") {
			o := net.ParseIP(old)
			if o == nil {
				return "", nil, fmt.Errorf("the capture's Service %q cannot be read", c)
			}
			nwIP := ""
			for _, ip := range cur {
				if (net.ParseIP(ip).To4() == nil) == (o.To4() == nil) {
					nwIP = ip
					break
				}
			}
			if nwIP == "" {
				fam := "IPv4"
				if o.To4() == nil {
					fam = "IPv6"
				}
				return "", nil, lost("with an " + fam + " cluster address (the captured one is " + old + ")")
			}
			if old != nwIP {
				moves = append(moves, old+"="+nwIP)
			}
			ips = append(ips, nwIP)
		}
		// No /etc/hosts line for a ClusterIP Service's name: pinned to the
		// counterpart's address, it would outlive that Service (recreated,
		// its address reassigned) and send fresh lookups to whatever holds
		// the address then. The name goes to cluster DNS; a captured-
		// namespace-qualified one reaches the captured namespace's Service
		// (known limit, NAMESPACE-CAPTURE-V2.md). Kept only for the swap
		// check below.
		clusterNames = append(clusterNames, serviceName{IPs: ips, Base: name + "." + from})
	}
	// A captured address that moves while another Service holds it is
	// refused before anything is restored. The rule was made for a NAT
	// rule on the moved address; Service addresses get none now
	// (instanceNATRules), so the refusal is stricter than it must be, a
	// cold start rather than a wrong route. Its removal is a follow-up.
	if err := movesCrossTargets(moves, target, append(append([]serviceName(nil), names...), clusterNames...), captured, from, to); err != nil {
		return "", nil, err
	}
	sort.Strings(moves)
	return strings.Join(moves, ","), names, nil
}

// movesCrossTargets is an error naming the first address that moves ("OLD=NEW"
// pairs) moves away from while something else has it: a cluster address of
// a Service of target, in any namespace, or an address a restored name
// points at. A captured Service still in from at its own recorded address
// (captured) is the one holder left out: that address is the one the move
// is for. At another captured Service's address it is a holder like any.
func movesCrossTargets(moves []string, target []corev1.Service, names []serviceName, captured []string, from, to string) error {
	if len(moves) == 0 {
		return nil
	}
	recorded := map[string]bool{} // "<name>=<address>" of each captured Service
	for _, c := range captured {
		if name, olds, ok := strings.Cut(c, "="); ok {
			for _, o := range strings.Split(olds, "/") {
				if a := net.ParseIP(o); a != nil {
					recorded[name+"="+a.String()] = true
				}
			}
		}
	}
	held := map[string]string{}
	for _, s := range target {
		for _, ip := range nscapture.ServiceClusterIPs(s) {
			a := net.ParseIP(ip)
			if a == nil || s.Namespace == from && recorded[s.Name+"="+a.String()] {
				continue
			}
			held[a.String()] = "Service " + s.Name + " of namespace " + s.Namespace
		}
	}
	for _, n := range names {
		for _, ip := range n.IPs {
			if a := net.ParseIP(ip); a != nil {
				if _, ok := held[a.String()]; !ok {
					held[a.String()] = "the name " + n.Base + ".svc"
				}
			}
		}
	}
	sorted := append([]string(nil), moves...)
	sort.Strings(sorted)
	for _, m := range sorted {
		old, nw, _ := strings.Cut(m, "=")
		a := net.ParseIP(old)
		if a == nil {
			continue
		}
		if who, ok := held[a.String()]; ok {
			return fmt.Errorf("the captured address %s of namespace %s moves to %s (in %s), but %s has it: "+
				"what the restored pods send to it would reach the moved Service's counterpart; the restore elsewhere is refused", old, from, nw, to, who)
		}
	}
	return nil
}

// ownEndpoints are the addresses, sorted, of the pods of own that headless
// Service svc selects: the restore's own pods, whose addresses live as
// long as the restored processes do. svc selecting any other live pod of
// pods, having no selector, or listing in slices an endpoint that is not
// one of own's pods is an error naming it: that address changes when the
// cluster replaces the pod, and a name frozen to it would not follow.
func ownEndpoints(svc corev1.Service, slices []discoveryv1.EndpointSlice, pods []corev1.Pod, own map[string]bool) ([]string, error) {
	if len(svc.Spec.Selector) == 0 {
		return nil, fmt.Errorf("has no selector (its endpoints are not the restore's pods)")
	}
	sel := labels.SelectorFromSet(svc.Spec.Selector)
	mine := map[string]bool{}
	var out []string
	for _, p := range pods {
		if p.DeletionTimestamp != nil || p.Status.Phase == corev1.PodSucceeded || p.Status.Phase == corev1.PodFailed || !sel.Matches(labels.Set(p.Labels)) {
			continue
		}
		if !own[p.Name] {
			return nil, fmt.Errorf("selects pod %s, which the restore does not restore", p.Name)
		}
		ips := servicePodAddresses(p)
		if len(ips) == 0 {
			return nil, fmt.Errorf("selects pod %s of the restore, which has no address", p.Name)
		}
		for _, ip := range ips {
			// Every address of the pod is its own (an endpoint of it is
			// no other pod's); the names get those of the Service's
			// families, the primary one when it names none.
			if mine[ip] {
				continue
			}
			mine[ip] = true
			if ofServiceFamily(svc, ip, ip == ips[0]) {
				out = append(out, ip)
			}
		}
	}
	for _, sl := range slices {
		if sl.Labels[discoveryv1.LabelServiceName] != svc.Name {
			continue
		}
		for _, ep := range sl.Endpoints {
			if ep.Conditions.Terminating != nil && *ep.Conditions.Terminating {
				continue
			}
			for _, ip := range ep.Addresses {
				if !mine[ip] {
					return nil, fmt.Errorf("has endpoint %s, which is no pod of the restore", ip)
				}
			}
		}
	}
	sort.Strings(out)
	return out, nil
}

// servicePodAddresses are pod p's addresses, its primary first: every family of
// a dual-stack pod (Status.PodIPs), or Status.PodIP alone.
func servicePodAddresses(p corev1.Pod) []string {
	var out []string
	seen := map[string]bool{}
	add := func(ip string) {
		if ip != "" && net.ParseIP(ip) != nil && !seen[ip] {
			seen[ip] = true
			out = append(out, ip)
		}
	}
	add(p.Status.PodIP)
	for _, a := range p.Status.PodIPs {
		add(a.IP)
	}
	return out
}

// ofServiceFamily reports whether address ip is of a family Service svc
// serves (Spec.IPFamilies). A Service that names none serves the pod's
// primary address only (primary).
func ofServiceFamily(svc corev1.Service, ip string, primary bool) bool {
	if len(svc.Spec.IPFamilies) == 0 {
		return primary
	}
	fam := corev1.IPv4Protocol
	if net.ParseIP(ip).To4() == nil {
		fam = corev1.IPv6Protocol
	}
	for _, f := range svc.Spec.IPFamilies {
		if f == fam {
			return true
		}
	}
	return false
}

// serviceHostAliases are the /etc/hosts lines of names: each Service's
// names as a resolver completes them, one line per address, under the
// cluster domain domain. With the domain unknown (""), the name under it
// is left for the restoring agent to complete from the restored pod's
// resolver configuration (hostAlias.InClusterDomain), never guessed.
func serviceHostAliases(names []serviceName, domain string) []hostAlias {
	var out []hostAlias
	for _, n := range names {
		for _, ip := range n.IPs {
			a := hostAlias{IP: ip, Names: []string{n.Base, n.Base + ".svc"}}
			if domain != "" {
				a.Names = append(a.Names, n.Base+".svc."+domain)
			} else {
				a.InClusterDomain = []string{n.Base + ".svc"}
			}
			out = append(out, a)
		}
	}
	return out
}

// restoreClusterDomain is the cluster domain kubelet's /etc/hosts lines
// give the captured pods' names (<host>.<subdomain>.<ns>.svc.<domain>),
// "" when none of them says (pods without a subdomain).
func restoreClusterDomain(names [][]string) string {
	for _, ns := range names {
		for _, n := range ns {
			if _, d, ok := strings.Cut(n, ".svc."); ok && d != "" {
				return d
			}
		}
	}
	return ""
}

// moveAddrs adds to inet address map addrMap ("OLD=NEW,...") each move of
// moves whose old address it does not already move.
func moveAddrs(addrMap, moves string) string {
	moved := map[string]bool{}
	for _, pair := range strings.Split(addrMap, ",") {
		if o, _, ok := strings.Cut(pair, "="); ok {
			moved[strings.TrimSpace(o)] = true
		}
	}
	out := addrMap
	for _, pair := range strings.Split(moves, ",") {
		o, _, ok := strings.Cut(pair, "=")
		if !ok || moved[o] {
			continue
		}
		moved[o] = true
		if out != "" {
			out += ","
		}
		out += pair
	}
	return out
}
