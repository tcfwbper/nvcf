// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A restored instance keeps the addresses its pods had when it was captured,
// not only in its sockets (criu rewrites those through the inet address map)
// but in its data: an engine advertises its own address to its peers (a
// Dynamo frontend names the address workers stream responses back to; NCCL,
// Ray and others exchange addresses the same way). Those addresses belong to
// pods that no longer exist. So each restored pod's network namespace sends
// traffic for a captured address of the instance to the pod that now has it:
// the instance reaches itself under the addresses it remembers.

import (
	"context"
	"fmt"
	"net"
	"os/exec"
	"strconv"
	"strings"

	"github.com/sirupsen/logrus"
)

// instanceNATRules returns, for an inet address map ("OLD=NEW,..."), the
// iptables arguments of one DNAT rule per moved address, by address family.
// An address of noNAT (a Service's cluster address) gets no rule: a rule
// lives as long as the pod, while what holds a cluster address can change
// after the restore (the Service deleted and its address given to
// another), and a rule to one pod would pin a replicated Service to it.
// Its sockets from the capture are still moved by CRIU (the map); new
// connections go by name or to the address, as kube-proxy serves it then.
func instanceNATRules(inetAddrMap string, noNAT ...string) (v4, v6 [][]string) {
	seen := map[string]bool{}
	for _, ip := range noNAT {
		if a := net.ParseIP(strings.TrimSpace(ip)); a != nil {
			seen[a.String()] = true
		}
	}
	for _, pair := range strings.Split(inetAddrMap, ",") {
		o, n, ok := strings.Cut(strings.TrimSpace(pair), "=")
		old, nw := net.ParseIP(strings.TrimSpace(o)), net.ParseIP(strings.TrimSpace(n))
		if !ok || old == nil || nw == nil || old.Equal(nw) || seen[old.String()] {
			continue
		}
		if (old.To4() == nil) != (nw.To4() == nil) {
			continue
		}
		seen[old.String()] = true
		if old.To4() != nil {
			v4 = append(v4, []string{"-t", "nat", "-A", "OUTPUT", "-d", old.String() + "/32", "-j", "DNAT", "--to-destination", nw.String()})
		} else {
			v6 = append(v6, []string{"-t", "nat", "-A", "OUTPUT", "-d", old.String() + "/128", "-j", "DNAT", "--to-destination", nw.String()})
		}
	}
	return v4, v6
}

// inetAddrMapMoves reports whether inetAddrMap ("OLD=NEW,...") has an entry
// for ip as an old address.
func inetAddrMapMoves(inetAddrMap, ip string) bool {
	a := net.ParseIP(strings.TrimSpace(ip))
	if a == nil {
		return false
	}
	for _, pair := range strings.Split(inetAddrMap, ",") {
		o, _, ok := strings.Cut(strings.TrimSpace(pair), "=")
		if ok && a.Equal(net.ParseIP(strings.TrimSpace(o))) {
			return true
		}
	}
	return false
}

// memberNATRules are the NAT rules member restore req installs: its inet
// address map's, less the Service cluster addresses (req.ServiceAddresses).
func memberNATRules(req RestoreRequest) (v4, v6 [][]string) {
	return instanceNATRules(req.InetAddrMap, req.ServiceAddresses...)
}

// natInstanceAddresses installs instanceNATRules (with no rule for the
// Service addresses noNAT) in the network namespace of host pid hostPID.
func natInstanceAddresses(hostPID int, inetAddrMap string, noNAT []string, log *logrus.Entry) error {
	v4, v6 := instanceNATRules(inetAddrMap, noNAT...)
	netns := "--net=" + hostProcBase() + "/" + strconv.Itoa(hostPID) + "/ns/net"
	for tool, rules := range map[string][][]string{"iptables": v4, "ip6tables": v6} {
		for _, r := range rules {
			args := append([]string{netns, "--", tool, "-w"}, r...)
			if err := runCaptured(context.Background(), tool, tool, exec.Command("nsenter", args...)); err != nil { //nolint:gosec // fixed tool; addresses parsed as IPs above
				return fmt.Errorf("%s %s: %w", tool, strings.Join(r, " "), err)
			}
		}
	}
	if n := len(v4) + len(v6); n > 0 {
		log.WithField("addresses", n).Info("CRIU restore: the instance's captured addresses lead to its restored pods")
	}
	return nil
}
