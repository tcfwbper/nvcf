// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"errors"
	"testing"
)

// A name the restore's own block would give two addresses (a pod alias
// and a Service alias that became one name) is a collision: a resolver
// takes the first line. The same address twice is not, nor an IPv4
// and an IPv6 address.
func TestWithHostAliasesRefusesANameTheBlockGivesTwoAddresses(t *testing.T) {
	hosts := []byte("127.0.0.1\tlocalhost\n")
	_, err := withHostAliases(hosts, []hostAlias{{IP: "10.1.0.10", Names: []string{"LDR-0.grp."}}, {IP: "10.96.0.7", Names: []string{"ldr-0.grp"}}})
	var c *hostNameCollision
	if !errors.As(err, &c) || len(c.Names) != 1 || c.Names[0] != "ldr-0.grp" {
		t.Errorf("two addresses for one name in the block: err %v, want a collision on it", err)
	}
	if _, err := withHostAliases(hosts, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0.grp"}}, {IP: "10.1.0.10", Names: []string{"ldr-0.grp"}}}); err != nil {
		t.Errorf("the same address twice: %v", err)
	}
	if _, err := withHostAliases(hosts, []hostAlias{{IP: "10.1.0.10", Names: []string{"ldr-0.grp"}}, {IP: "fd00::a", Names: []string{"ldr-0.grp"}}}); err != nil {
		t.Errorf("a dual-stack name (one IPv4, one IPv6 address): %v", err)
	}
}
