// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"testing"
	"time"
)

// NormalizeNamespace replaces each whole-token occurrence of the
// namespace once, both of two that share a separator, and never rescans
// what it inserted: a namespace named "namespace" (the token's own word)
// terminates.
func TestNormalizeNamespace(t *testing.T) {
	for _, tc := range []struct{ s, ns, want string }{
		{"default", "default", NamespaceToken},
		{"--ns=default", "default", "--ns=" + NamespaceToken},
		{"ns-ns", "ns", NamespaceToken + "-" + NamespaceToken},
		{"a.ns.ns.b", "ns", "a." + NamespaceToken + "." + NamespaceToken + ".b"},
		{"nsx xns ns1", "ns", "nsx xns ns1"},
		{"namespace", "namespace", NamespaceToken},
		{"namespace-namespace", "namespace", NamespaceToken + "-" + NamespaceToken},
		{"a-a-a", "a-a", NamespaceToken + "-a"}, // occurrences never overlap
		{"x", "", "x"},
	} {
		done := make(chan string, 1)
		go func() { done <- NormalizeNamespace(tc.s, tc.ns) }()
		select {
		case got := <-done:
			if got != tc.want {
				t.Errorf("NormalizeNamespace(%q, %q) = %q, want %q", tc.s, tc.ns, got, tc.want)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("NormalizeNamespace(%q, %q) does not terminate", tc.s, tc.ns)
		}
	}
}
