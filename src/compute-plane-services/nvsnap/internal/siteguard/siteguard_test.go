// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package siteguard

import "testing"

func TestUnreached(t *testing.T) {
	src := []byte(`package p
func direct() { _ = rootfsonly.Unshadowed(nil) }
func viaHelper() { helper() }
func helper() { x := 1; _ = x; Check() }
func viaMethod(a *A) { a.m() }
func (a *A) m() { Check() }
func shadowed() { Check := func() {}; Check() }
func qualified() { Check := 1; _ = Check; rootfsonly.Check() }
func none() { other() }
func other() {}
func viaValue() { run(helper) }
`)
	files := map[string][]byte{"p.go": src}
	got, err := Unreached(files, []string{"direct", "viaHelper", "viaMethod", "viaValue", "none", "shadowed", "qualified", "missing"}, []string{"Unshadowed", "Check"})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]bool{"none: never calls Unshadowed or Check": true, "shadowed: never calls Unshadowed or Check": true, "missing: not declared": true}
	if len(got) != len(want) {
		t.Fatalf("got %v", got)
	}
	for _, g := range got {
		if !want[g] {
			t.Errorf("unexpected %q", g)
		}
	}
}
