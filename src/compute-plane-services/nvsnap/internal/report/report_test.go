// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package report

import (
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

var (
	codeA = NewCode("TEST_A")
	codeB = NewCode("TEST_B")
	codeC = NewCode("test.c")
)

func TestValidatingConstructors(t *testing.T) {
	for _, c := range []struct {
		got  Safe
		want string
	}{
		{Name("engine-0"), "engine-0"},
		{Name("a.b-c"), "a.b-c"},
		{Name("Engine"), NotAName},
		{Name("x y"), NotAName},
		{Name("hf_" + "tok"), NotAName},
		{Name(""), NotAName},
		{NamespacedName("fn", "pod-1"), "fn/pod-1"},
		{NamespacedName("fn", "../x"), "fn/" + NotAName},
		{UID("0b8e6a3c-1f2d-4c5e-9a7b-1234567890ab"), "0b8e6a3c-1f2d-4c5e-9a7b-1234567890ab"},
		{UID("a b"), NotAUID},
		{Reason("OOMKilled"), "OOMKilled"},
		{Reason("Error: boom"), OtherReason},
		{Int(-3), "-3"},
		{Int(uint32(7)), "7"},
		{Dur(1500 * time.Microsecond), "2ms"},
		{Bool(true), "true"},
		{Join(Msg("a"), Safe{}, Int(2)), "a 2"},
		{List(Msg("a"), Msg("b")), "a; b"},
		{KV("exit", Int(3)), "exit=3"},
		{Msg("héllo wörld").Cut(9), "héllo…"}, {Msg("héllo wörld").Cut(5), "h…"},
		{Msg("short").Cut(10), "short"},
	} {
		if c.got.String() != c.want {
			t.Errorf("got %q, want %q", c.got, c.want)
		}
	}
}

// A named integer's String method is not what Int says.
type loud int

func (loud) String() string { return "tenant text" }

func TestIntIgnoresStringer(t *testing.T) {
	if got := Int(loud(5)).String(); got != "5" {
		t.Errorf("Int(loud(5)) = %q", got)
	}
}

func TestCodes(t *testing.T) {
	if c, ok := ParseCode("TEST_A"); !ok || c != codeA {
		t.Errorf("ParseCode(TEST_A) = %v, %v", c, ok)
	}
	if _, ok := ParseCode("TEST_NOPE"); ok {
		t.Error("an undefined code parsed")
	}
	if c, ok := LeadingCode("TEST_B the rest log=n/r/s"); !ok || c != codeB {
		t.Errorf("LeadingCode = %v, %v", c, ok)
	}
	for _, bad := range []string{"", "1A", "A B", strings.Repeat("A", 65)} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("NewCode(%q) did not panic", bad)
				}
			}()
			NewCode(codeID(bad))
		}()
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Error("a code defined twice did not panic")
			}
		}()
		NewCode("TEST_A")
	}()
	var c Code
	if err := json.Unmarshal([]byte(`"NOT_OURS"`), &c); err != nil || c != Unknown {
		t.Errorf("an unknown code read back as %v, %v", c, err)
	}
}

func TestLogRef(t *testing.T) {
	r, ok := NewLogRef("node-a", "ckpt-1", "suspend.123")
	if !ok || r.String() != "node-a/ckpt-1/suspend.123" || r.Safe().String() != "log=node-a/ckpt-1/suspend.123" {
		t.Fatalf("ref = %v, %v", r, ok)
	}
	if back, ok := ParseLogRef(r.String()); !ok || back != r {
		t.Errorf("ParseLogRef = %v, %v", back, ok)
	}
	for _, bad := range [][3]string{{"n", "..", "s"}, {"n", "a/b", "s"}, {"", "r", "s"}, {"n", "r", "x y"}, {"n", "r", "-x"}} {
		if _, ok := NewLogRef(bad[0], bad[1], bad[2]); ok {
			t.Errorf("NewLogRef%v was accepted", bad)
		}
	}
	var back LogRef
	if err := json.Unmarshal([]byte(`"n/../s"`), &back); err == nil {
		t.Error("a malformed ref was read back")
	}
}

// A tool's error as toolError has it: a Code, refs, a cause that is not
// rendered.
type toolErr struct {
	code Code
	ref  LogRef
}

func (e *toolErr) Error() string  { return "tool " + e.code.String() }
func (e *toolErr) Code() Code     { return e.code }
func (e *toolErr) Refs() []LogRef { return []LogRef{e.ref} }
func (e *toolErr) Safe() Safe     { return Join(e.code.Safe(), e.ref.Safe()) }

func TestErrorChains(t *testing.T) {
	ref, _ := NewLogRef("n", "r", "s")
	secret := "cnry" + "QUOTEDINPUT"
	_, perr := strconv.Atoi(secret)
	wrapped := fmt.Errorf("parse the env value %s: %w", secret, perr)
	if got := SafeOf(wrapped, codeA).String(); got != "TEST_A" {
		t.Errorf("SafeOf(an uncoded error) = %q, want the fallback alone", got)
	}
	tool := &toolErr{codeB, ref}
	chain := fmt.Errorf("criu-v2 with %s: %w", secret, errors.Join(tool, New(codeC, Msg("member failed")).Wrap(wrapped)))
	got := SafeOf(chain, codeA).String()
	if strings.Contains(got, secret) || got != "TEST_B log=n/r/s; test.c member failed" {
		t.Errorf("SafeOf = %q", got)
	}
	if CodeOf(chain, codeA) != codeB || !HasCode(chain, codeC) || HasCode(chain, codeA) {
		t.Errorf("CodeOf = %v", CodeOf(chain, codeA))
	}
	if refs := RefsOf(chain); len(refs) != 1 || refs[0] != ref {
		t.Errorf("RefsOf = %v", refs)
	}
	// errors.As still reaches a cause below an Error.
	var ee *exec.Error
	cause := &exec.Error{Name: "x", Err: errors.New("y")}
	if !errors.As(New(codeA).Wrap(cause), &ee) {
		t.Error("errors.As cannot reach an Error's cause")
	}
	if strings.Contains(New(codeA).Wrap(cause).Error(), "exec") {
		t.Error("an Error renders its cause")
	}
}

func TestSentinelMatchesItsCodeAcrossTheWire(t *testing.T) {
	sent := Sentinel(codeA, Msg("the source was left suspended"))
	f := FailureOf(fmt.Errorf("member: %w", sent), codeB)
	b, err := json.Marshal(f)
	if err != nil {
		t.Fatal(err)
	}
	var back Failure
	if err := json.Unmarshal(b, &back); err != nil {
		t.Fatal(err)
	}
	if !errors.Is(back.Err(), sent) {
		t.Errorf("a failure read back (%s) is not its sentinel", b)
	}
	if errors.Is(New(codeB), sent) || errors.Is(New(codeA), New(codeA)) {
		t.Error("errors.Is matched another code, or a non-sentinel")
	}
}

func TestFailureJSONKeepsNoPeerText(t *testing.T) {
	var f Failure
	if err := json.Unmarshal([]byte(`{"code":"TEST_A","logRefs":["n/r/s","bad ref","n/../x"],"detail":"peer words"}`), &f); err != nil {
		t.Fatal(err)
	}
	if f.Code != codeA || len(f.Refs) != 1 || !f.Detail.IsZero() {
		t.Errorf("read back %+v", f)
	}
	if err := json.Unmarshal([]byte(`{"code":"WHO"}`), &f); err != nil || f.Code != Unknown {
		t.Errorf("an unknown peer code read as %v", f.Code)
	}
	if err := json.Unmarshal([]byte(`{}`), &f); err != nil || f.Code != Unknown {
		t.Errorf("a reply with no code read as %v", f.Code)
	}
}

// ok is a shape: report values, a pointer to a shape, a time and refs.
type (
	ok struct {
		A Safe
		B []Code
		C *okInner
		D time.Time
		E []LogRef
	}
	okInner struct{ N int }
)

var _ = JSONShape[okInner]()

func TestJSONTakesOnlyReportValues(t *testing.T) {
	if s, err := JSON(ok{A: Msg("x"), B: []Code{codeA}}); err != nil || !strings.Contains(s.String(), `"TEST_A"`) {
		t.Errorf("JSON(ok) = %s, %v", s, err)
	}
	for _, v := range []any{
		struct{ S string }{"x"},
		struct{ M map[string]int }{},
		struct{ I any }{},
		[]struct{ E error }{},
		"plain",
	} {
		if _, err := JSON(v); err == nil {
			t.Errorf("JSON(%T) took a value that is not a report value", v)
		}
	}
}

func TestJoinPunctuation(t *testing.T) {
	got := Join(Msg("last:"), Msg("Error"), Msg(","), Msg("exit code"), Int(1), Msg("("), Msg("x"), Int(2), Msg(")"), Msg(";"), Msg("done")).String()
	if want := "last: Error, exit code 1 (x 2); done"; got != want {
		t.Errorf("Join = %q, want %q", got, want)
	}
	if got := List(Msg("a"), Msg(":b")).String(); got != "a; :b" {
		t.Errorf("List = %q", got)
	}
}

func TestCutKeepsRunes(t *testing.T) {
	for _, s := range []string{"aé" + strings.Repeat("b", 20), "a世" + strings.Repeat("b", 20), "a🙂" + strings.Repeat("b", 20)} {
		for n := 1; n < 12; n++ {
			got := Safe{s}.Cut(n).String()
			if !utf8.ValidString(got) || len(got) > n {
				t.Errorf("Cut(%q, %d) = %q", s, n, got)
			}
		}
	}
}
