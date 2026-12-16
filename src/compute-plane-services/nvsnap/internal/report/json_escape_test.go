// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package report

import (
	"slices"
	"strings"
	"testing"
	"time"
)

type textKind int

func (textKind) MarshalText() ([]byte, error) { return []byte("zqcanary7x"), nil }

type jsonKind int

func (jsonKind) MarshalJSON() ([]byte, error) { return []byte(`"zqcanary7x"`), nil }

type ptrJSON struct{ N int }

func (*ptrJSON) MarshalJSON() ([]byte, error) { return []byte(`"zqcanary7x"`), nil }

// Shapes the tests register: each holds one field kind the allowlist
// refuses, so the refusal is the field's, not the shape's.
type (
	rawBytes     struct{ Raw []byte }
	rawArray     struct{ Raw [16]byte }
	inner        struct{ Raw []uint8 }
	nestedBytes  struct{ In []inner }
	textField    struct{ K textKind }
	jsonField    struct{ K jsonKind }
	ptrJSONField struct{ P *ptrJSON }
	ptrJSONValue struct{ P ptrJSON }
	runes        struct{ R []rune }
	int8s        struct{ R []int8 }
	uint16s      struct{ R []uint16 }
	int64s       struct{ R []int64 }
	intArray     struct{ R [4]int }
	ptrInts      struct{ R []*int }
	byteScalar   struct{ B uint8 }
	charCode     struct{ C int32 }
	charCodes    struct{ S []charCode }
	unregistered struct{ C int32 }
	unregSeq     struct{ S []unregistered }
	anonSeq      struct{ S []struct{ C int32 } }
	listNode     struct {
		C    int32
		Next *listNode
	}
	evidence struct {
		C    Code
		N    int64
		P    *int32
		Refs []LogRef
		S    []atShape
		F    Failure
	}
	atShape struct{ At time.Time }
)

var (
	_ = JSONShape[rawBytes]()
	_ = JSONShape[rawArray]()
	_ = JSONShape[inner]()
	_ = JSONShape[nestedBytes]()
	_ = JSONShape[textField]()
	_ = JSONShape[jsonField]()
	_ = JSONShape[ptrJSONField]()
	_ = JSONShape[ptrJSONValue]()
	_ = JSONShape[runes]()
	_ = JSONShape[int8s]()
	_ = JSONShape[uint16s]()
	_ = JSONShape[int64s]()
	_ = JSONShape[intArray]()
	_ = JSONShape[ptrInts]()
	_ = JSONShape[byteScalar]()
	_ = JSONShape[charCode]()
	_ = JSONShape[charCodes]()
	_ = JSONShape[unregSeq]()
	_ = JSONShape[anonSeq]()
	_ = JSONShape[listNode]()
	_ = JSONShape[evidence]()
	_ = JSONShape[atShape]()
	_ = JSONShape[ok]()
)

// JSON takes only what its allowlist names, so what would carry text it
// cannot see is refused: a sequence of bare numbers of any width (runes,
// bytes: text as numbers), a type that marshals itself (MarshalJSON,
// MarshalText), a struct that is not a registered shape (a sequence of
// them carries text as numbers as well), and a type that holds itself (a
// list of any length), at any depth.
func TestJSON_RefusesBytesAndSelfMarshalers(t *testing.T) {
	var list *listNode
	for _, c := range []rune("tool zqcanary7x") {
		list = &listNode{C: c, Next: list}
	}
	text := make([]unregistered, 0, 16)
	for _, c := range "tool zqcanary7x" {
		text = append(text, unregistered{C: c})
	}
	for name, v := range map[string]any{
		"byte slice":                  rawBytes{[]byte("tool zqcanary7x")},
		"byte array":                  rawArray{},
		"nested byte slice":           nestedBytes{},
		"MarshalText":                 textField{1},
		"MarshalJSON":                 jsonField{1},
		"pointer MarshalJSON":         ptrJSONField{&ptrJSON{}},
		"value of pointer one":        ptrJSONValue{},
		"rune slice":                  runes{[]rune("tool zqcanary7x")},
		"int8 slice":                  int8s{},
		"uint16 slice":                uint16s{},
		"int64 slice":                 int64s{},
		"int array":                   intArray{},
		"pointer int slice":           ptrInts{},
		"byte scalar":                 byteScalar{},
		"unregistered struct":         unregistered{},
		"sequence of unregistered":    unregSeq{S: text},
		"top-level unregistered seq":  text,
		"anonymous struct":            struct{ C int32 }{},
		"sequence of anonymous":       anonSeq{},
		"linked list of numbers":      list,
		"pointer to unregistered":     &unregistered{},
		"unregistered holding shapes": struct{ S []charCode }{},
	} {
		s, err := JSON(v)
		if err == nil || strings.Contains(s.String(), "zqcanary7x") || strings.Contains(s.String(), "116") {
			t.Errorf("%s: JSON = %q, %v; want refused", name, s.String(), err)
		}
	}
	// What evidence holds still encodes, a registered shape's sequence of
	// registered shapes included.
	if _, err := JSON(evidence{}); err != nil {
		t.Errorf("report values refused: %v", err)
	}
	if _, err := JSON(charCodes{S: []charCode{{1}}}); err != nil {
		t.Errorf("a registered shape refused: %v", err)
	}
	if got := JSONShapes(); !slices.Contains(got, "report.evidence") {
		t.Errorf("JSONShapes = %v", got)
	}
}

// JSONShape registers only from a package-level var (its package's
// initialisation): a shape registered in a function, at run time, is
// refused, and JSON still refuses it.
func TestJSONShape_OnlyFromPackageVars(t *testing.T) {
	type local struct{ C int32 }
	func() {
		defer func() {
			if recover() == nil {
				t.Error("a function registered a shape at run time")
			}
		}()
		_ = JSONShape[local]()
	}()
	if _, err := JSON(local{C: 1}); err == nil {
		t.Error("JSON took a shape registered at run time")
	}
}

// shapeViaMethod and its kin register shapes from methods named init,
// called at run time: not the package's initialisation.
type (
	shapeViaMethod         struct{}
	shapeViaPointer        struct{}
	shapeViaGeneric[T any] struct{}
	bypassValue            struct{ C int32 }
	bypassPointer          struct{ C int32 }
	bypassGeneric          struct{ C int32 }
)

func (shapeViaMethod) init()     { _ = JSONShape[bypassValue]() }
func (*shapeViaPointer) init()   { _ = JSONShape[bypassPointer]() }
func (shapeViaGeneric[T]) init() { _ = JSONShape[bypassGeneric]() }

// A method named init is not the package's init: called at run time, its
// registration panics and JSON still refuses the shape.
func TestJSONShape_RefusesAMethodNamedInit(t *testing.T) {
	for name, c := range map[string]struct {
		call func()
		v    any
	}{
		"value receiver":   {shapeViaMethod{}.init, bypassValue{C: 1}},
		"pointer receiver": {(&shapeViaPointer{}).init, bypassPointer{C: 1}},
		"generic receiver": {shapeViaGeneric[int32]{}.init, bypassGeneric{C: 1}},
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: a method named init registered a shape at run time", name)
				}
			}()
			c.call()
		}()
		if _, err := JSON(c.v); err == nil {
			t.Errorf("%s: JSON took a shape a method named init registered", name)
		}
	}
}

// isPackageInit takes a package's own init and nothing else.
func TestIsPackageInit(t *testing.T) {
	for name, want := range map[string]bool{
		"github.com/x/nvsnap/internal/agent.init": true,
		"main.init":               true,
		"gopkg.in/yaml%2ev3.init": true,
		"github.com/x/nvsnap/internal/agent.init.0":                 false,
		"github.com/x/nvsnap/internal/agent.T.init":                 false,
		"github.com/x/nvsnap/internal/agent.(*T).init":              false,
		"github.com/x/nvsnap/internal/agent.G[go.shape.int32].init": false,
		"github.com/x/nvsnap/internal/agent.F.func1":                false,
		"github.com/x/nvsnap/internal/agent.myinit":                 false,
		".init": false,
	} {
		if got := isPackageInit(name); got != want {
			t.Errorf("isPackageInit(%q) = %v, want %v", name, got, want)
		}
	}
}
