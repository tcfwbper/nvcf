// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Tests read back what the agent wrote (a record's evidence) into its own
// types. report.Safe has no way in from text, by design (a peer's text is
// not this agent's), so the tests' decoder sets a Safe's text directly.

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"time"
	"unsafe"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

// testSafe is s as a report.Safe: tests only.
func testSafe(s string) report.Safe {
	var v report.Safe
	*(*string)(unsafe.Pointer(&v)) = s //nolint:gosec // a test's decoder: Safe is struct{ s string }
	return v
}

// decodeReport is json.Unmarshal of data into v, whose report.Safe
// fields take their text as it is.
func decodeReport(data []byte, v any) error {
	var tree any
	if err := json.Unmarshal(data, &tree); err != nil {
		return err
	}
	return decodeValue(reflect.ValueOf(v).Elem(), tree)
}

var (
	safeType = reflect.TypeFor[report.Safe]()
	timeType = reflect.TypeFor[time.Time]()
)

func decodeValue(v reflect.Value, x any) error {
	if x == nil {
		return nil
	}
	switch {
	case v.Type() == safeType:
		s, ok := x.(string)
		if !ok {
			return fmt.Errorf("%T for a Safe", x)
		}
		v.Set(reflect.ValueOf(testSafe(s)))
		return nil
	case v.Type() == timeType || v.Addr().Type().Implements(reflect.TypeFor[json.Unmarshaler]()) ||
		v.Addr().Type().Implements(reflect.TypeFor[interface{ UnmarshalText([]byte) error }]()):
		b, err := json.Marshal(x)
		if err != nil {
			return err
		}
		return json.Unmarshal(b, v.Addr().Interface())
	}
	switch v.Kind() {
	case reflect.Pointer:
		p := reflect.New(v.Type().Elem())
		if err := decodeValue(p.Elem(), x); err != nil {
			return err
		}
		v.Set(p)
	case reflect.Slice:
		arr, ok := x.([]any)
		if !ok {
			return fmt.Errorf("%T for a slice", x)
		}
		s := reflect.MakeSlice(v.Type(), len(arr), len(arr))
		for i := range arr {
			if err := decodeValue(s.Index(i), arr[i]); err != nil {
				return err
			}
		}
		v.Set(s)
	case reflect.Struct:
		m, ok := x.(map[string]any)
		if !ok {
			return fmt.Errorf("%T for a struct", x)
		}
		for i := range v.NumField() {
			f := v.Type().Field(i)
			name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
			if name == "" {
				name = f.Name
			}
			if val, ok := m[name]; ok && f.IsExported() {
				if err := decodeValue(v.Field(i), val); err != nil {
					return fmt.Errorf("%s: %w", name, err)
				}
			}
		}
	default:
		b, err := json.Marshal(x)
		if err != nil {
			return err
		}
		return json.Unmarshal(b, v.Addr().Interface())
	}
	return nil
}
