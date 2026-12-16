// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package redact

import (
	"fmt"
	"reflect"
	"regexp"
	"time"

	"github.com/sirupsen/logrus"
)

// NewLogger is a logger whose every entry is redacted (Install) before
// any other hook or its formatter sees it.
func NewLogger() *logrus.Logger {
	l := logrus.New()
	Install(l)
	return l
}

// Install makes l redact every entry: its message and every field, errors
// included. Its hook runs first, before every other hook, which sees the
// entry redacted. Installed again, l still has the one hook.
func Install(l *logrus.Logger) {
	hooks := make(logrus.LevelHooks)
	hooks.Add(hook{})
	for lvl, hs := range l.ReplaceHooks(hooks) {
		for _, h := range hs {
			if _, ok := h.(hook); !ok {
				hooks[lvl] = append(hooks[lvl], h)
			}
		}
	}
}

// secretFieldRE is a field key that names a secret (password, hfToken,
// api_key): its value is replaced whatever it is. Not key, overlayKey or
// max_tokens, which name no secret. Its words are secretWords, the list
// the text rules use.
var secretFieldRE = regexp.MustCompile(`(?i)` + secretWords + `$`)

// SecretName is whether a field's or an attribute's name names a secret:
// its value is replaced whatever it is.
func SecretName(k string) bool { return secretFieldRE.MatchString(k) }

// hook redacts an entry in place. logrus hands hooks and the formatter a
// copy of the entry (Entry.Dup), with its own Data, so the caller's entry
// keeps its fields.
type hook struct{}

func (hook) Levels() []logrus.Level { return logrus.AllLevels }

func (hook) Fire(e *logrus.Entry) error {
	e.Message = String(e.Message)
	data := make(logrus.Fields, len(e.Data))
	for k, v := range e.Data {
		if v != nil && secretFieldRE.MatchString(k) {
			data[String(k)] = Mark
			continue
		}
		data[String(k)] = Value(v)
	}
	e.Data = data
	return nil
}

// Value is v, redacted: text (a string, bytes, an error, a Stringer)
// redacted; numbers, booleans and times as they are; anything else, whose
// printed form has no key a rule could find, replaced by its type.
func Value(v any) any {
	switch x := v.(type) {
	case nil, bool, int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64, float32, float64, time.Time, time.Duration:
		return v
	case string:
		return String(x)
	case []byte:
		return String(string(x))
	case error:
		return String(fmt.Sprint(x))
	case []string:
		return StringSlice(x)
	case fmt.Stringer:
		return String(fmt.Sprint(x))
	}
	if k := reflect.TypeOf(v).Kind(); k == reflect.String {
		return String(fmt.Sprint(v))
	} else if k == reflect.Bool || (k >= reflect.Int && k <= reflect.Complex128) {
		return v
	}
	return fmt.Sprintf("[REDACTED: %T]", v)
}
