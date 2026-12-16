// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package report holds the only values nvsnap sends off the node about a
// failure (docs/design/FAILURE-VISIBILITY.md, invariant I2).
//
// A Safe is text that holds no byte the agent did not write. Its only
// constructors take a constant (Msg), a number, a Code, a LogRef, or a
// string they validate as a Kubernetes name, UID or reason. A string
// variable has no way in: Msg's parameter is an unexported string type, so
// the compiler accepts only an untyped constant for it, and Safe's field is
// unexported.
//
// A Code is one of a closed set, each defined once from a constant
// (NewCode). An error carries one through Error or any type with a Code
// method; CodeOf and SafeOf read an error chain for them, never its text.
// A LogRef names a tool log on a node (internal/toollog): where the raw
// output an error left behind is kept.
package report

import (
	"encoding"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// msg is a constant of the agent's own wording. Unexported: outside this
// package only an untyped constant converts to it.
type msg string

// Safe is text that may leave the node. The zero Safe is empty.
type Safe struct{ s string }

// Msg is the constant m as a Safe. m must be a constant: a string
// variable does not compile.
func Msg(m msg) Safe { return Safe{string(m)} }

// String is the text.
func (s Safe) String() string { return s.s }

// IsZero is whether s is empty.
func (s Safe) IsZero() bool { return s.s == "" }

// MarshalJSON is s as a JSON string. There is no UnmarshalJSON: bytes
// read back are not the agent's to vouch for.
func (s Safe) MarshalJSON() ([]byte, error) { return json.Marshal(s.s) }

// Cut is s cut to at most n bytes, at a rune's start, with "…" when cut.
// Cutting text the agent wrote cannot expose anything.
func (s Safe) Cut(n int) Safe {
	if len(s.s) <= n {
		return s
	}
	const more = "…"
	if n <= len(more) {
		return Safe{}
	}
	k := n - len(more)
	for k > 0 && (s.s[k]&0xC0) == 0x80 {
		k--
	}
	return Safe{s.s[:k] + more}
}

// Integer is any integer type.
type Integer interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 | ~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64
}

// Int is v in decimal. (Not fmt's: a named integer's String method could
// say anything.)
func Int[T Integer](v T) Safe {
	if v < 0 {
		return Safe{strconv.FormatInt(int64(v), 10)}
	}
	return Safe{strconv.FormatUint(uint64(v), 10)}
}

// Times is "x<n>", a count of occurrences.
func Times[T Integer](n T) Safe { return Safe{"x" + Int(n).s} }

// Dur is d rounded to a millisecond.
func Dur(d time.Duration) Safe { return Safe{d.Round(time.Millisecond).String()} }

// Time is t in RFC 3339, UTC.
func Time(t time.Time) Safe { return Safe{t.UTC().Format(time.RFC3339)} }

// Bool is "true" or "false".
func Bool(b bool) Safe { return Safe{strconv.FormatBool(b)} }

var (
	nameRE   = regexp.MustCompile(`^[a-z0-9](?:[-a-z0-9.]{0,251}[a-z0-9])?$`)
	uidRE    = regexp.MustCompile(`^[0-9a-zA-Z][0-9a-zA-Z-]{0,63}$`)
	reasonRE = regexp.MustCompile(`^[A-Z][A-Za-z]{0,63}$`)
)

// NotAName, NotAUID and OtherReason stand for a value that failed its
// validation.
const (
	NotAName    = "(not-a-name)"
	NotAUID     = "(not-a-uid)"
	OtherReason = "Other"
)

// Name is s when it is a Kubernetes object or container name (a DNS
// label or subdomain), NotAName otherwise.
func Name(s string) Safe {
	if nameRE.MatchString(s) {
		return Safe{s}
	}
	return Safe{NotAName}
}

// NamespacedName is ns/name, each a Name.
func NamespacedName(ns, name string) Safe { return Safe{Name(ns).s + "/" + Name(name).s} }

// UID is s when it has a Kubernetes UID's shape, NotAUID otherwise.
func UID(s string) Safe {
	if uidRE.MatchString(s) {
		return Safe{s}
	}
	return Safe{NotAUID}
}

// Reason is s when it is a Kubernetes reason (a CamelCase word),
// OtherReason otherwise.
func Reason(s string) Safe {
	if reasonRE.MatchString(s) {
		return Safe{s}
	}
	return Safe{OtherReason}
}

// Join is parts joined by spaces, the empty ones left out: no space
// before a part that starts with punctuation that follows a word (",",
// ";", ":", ")"), nor after one that ends with "(".
func Join(parts ...Safe) Safe { return joinWith(" ", parts) }

// List is parts joined by "; ", the empty ones left out.
func List(parts ...Safe) Safe { return joinWith("; ", parts) }

func joinWith(sep string, parts []Safe) Safe {
	var b strings.Builder
	for _, p := range parts {
		if p.s == "" {
			continue
		}
		if b.Len() > 0 && (sep != " " || !glued(b.String(), p.s)) {
			b.WriteString(sep)
		}
		b.WriteString(p.s)
	}
	return Safe{b.String()}
}

// glued is whether next follows prev in Join without a space.
func glued(prev, next string) bool {
	return strings.HasSuffix(prev, "(") || strings.ContainsRune(",;:)", rune(next[0]))
}

// KV is key=v.
func KV(key msg, v Safe) Safe { return Safe{string(key) + "=" + v.s} }

// Code is one failure or outcome nvsnap names, from a closed set.
type Code struct{ id string }

// codeID is a Code's constant name.
type codeID string

var (
	codesMu sync.RWMutex
	codes   = map[string]Code{}
	codeRE  = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9_.-]{0,63}$`)
)

// NewCode defines the Code id. It panics on a malformed id or one defined
// twice: codes are defined once, at package initialisation.
func NewCode(id codeID) Code {
	if !codeRE.MatchString(string(id)) {
		panic("report: malformed code " + strconv.Quote(string(id)))
	}
	codesMu.Lock()
	defer codesMu.Unlock()
	if _, dup := codes[string(id)]; dup {
		panic("report: code defined twice: " + string(id))
	}
	c := Code{string(id)}
	codes[string(id)] = c
	return c
}

// Unknown is a code read back (a peer's reply, a record) that is none of
// this build's.
var Unknown = NewCode("UNKNOWN")

// ParseCode is the Code named s, if one is defined.
func ParseCode(s string) (Code, bool) {
	codesMu.RLock()
	defer codesMu.RUnlock()
	c, ok := codes[s]
	return c, ok
}

// LeadingCode is the Code s starts with (up to its first space), if one
// is: a reason a record kept, rendered by Safe.
func LeadingCode(s string) (Code, bool) {
	first, _, _ := strings.Cut(s, " ")
	return ParseCode(first)
}

func (c Code) String() string { return c.id }

// IsZero is whether c is no code.
func (c Code) IsZero() bool { return c.id == "" }

// Safe is c's name.
func (c Code) Safe() Safe { return Safe{c.id} }

// MarshalText is c's name.
func (c Code) MarshalText() ([]byte, error) { return []byte(c.id), nil }

// UnmarshalText reads a code back: Unknown when it is none of ours.
func (c *Code) UnmarshalText(b []byte) error {
	if k, ok := ParseCode(string(b)); ok {
		*c = k
	} else {
		*c = Unknown
	}
	return nil
}

// LogRef names one tool log: the node it is on, its record and its step.
type LogRef struct{ node, record, step string }

var refPartRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$`)

// NewLogRef is the ref of node, record and step, when each is a plain
// name (letters, digits, ".", "_", "-"; no path).
func NewLogRef(node, record, step string) (LogRef, bool) {
	for _, p := range []string{node, record, step} {
		if !refPartRE.MatchString(p) || strings.Contains(p, "..") {
			return LogRef{}, false
		}
	}
	return LogRef{node, record, step}, true
}

// ParseLogRef reads a ref's String back.
func ParseLogRef(s string) (LogRef, bool) {
	parts := strings.Split(s, "/")
	if len(parts) != 3 {
		return LogRef{}, false
	}
	return NewLogRef(parts[0], parts[1], parts[2])
}

func (r LogRef) String() string {
	if r.IsZero() {
		return ""
	}
	return r.node + "/" + r.record + "/" + r.step
}

// IsZero is whether r names no log.
func (r LogRef) IsZero() bool { return r.node == "" }

// Node, Record and Step are r's parts.
func (r LogRef) Node() string   { return r.node }
func (r LogRef) Record() string { return r.record }
func (r LogRef) Step() string   { return r.step }

// Safe is "log=<ref>".
func (r LogRef) Safe() Safe {
	if r.IsZero() {
		return Safe{}
	}
	return Safe{"log=" + r.String()}
}

// MarshalText is r's String.
func (r LogRef) MarshalText() ([]byte, error) { return []byte(r.String()), nil }

// UnmarshalText reads a ref back; a malformed one is an error.
func (r *LogRef) UnmarshalText(b []byte) error {
	if len(b) == 0 {
		*r = LogRef{}
		return nil
	}
	v, ok := ParseLogRef(string(b))
	if !ok {
		return errors.New("report: malformed log ref")
	}
	*r = v
	return nil
}

// Error is an error whose text is Safe: a Code, the agent's own detail
// and the tool logs it left. Its cause, when it has one, is for errors.Is
// and errors.As only: it is never rendered.
type Error struct {
	code     Code
	detail   Safe
	refs     []LogRef
	cause    error
	sentinel bool
}

// New is an error of code with detail (joined by spaces).
func New(code Code, detail ...Safe) *Error { return &Error{code: code, detail: Join(detail...)} }

// Sentinel is New, matched by errors.Is against any Error of its code: an
// error read from a peer's reply is its sentinel.
func Sentinel(code Code, detail ...Safe) *Error {
	e := New(code, detail...)
	e.sentinel = true
	return e
}

// WithRefs is e naming the tool logs refs too.
func (e *Error) WithRefs(refs ...LogRef) *Error {
	c := *e
	c.refs = append(append([]LogRef(nil), e.refs...), refs...)
	c.sentinel = false
	return &c
}

// Wrap is e with cause, which errors.Is and errors.As see and nothing
// renders.
func (e *Error) Wrap(cause error) *Error {
	c := *e
	c.cause, c.sentinel = cause, false
	return &c
}

func (e *Error) Error() string { return e.Safe().String() }

// Code is e's code.
func (e *Error) Code() Code { return e.code }

// Refs are the tool logs e names.
func (e *Error) Refs() []LogRef { return e.refs }

// Safe is e's text: its code, detail and refs.
func (e *Error) Safe() Safe {
	parts := []Safe{e.code.Safe(), e.detail}
	for _, r := range e.refs {
		parts = append(parts, r.Safe())
	}
	return Join(parts...)
}

func (e *Error) Unwrap() error { return e.cause }

// Is matches a sentinel of e's code.
func (e *Error) Is(target error) bool {
	t, ok := target.(*Error)
	return ok && t.sentinel && t.code == e.code
}

// Coded is an error that names its Code.
type Coded interface {
	error
	Code() Code
}

type refser interface{ Refs() []LogRef }

type safer interface{ Safe() Safe }

// walk visits err and its chain, depth first; visit returns whether to
// go below the error it is given.
func walk(err error, visit func(error) bool) {
	if err == nil || !visit(err) {
		return
	}
	switch u := err.(type) {
	case interface{ Unwrap() []error }:
		for _, e := range u.Unwrap() {
			walk(e, visit)
		}
	case interface{ Unwrap() error }:
		walk(u.Unwrap(), visit)
	}
}

// CodeOf is the Code of the first coded error in err's chain, fallback
// when there is none.
func CodeOf(err error, fallback Code) Code {
	c := fallback
	found := false
	walk(err, func(e error) bool {
		if found {
			return false
		}
		if k, ok := e.(Coded); ok && !k.Code().IsZero() {
			c, found = k.Code(), true
			return false
		}
		return true
	})
	return c
}

// HasCode is whether a coded error in err's chain is code.
func HasCode(err error, code Code) bool {
	found := false
	walk(err, func(e error) bool {
		if k, ok := e.(Coded); ok && k.Code() == code {
			found = true
		}
		return !found
	})
	return found
}

// RefsOf is every tool log err's chain names, once each.
func RefsOf(err error) []LogRef {
	var out []LogRef
	seen := map[LogRef]bool{}
	walk(err, func(e error) bool {
		if r, ok := e.(refser); ok {
			for _, ref := range r.Refs() {
				if !seen[ref] && !ref.IsZero() {
					seen[ref] = true
					out = append(out, ref)
				}
			}
		}
		return true
	})
	return out
}

// SafeOf is what may be said of err off the node: each Safe error of its
// chain (an Error, a tool's error) and the Code of each other coded one,
// in order, once each; fallback's name when there is none. Never err's
// text.
func SafeOf(err error, fallback Code) Safe {
	var parts []Safe
	seen := map[string]bool{}
	add := func(s Safe) {
		if !s.IsZero() && !seen[s.s] {
			seen[s.s] = true
			parts = append(parts, s)
		}
	}
	walk(err, func(e error) bool {
		if s, ok := e.(safer); ok {
			add(s.Safe())
			// An Error's cause can hold more codes and refs: they are
			// read below it, its text never.
			_, isError := e.(*Error)
			return isError
		}
		if k, ok := e.(Coded); ok {
			add(k.Code().Safe())
		}
		return true
	})
	if len(parts) == 0 {
		return fallback.Safe()
	}
	return List(parts...)
}

// Failure is a failure as one agent tells another, or an HTTP client: its
// Code, its tool logs and, for a human, its Safe detail. Read back, only
// the Code and the refs are kept: a peer's text is not this agent's.
type Failure struct {
	Code   Code
	Refs   []LogRef
	Detail Safe
}

// FailureOf is err as a Failure: CodeOf, RefsOf and SafeOf.
func FailureOf(err error, fallback Code) Failure {
	return Failure{Code: CodeOf(err, fallback), Refs: RefsOf(err), Detail: SafeOf(err, fallback)}
}

// Fail is a Failure of code with detail and no tool log.
func Fail(code Code, detail ...Safe) Failure {
	d := Join(detail...)
	if d.IsZero() {
		d = code.Safe()
	} else {
		d = Join(code.Safe(), d)
	}
	return Failure{Code: code, Detail: d}
}

// Safe is f's detail, or its code and refs when it has none.
func (f Failure) Safe() Safe {
	if !f.Detail.IsZero() {
		return f.Detail
	}
	parts := []Safe{f.Code.Safe()}
	for _, r := range f.Refs {
		parts = append(parts, r.Safe())
	}
	return Join(parts...)
}

// IsZero is whether f is no failure.
func (f Failure) IsZero() bool { return f.Code.IsZero() }

// Err is f as an error here: an Error of its code naming its refs.
func (f Failure) Err() error {
	if f.IsZero() {
		return nil
	}
	return New(f.Code).WithRefs(f.Refs...)
}

type failureJSON struct {
	Code   Code     `json:"code"`
	Refs   []LogRef `json:"logRefs,omitempty"`
	Detail Safe     `json:"detail,omitzero"`
}

// MarshalJSON is {"code", "logRefs", "detail"}.
func (f Failure) MarshalJSON() ([]byte, error) {
	return json.Marshal(failureJSON{f.Code, f.Refs, f.Detail})
}

// UnmarshalJSON reads a Failure back: its code (Unknown when none of
// ours) and its well-formed refs. Its detail is not read.
func (f *Failure) UnmarshalJSON(b []byte) error {
	var v struct {
		Code Code     `json:"code"`
		Refs []string `json:"logRefs"`
	}
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	*f = Failure{Code: v.Code}
	if f.Code.IsZero() {
		f.Code = Unknown
	}
	for _, s := range v.Refs {
		if r, ok := ParseLogRef(s); ok {
			f.Refs = append(f.Refs, r)
		}
	}
	return nil
}

// JSON is v encoded as JSON, when what v holds is on an allowlist, at
// any depth (onlyReport): report values and times; bools and single
// numbers; pointers of those; registered shapes (JSONShape: named struct
// types, not recursive) whose fields are all on the list; and slices or
// arrays of report values or registered shapes only. Nothing else: no
// string, map or interface, no unregistered or anonymous struct, no
// sequence of bare numbers (text as runes, bytes or any width), no type
// that holds itself (a list), and no type of its own that marshals itself
// (MarshalJSON, MarshalText). A struct must be registered because a
// sequence of structs with a number field can carry text as numbers as
// well as a bare one: each shape is a reviewed decision, listed in one
// place. It is how a record keeps a structure (the evidence of a
// failure) as Safe text.
func JSON(v any) (Safe, error) {
	if err := onlyReport(reflect.TypeOf(v), nil); err != nil {
		return Safe{}, err
	}
	b, err := json.Marshal(v)
	if err != nil {
		return Safe{}, err
	}
	return Safe{string(b)}, nil
}

// JSONShape registers T, a named struct type, as a shape JSON takes
// (with fields on its allowlist). It is called only in a package-level
// var, so every shape is listed where it is declared, before anything
// runs: called from a function it panics. JSONShapes lists them.
func JSONShape[T any]() struct{} {
	if !fromPackageVar() {
		panic("report.JSONShape[" + reflect.TypeFor[T]().String() + "]: register a shape in a package-level var")
	}
	shapesMu.Lock()
	defer shapesMu.Unlock()
	t := reflect.TypeFor[T]()
	if !slices.Contains(shapes, t) {
		shapes = append(shapes, t)
	}
	return struct{}{}
}

// fromPackageVar reports whether JSONShape's caller initialises a
// package's vars: the function <package>.init, not an init func
// (<package>.init.N), a method named init or any other.
func fromPackageVar() bool {
	pc, _, _, ok := runtime.Caller(2)
	if !ok {
		return false
	}
	f := runtime.FuncForPC(pc)
	return f != nil && isPackageInit(f.Name())
}

// isPackageInit reports whether name, a runtime function name, is a
// package's own init: <path>/<pkg>.init, with no receiver (pkg.T.init,
// pkg.(*T).init), no type arguments and no suffix (pkg.init.0). The
// runtime escapes dots in the last path element, so <pkg> holds none.
func isPackageInit(name string) bool {
	if strings.ContainsAny(name, "[(") {
		return false
	}
	pkg, ok := strings.CutSuffix(name[strings.LastIndexByte(name, '/')+1:], ".init")
	return ok && pkg != "" && !strings.Contains(pkg, ".")
}

// JSONShapes are the registered shapes' names (package.Type), sorted.
func JSONShapes() []string {
	shapesMu.Lock()
	defer shapesMu.Unlock()
	out := make([]string, 0, len(shapes))
	for _, t := range shapes {
		out = append(out, t.String())
	}
	slices.Sort(out)
	return out
}

var (
	shapesMu sync.Mutex
	shapes   []reflect.Type
)

func isShape(t reflect.Type) bool {
	shapesMu.Lock()
	defer shapesMu.Unlock()
	return slices.Contains(shapes, t)
}

var reportTypes = []reflect.Type{reflect.TypeFor[Safe](), reflect.TypeFor[Code](), reflect.TypeFor[LogRef](),
	reflect.TypeFor[time.Time](), reflect.TypeFor[Failure]()}

// scalarKinds are the kinds JSON takes as single values.
var scalarKinds = []reflect.Kind{reflect.Bool, reflect.Int, reflect.Int32, reflect.Int64,
	reflect.Uint, reflect.Uint32, reflect.Uint64, reflect.Float32, reflect.Float64}

func onlyReport(t reflect.Type, seen []reflect.Type) error {
	if t == nil {
		return errors.New("report: JSON of nil")
	}
	if slices.Contains(reportTypes, t) {
		return nil
	}
	if slices.Contains(seen, t) {
		// A type that holds itself is a sequence of any length.
		return fmt.Errorf("report: %s holds itself", t)
	}
	// A type that marshals itself writes what it likes.
	pt := reflect.PointerTo(t)
	for _, m := range []reflect.Type{reflect.TypeFor[json.Marshaler](), reflect.TypeFor[encoding.TextMarshaler]()} {
		if t.Implements(m) || pt.Implements(m) {
			return fmt.Errorf("report: %s marshals itself", t)
		}
	}
	switch k := t.Kind(); {
	case slices.Contains(scalarKinds, k):
		return nil
	case k == reflect.Pointer:
		return onlyReport(t.Elem(), append(seen, t))
	case k == reflect.Slice || k == reflect.Array:
		// A sequence carries report values or structs, never bare
		// numbers: those would be text (runes, bytes) as numbers.
		e := t.Elem()
		for e.Kind() == reflect.Pointer {
			e = e.Elem()
		}
		if !slices.Contains(reportTypes, e) && e.Kind() != reflect.Struct {
			return fmt.Errorf("report: %s is a sequence of %s, not of report values or shapes", t, e)
		}
		return onlyReport(t.Elem(), append(seen, t))
	case k == reflect.Struct:
		if t.Name() == "" || !isShape(t) {
			return fmt.Errorf("report: %s is not a registered shape (report.JSONShape)", t)
		}
		for i := 0; i < t.NumField(); i++ {
			f := t.Field(i)
			if err := onlyReport(f.Type, append(seen, t)); err != nil {
				return fmt.Errorf("%s.%s: %w", t.Name(), f.Name, err)
			}
		}
		return nil
	}
	return fmt.Errorf("report: %s is not a report value", t)
}
