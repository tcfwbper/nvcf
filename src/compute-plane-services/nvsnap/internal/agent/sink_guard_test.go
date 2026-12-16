// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The static guard of invariants I2 and I3 (docs/design/FAILURE-VISIBILITY.md).
//
// I2: every typed off-node sink takes only report.Safe. The compiler holds
// the arguments of a sink to its parameter types, and report.Safe has no
// way in from a string variable (report.Msg takes only a constant). So
// this guard checks what the compiler cannot:
//
//   - each typed sink is declared with its report types;
//   - it is the only writer of what it guards: the events recorder, the
//     HTTP failure status and body, a span's status and error, a record's
//     failure and evidence fields, an Event object's message;
//   - no report constructor that validates a string is handed an error's
//     text or a formatted one.
//
// I3: a tool's raw output reaches only the tool log and the catalogue.
// Every external command's output is collected in a toollog.Capture, and
// a Capture, a variable or a parameter, may only be written to, handed to
// toollog.Write or the catalogue, or read for its stdout (which callers
// parse); only the catalogue (captureCodes) reads its lines. The helpers
// that quoted output into errors are gone, and so is any CombinedOutput or
// Output outside the parse-only allowlist.

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// typedSinks are the sinks and their declared parameter types, in order
// ("..." is variadic). A missing one fails as much as a wrong one.
var typedSinks = map[string][]string{
	"podEvent":      {"*corev1.Pod", "bool", "report.Code", "...report.Safe"},
	"nodeEvent":     {"bool", "report.Code", "...report.Safe"},
	"event":         {"k8sruntime.Object", "bool", "report.Code", "...report.Safe"},
	"writeFailure":  {"http.ResponseWriter", "int", "report.Failure"},
	"setFailure":    {"map[string]string", "string", "report.Safe"},
	"putEvidence":   {"map[string]string", "string", "report.Safe"},
	"memberFailure": {"report.Safe", "report.Failure"},
	"spanFailed":    {"trace.Span", "report.Safe"},
	"spanNoted":     {"trace.Span", "report.Safe"},
	"writeRedirect": {"http.ResponseWriter", "BackendKind"},
	// The failure marker on a model volume, read by every reader pod.
	"markFailedThroughHolder": {"context.Context", "string", "string", "string", "report.Safe"},
}

// typedResults are functions whose result reaches a typed sink and must
// be report.Safe: the termination reason (kubeletKill), a failed start
// (failedStart).
var typedResults = map[string]string{
	"kubeletKill": "report.Safe",
	"failedStart": "report.Safe",
}

// recordFailureKeys are the record fields that hold a failure or its
// evidence: only setFailure and putEvidence write them.
var recordFailureKeys = map[string]bool{
	`"reason"`: true, `"lastStall"`: true, `"previousReason"`: true,
	"groupLastRestoreFailureKey": true, "groupLastNodeRefusalKey": true, "groupGPUShareFailureKey": true,
	"groupLastGPUFaultKey": true, "groupGPUShareEvidenceKey": true, "groupFallbackEvidenceKey": true,
	"groupRestoreEvidenceKey": true, "groupCaptureEvidenceKey": true, "groupAbandonedReasonKey": true,
}

// goneHelpers quoted or cut a tool's output into an error or a sink.
var goneHelpers = []string{"lastLines", "toolFailures", "redactLines", "redactHead", "headWordCut", "quoteOutput",
	"tailOfText", "tailOfFile", "boundOutput", "runBounded", "recordText", "truncateMiddle", "replacementSignals",
	"sourceMustBeReplacedText", "toolOutput", "headWriter", "tailWriter", "redactErrors", "errorReply"}

// outputAllowed are the functions that may read a command's output with
// Output or CombinedOutput: they parse it into values and quote none of
// it.
var outputAllowed = map[string]bool{
	"agentCRIUHelp":           true, // the agent's own CRIU's --help, read for its flags
	"hostNvidiaSMI":           true, // CSV of pids and GPUs, parsed into numbers
	"dumpedTaskIDs":           true, // crit's JSON of pstree.img, parsed into pids
	"precreateUnixSocketDirs": true, // crit's JSON of files.img, parsed into socket paths
	"dumpedMonotonic":         true, // crit's JSON of a timens image, parsed into a clock
}

// jsonStatusWriters are the only callers of writeJSONStatus, the one
// function that writes a non-success HTTP status: a failure
// (writeFailure), a group's result of report.Failure members
// (writeResult) and the rootfs redirect of constants (writeRedirect).
var jsonStatusWriters = map[string]bool{"writeFailure": true, "writeResult": true, "writeRedirect": true}

// successStatus are the statuses a handler may write itself.
var successStatus = map[string]bool{"StatusOK": true, "StatusNoContent": true, "StatusAccepted": true,
	"StatusCreated": true, "StatusPartialContent": true, "StatusNotModified": true, "StatusSwitchingProtocols": true}

// captureUses are what a toollog.Capture may be used for: Dropped, like
// Len and Cut, says how much was kept, not what.
var captureUses = map[string]bool{"Out": true, "Err": true, "Stdout": true, "Cut": true, "Len": true, "Dropped": true}

// captureSinks are the functions a Capture may be handed to: the tool log
// and the catalogue.
var captureSinks = map[string]bool{"toollog.Write": true, "captureCodes": true, "capturedResult": true, "toolFailed": true}

// validatingCtors are report's constructors of a string: none may be
// handed an error's text or a formatted string.
var validatingCtors = map[string]bool{"Name": true, "UID": true, "Reason": true, "ParseCode": true, "LeadingCode": true}

func TestSinkGuard_ProductionTree(t *testing.T) {
	fset := token.NewFileSet()
	files := agentFiles(t, fset)
	if v := sinkGuardViolations(fset, files); len(v) > 0 {
		t.Errorf("%d violations of the typed sinks (I2) or the tool log (I3):\n%s", len(v), strings.Join(v, "\n"))
	}
}

// agentFiles parses the package's non-test files.
func agentFiles(t *testing.T, fset *token.FileSet) []*ast.File {
	t.Helper()
	names, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	sort.Strings(names)
	var files []*ast.File
	for _, n := range names {
		if strings.HasSuffix(n, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, n, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, f)
	}
	// Under bazel the sources are the test's data (:go_srcs): with none,
	// every guard on them would pass on nothing.
	if len(files) < 50 {
		t.Fatalf("%d agent source files found: the guards need the package's sources (data :go_srcs under bazel)", len(files))
	}
	return files
}

// exprString is e as source text, for types and callees.
func exprString(e ast.Expr) string {
	switch x := e.(type) {
	case *ast.Ident:
		return x.Name
	case *ast.SelectorExpr:
		return exprString(x.X) + "." + x.Sel.Name
	case *ast.StarExpr:
		return "*" + exprString(x.X)
	case *ast.Ellipsis:
		return "..." + exprString(x.Elt)
	case *ast.MapType:
		return "map[" + exprString(x.Key) + "]" + exprString(x.Value)
	case *ast.ArrayType:
		return "[]" + exprString(x.Elt)
	case *ast.BasicLit:
		return x.Value
	case *ast.IndexExpr:
		return exprString(x.X) + "[" + exprString(x.Index) + "]"
	case *ast.CallExpr:
		return exprString(x.Fun) + "(…)"
	}
	return "?"
}

func paramTypes(ft *ast.FuncType) []string {
	var out []string
	for _, f := range ft.Params.List {
		n := max(1, len(f.Names))
		for i := 0; i < n; i++ {
			out = append(out, exprString(f.Type))
		}
	}
	return out
}

func resultTypes(ft *ast.FuncType) []string {
	if ft.Results == nil {
		return nil
	}
	var out []string
	for _, f := range ft.Results.List {
		for i := 0; i < max(1, len(f.Names)); i++ {
			out = append(out, exprString(f.Type))
		}
	}
	return out
}

// sinkGuardViolations is every violation in files, as "file:line: what".
func sinkGuardViolations(fset *token.FileSet, files []*ast.File) []string {
	var out []string
	at := func(n ast.Node, what string) {
		p := fset.Position(n.Pos())
		out = append(out, filepath.Base(p.Filename)+":"+strconv.Itoa(p.Line)+": "+what)
	}
	declared := map[string]bool{}
	for _, f := range files {
		for _, d := range f.Decls {
			switch x := d.(type) {
			case *ast.FuncDecl:
				declared[x.Name.Name] = true
				if want, ok := typedSinks[x.Name.Name]; ok {
					if got := paramTypes(x.Type); strings.Join(got, ", ") != strings.Join(want, ", ") {
						at(x, "sink "+x.Name.Name+" takes ("+strings.Join(got, ", ")+"), want ("+strings.Join(want, ", ")+")")
					}
				}
				if want, ok := typedResults[x.Name.Name]; ok {
					if got := resultTypes(x.Type); len(got) != 1 || got[0] != want {
						at(x, x.Name.Name+" returns ("+strings.Join(got, ", ")+"), want "+want)
					}
				}
			case *ast.GenDecl:
				for _, s := range x.Specs {
					if ts, ok := s.(*ast.TypeSpec); ok {
						declared[ts.Name.Name] = true
					}
				}
			}
		}
	}
	for name := range typedSinks {
		if !declared[name] {
			out = append(out, "sink "+name+" is not declared")
		}
	}
	for _, g := range goneHelpers {
		if declared[g] {
			out = append(out, g+" is declared: it quoted or cut a tool's output")
		}
	}
	for _, f := range files {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			fn := fd.Name.Name
			captures := captureVars(fd)
			parents := parentMap(fd.Body)
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch x := n.(type) {
				case *ast.CallExpr:
					callee := exprString(x.Fun)
					sel, _ := x.Fun.(*ast.SelectorExpr)
					switch {
					case sel != nil && (sel.Sel.Name == "Event" || sel.Sel.Name == "Eventf" || sel.Sel.Name == "AnnotatedEventf") &&
						strings.HasSuffix(exprString(sel.X), "events") && fn != "event":
						at(x, fn+" records an event itself: only event does")
					case callee == "http.Error":
						at(x, fn+" writes an HTTP error reply itself: only writeFailure does")
					case sel != nil && sel.Sel.Name == "WriteHeader" && len(x.Args) == 1 && fn != "writeJSONStatus" && !successArg(x.Args[0]) &&
						!tarHeader(x.Args[0]):
						at(x, fn+" writes a failure status itself ("+exprString(x.Args[0])+"): only writeFailure does")
					case callee == "writeJSONStatus" && !jsonStatusWriters[fn]:
						at(x, fn+" writes a JSON status reply itself: only writeFailure, writeResult and writeRedirect do")
					case sel != nil && (sel.Sel.Name == "SetStatus" || sel.Sel.Name == "RecordError") && fn != "spanFailed" && fn != "spanNoted":
						at(x, fn+" sets a span's status or error itself: only spanFailed and spanNoted do")
					case sel != nil && (sel.Sel.Name == "CombinedOutput" || sel.Sel.Name == "Output") && len(x.Args) == 0 && !outputAllowed[fn]:
						at(x, fn+" reads a command's output with "+sel.Sel.Name+": collect it in a toollog.Capture")
					case sel != nil && exprString(sel.X) == "report" && validatingCtors[sel.Sel.Name]:
						for _, a := range x.Args {
							if textOfError(a) {
								at(x, fn+" hands report."+sel.Sel.Name+" an error's text or a formatted string")
							}
						}
					}
				case *ast.AssignStmt:
					for _, l := range x.Lhs {
						ix, ok := l.(*ast.IndexExpr)
						if !ok || !recordFailureKeys[exprString(ix.Index)] {
							continue
						}
						if m := exprString(ix.X); m == "fields" || m == "f" || strings.HasSuffix(m, "Fields") {
							continue // a log entry's fields
						}
						if fn != "setFailure" && fn != "putEvidence" {
							at(x, fn+" writes record field "+exprString(ix.Index)+" itself: only setFailure and putEvidence do")
						}
					}
				case *ast.CompositeLit:
					if t := exprString(x.Type); t == "corev1.Event" {
						for _, e := range x.Elts {
							if kv, ok := e.(*ast.KeyValueExpr); ok && exprString(kv.Key) == "Message" && !safeString(kv.Value) {
								at(x, fn+" sets an Event's message from "+exprString(kv.Value)+": only a report.Safe's String")
							}
						}
					}
				case *ast.Ident:
					if !captures[x.Name] {
						return true
					}
					if !captureUseOK(parents, x) {
						at(x, fn+" uses toollog.Capture "+x.Name+" other than writing it, its stdout, the tool log or the catalogue")
					}
				}
				return true
			})
		}
	}
	sort.Strings(out)
	return out
}

// tarHeader is whether a WriteHeader argument is a tar header (a
// tar.Writer's WriteHeader, not an HTTP status): a variable named hdr or
// a tar.Header literal.
func tarHeader(e ast.Expr) bool {
	switch x := e.(type) {
	case *ast.Ident:
		return x.Name == "hdr"
	case *ast.UnaryExpr:
		if c, ok := x.X.(*ast.CompositeLit); ok {
			return exprString(c.Type) == "tar.Header"
		}
	}
	return false
}

// successArg is whether a WriteHeader argument is a success constant.
func successArg(e ast.Expr) bool {
	s, ok := e.(*ast.SelectorExpr)
	return ok && exprString(s.X) == "http" && successStatus[s.Sel.Name]
}

// textOfError is whether e is an error's text (x.Error()) or a formatted
// string (fmt.Sprint*, a concatenation holding either).
func textOfError(e ast.Expr) bool {
	switch x := e.(type) {
	case *ast.CallExpr:
		c := exprString(x.Fun)
		return strings.HasSuffix(c, ".Error") || strings.HasPrefix(c, "fmt.Sprint")
	case *ast.BinaryExpr:
		return textOfError(x.X) || textOfError(x.Y)
	}
	return false
}

// safeString is whether e is a report value's String(): x.String() where
// x is a call into report or a variable the guard cannot see the type of
// but whose name says Safe (msg, safe).
func safeString(e ast.Expr) bool {
	c, ok := e.(*ast.CallExpr)
	if !ok {
		return false
	}
	s, ok := c.Fun.(*ast.SelectorExpr)
	if !ok || s.Sel.Name != "String" {
		return false
	}
	if inner, ok := s.X.(*ast.CallExpr); ok {
		return strings.HasPrefix(exprString(inner.Fun), "report.")
	}
	n := exprString(s.X)
	return n == "msg" || n == "safe"
}

// The catalogue reads lines and the GPU status parser reads the bounded
// stderr tail. Each returns typed codes or a validated status only.
var captureReaders = map[string]bool{"captureCodes": true, "capturedResult": true}

// captureVars are fd's variables assigned a toollog.NewCapture, and its
// parameters of type *toollog.Capture (none in a captureReader).
func captureVars(fd *ast.FuncDecl) map[string]bool {
	out := map[string]bool{}
	if !captureReaders[fd.Name.Name] {
		for _, fl := range fd.Type.Params.List {
			if exprString(fl.Type) == "*toollog.Capture" {
				for _, n := range fl.Names {
					out[n.Name] = true
				}
			}
		}
	}
	ast.Inspect(fd.Body, func(n ast.Node) bool {
		if as, ok := n.(*ast.AssignStmt); ok {
			for i, r := range as.Rhs {
				if c, ok := r.(*ast.CallExpr); ok && exprString(c.Fun) == "toollog.NewCapture" && i < len(as.Lhs) {
					out[exprString(as.Lhs[i])] = true
				}
			}
		}
		return true
	})
	return out
}

func parentMap(body ast.Node) map[ast.Node]ast.Node {
	parents := map[ast.Node]ast.Node{}
	var stack []ast.Node
	ast.Inspect(body, func(n ast.Node) bool {
		if n == nil {
			stack = stack[:len(stack)-1]
			return true
		}
		if len(stack) > 0 {
			parents[n] = stack[len(stack)-1]
		}
		stack = append(stack, n)
		return true
	})
	return parents
}

// captureUseOK is whether a use of a Capture variable is one captureUses
// or captureSinks allows, or its declaration.
func captureUseOK(parents map[ast.Node]ast.Node, id *ast.Ident) bool {
	switch p := parents[id].(type) {
	case *ast.AssignStmt:
		for _, l := range p.Lhs {
			if l == id {
				return true // its declaration
			}
		}
	case *ast.SelectorExpr:
		return p.X == id && captureUses[p.Sel.Name]
	case *ast.CallExpr:
		return captureSinks[exprString(p.Fun)]
	}
	return false
}

// TestSinkGuard_CatchesEachBypass runs the guard on a file of bypasses:
// each must be reported.
func TestSinkGuard_CatchesEachBypass(t *testing.T) {
	const src = `package agent

func (a *Agent) podEvent(pod *corev1.Pod, warning bool, reason, format string, args ...any) {}
func (a *Agent) event(obj k8sruntime.Object, warning bool, reason report.Code, fields ...report.Safe) {}
func writeFailure(w http.ResponseWriter, status int, f report.Failure) {}
func setFailure(d map[string]string, key string, s report.Safe) {}
func putEvidence(d map[string]string, key string, s report.Safe) {}
func memberFailure(name report.Safe, f report.Failure) report.Safe { return name }
func spanFailed(span trace.Span, s report.Safe) {}
func spanNoted(span trace.Span, s report.Safe) {}
func writeRedirect(w http.ResponseWriter, backend BackendKind) {}
func (a *Agent) nodeEvent(warning bool, reason report.Code, fields ...report.Safe) {}
func failedStart(pod *corev1.Pod) string { return "" }
func (a *Agent) kubeletKill() report.Safe { return report.Safe{} }
func lastLines(s string, n int) string { return s }

func bypass(a *Agent, w http.ResponseWriter, d map[string]string, err error, span trace.Span, cmd *exec.Cmd) {
	a.events.Event(nil, "Warning", "X", err.Error())
	http.Error(w, err.Error(), 500)
	w.WriteHeader(http.StatusBadGateway)
	span.SetStatus(codes.Error, err.Error())
	span.RecordError(err)
	d["reason"] = err.Error()
	d[groupLastRestoreFailureKey] = "x"
	out, _ := cmd.CombinedOutput()
	_ = report.Name(err.Error())
	_ = report.Reason(fmt.Sprintf("%s", out))
	_ = corev1.Event{Message: err.Error()}
	c := toollog.NewCapture(1)
	_ = fmt.Errorf("%s", c)
	log.Info(c.Bytes())
	writeJSONStatus(w, 502, err)
}

func readsLines(c *toollog.Capture) string {
	var out []byte
	c.Lines(func(l []byte) { out = append(out, l...) })
	return string(out)
}

func fine(w http.ResponseWriter, d map[string]string, fields logrus.Fields, c *exec.Cmd) {
	w.WriteHeader(http.StatusOK)
	fields["reason"] = "x"
	cap := toollog.NewCapture(1)
	c.Stdout = cap.Out()
	_ = cap.Stdout()
	_ = toollog.Write(ref, cap)
	_ = captureCodes(cap)
	_ = tw.WriteHeader(hdr)
	_ = corev1.Event{Message: report.Msg("x").String()}
}

func captureCodes(c *toollog.Capture) []report.Code {
	c.Lines(func(l []byte) {})
	return nil
}

func failedWith(c *toollog.Capture) {
	_ = c.Len()
	_ = captureCodes(c)
	_ = toollog.Write(ref, c)
}
`
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "bypass.go", src, parser.SkipObjectResolution)
	if err != nil {
		t.Fatal(err)
	}
	got := strings.Join(sinkGuardViolations(fset, []*ast.File{f}), "\n")
	for _, want := range []string{
		"sink podEvent takes", "failedStart returns", "lastLines is declared",
		"bypass records an event itself", "bypass writes an HTTP error reply itself", "bypass writes a failure status itself",
		"bypass sets a span's status or error itself", "bypass writes record field \"reason\"", "bypass writes record field groupLastRestoreFailureKey",
		"reads a command's output with CombinedOutput", "hands report.Name an error's text", "hands report.Reason an error's text",
		"sets an Event's message from err.Error", "uses toollog.Capture c", "bypass writes a JSON status reply itself",
		"readsLines uses toollog.Capture c",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("the guard missed %q; it reported:\n%s", want, got)
		}
	}
	if strings.Contains(got, "fine ") || strings.Contains(got, "fine writes") || strings.Contains(got, "fine uses") ||
		strings.Contains(got, "captureCodes uses") || strings.Contains(got, "failedWith uses") {
		t.Errorf("the guard reported an allowed use:\n%s", got)
	}
	if strings.Contains(got, "bypass uses toollog.Capture c other") && strings.Count(got, "uses toollog.Capture c") < 2 {
		t.Errorf("the guard missed one of the Capture's two leaks:\n%s", got)
	}
}
