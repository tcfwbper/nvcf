// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The static guard of invariant I1 for tenant text, and of the agent's
// untyped sink, its log (docs/design/FAILURE-VISIBILITY.md).
//
// Tenant text keeps to tenant_text.go: a pod's log is read by
// scanTenantLog only, which checks the pod's UID before and after the
// read and hands each line to countSignatures only; a termination's or an
// event's Message is read in tenant_text.go only (or as scanText's
// argument), save by the readers of nvsnap's own containers' and
// services' messages (ownMessageReaders); and the derived types that hold
// what is kept of it are made by their constructors only.
//
// The agent's log redacts (I4): no logger is built but through
// redact.NewLogger, the standard logger and the flag parser's output are
// made to redact, nothing prints to the process's output around them, and
// a span is named by a literal or a constant.

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var (
	// ownMessageReaders read a Message that is nvsnap's own, or its
	// services': the etcd gateway's errors, a Job's or pod's condition set
	// by a controller, and the termination messages of nvsnap's own
	// containers (the model volume populator, the model cache's init, the
	// rails fetch).
	ownMessageReaders = map[string]bool{
		"identity_etcd_client.go:Error": true, "identity_etcd_client.go:postFrom": true, "identity_etcd_client.go:Grant": true,
		"identity_etcd_client.go:KeepAlive": true, "identity_etcd_client.go:Revoke": true,
		"modelvolume_controller.go:handleJob": true, "modelvolume_controller.go:failJob": true,
		"modelvolume_controller.go:jobPodLastWords": true, "modelvolume_controller.go:recordJobBytes": true,
		"node_model_cache.go:handlePod": true, "node_model_cache.go:countInit": true,
		"rails_fetch.go:podUnschedulable": true, "rails_fetch.go:terminationSummary": true,
	}
	// derivedMakers are the only makers of the derived types of
	// tenant_text.go from a value that is not a constant ("" for none).
	derivedMakers = map[string]string{"kubeName": "kubeNameOf", "kubeReason": "kubeReasonOf", "sigID": "", "word": ""}
	// lineReaders are the bufio.Reader methods scanTenantLog may read a
	// log with: each returns the line, which tenantBytesEscape tracks.
	lineReaders = map[string]bool{"ReadSlice": true, "ReadBytes": true, "ReadString": true, "ReadLine": true}
)

func tenantGuardViolations(fset *token.FileSet, files []*ast.File) []string {
	var out []string
	bad := func(n ast.Node, what string) {
		out = append(out, fset.Position(n.Pos()).String()+": "+what)
	}
	consts := map[string]bool{}
	for _, f := range files {
		for _, decl := range f.Decls {
			if gd, ok := decl.(*ast.GenDecl); ok && gd.Tok == token.CONST {
				for _, sp := range gd.Specs {
					for _, n := range sp.(*ast.ValueSpec).Names {
						consts[n.Name] = true
					}
				}
			}
		}
	}
	for _, f := range files {
		file := filepath.Base(fset.Position(f.Pos()).Filename)
		for _, im := range f.Imports {
			if im.Path.Value == `"log"` {
				bad(im.Path, "the standard library's log package, whose output nothing redacts")
			}
		}
		for _, decl := range f.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			name := fn.Name.Name
			parents := parentMap(fn.Body)
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				switch x := n.(type) {
				case *ast.CallExpr:
					sel, isSel := x.Fun.(*ast.SelectorExpr)
					if isSel && sel.Sel.Name == "GetLogs" && name != "scanTenantLog" {
						bad(x, "pod log read outside scanTenantLog")
					}
					if isSel && isIdent(sel.X, "fmt") {
						to := ""
						if len(x.Args) > 0 {
							if s, ok := x.Args[0].(*ast.SelectorExpr); ok && isIdent(s.X, "os") {
								to = s.Sel.Name
							}
						}
						if strings.HasPrefix(sel.Sel.Name, "Print") || (strings.HasPrefix(sel.Sel.Name, "Fprint") && (to == "Stderr" || to == "Stdout")) {
							bad(x, "printed to the process's output without redact: fmt."+sel.Sel.Name)
						}
					}
					if isSel && sel.Sel.Name == "Start" && isSelectorCall(sel.X, "Tracer") && len(x.Args) > 1 {
						_, lit := x.Args[1].(*ast.BasicLit)
						if id, isID := x.Args[1].(*ast.Ident); !lit && !(isID && consts[id.Name]) {
							bad(x, "span named at run time (its name must be a literal or a constant)")
						}
					}
					if id, ok := ast.Unparen(x.Fun).(*ast.Ident); ok && len(x.Args) == 1 {
						maker, derived := derivedMakers[id.Name]
						_, lit := x.Args[0].(*ast.BasicLit)
						if derived && !lit && (maker == "" || name != maker) {
							switch {
							case id.Name == "sigID":
								bad(x, "sigID made outside the catalogue")
							case maker == "":
								bad(x, id.Name+" made outside a constant")
							default:
								bad(x, id.Name+" made outside its constructor "+maker)
							}
						}
					}
					if isSel && isIdent(sel.X, "logrus") && sel.Sel.Name == "New" {
						bad(x, "logger built without redact: logrus.New (use redact.NewLogger)")
					}
				case *ast.CompositeLit:
					if sel, ok := x.Type.(*ast.SelectorExpr); ok && isIdent(sel.X, "logrus") && sel.Sel.Name == "Logger" {
						bad(x, "logger built without redact: a logrus.Logger literal (use redact.NewLogger)")
					}
				case *ast.SelectorExpr:
					if x.Sel.Name == "Message" && file != "tenant_text.go" && !ownMessageReaders[file+":"+name] && !written(parents, x) && !isArgOf(parents, x, "scanText") {
						bad(x, "tenant text (a termination's or an event's Message) read outside tenant_text.go")
					}
				}
				return true
			})
			if name == "New" && fn.Recv == nil && file != "main.go" && !agentLogFromFactory(fn.Body) {
				bad(fn, "New does not give the Agent (its log field) the logger newAgentLogger built")
			}
			if name == "scanTenantLog" && !uidChecksBracketRead(fn.Body) {
				bad(fn, "scanTenantLog does not check the pod's UID before and after its read (samePod)")
			}
			if name == "scanTenantLog" {
				for _, v := range tenantBytesEscape(fn.Body, parents) {
					bad(v.n, v.what)
				}
			}
			if name == "main" && fn.Recv == nil && !(callsSelector(fn.Body, "redact", "Install") && callsSelector(fn.Body, "logrus", "StandardLogger")) {
				bad(fn, "main does not make the standard logger redact (redact.Install(logrus.StandardLogger()))")
			}
			if name == "main" && fn.Recv == nil && !(callsSelector(fn.Body, "redact", "Writer") && countCalls(fn.Body, "SetOutput") > 0) {
				bad(fn, "main does not redact the flag parser's output (flag.CommandLine.SetOutput(redact.Writer(...)))")
			}
			if name == "newAgentLogger" && !callsSelector(fn.Body, "redact", "NewLogger") {
				bad(fn, "newAgentLogger does not use redact.NewLogger")
			}
			if name == "newAgentLogger" && !(callsSelector(fn.Body, "redact", "Install") && callsSelector(fn.Body, "logrus", "StandardLogger")) {
				bad(fn, "newAgentLogger does not make the standard logger redact (redact.Install(logrus.StandardLogger()))")
			}
		}
	}
	return out
}

// The agent's package and its binary keep tenant text to tenant_text.go,
// and build every logger to redact.
func TestTenantGuard_ProductionTree(t *testing.T) {
	fset := token.NewFileSet()
	files := agentFiles(t, fset)
	cmd, err := filepath.Glob("../../cmd/agent/*.go")
	if err != nil || len(cmd) == 0 {
		t.Fatalf("cmd/agent's sources are not here (%v): the guard must scan them", err)
	}
	sawMain, sawLogger := false, false
	for _, p := range cmd {
		if strings.HasSuffix(p, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, p, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, f)
	}
	for _, f := range files {
		for _, d := range f.Decls {
			if fn, ok := d.(*ast.FuncDecl); ok && fn.Recv == nil {
				sawMain = sawMain || fn.Name.Name == "main"
				sawLogger = sawLogger || fn.Name.Name == "newAgentLogger"
			}
		}
	}
	if !sawMain || !sawLogger {
		t.Fatalf("main (%v) or newAgentLogger (%v) is gone: the guard checks both", sawMain, sawLogger)
	}
	if v := tenantGuardViolations(fset, files); len(v) > 0 {
		t.Errorf("%d violations of tenant text (I1) or the agent's log (I4):\n%s", len(v), strings.Join(v, "\n"))
	}
}

// The guard catches each way around it.
func TestTenantGuard_CatchesEachBypass(t *testing.T) {
	src := `package agent
import "log"
func loggers(s string) {
	_ = &logrus.Logger{Out: os.Stderr}
	_ = logrus.New()
	log.Printf("x %s", s)
	fmt.Println(s)
	fmt.Fprintln(os.Stderr, s)
	fmt.Fprintf(os.Stdout, "%s", s)
	fmt.Fprintln(redact.Writer(os.Stderr), s)
}
func spans(ctx context.Context, s string) {
	_, _ = tracing.Tracer().Start(ctx, s)
	_, _ = tracing.Tracer().Start(ctx, "fine")
	_, _ = tracing.Tracer().Start(ctx, fineSpan)
}
const fineSpan = "fine"
func forge(s string, ev *corev1.Event) {
	_ = kubeName(s)
	_ = (kubeName)(s)
	_ = sigID(s)
	_ = word(s)
	_ = kubeName("literal-ok")
	_ = ev.Message
	_ = scanText(ev.Message)
}
func readLogs(kc kubernetes.Interface) { _, _ = kc.CoreV1().Pods("n").GetLogs("p", nil).Stream(ctx) }
func scanTenantLog(a *Agent, pod *corev1.Pod) logScan {
	var kept string
	r, _ := a.kubeClient.CoreV1().Pods("n").GetLogs("p", nil).Stream(ctx)
	br := bufio.NewReaderSize(r, 10)
	line, _ := br.ReadSlice('\n')
	countSignatures(line, nil)
	kept = string(line)
	_ = r
	var buf [8]byte
	_, _ = br.Read(buf[:])
	return logScan{}
}
func New() { _ = &Agent{log: other} }
func newAgentLogger() {}
func main() {}
`
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "tenant.go", src, 0)
	if err != nil {
		t.Fatal(err)
	}
	got := strings.Join(tenantGuardViolations(fset, []*ast.File{f}), "\n")
	want := []string{
		"tenant.go:2:8: the standard library's log package, whose output nothing redacts",
		"tenant.go:4:7: logger built without redact: a logrus.Logger literal (use redact.NewLogger)",
		"tenant.go:5:6: logger built without redact: logrus.New (use redact.NewLogger)",
		"tenant.go:7:2: printed to the process's output without redact: fmt.Println",
		"tenant.go:8:2: printed to the process's output without redact: fmt.Fprintln",
		"tenant.go:9:2: printed to the process's output without redact: fmt.Fprintf",
		"tenant.go:13:9: span named at run time (its name must be a literal or a constant)",
		"tenant.go:19:6: kubeName made outside its constructor kubeNameOf",
		"tenant.go:20:6: kubeName made outside its constructor kubeNameOf",
		"tenant.go:21:6: sigID made outside the catalogue",
		"tenant.go:22:6: word made outside a constant",
		"tenant.go:24:6: tenant text (a termination's or an event's Message) read outside tenant_text.go",
		"tenant.go:27:49: pod log read outside scanTenantLog",
		"tenant.go:34:16: a tenant log's bytes used other than by countSignatures",
		"tenant.go:35:6: a tenant log's stream used other than by bufio and Close",
		"tenant.go:37:9: a tenant log's reader used other than to read it by line",
		"scanTenantLog does not check the pod's UID before and after its read (samePod)",
		"New does not give the Agent (its log field) the logger newAgentLogger built",
		"newAgentLogger does not use redact.NewLogger",
		"newAgentLogger does not make the standard logger redact (redact.Install(logrus.StandardLogger()))",
		"main does not make the standard logger redact (redact.Install(logrus.StandardLogger()))",
		"main does not redact the flag parser's output (flag.CommandLine.SetOutput(redact.Writer(...)))",
	}
	for _, w := range want {
		if !strings.Contains(got, w) {
			t.Errorf("guard missed %q; got:\n%s", w, got)
		}
	}
	if n := strings.Count(got, "\n") + 1; n != len(want) {
		t.Errorf("guard reported %d violations, want %d (redact.Writer, literals, constants and scanText are allowed):\n%s", n, len(want), got)
	}
}

// scanTenantLog's UID checks bracket its read: two checks both before it,
// or both after it, leave a replacement during the read unseen.
func TestTenantGuard_UIDChecksBracketTheRead(t *testing.T) {
	for name, body := range map[string]string{
		"both before":   `samePod(); samePod(); _ = kc.CoreV1().Pods("n").GetLogs("p", nil)`,
		"both after":    `_ = kc.CoreV1().Pods("n").GetLogs("p", nil); samePod(); samePod()`,
		"bracketed":     `samePod(); _ = kc.CoreV1().Pods("n").GetLogs("p", nil); samePod()`,
		"closure":       `read := func() { _ = kc.CoreV1().Pods("n").GetLogs("p", nil) }; samePod(); read(); samePod()`,
		"closure early": `read := func() { _ = kc.CoreV1().Pods("n").GetLogs("p", nil) }; samePod(); samePod(); read()`,
	} {
		src := "package agent\nfunc scanTenantLog(kc kubernetes.Interface) { " + body + " }\n"
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, "r.go", src, 0)
		if err != nil {
			t.Fatal(err)
		}
		got := strings.Join(tenantGuardViolations(fset, []*ast.File{f}), "\n")
		want := name == "bracketed" || name == "closure"
		if ok := !strings.Contains(got, "scanTenantLog does not check"); ok != want {
			t.Errorf("%s: guard accepted %v, want %v: %s", name, ok, want, got)
		}
	}
}

// agentLogFromFactory is whether body builds an Agent literal whose log
// field is newAgentLogger's logger: the call itself, or a variable only
// ever assigned from it.
func agentLogFromFactory(body ast.Node) bool {
	fromFactory, other := map[string]bool{}, map[string]bool{}
	ast.Inspect(body, func(n ast.Node) bool {
		if as, ok := n.(*ast.AssignStmt); ok && len(as.Lhs) == len(as.Rhs) {
			for i, l := range as.Lhs {
				if id, ok := l.(*ast.Ident); ok {
					if isCallTo(as.Rhs[i], "newAgentLogger") {
						fromFactory[id.Name] = true
					} else {
						other[id.Name] = true
					}
				}
			}
		}
		return true
	})
	found, ok := false, true
	ast.Inspect(body, func(n ast.Node) bool {
		cl, isLit := n.(*ast.CompositeLit)
		if !isLit || !isIdent(cl.Type, "Agent") {
			return true
		}
		for _, el := range cl.Elts {
			if kv, isKV := el.(*ast.KeyValueExpr); isKV && isIdent(kv.Key, "log") {
				found = true
				id, isID := kv.Value.(*ast.Ident)
				ok = ok && (isCallTo(kv.Value, "newAgentLogger") || (isID && fromFactory[id.Name] && !other[id.Name]))
			}
		}
		return true
	})
	return found && ok
}

// uidChecksBracketRead is whether body's statements check the pod's UID
// (samePod) before the statement that reads the log and after it: the read
// is a GetLogs call, or a call to a closure that makes one.
func uidChecksBracketRead(body *ast.BlockStmt) bool {
	readers := map[string]bool{}
	ast.Inspect(body, func(n ast.Node) bool {
		if as, ok := n.(*ast.AssignStmt); ok && len(as.Lhs) == len(as.Rhs) {
			for i, l := range as.Lhs {
				if lit, isLit := as.Rhs[i].(*ast.FuncLit); isLit && countCalls(lit, "GetLogs") > 0 {
					readers[identName(l)] = true
				}
			}
		}
		return true
	})
	reads := func(st ast.Stmt) bool {
		found := false
		ast.Inspect(st, func(n ast.Node) bool {
			switch x := n.(type) {
			case *ast.FuncLit:
				return false // a closure defined here reads only when called
			case *ast.CallExpr:
				if sel, ok := x.Fun.(*ast.SelectorExpr); (ok && sel.Sel.Name == "GetLogs") || readers[identName(x.Fun)] {
					found = true
				}
			}
			return !found
		})
		return found
	}
	before, read, after := false, false, false
	for _, st := range body.List {
		switch {
		case reads(st):
			read = read || before
		case countCalls(st, "samePod") > 0 && !read:
			before = true
		case countCalls(st, "samePod") > 0 && read:
			after = true
		}
	}
	return before && read && after
}

// written is whether e is assigned to, not read.
func written(parents map[ast.Node]ast.Node, e ast.Expr) bool {
	switch p := parents[e].(type) {
	case *ast.AssignStmt:
		return slices.Contains(p.Lhs, e)
	case *ast.ValueSpec: // declared: var x []byte
		return slices.ContainsFunc(p.Names, func(n *ast.Ident) bool { return n == e })
	}
	return false
}

// isArgOf is whether e is an argument of a call to fn.
func isArgOf(parents map[ast.Node]ast.Node, e ast.Expr, fn string) bool {
	c, ok := parents[e].(*ast.CallExpr)
	return ok && isIdent(c.Fun, fn) && slices.Contains(c.Args, e)
}

type escape struct {
	n    ast.Node
	what string
}

// tenantBytesEscape lists where scanTenantLog's body uses a log's bytes
// (a line read from it) other than by counting its signatures, or its
// stream or reader other than to read it.
func tenantBytesEscape(body ast.Node, parents map[ast.Node]ast.Node) []escape {
	kinds := map[string]string{} // variable: "bytes", "stream" or "reader"
	ast.Inspect(body, func(n ast.Node) bool {
		as, ok := n.(*ast.AssignStmt)
		if !ok || len(as.Rhs) != 1 {
			return true
		}
		kind := ""
		switch {
		case isSelectorCall(as.Rhs[0], "ReadSlice"), isSelectorCall(as.Rhs[0], "ReadBytes"), isSelectorCall(as.Rhs[0], "ReadString"),
			isSelectorCall(as.Rhs[0], "ReadLine"), isSelectorCall(as.Rhs[0], "ReadAll"), isSelectorCall(as.Rhs[0], "DoRaw"):
			kind = "bytes"
		case isSelectorCall(as.Rhs[0], "Stream"):
			kind = "stream"
		case isSelectorCall(as.Rhs[0], "NewReaderSize"), isSelectorCall(as.Rhs[0], "NewReader"), isSelectorCall(as.Rhs[0], "NewScanner"):
			kind = "reader"
		}
		if kind != "" {
			if id, ok := as.Lhs[0].(*ast.Ident); ok && id.Name != "_" {
				kinds[id.Name] = kind
			}
		}
		return true
	})
	var out []escape
	ast.Inspect(body, func(n ast.Node) bool {
		id, ok := n.(*ast.Ident)
		if !ok || kinds[id.Name] == "" || written(parents, id) {
			return true
		}
		p := parents[id]
		switch kinds[id.Name] {
		case "bytes":
			if c, ok := p.(*ast.CallExpr); ok && (isIdent(c.Fun, "countSignatures") || isIdent(c.Fun, "len")) {
				return true
			}
			out = append(out, escape{id, "a tenant log's bytes used other than by countSignatures"})
		case "stream":
			if c, ok := p.(*ast.CallExpr); ok && (isSelectorCall(c, "NewReaderSize") || isSelectorCall(c, "NewReader")) {
				return true
			}
			if sel, ok := p.(*ast.SelectorExpr); ok && sel.Sel.Name == "Close" {
				return true
			}
			out = append(out, escape{id, "a tenant log's stream used other than by bufio and Close"})
		case "reader":
			// Only the line readers, whose result is tracked as bytes above:
			// Read, Peek and the like fill a buffer nothing tracks.
			if sel, ok := p.(*ast.SelectorExpr); ok && lineReaders[sel.Sel.Name] {
				return true
			}
			out = append(out, escape{id, "a tenant log's reader used other than to read it by line"})
		}
		return true
	})
	return out
}

// isSelectorCall is whether e calls a method named name: x.Name(...).
func isSelectorCall(e ast.Expr, name string) bool {
	c, ok := e.(*ast.CallExpr)
	if !ok {
		return false
	}
	sel, ok := c.Fun.(*ast.SelectorExpr)
	return ok && sel.Sel.Name == name
}

func identName(e ast.Expr) string {
	if id, ok := e.(*ast.Ident); ok {
		return id.Name
	}
	return ""
}

func isIdent(e ast.Expr, name string) bool {
	id, ok := e.(*ast.Ident)
	return ok && id.Name == name
}

func isCallTo(e ast.Expr, name string) bool {
	c, ok := e.(*ast.CallExpr)
	return ok && isIdent(c.Fun, name)
}

// countCalls is how many calls body makes to name, as f(...) or x.f(...).
func countCalls(body ast.Node, name string) int {
	n := 0
	ast.Inspect(body, func(node ast.Node) bool {
		if c, ok := node.(*ast.CallExpr); ok {
			if isIdent(c.Fun, name) {
				n++
			} else if sel, ok := c.Fun.(*ast.SelectorExpr); ok && sel.Sel.Name == name {
				n++
			}
		}
		return true
	})
	return n
}

func callsSelector(body ast.Node, pkg, name string) bool {
	found := false
	ast.Inspect(body, func(n ast.Node) bool {
		if c, ok := n.(*ast.CallExpr); ok {
			if sel, ok := c.Fun.(*ast.SelectorExpr); ok && isIdent(sel.X, pkg) && sel.Sel.Name == name {
				found = true
			}
		}
		return !found
	})
	return found
}
