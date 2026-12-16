// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package modelvolume

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// TestFailureRecord_TakesOnlySafe: the failure record is read off the node
// (an annotation of a ConfigMap), so RecordFailure takes its reason as a
// report.Safe, and no annotation or label this package writes is built
// from a text source: an error's Error(), a Kubernetes Message, a
// command's output, a file read or a formatted string.
func TestFailureRecord_TakesOnlySafe(t *testing.T) {
	names, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	sort.Strings(names)
	fset := token.NewFileSet()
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
	// Under bazel the sources are the test's data (:go_srcs); without them,
	// or without RecordFailure, the guard would pass on nothing.
	found := false
	for _, f := range files {
		for _, d := range f.Decls {
			if fd, ok := d.(*ast.FuncDecl); ok && fd.Name.Name == "RecordFailure" {
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("RecordFailure not found in %d source files (data :go_srcs under bazel)", len(files))
	}
	if v := recordGuardViolations(fset, files); len(v) > 0 {
		t.Errorf("%d violations:\n%s", len(v), strings.Join(v, "\n"))
	}
}

// The guard finds each shape it is for.
func TestFailureRecord_GuardFindsEachShape(t *testing.T) {
	for name, src := range map[string]string{
		"string reason": `func (p *Provisioner) RecordFailure(ctx context.Context, uri, reason string) error { return nil }`,
		"message":       `func f(c *Cond) any { return metav1.ObjectMeta{Annotations: map[string]string{"k": c.Message}} }`,
		"error text":    `func f(p *Pod, err error) { p.Annotations["k"] = err.Error() }`,
		"formatted":     `func f(p *Pod, s string) { p.Labels["k"] = fmt.Sprintf("%s", s) }`,
	} {
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, "x.go", "package modelvolume\n"+src, 0)
		if err != nil {
			t.Fatal(err)
		}
		if v := recordGuardViolations(fset, []*ast.File{f}); len(v) == 0 {
			t.Errorf("%s: not found", name)
		}
	}
}

func recordGuardViolations(fset *token.FileSet, files []*ast.File) []string {
	sources := map[string]bool{"Error": true, "Message": true, "Output": true, "CombinedOutput": true,
		"ReadFile": true, "ReadAll": true, "Errorf": true, "Sprintf": true}
	var out []string
	at := func(n ast.Node, what string) { out = append(out, fset.Position(n.Pos()).String()+": "+what) }
	tainted := func(e ast.Expr) string {
		found := ""
		ast.Inspect(e, func(n ast.Node) bool {
			if s, ok := n.(*ast.SelectorExpr); ok && sources[s.Sel.Name] {
				found = s.Sel.Name
			}
			return found == ""
		})
		return found
	}
	isMeta := func(e ast.Expr) bool {
		switch x := e.(type) {
		case *ast.Ident:
			return x.Name == "Annotations" || x.Name == "Labels"
		case *ast.SelectorExpr:
			return x.Sel.Name == "Annotations" || x.Sel.Name == "Labels"
		}
		return false
	}
	for _, f := range files {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok {
				continue
			}
			if fd.Name.Name == "RecordFailure" {
				ps := fd.Type.Params.List
				last := ps[len(ps)-1]
				if sel, ok := last.Type.(*ast.SelectorExpr); !ok || sel.Sel.Name != "Safe" || len(last.Names) != 1 {
					at(fd, "RecordFailure's reason is not a report.Safe")
				}
			}
			if fd.Body == nil {
				continue
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch x := n.(type) {
				case *ast.KeyValueExpr:
					if isMeta(x.Key) {
						if src := tainted(x.Value); src != "" {
							at(x, fd.Name.Name+": an annotation or label from "+src)
						}
					}
					if id, ok := x.Key.(*ast.Ident); ok && id.Name == "FailedAnnotation" {
						if c, ok := x.Value.(*ast.CallExpr); !ok || !strings.HasSuffix(calleeText(c.Fun), ".String") {
							at(x, fd.Name.Name+": FailedAnnotation is not a report.Safe's String()")
						}
					}
				case *ast.AssignStmt:
					for i, l := range x.Lhs {
						if ix, ok := l.(*ast.IndexExpr); ok && isMeta(ix.X) && i < len(x.Rhs) {
							if src := tainted(x.Rhs[i]); src != "" {
								at(x, fd.Name.Name+": an annotation or label from "+src)
							}
						}
					}
				}
				return true
			})
		}
	}
	return out
}

// calleeText is a callee as source text.
func calleeText(e ast.Expr) string {
	switch x := e.(type) {
	case *ast.Ident:
		return x.Name
	case *ast.SelectorExpr:
		return calleeText(x.X) + "." + x.Sel.Name
	}
	return "?"
}
