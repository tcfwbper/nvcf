// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// textSources are the expressions that carry a tool's, a workload's or an
// error's own words: an error's Error(), a Kubernetes Message (a
// condition's, a termination's, an event's), a command's output, a file
// read, a formatted error, and the helpers that return a download's last
// words. None may become an annotation or label value, or the failure
// marker on a model volume.
var textSources = map[string]bool{
	"Error": true, "Message": true, "Output": true, "CombinedOutput": true, "ReadFile": true, "ReadAll": true,
	"Errorf": true, "jobPodLastWords": true, "StagingFailed": true, "terminationSummary": true,
}

// TestAnnotationGuard_ProductionTree: an annotation or label the agent
// writes (a literal map entry under Annotations or Labels, or an
// assignment to X.Annotations[k] or X.Labels[k]) is never built from a
// text source, and the model volume's failure marker is written only by
// markFailedThroughHolder, a typed sink (report.Safe).
func TestAnnotationGuard_ProductionTree(t *testing.T) {
	fset := token.NewFileSet()
	if v := annotationGuardViolations(fset, agentFiles(t, fset)); len(v) > 0 {
		t.Errorf("%d annotation, label or marker writes from a text source (I1):\n%s", len(v), strings.Join(v, "\n"))
	}
}

// The guard finds each shape it is for.
func TestAnnotationGuard_FindsEachShape(t *testing.T) {
	for name, src := range map[string]string{
		"literal entry": `func f(c *Cond) any { return metav1.ObjectMeta{Annotations: map[string]string{"k": c.Message}} }`,
		"index assign":  `func f(p *Pod, err error) { p.Annotations["k"] = "x " + err.Error() }`,
		"label assign":  `func f(p *Pod, b []byte) { p.ObjectMeta.Labels["k"] = string(mustRead(os.ReadFile("x"))) }`,
		"last words":    `func f(c *C, p *Pod) { p.Annotations["k"] = c.jobPodLastWords(nil, nil) }`,
		"marker":        `func g(dst string) { _ = os.WriteFile(filepath.Join(dst, modelvolume.FailedMarkerFile), nil, 0o644) }`,
	} {
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, "x.go", "package agent\n"+src, 0)
		if err != nil {
			t.Fatal(err)
		}
		if v := annotationGuardViolations(fset, []*ast.File{f}); len(v) == 0 {
			t.Errorf("%s: not found", name)
		}
	}
}

func annotationGuardViolations(fset *token.FileSet, files []*ast.File) []string {
	var out []string
	at := func(n ast.Node, what string) {
		p := fset.Position(n.Pos())
		out = append(out, filepath.Base(p.Filename)+":"+strconv.Itoa(p.Line)+": "+what)
	}
	tainted := func(e ast.Expr) string {
		found := ""
		ast.Inspect(e, func(n ast.Node) bool {
			switch x := n.(type) {
			case *ast.SelectorExpr:
				if textSources[x.Sel.Name] {
					found = x.Sel.Name
				}
			case *ast.Ident:
				if textSources[x.Name] {
					found = x.Name
				}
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
			if !ok || fd.Body == nil {
				continue
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch x := n.(type) {
				case *ast.KeyValueExpr:
					if !isMeta(x.Key) {
						return true
					}
					if src := tainted(x.Value); src != "" {
						at(x, fd.Name.Name+": an annotation or label from "+src)
					}
				case *ast.AssignStmt:
					for i, l := range x.Lhs {
						ix, ok := l.(*ast.IndexExpr)
						if !ok || !isMeta(ix.X) || i >= len(x.Rhs) {
							continue
						}
						if src := tainted(x.Rhs[i]); src != "" {
							at(x, fd.Name.Name+": an annotation or label from "+src)
						}
					}
				case *ast.CallExpr:
					if exprString(x.Fun) == "os.WriteFile" && len(x.Args) > 0 && fd.Name.Name != "markFailedThroughHolder" {
						marker := false
						ast.Inspect(x.Args[0], func(n ast.Node) bool {
							if s, ok := n.(*ast.SelectorExpr); ok && s.Sel.Name == "FailedMarkerFile" {
								marker = true
							}
							return !marker
						})
						if marker {
							at(x, fd.Name.Name+": the failure marker written outside markFailedThroughHolder")
						}
					}
				}
				return true
			})
		}
	}
	return out
}
