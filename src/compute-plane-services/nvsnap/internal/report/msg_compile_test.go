// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package report_test

// A string variable, an error's text or a struct literal cannot become a
// report.Safe: the type checker refuses them. Each snippet is type-checked
// in this process (go/parser, go/types) against the report package,
// itself type-checked from its source file (report.go, a data dependency
// under bazel): no go tool and no go.mod, so it runs the same under go
// test and in the bazel sandbox, and never skips. Each must fail for the
// reason named, and the control, constants only, must pass.
//
// The standard library's source is not in the bazel sandbox, so the
// packages report.go imports are empty here: report.go's own errors (its
// uses of time, json, ...) are expected and ignored. What the snippets use
// is checked to be fully typed first (reportAPI), so an import the
// checker could not see never makes a snippet pass.

import (
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"strings"
	"testing"
)

const reportPath = "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"

// emptyImporter gives each standard library package report.go imports as
// an empty, complete package.
type emptyImporter struct{}

func (emptyImporter) Import(path string) (*types.Package, error) {
	p := types.NewPackage(path, path[strings.LastIndex(path, "/")+1:])
	p.MarkComplete()
	return p, nil
}

// reportPackage is the report package type-checked from report.go.
func reportPackage(t *testing.T, fset *token.FileSet) *types.Package {
	t.Helper()
	src, err := os.ReadFile("report.go")
	if err != nil {
		t.Fatalf("report.go (a data dependency of this test under bazel): %v", err)
	}
	f, err := parser.ParseFile(fset, "report.go", src, 0)
	if err != nil {
		t.Fatal(err)
	}
	conf := types.Config{Importer: emptyImporter{}, Error: func(error) {}}
	pkg, _ := conf.Check(reportPath, fset, []*ast.File{f}, nil)
	if pkg == nil {
		t.Fatal("report.go did not type-check at all")
	}
	return pkg
}

// reportAPI fails the test unless every report name the snippets use is
// declared and fully typed: an invalid type would let a snippet pass.
func reportAPI(t *testing.T, pkg *types.Package) {
	t.Helper()
	for _, name := range []string{"Msg", "Safe", "Join", "Int"} {
		obj := pkg.Scope().Lookup(name)
		if obj == nil {
			t.Fatalf("report.%s is not declared", name)
		}
		if s := types.TypeString(obj.Type(), nil); strings.Contains(s, "invalid type") {
			t.Fatalf("report.%s is not fully typed here: %s", name, s)
		}
	}
	if st, ok := pkg.Scope().Lookup("Safe").Type().Underlying().(*types.Struct); !ok || st.NumFields() == 0 {
		t.Fatal("report.Safe is not a struct with fields here")
	}
}

// pkgImporter gives the report package from source; nothing else.
type pkgImporter struct{ report *types.Package }

func (i pkgImporter) Import(path string) (*types.Package, error) {
	if path == reportPath {
		return i.report, nil
	}
	return nil, errors.New("the snippets import only report")
}

// checkSnippet type-checks a function returning a report.Safe with body,
// and returns its errors.
func checkSnippet(t *testing.T, body string) string {
	t.Helper()
	fset := token.NewFileSet()
	rep := reportPackage(t, fset)
	reportAPI(t, rep)
	src := `package snippet

import "` + reportPath + `"

func F() report.Safe {
` + body + `
}
`
	f, err := parser.ParseFile(fset, "snippet.go", src, 0)
	if err != nil {
		t.Fatal(err)
	}
	var errs []string
	conf := types.Config{Importer: pkgImporter{rep}, Error: func(err error) { errs = append(errs, err.Error()) }}
	_, _ = conf.Check("snippet", fset, []*ast.File{f}, nil)
	return strings.Join(errs, "\n")
}

func TestMsg_RefusesAnythingButAConstant(t *testing.T) {
	for _, c := range []struct{ name, body, why string }{
		{"string variable", `s := "x"
	return report.Msg(s)`, "cannot use s"},
		{"error text", `var e error
	return report.Msg(e.Error())`, "cannot use e.Error()"},
		{"string typed constant", `const s string = "x"
	return report.Msg(s)`, "cannot use s"},
		{"struct literal", `return report.Safe{s: "x"}`, "unexported field s"},
		{"conversion", `return report.Safe(struct{ s string }{"x"})`, "cannot convert"},
	} {
		t.Run(c.name, func(t *testing.T) {
			errs := checkSnippet(t, c.body)
			if errs == "" {
				t.Fatalf("it type-checked: a %s became a report.Safe", c.name)
			}
			if !strings.Contains(errs, c.why) {
				t.Errorf("it failed, but not for %q:\n%s", c.why, errs)
			}
		})
	}
}

func TestMsg_TakesConstants(t *testing.T) {
	if errs := checkSnippet(t, `const fixed = "the agent's own words"
	return report.Join(report.Msg(fixed), report.Msg("a literal"), report.Int(3))`); errs != "" {
		t.Fatalf("constants did not type-check:\n%s", errs)
	}
}
