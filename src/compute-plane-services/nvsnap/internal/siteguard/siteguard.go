// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package siteguard checks, for guard tests, that named functions of a
// package reach a call to a named predicate: one rule, called at every
// site that decides by it. A guard test embeds its package's sources and
// lists its sites; a site that stops calling the predicate fails the
// test.
package siteguard

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"slices"
	"strings"
)

// Sources reads the non-test Go files of fsys (a package's embedded
// sources) by name.
func Sources(fsys fs.FS) (map[string][]byte, error) {
	files := map[string][]byte{}
	err := fs.WalkDir(fsys, ".", func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
			return err
		}
		b, err := fs.ReadFile(fsys, p)
		files[p] = b
		return err
	})
	return files, err
}

// Unreached returns each of sites (function or method names declared in
// files) that does not reach, through the package's own functions,
// called or passed by name, a call whose function's name is one of
// preds (a function of the package or a selector such as
// rootfsonly.Unshadowed). A site not declared in files is reported too.
func Unreached(files map[string][]byte, sites, preds []string) ([]string, error) {
	fset := token.NewFileSet()
	funcs := map[string][]*ast.FuncDecl{}
	for name, src := range files {
		f, err := parser.ParseFile(fset, name, src, 0)
		if err != nil {
			return nil, err
		}
		for _, d := range f.Decls {
			if fd, ok := d.(*ast.FuncDecl); ok && fd.Body != nil {
				funcs[fd.Name.Name] = append(funcs[fd.Name.Name], fd)
			}
		}
	}
	var out []string
	for _, site := range sites {
		if len(funcs[site]) == 0 {
			out = append(out, site+": not declared")
			continue
		}
		if !reaches(funcs, site, preds) {
			out = append(out, fmt.Sprintf("%s: never calls %s", site, strings.Join(preds, " or ")))
		}
	}
	return out, nil
}

func reaches(funcs map[string][]*ast.FuncDecl, site string, preds []string) bool {
	seen, queue := map[string]bool{site: true}, []string{site}
	found := false
	for len(queue) > 0 && !found {
		name := queue[0]
		queue = queue[1:]
		for _, fd := range funcs[name] {
			local := localNames(fd)
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch x := n.(type) {
				case *ast.CallExpr:
					var callee string
					qualified := false // a local name cannot shadow a selector
					switch f := x.Fun.(type) {
					case *ast.Ident:
						callee = f.Name
					case *ast.SelectorExpr:
						callee, qualified = f.Sel.Name, true
					}
					if slices.Contains(preds, callee) && (qualified || !local[callee]) {
						found = true
					}
				case *ast.Ident:
					if _, ok := funcs[x.Name]; ok && !local[x.Name] && !seen[x.Name] {
						seen[x.Name] = true
						queue = append(queue, x.Name)
					}
				}
				return !found
			})
		}
	}
	return found
}

// localNames are the names fd declares itself: not references to the
// package's functions.
func localNames(fd *ast.FuncDecl) map[string]bool {
	out := map[string]bool{}
	ast.Inspect(fd, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.Field:
			for _, id := range x.Names {
				out[id.Name] = true
			}
		case *ast.AssignStmt:
			if x.Tok == token.DEFINE {
				for _, e := range x.Lhs {
					if id, ok := e.(*ast.Ident); ok {
						out[id.Name] = true
					}
				}
			}
		case *ast.ValueSpec:
			for _, id := range x.Names {
				out[id.Name] = true
			}
		}
		return true
	})
	return out
}
