// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"go/ast"
	"go/parser"
	"go/token"
	"strconv"
	"strings"
	"testing"
)

// publishEndCalls are the calls that end a restore or declare it
// restored. After beginPublish only the publication (restorePublish) makes
// them: its undo, or its commit. A restore's own code that called one
// there would be a success or failure path written by hand, the class of
// bug the publication removes (restore_publish.go).
var publishEndCalls = map[string]bool{
	"unpublish": true, "endGroup": true, "failRanks": true, "failGroup": true, "failOwned": true,
	"unregisterRestoredPods": true, "deleteRegistrationsOf": true,
	"disposeFailedPlaceholder": true, "disposeFailedPlaceholderIn": true, "markFailed": true,
}

// publishingFuncs are the functions that publish a restore, each by
// file: the group path and the lone-rank path.
var publishingFuncs = []struct{ file, fn, fence string }{
	{"criu_group.go", "restoreGroup", "restoreInstance"},
	{"criu_auto_restore.go", "restore", "restoreForRequest"},
}

// callName is the name a call expression calls: f for f(...) and x.f(...).
func callName(call *ast.CallExpr) string {
	switch f := call.Fun.(type) {
	case *ast.Ident:
		return f.Name
	case *ast.SelectorExpr:
		return f.Sel.Name
	}
	return ""
}

// endCallsAfter lists, in the statements of body after pos, every call
// that ends the restore or observes it restored, with its line.
func endCallsAfter(fset *token.FileSet, body ast.Node, pos token.Pos) []string {
	var out []string
	ast.Inspect(body, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok || call.Pos() < pos {
			return true
		}
		name := callName(call)
		restored := false
		if name == "observeRestore" {
			for _, a := range call.Args {
				if s, ok := a.(*ast.SelectorExpr); ok && s.Sel.Name == "RestoreRestored" {
					restored = true
				}
			}
		}
		if publishEndCalls[name] || restored {
			out = append(out, name+" at line "+strconv.Itoa(fset.Position(call.Pos()).Line))
		}
		return true
	})
	return out
}

// enclosingBlock is the innermost block of fn that holds a statement
// containing pos, and that statement's index.
func enclosingBlock(fn *ast.FuncDecl, pos token.Pos) (*ast.BlockStmt, int) {
	var best *ast.BlockStmt
	idx := -1
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		b, ok := n.(*ast.BlockStmt)
		if !ok || pos < b.Pos() || pos >= b.End() {
			return true
		}
		for i, s := range b.List {
			if s.Pos() <= pos && pos < s.End() {
				best, idx = b, i
			}
		}
		return true
	})
	return best, idx
}

// After beginPublish, no restore code ends the restore or declares it
// restored except through the publication: on both the group path and the
// lone-rank path, every call that does follows beginPublish only inside
// beginPublish's own arguments (the undo and the observation it is given).
// The block that calls beginPublish ends in a return, so nothing after it
// runs once the publication began.
func TestRestorePublish_NoEndingAfterBeginPublishButThroughIt(t *testing.T) {
	for _, pf := range publishingFuncs {
		t.Run(pf.fn, func(t *testing.T) {
			fset := token.NewFileSet()
			f, err := parser.ParseFile(fset, pf.file, nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			var fn *ast.FuncDecl
			for _, d := range f.Decls {
				if x, ok := d.(*ast.FuncDecl); ok && x.Name.Name == pf.fn {
					fn = x
				}
			}
			if fn == nil {
				t.Fatalf("%s has no func %s", pf.file, pf.fn)
			}
			var begin, fence *ast.CallExpr
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				if call, ok := n.(*ast.CallExpr); ok {
					switch callName(call) {
					case "beginPublish":
						if begin == nil {
							begin = call
						}
					case pf.fence:
						fence = call
					}
				}
				return true
			})
			if begin == nil {
				if fence != nil {
					b, i := enclosingBlock(fn, fence.Pos())
					if b != nil {
						rest := &ast.BlockStmt{List: b.List[i:]}
						t.Logf("after the fence (%s, line %d), by hand: %s", pf.fence, fset.Position(fence.Pos()).Line,
							strings.Join(endCallsAfter(fset, rest, fence.End()), ", "))
					}
				}
				t.Fatalf("%s publishes without beginPublish: every success and failure path after the fence is written by hand", pf.fn)
			}
			b, i := enclosingBlock(fn, begin.Pos())
			if b == nil {
				t.Fatal("beginPublish is in no block")
			}
			rest := &ast.BlockStmt{List: b.List[i:]}
			if got := endCallsAfter(fset, rest, begin.End()); len(got) != 0 {
				t.Errorf("%s ends or declares the restore by hand after beginPublish: %s", pf.fn, strings.Join(got, ", "))
			}
			if _, ok := b.List[len(b.List)-1].(*ast.ReturnStmt); !ok {
				t.Errorf("the block of %s that calls beginPublish does not end in a return: code after it may run after the publication", pf.fn)
			}
			var defers int
			for _, s := range b.List[i:] {
				if d, ok := s.(*ast.DeferStmt); ok && callName(d.Call) == "undoUnlessCommitted" {
					defers++
				}
			}
			if defers != 1 {
				t.Errorf("%s: want one deferred undoUnlessCommitted after beginPublish, found %d", pf.fn, defers)
			}
		})
	}
}
