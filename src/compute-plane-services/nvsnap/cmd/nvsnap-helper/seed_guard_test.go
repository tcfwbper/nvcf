// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"embed"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"slices"
	"strings"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/siteguard"
)

// The helper's own sources, read by the guard below.
//
//go:embed *.go
var helperSources embed.FS

// pathWrites are the calls that change the filesystem through a path:
// every component of it is resolved again, through any link, at the call.
// The seed changes the destination only through descriptors (copy.go).
var pathWrites = map[string][]string{
	"os": {"Chmod", "Chown", "Lchown", "Chtimes", "Rename", "Symlink", "Link", "Remove", "RemoveAll",
		"Mkdir", "MkdirAll", "MkdirTemp", "CreateTemp", "WriteFile", "Create", "Truncate", "OpenFile"},
	"syscall": {"Chmod", "Chown", "Lchown", "Rename", "Symlink", "Link", "Unlink", "Rmdir", "Mkdir",
		"Creat", "Truncate", "Utimes", "UtimesNano", "Open"},
	"unix": {"Chmod", "Chown", "Lchown", "Rename", "Symlink", "Link", "Unlink", "Rmdir", "Mkdir",
		"Creat", "Truncate", "Utimes", "UtimesNano", "Lutimes", "Open", "Mknod"},
}

// atCwd are the *at calls that, given AT_FDCWD, resolve a path.
var atCwd = []string{"Fchmodat", "Fchownat", "Mkdirat", "Renameat", "Renameat2", "Symlinkat", "Linkat",
	"Unlinkat", "Openat", "Openat2", "UtimesNanoAt", "Mknodat"}

// writeFlags are the open flags that make an open a write.
var writeFlags = []string{"O_WRONLY", "O_RDWR", "O_CREATE", "O_CREAT", "O_TRUNC", "O_APPEND"}

// seedPathWrites lists every path-based write in the functions the seed
// command reaches (seedCmd and what it calls, by name, in files): an open
// for reading and a chmod of a descriptor's /proc/self/fd link are not.
func seedPathWrites(t *testing.T, files map[string][]byte) []string {
	t.Helper()
	fset := token.NewFileSet()
	funcs := map[string][]*ast.FuncDecl{}
	for name, src := range files {
		f, err := parser.ParseFile(fset, name, src, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range f.Decls {
			if fd, ok := d.(*ast.FuncDecl); ok {
				funcs[fd.Name.Name] = append(funcs[fd.Name.Name], fd)
			}
		}
	}
	if len(funcs["seedCmd"]) == 0 {
		t.Fatal("no seedCmd in the helper's sources")
	}
	reached, queue := map[string]bool{"seedCmd": true}, []string{"seedCmd"}
	var found []string
	for len(queue) > 0 {
		name := queue[0]
		queue = queue[1:]
		for _, fd := range funcs[name] {
			local := localNames(fd)
			ast.Inspect(fd, func(n ast.Node) bool {
				switch x := n.(type) {
				case *ast.Ident:
					if _, ok := funcs[x.Name]; ok && !local[x.Name] && !reached[x.Name] {
						reached[x.Name] = true
						queue = append(queue, x.Name)
					}
				case *ast.CallExpr:
					if w := pathWrite(x); w != "" {
						found = append(found, fset.Position(x.Pos()).String()+": "+w+" in "+fd.Name.Name)
					}
				}
				return true
			})
		}
	}
	slices.Sort(found)
	return found
}

// localNames are the names fd declares itself (parameters, results,
// variables, those of its function literals included): such a name is
// not a reference to a function of the package.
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

// pathWrite names the path-based write call c is, or "".
func pathWrite(c *ast.CallExpr) string {
	sel, ok := c.Fun.(*ast.SelectorExpr)
	if !ok {
		return ""
	}
	pkg, ok := sel.X.(*ast.Ident)
	if !ok {
		return ""
	}
	name := pkg.Name + "." + sel.Sel.Name
	hasWriteFlag := func(e ast.Expr) bool {
		w := false
		ast.Inspect(e, func(n ast.Node) bool {
			if s, ok := n.(*ast.SelectorExpr); ok && slices.Contains(writeFlags, s.Sel.Name) {
				w = true
			}
			return true
		})
		return w
	}
	if slices.Contains(pathWrites[pkg.Name], sel.Sel.Name) {
		switch sel.Sel.Name {
		case "OpenFile", "Open":
			if len(c.Args) >= 2 && !hasWriteFlag(c.Args[1]) {
				return "" // a read
			}
		}
		return name
	}
	if (pkg.Name == "unix" || pkg.Name == "syscall") && slices.Contains(atCwd, sel.Sel.Name) && len(c.Args) >= 2 {
		if d, ok := c.Args[0].(*ast.SelectorExpr); ok && d.Sel.Name == "AT_FDCWD" {
			if call, ok := c.Args[1].(*ast.CallExpr); ok && len(call.Args) > 0 {
				if lit, ok := call.Args[0].(*ast.BasicLit); ok && strings.HasPrefix(lit.Value, `"/proc/self/fd/`) {
					return "" // a descriptor, through its magic link
				}
			}
			if (sel.Sel.Name == "Openat" || sel.Sel.Name == "Openat2") && len(c.Args) >= 3 && !hasWriteFlag(c.Args[2]) {
				return ""
			}
			return name + "(AT_FDCWD)"
		}
	}
	return ""
}

func helperSourceFiles(t *testing.T) map[string][]byte {
	t.Helper()
	files := map[string][]byte{}
	err := fs.WalkDir(helperSources, ".", func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || strings.HasSuffix(p, "_test.go") {
			return err
		}
		b, err := helperSources.ReadFile(p)
		files[p] = b
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return files
}

// S1 guard: nothing the seed command reaches changes the filesystem
// through a path. Every write into a destination goes through the
// descriptor-confined writer (copy.go).
func TestS1GuardNoPathBasedWritesInTheSeed(t *testing.T) {
	if found := seedPathWrites(t, helperSourceFiles(t)); len(found) > 0 {
		t.Errorf("path-based writes in the seed:\n  %s", strings.Join(found, "\n  "))
	}
}

// The guard sees what it is meant to: a path-based chmod, rename, mkdir,
// write-open or AT_FDCWD write added to a function the seed reaches.
func TestS1GuardCatchesAPathBasedWrite(t *testing.T) {
	for _, call := range []string{
		`_ = os.Chmod(p, 0o777)`, `_ = os.Rename(p, p)`, `_ = os.MkdirAll(p, 0o777)`, `_ = syscall.Chmod(p, 0)`,
		`_, _ = os.OpenFile(p, os.O_WRONLY|os.O_CREATE, 0)`, `_ = unix.Fchmodat(unix.AT_FDCWD, p, 0, 0)`,
		`_ = os.RemoveAll(p)`, `_ = os.Symlink(p, p)`,
	} {
		src := "package main\nfunc seedCmd(args []string) { helper(\"x\") }\nfunc helper(p string) {\n" + call + "\n}\n"
		if found := seedPathWrites(t, map[string][]byte{"m.go": []byte(src)}); len(found) != 1 {
			t.Errorf("%s: the guard found %v", call, found)
		}
	}
	src := "package main\nfunc seedCmd(args []string) { helper(\"x\") }\nfunc helper(p string) {\n" +
		"_, _ = os.OpenFile(p, os.O_RDONLY|syscall.O_NOFOLLOW, 0)\n_ = unix.Fchmodat(unix.AT_FDCWD, fmt.Sprintf(\"/proc/self/fd/%d\", 3), 0, 0)\n}\n"
	if found := seedPathWrites(t, map[string][]byte{"m.go": []byte(src)}); len(found) != 0 {
		t.Errorf("reads and descriptor chmods are not writes by path: %v", found)
	}
}

// S2b guard: the seed installs a capture only as CheckManifest, the
// agent's own judgment before it publishes, allows.
func TestS2bGuardSeedCallsCheckManifest(t *testing.T) {
	missing, err := siteguard.Unreached(helperSourceFiles(t), []string{"seedGeneration"}, []string{"CheckManifest"})
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range missing {
		t.Error(m)
	}
}
