// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Every log or work directory the agent names to a tool is in the tool
// log (toollog.NewWork), never under a directory the node serves (I1):
// the argv each builder makes, the builders' source, and the canary
// through the real CRIU invocations, swept while the tool runs.

import (
	"context"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/vishvananda/netns"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// criuLongFlags are CRIU's long flags for the short ones the guards read.
var criuLongFlags = map[string]string{"--images-dir": "-D", "--work-dir": "-W", "--log-file": "-o"}

// criuLogOf is where CRIU writes its log for args: it changes to its work
// directory (-W, else the images directory -D) and opens -o there
// (criu/crtools.c: chdir(opts.work_dir), then log_init(opts.output)). The
// long flags and their joined forms (--work-dir=<dir>) count as the short.
func criuLogOf(args []string) (workDir, logFile string) {
	var d, w, o string
	set := func(flag, v string) {
		switch flag {
		case "-D":
			d = v
		case "-W":
			w = v
		case "-o":
			o = v
		}
	}
	for i := 0; i < len(args); i++ {
		a := args[i]
		if k, v, ok := strings.Cut(a, "="); ok && criuLongFlags[k] != "" {
			set(criuLongFlags[k], v)
			continue
		}
		if short := criuLongFlags[a]; short != "" {
			a = short
		}
		if i+1 < len(args) && (a == "-D" || a == "-W" || a == "-o") {
			set(a, args[i+1])
			i++
		}
	}
	if w == "" {
		w = d
	}
	if filepath.IsAbs(o) {
		return w, o
	}
	return w, filepath.Join(w, o)
}

// toolArgvBuilders are the builders of an argv that names a tool's log or
// work directory, each with the argv it makes for images under a served
// checkpoint directory and a work directory of the tool log.
func toolArgvBuilders(t *testing.T, imgs string) map[string][]string {
	t.Helper()
	ctx := context.Background()
	work := func(step string) *toollog.Work {
		w, err := toollog.NewWork(ctx, step)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(w.Remove)
		return w
	}
	return map[string][]string{
		"pidNSRestoreArgs": pidNSRestoreArgs(imgs, work("restore"), PIDNSRestoreRoot, nil, nil, false, false, "", ""),
		"netUnlockArgs":    netUnlockArgs(42, imgs, work("net-unlock")),
		"netUnlockCmd":     netUnlockCmd(ctx, "/criu-bundle/criu", imgs, work("net-unlock")).Args,
	}
}

// dumpLogCarveOut is the one CRIU log written beside its images: a
// successful dump's dump.log, part of the checkpoint the serve exports
// (docs/design/FAILURE-VISIBILITY.md); a failed dump's is kept in the tool
// log and the checkpoint removed (keepFailedCapture).
const dumpLogCarveOut = "pidNSDumpArgs"

func TestToolArgv_LogsAndWorkDirsInTheToolLog(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(toollog.Configure(root, "n0"))
	served := t.TempDir()
	imgs := filepath.Join(served, "ck1")
	for name, args := range toolArgvBuilders(t, imgs) {
		w, l := criuLogOf(args)
		for what, p := range map[string]string{"work directory": w, "log": l} {
			if !pathUnder(p, filepath.Join(root, toollog.WorkDir)) || pathUnder(p, served) {
				t.Errorf("%s: the %s %s is not in a work directory of the tool log %s: %v", name, what, p, root, args)
			}
		}
	}
	dump := pidNSDumpArgs(7, "/proc/7/root", imgs, "", 1, nil, nil, nil, 0, false, false, 0)
	if _, l := criuLogOf(dump); l != filepath.Join(imgs, "dump.log") {
		t.Errorf("the dump's log is %s: the carve-out names dump.log beside the images", l)
	}
}

// The builders' source: an argv that names CRIU's images (-D or
// --images-dir) names its work directory (-W or --work-dir) as the Dir of
// a *toollog.Work parameter, its log (-o or --log-file) as a plain name in
// it, and no other function builds one; no work directory anywhere else,
// and no joined long flag (--work-dir=<dir>) anywhere.
func TestToolArgv_BuildersTakeTheirWorkFromTheToolLog(t *testing.T) {
	fset := token.NewFileSet()
	if v := toolArgvViolations(fset, agentFiles(t, fset)); len(v) > 0 {
		t.Errorf("%d tool argv outside the tool log:\n%s", len(v), strings.Join(v, "\n"))
	}
}

func toolArgvViolations(fset *token.FileSet, files []*ast.File) []string {
	builders := map[string]bool{"pidNSRestoreArgs": true, "netUnlockArgs": true, "netUnlockCmd": true, dumpLogCarveOut: true}
	var out []string
	bad := func(n ast.Node, f string, a ...any) {
		out = append(out, fset.Position(n.Pos()).String()+": "+fmt.Sprintf(f, a...))
	}
	lit := func(e ast.Expr) (string, bool) {
		b, ok := e.(*ast.BasicLit)
		if !ok || b.Kind != token.STRING {
			return "", false
		}
		s, err := strconv.Unquote(b.Value)
		return s, err == nil
	}
	for _, file := range files {
		for _, d := range file.Decls {
			fn, ok := d.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			workParams := map[string]bool{}
			for _, p := range fn.Type.Params.List {
				if exprString(p.Type) == "*toollog.Work" {
					for _, n := range p.Names {
						workParams[n.Name] = true
					}
				}
			}
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				var elts []ast.Expr
				switch x := n.(type) {
				case *ast.CompositeLit:
					elts = x.Elts
				case *ast.CallExpr:
					elts = x.Args
				default:
					return true
				}
				hasD, hasW := false, false
				for i, e := range elts {
					// A joined long flag (--work-dir=<dir>), literal or
					// built, hides its value from this guard.
					head := e
					for {
						b, ok := head.(*ast.BinaryExpr)
						if !ok {
							break
						}
						head = b.X
					}
					if h, ok := lit(head); ok {
						if k, _, joined := strings.Cut(h, "="); joined && criuLongFlags[k] != "" {
							bad(e, "%s: a joined %s: give the flag and its value apart", fn.Name.Name, k)
							continue
						}
					}
					s, ok := lit(e)
					if !ok {
						continue
					}
					long := s
					if short := criuLongFlags[s]; short != "" {
						s = short
					}
					switch s {
					case ".restore-work":
						bad(e, "%q in %s", s, fn.Name.Name)
					case "-D":
						hasD = true
					case "-W":
						hasW = true
						if fn.Name.Name == dumpLogCarveOut || !builders[fn.Name.Name] {
							bad(e, "-W outside the tool argv builders, in %s", fn.Name.Name)
							continue
						}
						if i+1 >= len(elts) || !isWorkDir(elts[i+1], workParams) {
							bad(e, "%s: -W is not the Dir() of its *toollog.Work parameter", fn.Name.Name)
						}
					case "-o":
						// CRIU's log, after its -D (iptables' -o, an
						// interface, comes without one); --log-file is
						// a log wherever it is.
						if v, ok := "", false; (hasD || long == "--log-file") && i+1 < len(elts) {
							if v, ok = lit(elts[i+1]); !ok || filepath.IsAbs(v) || strings.Contains(v, "/") {
								bad(e, "%s: CRIU's -o is not a plain name in its work directory", fn.Name.Name)
							}
						}
					}
				}
				if hasD && !builders[fn.Name.Name] {
					bad(n, "a CRIU argv (-D) built in %s, not in a tool argv builder", fn.Name.Name)
				}
				if hasD && !hasW && fn.Name.Name != dumpLogCarveOut {
					bad(n, "%s: a CRIU argv without -W: CRIU then logs beside its images", fn.Name.Name)
				}
				return true
			})
		}
	}
	return out
}

// isWorkDir reports whether e is w.Dir() for a *toollog.Work parameter w.
func isWorkDir(e ast.Expr, workParams map[string]bool) bool {
	c, ok := e.(*ast.CallExpr)
	if !ok || len(c.Args) != 0 {
		return false
	}
	s, ok := c.Fun.(*ast.SelectorExpr)
	if !ok || s.Sel.Name != "Dir" {
		return false
	}
	id, ok := s.X.(*ast.Ident)
	return ok && workParams[id.Name]
}

// The guard itself: it finds each shape it is for.
func TestToolArgv_GuardFindsEachShape(t *testing.T) {
	for name, src := range map[string]string{
		"work dir under the checkpoints": `func pidNSRestoreArgs(imgs string, work *toollog.Work) []string { return []string{"-D", imgs, "-W", imgs + "/.restore-work"} }`,
		"no -W":                          `func netUnlockArgs(imgs string, work *toollog.Work) []string { return []string{"-D", imgs, "-o", "net-unlock.log"} }`,
		"a new builder":                  `func lockArgs(imgs string, work *toollog.Work) []string { return []string{"-D", imgs, "-W", work.Dir()} }`,
		"an absolute -o":                 `func netUnlockCmd(imgs string, work *toollog.Work) []string { return []string{"-D", imgs, "-W", work.Dir(), "-o", imgs + "/x.log"} }`,
		"a string work dir":              `func netUnlockCmd(imgs, work string) []string { return []string{"-D", imgs, "-W", work} }`,
		"the old work dir name":          `func f() string { return filepath.Join("x", ".restore-work") }`,
		"long images dir, no work dir":   `func netUnlockArgs(imgs string, work *toollog.Work) []string { return []string{"--images-dir", imgs, "-o", "x.log"} }`,
		"long work dir under the images": `func pidNSRestoreArgs(imgs string, work *toollog.Work) []string { return []string{"--images-dir", imgs, "--work-dir", imgs + "/w"} }`,
		"long log file, absolute":        `func netUnlockCmd(imgs string, work *toollog.Work) []string { return []string{"-D", imgs, "-W", work.Dir(), "--log-file", imgs + "/x.log"} }`,
		"joined images dir":              `func pidNSRestoreArgs(imgs string, work *toollog.Work) []string { return []string{"--images-dir=" + imgs, "-W", work.Dir()} }`,
		"joined work dir literal":        `func f() []string { return []string{"--work-dir=/srv/ck/.w"} }`,
	} {
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, "x.go", "package agent\n"+src, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(name, err)
		}
		if v := toolArgvViolations(fset, []*ast.File{f}); len(v) == 0 {
			t.Errorf("%s: not found", name)
		}
	}
	// CRIU's long flags are its short ones: a builder that uses them right
	// passes.
	ok := `func netUnlockCmd(imgs string, work *toollog.Work) []string { return []string{"--images-dir", imgs, "--work-dir", work.Dir(), "--log-file", "x.log"} }`
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "x.go", "package agent\n"+ok, parser.SkipObjectResolution)
	if err != nil {
		t.Fatal(err)
	}
	if v := toolArgvViolations(fset, []*ast.File{f}); len(v) > 0 {
		t.Errorf("long flags used right: %v", v)
	}
}

// criuLogOf reads CRIU's long flags, and the joined forms, as its short
// ones.
func TestCriuLogOf_LongFlags(t *testing.T) {
	for _, args := range [][]string{
		{"--images-dir", "/i", "--work-dir", "/w", "--log-file", "l"},
		{"--images-dir=/i", "--work-dir=/w", "--log-file=l"},
		{"-D", "/i", "-W", "/w", "-o", "l"},
	} {
		if w, l := criuLogOf(args); w != "/w" || l != "/w/l" {
			t.Errorf("%v: work %s log %s, want /w /w/l", args, w, l)
		}
	}
	if w, l := criuLogOf([]string{"--images-dir", "/i", "--log-file", "l"}); w != "/i" || l != "/i/l" {
		t.Errorf("no work dir: work %s log %s, want the images", w, l)
	}
}

// fakeCRIUTools puts an nsenter on PATH that runs the fake CRIU with the
// arguments after its program (and pidns-restore-exec's CRIU path), and a
// CRIU that writes the canary to its log as CRIU does (-o in -W, else in
// -D), then waits for release and fails.
func fakeCRIUTools(t *testing.T) (criu, started, release string) {
	t.Helper()
	dir := t.TempDir()
	started, release = filepath.Join(dir, "started"), filepath.Join(dir, "release")
	canary := filepath.Join(dir, "canary.txt")
	if err := os.WriteFile(canary, []byte(canaryOutput()), 0o600); err != nil {
		t.Fatal(err)
	}
	criu = filepath.Join(dir, "criu")
	script := fmt.Sprintf(`#!/bin/sh
D=; W=; O=
while [ $# -gt 0 ]; do case "$1" in -D) D=$2; shift;; -W) W=$2; shift;; -o) O=$2; shift;; esac; shift; done
[ -n "$W" ] || W=$D
cd "$W" || exit 9
cat %q > "$O"
cat %q
: > %q
while [ ! -e %q ]; do sleep 0.02; done
exit 1
`, canary, canary, started, release)
	if err := os.WriteFile(criu, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	nsenter := fmt.Sprintf(`#!/bin/sh
while [ "$1" != "--" ]; do shift; done
shift; shift
[ "$1" = pidns-restore-exec ] && shift 2
exec %q "$@"
`, criu)
	bin := filepath.Join(dir, "bin")
	if err := os.MkdirAll(bin, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(bin, "nsenter"), []byte(nsenter), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+":"+os.Getenv("PATH"))
	return criu, started, release
}

// startWorker runs work in a goroutine, with a context the test's cleanup
// cancels. The cleanup is registered before the worker starts: it
// releases the fake CRIU, cancels, and waits for the worker to end, so a
// test that stops early (a whileRunning timeout) leaks neither the worker
// nor the fake process.
func (s *canarySinks) startWorker(release string, work func(ctx context.Context) error) <-chan error {
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	finished := make(chan struct{})
	s.t.Cleanup(func() {
		_ = os.WriteFile(release, nil, 0o600)
		cancel()
		<-finished
	})
	go func() {
		defer close(finished)
		done <- work(ctx)
	}()
	return done
}

// whileRunning waits for the fake CRIU to have written its log, then
// fails if a served directory holds the canary or no tool log does, then
// lets CRIU end.
func (s *canarySinks) whileRunning(started, release string, done <-chan error) error {
	t := s.t
	t.Helper()
	deadline := time.Now().Add(30 * time.Second)
	for {
		if _, err := os.Stat(started); err == nil {
			break
		}
		select {
		case err := <-done:
			t.Fatalf("the tool ended before it wrote its log: %v", err)
		default:
		}
		if time.Now().After(deadline) {
			t.Fatal("the fake CRIU never started")
		}
		time.Sleep(10 * time.Millisecond)
	}
	for _, d := range append(s.a.config.servedDirs(), s.a.config.CheckpointHostDir) {
		if d != "" && canaryInToolLog(t, d) {
			t.Errorf("while CRIU runs, a file under the served directory %s holds the canary", d)
		}
	}
	if !canaryInToolLog(t, filepath.Join(s.a.config.ToolLogDir, toollog.WorkDir)) {
		t.Error("while CRIU runs, its log is not in a work directory of the tool log")
	}
	if err := os.WriteFile(release, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	return <-done
}

// The checkpoint images under the served checkpoint directory.
func canaryImages(t *testing.T, s *canarySinks) string {
	t.Helper()
	imgs := filepath.Join(s.a.config.CheckpointDir, "ck1")
	if err := os.MkdirAll(imgs, 0o755); err != nil {
		t.Fatal(err)
	}
	return imgs
}

// A v2 restore's CRIU (runPIDNSRestoreCRIU, with the argv and work
// directory restoreV2 gives it): its restore.log while it runs and after.
func TestCanary_CRIURestoreLogWhileRunning(t *testing.T) {
	s := newCanarySinks(t)
	_, started, release := fakeCRIUTools(t)
	imgs := canaryImages(t, s)
	ctx := context.Background()
	tw, err := toollog.NewWork(ctx, "restore")
	if err != nil {
		t.Fatal(err)
	}
	defer tw.Remove()
	criuWork, err := openConfinedDir(tw.Dir())
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = criuWork.Close() }()
	args := pidNSRestoreArgs(imgs, tw, PIDNSRestoreRoot, nil, nil, false, false, "", "")
	nsArgs := append([]string{"-t", "1", "-p", "-n", "--", "/agent", "pidns-restore-exec", "/criu-bundle/criu"}, args...)
	stage := t.TempDir()
	done := s.startWorker(release, func(wctx context.Context) error {
		rctx, cancel := context.WithCancel(wctx)
		defer cancel()
		return s.a.runPIDNSRestoreCRIU(wctx, rctx, cancel, nsArgs, nil, PIDNSFDs{}, criuWork, stage, 1, logrus.NewEntry(s.a.log))
	})
	err = s.whileRunning(started, release, done)
	if err == nil {
		t.Fatal("the restore did not fail")
	}
	s.failingThrough(err)
	s.check()
}

// A group restore's net-unlock (netUnlock, as restoreV2 runs it).
func TestCanary_NetUnlockLogWhileRunning(t *testing.T) {
	s := newCanarySinks(t)
	_, started, release := fakeCRIUTools(t)
	imgs := canaryImages(t, s)
	done := s.startWorker(release, func(ctx context.Context) error { return netUnlock(ctx, 1, imgs, logrus.NewEntry(s.a.log)) })
	err := s.whileRunning(started, release, done)
	if err == nil {
		t.Fatal("the net-unlock did not fail")
	}
	s.failingThrough(err)
	s.check()
	if ents, _ := os.ReadDir(filepath.Join(s.a.config.ToolLogDir, toollog.WorkDir)); len(ents) != 0 {
		t.Errorf("the work directory was left: %v", ents)
	}
}

// A dumped source's net-unlock (runNetUnlock, as afterDump runs it).
func TestCanary_NetUnlockSourceLogWhileRunning(t *testing.T) {
	s := newCanarySinks(t)
	criu, started, release := fakeCRIUTools(t)
	imgs := canaryImages(t, s)
	f, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	done := s.startWorker(release, func(ctx context.Context) error {
		return runNetUnlock(ctx, netns.NsHandle(f.Fd()), criu, imgs)
	})
	err = s.whileRunning(started, release, done)
	if err == nil {
		t.Fatal("the net-unlock did not fail")
	}
	s.failingThrough(err)
	s.check()
}
