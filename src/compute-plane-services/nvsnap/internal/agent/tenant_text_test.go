// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// catalogueSamples is a line each catalogue row must recognize.
var catalogueSamples = map[string]string{
	"cuda.oom":                   "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
	"cuda.illegal_address":       "RuntimeError: CUDA error: an illegal memory access was encountered",
	"cuda.ecc_uncorrectable":     "CUDA error: uncorrectable ECC error encountered",
	"cuda.launch_failure":        "CUDA error: unspecified launch failure",
	"cuda.no_device":             "RuntimeError: no CUDA-capable device is detected",
	"cuda.driver_too_old":        "CUDA driver version is insufficient for CUDA runtime version",
	"cuda.not_initialized":       "cuInit failed: CUDA_ERROR_NOT_INITIALIZED",
	"xid.13":                     "NVRM: Xid (PCI:0000:3b:00): 13, Graphics Exception",
	"xid.31":                     "NVRM: Xid (PCI:0000:3b:00): 31, pid=1, Ch 00000008, intr 10000000",
	"xid.43":                     "NVRM: Xid (PCI:0000:3b:00): 43, pid=1, Ch 00000008",
	"xid.48":                     "NVRM: Xid (PCI:0000:3b:00): 48, An uncorrectable double bit error",
	"xid.63":                     "NVRM: Xid (PCI:0000:3b:00): 63, Row remapping event",
	"xid.64":                     "NVRM: Xid (PCI:0000:3b:00): 64, Row remapping failure",
	"xid.74":                     "NVRM: Xid (PCI:0000:3b:00): 74, NVLink: fatal error",
	"xid.79":                     "NVRM: Xid (PCI:0000:3b:00): 79, GPU has fallen off the bus.",
	"xid.94":                     "NVRM: Xid (PCI:0000:3b:00): 94, Contained ECC error",
	"xid.95":                     "NVRM: Xid (PCI:0000:3b:00): 95, Uncontained ECC error",
	"nccl.system_error":          "NCCL error in: init.cc:1, unhandled system error (run with NCCL_DEBUG=INFO for details)",
	"nccl.internal_error":        "ncclInternalError: Internal check failed.",
	"nccl.unhandled_cuda_error":  "NCCL error in: enqueue.cc:1, unhandled cuda error",
	"nccl.remote_error":          "NCCL error: remote process exited or there was a network error",
	"nccl.invalid_usage":         "ncclInvalidUsage: This usually reflects invalid usage of NCCL library.",
	"nccl.watchdog_timeout":      "[Rank 3] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=1)",
	"py.RuntimeError":            "RuntimeError: Engine core initialization failed.",
	"py.torch.OutOfMemoryError":  "torch.cuda.OutOfMemoryError: out of memory",
	"py.ValueError":              "ValueError: max_model_len is larger than the model's",
	"py.KeyError":                "KeyError: 'model.layers.0.weight'",
	"py.ImportError":             "ImportError: cannot import name 'x' from 'y'",
	"py.ModuleNotFoundError":     "ModuleNotFoundError: No module named 'flash_attn'",
	"py.AssertionError":          "AssertionError",
	"py.OSError":                 "OSError: [Errno 28] model not found",
	"py.FileNotFoundError":       "FileNotFoundError: [Errno 2] No such file",
	"py.ConnectionError":         "ConnectionError: peer closed",
	"py.TimeoutError":            "TimeoutError: timed out waiting for workers",
	"py.EngineDeadError":         "vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.",
	"hf.GatedRepoError":          "huggingface_hub.errors.GatedRepoError: 401 Client Error.",
	"hf.RepositoryNotFoundError": "huggingface_hub.errors.RepositoryNotFoundError: 404 Client Error.",
	"proc.segfault":              "Segmentation fault (core dumped)",
	"proc.core_dumped":           "Aborted (core dumped)",
	"proc.bad_alloc":             "what():  std::bad_alloc",
	"proc.terminate_called":      "terminate called after throwing an instance of 'c10::Error'",
	"proc.killed":                "Killed",
	"env.addr_in_use":            "OSError: [Errno 98] Address already in use",
	"env.no_space":               "OSError: [Errno 28] No space left on device",
	"env.permission_denied":      "PermissionError: [Errno 13] Permission denied: '/models'",
	"env.conn_refused":           "dial tcp 10.0.0.1:2379: connect: connection refused ECONNREFUSED",
	"probe.liveness_failed":      "Liveness probe failed: HTTP probe failed with statuscode: 503",
	"probe.readiness_failed":     "Readiness probe failed: Get \"http://10.0.0.1:8000/health\": context deadline exceeded",
	"probe.startup_failed":       "Startup probe failed: dial tcp 10.0.0.1:8000: connect: connection refused",
	"probe.errored":              "Liveness probe errored: rpc error: code = Unknown",
}

// Every catalogue row recognizes its sample, and every row has one.
func TestFailureCatalogue_EachRowRecognizesItsSample(t *testing.T) {
	for _, r := range failureCatalogue {
		sample, ok := catalogueSamples[r.id.String()]
		if !ok {
			t.Errorf("row %s has no sample", r.id)
			continue
		}
		if !slices.ContainsFunc(scanText(sample), func(s signature) bool { return s.ID == r.id }) {
			t.Errorf("row %s does not recognize %q: %v", r.id, sample, scanText(sample))
		}
	}
	if got := scanText("INFO: Started server process\nINFO: all good"); len(got) != 0 {
		t.Errorf("a clean log has signatures %v", got)
	}
	// A Python exception no row names is counted, and only by its ID.
	if got := scanText("mylib.errors.QuotaExceededError: quota sk-QzOther0123"); len(got) != 1 || got[0] != (signature{pyOther, 1}) {
		t.Errorf("unknown exception: %v", got)
	}
	// A bare Exception is an unknown Python exception too; a named Hugging
	// Face exception is known, so it is not also counted as unknown.
	if got := scanText("Exception: operation failed"); len(got) != 1 || got[0] != (signature{pyOther, 1}) {
		t.Errorf("bare Exception: %v", got)
	}
	for _, id := range []sigID{sig("hf.GatedRepoError"), sig("hf.RepositoryNotFoundError")} {
		if got := scanText(catalogueSamples[id.String()]); len(got) != 1 || got[0] != (signature{id, 1}) {
			t.Errorf("%s: %v, want it alone", id, got)
		}
	}
	// The kubelet's Killing message for a probe names the probe's kind.
	for msg, id := range map[string]sigID{
		"Container engine failed liveness probe, will be restarted": sig("probe.liveness_failed"),
		"Container engine failed startup probe, will be restarted":  sig("probe.startup_failed"),
	} {
		if got := scanText(msg); len(got) != 1 || got[0] != (signature{id, 1}) {
			t.Errorf("%q: %v, want %s", msg, got, id)
		}
	}
	// Counts are of lines.
	if got := scanText(strings.Repeat(catalogueSamples["cuda.oom"]+"\n", 3)); len(got) == 0 || got[0] != (signature{sig("cuda.oom"), 3}) {
		t.Errorf("counts %v", got)
	}
}

// Signatures keep nothing of the text but catalogue IDs: every review
// shape, with a sample beside it, yields IDs and counts only.
func TestFailureCatalogue_KeepsOnlyIDs(t *testing.T) {
	ids := map[sigID]bool{pyOther: true}
	for _, r := range failureCatalogue {
		ids[r.id] = true
	}
	var samples []string
	for _, sample := range catalogueSamples {
		samples = append(samples, sample)
	}
	for _, shape := range tenantShapes() {
		{
			sigs := scanText(shape.in + "\n" + strings.Join(samples, "\n"))
			b, _ := json.Marshal(sigs)
			if len(sigs) < len(failureCatalogue) || strings.Contains(string(b), shape.secret) {
				t.Fatalf("%s: signatures %s hold the secret, or miss a row", shape.name, b)
			}
			for _, s := range sigs {
				if !ids[s.ID] {
					t.Fatalf("signature %q is not a catalogue ID", s.ID)
				}
			}
		}
	}
}

// No event keeps its message, whatever its reason: a kubelet template
// quotes an image name or a container name, and a tenant chooses both
// (#3975 round 2: an image tagged with a token). An event keeps its
// reason, type, count, times and container, and the failures its message
// shows.
func TestEventShape_KeepsNoMessage(t *testing.T) {
	for _, msg := range []string{
		`Pulling image "nvcr.io/org/img:` + synth("nvapi-", "QzSynthAAAAAAAAAAAAAAAAAAAAAAA") + `"`,
		`Pulling image "` + synth("hf_", "QzSynthAAAAAAAAAAAAAAAAAAAAAAA") + `"`,
		`Pulling image "admin:` + synth("QzSynth", "PW9") + `@registry.example/x"`,
		`Container image "` + synth("AKIA", "QZSYNTHAAAAAAAAA") + `" already present on machine`,
		`Back-off pulling image "` + synth("ghp_", "QzSynthAAAAAAAAAAAAAAAAAAAAAAA") + `"`,
		"Started container " + synth("qzsynth", "secret0123456789abcdef"),
		"Successfully assigned fn/engine-0 to " + synth("qzsynth", "node0123"),
		"Liveness probe failed: password=" + synth("QzSynth", "PW9xyz"),
	} {
		for _, reason := range []string{"Scheduled", "Pulling", "Pulled", "Created", "Started", "Killing", "BackOff", "Unhealthy", "Failed"} {
			ev := &corev1.Event{Reason: reason, Message: msg, Type: corev1.EventTypeNormal, Count: 2,
				InvolvedObject: corev1.ObjectReference{FieldPath: "spec.containers{engine}"}}
			shape := eventShapeOf(ev)
			rec, err := tenantRecord(shape)
			if err != nil {
				t.Fatal(err)
			}
			for _, out := range []string{rec.String(), shape.String()} {
				if strings.Contains(strings.ToLower(out), "qzsynth") {
					t.Errorf("%s %q: the event's shape keeps its message: %s", reason, msg, out)
				}
			}
			if shape.Reason != report.Reason(reason) || shape.Count != 2 || shape.Container != report.Name("engine") {
				t.Errorf("%s: shape %+v", reason, shape)
			}
		}
	}
	if sh := eventShapeOf(&corev1.Event{Reason: "Unhealthy", Message: "Liveness probe failed: HTTP probe failed with statuscode: 503"}); sh.String() != "Unhealthy (probe.liveness_failed x1)" {
		t.Errorf("Unhealthy shape %q, want its signature", sh.String())
	}
}

// A log line longer than the scanner's bound is scanned by its head and
// skipped; the scan keeps the pointer and the signatures, never the text.
func TestScanTenantLog_LongLinesAndPointer(t *testing.T) {
	a, cs := fallbackAgent(t)
	secret := "QzLongLineSecret0123"
	body := strings.Repeat("x", 2*tenantLineMax) + " " + secret + "\n" + catalogueSamples["cuda.oom"] + "\n" + secret + "\n"
	a.kubeClient = plantedLogs{Interface: cs, body: body, previous: body}
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	if _, err := cs.CoreV1().Pods("fn").Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	s := a.scanTenantLog(context.Background(), pod, "engine", runPrevious)
	want := logPointer{Namespace: report.Name("fn"), Pod: report.Name("engine-0"), UID: report.UID("uid-0"), Container: report.Name("engine"), RestartCount: 2, Run: runPrevious}
	if s.Pointer != want || s.Lines != 3 || s.LongLines != 1 || !s.Err.IsZero() || len(s.Signatures) == 0 || s.Signatures[0].ID != sig("cuda.oom") {
		t.Errorf("scan %+v", s)
	}
	b, _ := json.Marshal(s)
	if strings.Contains(string(b), secret) || strings.Contains(formatSignatures(s.Signatures), secret) {
		t.Errorf("the scan holds the secret: %s", b)
	}
	for k, v := range s.fields() {
		if str, ok := v.(string); ok && strings.Contains(str, secret) {
			t.Errorf("field %s holds the secret", k)
		}
	}
}

// Every row has keys, so that a line runs only the patterns it may
// match (a regexp pass is about 30 MB/s); and a key never hides a match:
// each row's sample holds one, and so does every match of its pattern in
// a line of all the samples.
func TestFailureCatalogue_KeysPrefilterEveryRow(t *testing.T) {
	var all []string
	for _, l := range catalogueSamples {
		all = append(all, l)
	}
	joined := []byte(strings.Join(all, " | "))
	for i := range catalogueRows {
		r := &catalogueRows[i]
		if len(r.keys) == 0 {
			t.Errorf("%s: no keys; every line runs its pattern", r.id)
			continue
		}
		if sample := catalogueSamples[r.id.String()]; sample != "" && !r.mayMatch([]byte(sample)) {
			t.Errorf("%s: its keys %q miss its sample %q", r.id, r.keys, sample)
		}
		for _, m := range r.re.FindAll(joined, -1) {
			if !r.mayMatch(m) {
				t.Errorf("%s: match %q holds none of its keys %q", r.id, m, r.keys)
			}
		}
	}
}

// serverLogs answers a log read as the API server does: the last
// TailLines lines of log, then at most LimitBytes bytes of their start.
func serverLogs(log string) func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
	return func(_ context.Context, _, _ string, o *corev1.PodLogOptions) ([]byte, error) {
		lines := strings.SplitAfter(log, "\n")
		if o.TailLines != nil && int64(len(lines)) > *o.TailLines {
			lines = lines[int64(len(lines))-*o.TailLines:]
		}
		out := strings.Join(lines, "")
		if o.LimitBytes != nil && int64(len(out)) > *o.LimitBytes {
			out = out[:*o.LimitBytes]
		}
		return []byte(out), nil
	}
}

// A window of long lines larger than any byte bound still has its end
// scanned, where a failure says why: the server's LimitBytes would keep
// the window's start and cut the end.
func TestScanTenantLog_ScansTheEndOfALongWindow(t *testing.T) {
	a, cs := fallbackAgent(t)
	var b strings.Builder
	for i := 0; i < 60; i++ {
		fmt.Fprintf(&b, "line %d %s\n", i, strings.Repeat("x", 200<<10))
	}
	b.WriteString(catalogueSamples["cuda.illegal_address"] + "\n")
	a.kubeClient = plantedLogs{Interface: cs, read: serverLogs(b.String())}
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	if _, err := cs.CoreV1().Pods("fn").Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	s := a.scanTenantLog(context.Background(), pod, "engine", runPrevious)
	if s.Lines != 61 || s.LongLines != 60 || s.Cut || !strings.Contains(formatSignatures(s.Signatures), "cuda.illegal_address x1") {
		t.Errorf("scan: %d lines, %d long, cut %v, signatures %s; want 61, 60, not cut, cuda.illegal_address x1 among them",
			s.Lines, s.LongLines, s.Cut, formatSignatures(s.Signatures))
	}
}

// A read past tenantLogBytes stops there, and the scan says so.
func TestScanTenantLog_MarksAReadCutAtItsBound(t *testing.T) {
	a, cs := fallbackAgent(t)
	line := strings.Repeat("y", tenantLineMax-1) + "\n"
	body := strings.Repeat(line, tenantLogBytes/len(line)+2)
	a.kubeClient = plantedLogs{Interface: cs, body: body, previous: body}
	pod := withLibrary(crashing(enginePod(0), 2, 137))
	if _, err := cs.CoreV1().Pods("fn").Create(context.Background(), pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if s := a.scanTenantLog(context.Background(), pod, "engine", runPrevious); !s.Cut || !s.Err.IsZero() {
		t.Errorf("scan cut %v, error %q: want cut, no error", s.Cut, s.Err.String())
	}
}

// The types that leave tenant_text.go, and the evidence made of them, hold
// no string but report's types: the proof, with report's own rules on
// their makers, that no tenant text reaches a sink through them.
func TestTenantTypes_HoldNoFreeText(t *testing.T) {
	allowed := map[reflect.Type]bool{reflect.TypeFor[time.Time](): true, reflect.TypeFor[report.Safe](): true,
		reflect.TypeFor[report.Code](): true, reflect.TypeFor[report.LogRef](): true}
	var walk func(path string, ty reflect.Type, seen map[reflect.Type]bool)
	walk = func(path string, ty reflect.Type, seen map[reflect.Type]bool) {
		if allowed[ty] || seen[ty] {
			return
		}
		seen[ty] = true
		switch ty.Kind() {
		case reflect.String, reflect.Interface, reflect.Map, reflect.Func, reflect.Chan, reflect.UnsafePointer:
			t.Errorf("%s is %s: it could hold tenant text", path, ty)
		case reflect.Slice, reflect.Array, reflect.Pointer:
			if ty.Elem().Kind() == reflect.Uint8 {
				t.Errorf("%s is %s: bytes", path, ty)
				return
			}
			walk(path+"[]", ty.Elem(), seen)
		case reflect.Struct:
			for i := range ty.NumField() {
				walk(path+"."+ty.Field(i).Name, ty.Field(i).Type, seen)
			}
		}
	}
	for _, ty := range []reflect.Type{reflect.TypeFor[logScan](), reflect.TypeFor[gpushareEvidence](), reflect.TypeFor[eventShape](),
		reflect.TypeFor[probeShape](), reflect.TypeFor[terminationShape](), reflect.TypeFor[signature]()} {
		walk(ty.Name(), ty, map[reflect.Type]bool{})
	}
	if _, err := tenantRecord(struct{ S string }{"x"}); err == nil {
		t.Error("tenantRecord took a plain string")
	}
	if _, err := tenantRecord(gpushareEvidence{UID: report.UID("u")}); err != nil {
		t.Errorf("tenantRecord refused the evidence: %v", err)
	}
}

// sig is the catalogue's Code id.
func sig(id string) sigID {
	c, ok := report.ParseCode(id)
	if !ok {
		panic("no catalogue code " + id)
	}
	return c
}

// The shapes report.JSON takes in the agent are exactly these: a new one
// is a reviewed change here (a sequence of shapes with a number field can
// carry text as numbers).
func TestTenantRecordShapes(t *testing.T) {
	want := []string{"agent.eventShape", "agent.gpushareEvidence", "agent.logPointer", "agent.logScan",
		"agent.probeShape", "agent.signature", "agent.terminationShape"}
	if got := report.JSONShapes(); !slices.Equal(got, want) {
		t.Errorf("report.JSONShapes() = %v, want %v", got, want)
	}
}

// The agent registers its tenant record shapes in one place: the
// package-level var block of tenant_text.go, where TestTenantRecordShapes
// lists them. A JSONShape call anywhere else in the agent is refused.
func TestTenantRecordShapes_RegisteredInOneFile(t *testing.T) {
	fset := token.NewFileSet()
	if v := shapeRegistrationViolations(fset, agentFiles(t, fset)); len(v) > 0 {
		t.Errorf("JSONShape outside tenant_text.go's var block:\n%s", strings.Join(v, "\n"))
	}
	for name, src := range map[string]string{
		"in a function":       `func f() { _ = report.JSONShape[x]() }`,
		"a var in a function": `func f() { var _ = report.JSONShape[x]() }`,
	} {
		f, err := parser.ParseFile(fset, "tenant_text.go", "package agent\n"+src, 0)
		if err != nil {
			t.Fatal(err)
		}
		if len(shapeRegistrationViolations(fset, []*ast.File{f})) == 0 {
			t.Errorf("%s: not found", name)
		}
	}
	f, _ := parser.ParseFile(fset, "other.go", "package agent\nvar _ = report.JSONShape[x]()", 0)
	if len(shapeRegistrationViolations(fset, []*ast.File{f})) == 0 {
		t.Error("a package-level var in another file: not found")
	}
}

func shapeRegistrationViolations(fset *token.FileSet, files []*ast.File) []string {
	var out []string
	isShape := func(n ast.Node) bool {
		c, ok := n.(*ast.CallExpr)
		if !ok {
			return false
		}
		ix, ok := c.Fun.(*ast.IndexExpr)
		if !ok {
			return false
		}
		s, ok := ix.X.(*ast.SelectorExpr)
		return ok && s.Sel.Name == "JSONShape"
	}
	for _, f := range files {
		name := filepath.Base(fset.Position(f.Pos()).Filename)
		for _, d := range f.Decls {
			allowed := false
			if g, ok := d.(*ast.GenDecl); ok && g.Tok == token.VAR && name == "tenant_text.go" {
				allowed = true
			}
			ast.Inspect(d, func(n ast.Node) bool {
				if isShape(n) && !allowed {
					out = append(out, fset.Position(n.Pos()).String())
				}
				return true
			})
		}
	}
	return out
}
