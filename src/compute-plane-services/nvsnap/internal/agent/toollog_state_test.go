// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The final state of the tool log (I1): a failed tool's whole output, up
// to the cap, in one file on the node's data volume, mode 0600, named by
// the error's LogRef; removed with its record by the record GC. A failure
// with 4 MiB of output is fast: nothing on its way redacts or quotes it.

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// bigOutput is n bytes of numbered lines.
func bigOutput(n int) []byte {
	var b bytes.Buffer
	b.Grow(n + 64) // leave room for the last whole line
	for i := 0; b.Len() < n; i++ {
		fmt.Fprintf(&b, "line %07d of the tool's progress, nothing failed here\n", i)
	}
	return b.Bytes()[:n]
}

// failingTool runs a tool that prints out on stdout and exits 1, under
// record, through runTool; it returns the tool error and how long it took.
func failingTool(t *testing.T, record string, out []byte) (*toolError, time.Duration) {
	t.Helper()
	f := filepath.Join(t.TempDir(), "out")
	if err := os.WriteFile(f, out, 0o600); err != nil {
		t.Fatal(err)
	}
	ctx := toollog.WithRecord(context.Background(), record)
	t0 := time.Now()
	_, err := runTool(ctx, exec.CommandContext(ctx, "sh", "-c", `cat "$1"; exit 1`, "sh", f), []string{"suspend", "7"})
	took := time.Since(t0)
	var te *toolError
	if !errors.As(err, &te) {
		t.Fatalf("err = %v, want a toolError", err)
	}
	return te, took
}

func TestToolLog_FinalStateOfAFailure(t *testing.T) {
	dir := t.TempDir()
	t.Cleanup(toollog.Configure(dir, "node-a"))
	out := bigOutput(4 << 20)
	// The first run warms the shell and the page cache.
	failingTool(t, "ckpt-1", out[:1<<10])
	te, took := failingTool(t, "ckpt-1", out)
	if took > 100*time.Millisecond {
		t.Errorf("a failure with 4 MiB of output took %s, want < 100ms", took)
	}
	ref := te.LogRef
	if ref.IsZero() {
		t.Fatalf("the error names no tool log: %v", te)
	}
	path := toollog.Path(ref)
	if !strings.HasPrefix(path, dir+string(filepath.Separator)) {
		t.Errorf("tool log %s is not on the data volume %s", path, dir)
	}
	st, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if st.Mode().Perm() != 0o600 {
		t.Errorf("tool log mode %v, want 0600", st.Mode().Perm())
	}
	got, err := os.ReadFile(path) //nolint:gosec // the test's own temp dir
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, out) {
		t.Errorf("tool log holds %d bytes, want the whole %d-byte output", len(got), len(out))
	}
	msg := te.Error()
	if strings.Contains(msg, "line 0") || len(msg) > 256 {
		t.Errorf("the error quotes the output or is long (%d bytes): %.300s", len(msg), msg)
	}
	for _, want := range []string{te.Code.String(), "exit=1", ref.String()} {
		if !strings.Contains(msg, want) {
			t.Errorf("the error %q lacks %q", msg, want)
		}
	}
	if ref.Node() != "node-a" || ref.Record() != "ckpt-1" || !strings.HasPrefix(ref.Step(), te.Step+".") {
		t.Errorf("LogRef = %s, want node-a/ckpt-1/%s.…", ref, te.Step)
	}
}

// Past the cap the log keeps the output's head and its end, and says how
// much it left out between them.
func TestToolLog_CappedOutputKeepsHeadAndEnd(t *testing.T) {
	dir := t.TempDir()
	t.Cleanup(toollog.Configure(dir, "node-a"))
	out := bigOutput(2*toollog.MaxBytes + 4096)
	te, _ := failingTool(t, "ckpt-2", out)
	got, err := os.ReadFile(toollog.Path(te.LogRef))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) > toollog.MaxBytes+256 {
		t.Errorf("tool log is %d bytes, over its cap %d", len(got), toollog.MaxBytes)
	}
	if !bytes.HasPrefix(got, out[:4096]) || !bytes.HasSuffix(got, out[len(out)-4096:]) {
		t.Error("the capped tool log lost the output's head or its end")
	}
	if !bytes.Contains(got, []byte("bytes not kept")) {
		t.Error("the capped tool log does not say what it left out")
	}
}

// A second failure of the same step under the same record keeps its own
// file: each failure's log is its own.
func TestToolLog_EachFailureItsOwnFile(t *testing.T) {
	t.Cleanup(toollog.Configure(t.TempDir(), "node-a"))
	a, _ := failingTool(t, "ckpt-3", []byte("first\n"))
	b, _ := failingTool(t, "ckpt-3", []byte("second\n"))
	if a.LogRef == b.LogRef {
		t.Fatalf("two failures share the tool log %s", a.LogRef)
	}
	for ref, want := range map[string]string{toollog.Path(a.LogRef): "first\n", toollog.Path(b.LogRef): "second\n"} {
		if got, err := os.ReadFile(ref); err != nil || string(got) != want { //nolint:gosec // the test's own temp dir
			t.Errorf("%s = %q, %v; want %q", ref, got, err, want)
		}
	}
}

// The record GC removes a checkpoint's tool logs with it, and the logs of
// a record no checkpoint names once they are older than toolLogRetain.
func TestToolLog_RemovedByRecordGC(t *testing.T) {
	a, _ := fallbackAgent(t)
	a.config.CheckpointDir = t.TempDir()
	t.Cleanup(toollog.Configure(t.TempDir(), "n0"))
	ctx := context.Background()
	now := time.Now()
	// A blocked checkpoint is retired; its failure's log goes with it.
	if err := os.MkdirAll(filepath.Join(a.config.CheckpointDir, "ckpt-dead"), 0o750); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(a.config.CheckpointDir, "ckpt-dead", "metadata.json"), []byte(`{}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: criuRestoreFailedConfigMap, Namespace: a.criuFailedNamespace()},
		Data:       map[string]string{"ckpt-dead": "CRIU_RESTORE_FAILED"}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	dead, _ := failingTool(t, "ckpt-dead", []byte("dead\n"))
	// A live checkpoint keeps its logs, however old.
	if err := os.MkdirAll(filepath.Join(a.config.CheckpointDir, "ckpt-live"), 0o750); err != nil {
		t.Fatal(err)
	}
	live, _ := failingTool(t, "ckpt-live", []byte("live\n"))
	// A record no checkpoint names: kept while recent, removed once old.
	recent, _ := failingTool(t, "pod-uid-recent", []byte("recent\n"))
	old, _ := failingTool(t, "pod-uid-old", []byte("old\n"))
	past := now.Add(-2 * toolLogRetain)
	for _, ref := range []string{toollog.Path(live.LogRef), toollog.Path(old.LogRef)} {
		if err := os.Chtimes(filepath.Dir(ref), past, past); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(ref, past, past); err != nil {
			t.Fatal(err)
		}
	}
	a.reapCheckpoints(ctx, nil, now)
	for ref, want := range map[string]bool{
		toollog.Path(dead.LogRef): false, toollog.Path(live.LogRef): true,
		toollog.Path(recent.LogRef): true, toollog.Path(old.LogRef): false,
	} {
		_, err := os.Stat(ref)
		if got := err == nil; got != want {
			t.Errorf("after the record GC, %s exists = %v, want %v", ref, got, want)
		}
	}
	if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, "ckpt-dead")); !os.IsNotExist(err) {
		t.Errorf("the blocked checkpoint was not retired: %v", err)
	}
}
