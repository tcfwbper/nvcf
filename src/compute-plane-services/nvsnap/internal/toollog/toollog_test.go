// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package toollog

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestUnconfiguredKeepsNothing(t *testing.T) {
	t.Cleanup(Configure("", ""))
	cur.Store(nil)
	c := NewCapture(16)
	_, _ = c.Out().Write([]byte("x"))
	if ref := Write(context.Background(), "suspend", c); !ref.IsZero() {
		t.Errorf("an unconfigured log wrote %s", ref)
	}
}

func TestWriteIsOneFilePerFailure(t *testing.T) {
	dir := t.TempDir()
	t.Cleanup(Configure(dir, "node-a"))
	ctx := WithRecord(context.Background(), "ckpt-1")
	c := NewCapture(1 << 10)
	_, _ = c.Out().Write([]byte("out 1\n"))
	_, _ = c.Err().Write([]byte("err 1\n"))
	_, _ = c.Out().Write([]byte("out 2\n"))
	a, b := Write(ctx, "suspend", c), Write(ctx, "suspend", c)
	if a.IsZero() || a == b {
		t.Fatalf("refs %s, %s", a, b)
	}
	if a.Node() != "node-a" || a.Record() != "ckpt-1" || !strings.HasPrefix(a.Step(), "suspend.") {
		t.Errorf("ref %s", a)
	}
	got, err := os.ReadFile(Path(a))
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "out 1\nerr 1\nout 2\n" {
		t.Errorf("log = %q: stdout and stderr as written", got)
	}
	if c.Stdout() != "out 1\nout 2\n" {
		t.Errorf("stdout = %q", c.Stdout())
	}
	st, _ := os.Stat(Path(a))
	if st.Mode().Perm() != 0o600 {
		t.Errorf("mode %v", st.Mode().Perm())
	}
	dst, _ := os.Stat(filepath.Dir(Path(a)))
	if dst.Mode().Perm() != 0o700 {
		t.Errorf("record dir mode %v", dst.Mode().Perm())
	}
}

func TestRecordOfRefusesPaths(t *testing.T) {
	for in, want := range map[string]string{"ckpt-1": "ckpt-1", "../etc": Unattributed, "a/b": Unattributed, "": Unattributed} {
		if got := RecordOf(WithRecord(context.Background(), in)); got != want {
			t.Errorf("RecordOf(%q) = %q, want %q", in, got, want)
		}
	}
	if got := RecordOf(context.Background()); got != Unattributed {
		t.Errorf("RecordOf(none) = %q", got)
	}
}

func TestCaptureBounds(t *testing.T) {
	t.Cleanup(Configure(t.TempDir(), "n"))
	c := NewCapture(8)
	big := bytes.Repeat([]byte("0123456789abcdef\n"), (MaxBytes/17)*2)
	for i := 0; i < len(big); i += 4096 {
		_, _ = c.Out().Write(big[i:min(len(big), i+4096)])
	}
	if c.Len() != int64(len(big)) || !c.Cut() {
		t.Errorf("Len %d Cut %v", c.Len(), c.Cut())
	}
	got, err := os.ReadFile(Path(Write(context.Background(), "x", c)))
	if err != nil {
		t.Fatal(err)
	}
	var dropped int
	i := bytes.Index(got, []byte("\n… "))
	if i >= 0 {
		_, _ = fmt.Sscanf(string(got[i+len("\n… "):]), "%d bytes not kept", &dropped)
	}
	gap := len(fmt.Sprintf("\n… %d bytes not kept …\n", dropped))
	if len(got) > MaxBytes || !bytes.HasPrefix(got, big[:1024]) || !bytes.HasSuffix(got, big[len(big)-1024:]) ||
		len(got)-gap+dropped != len(big) {
		t.Errorf("capped log of %d bytes, %d said dropped, of %d", len(got), dropped, len(big))
	}
	n := 0
	c.Lines(func(l []byte) { n++ })
	if n == 0 {
		t.Error("Lines saw nothing")
	}
}

func TestWriteBytesCapsAndSweep(t *testing.T) {
	dir := t.TempDir()
	t.Cleanup(Configure(dir, "n"))
	old := WriteBytes(WithRecord(context.Background(), "old"), "dump-log", bytes.Repeat([]byte("x"), MaxBytes+10))
	live := WriteBytes(WithRecord(context.Background(), "live"), "dump-log", []byte("y"))
	recent := WriteBytes(WithRecord(context.Background(), "recent"), "dump-log", []byte("z"))
	if b, _ := os.ReadFile(Path(old)); len(b) > MaxBytes+64 {
		t.Errorf("WriteBytes kept %d bytes", len(b))
	}
	past := time.Now().Add(-time.Hour)
	for _, r := range []string{"old", "live"} {
		if err := os.Chtimes(filepath.Join(dir, r), past, past); err != nil {
			t.Fatal(err)
		}
	}
	if n := Sweep(time.Now().Add(-time.Minute), func(r string) bool { return r == "live" }); n != 1 {
		t.Errorf("Sweep removed %d records, want 1", n)
	}
	for ref, want := range map[string]bool{Path(old): false, Path(live): true, Path(recent): true} {
		if _, err := os.Stat(ref); (err == nil) != want {
			t.Errorf("%s exists = %v, want %v", ref, err == nil, want)
		}
	}
	if err := Remove("recent"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(Path(recent)); !os.IsNotExist(err) {
		t.Errorf("Remove left %s", Path(recent))
	}
	if Remove("../x") == nil {
		t.Error("Remove took a path")
	}
}
