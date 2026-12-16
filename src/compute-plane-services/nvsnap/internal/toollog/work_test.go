// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package toollog

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// A tool's work directory is private, in the tool log, untouched by the
// bounds while the tool runs, removed by its owner, and swept by age when
// a crash left it.
func TestNewWork(t *testing.T) {
	if _, err := NewWork(context.Background(), "restore"); !errors.Is(err, ErrNotConfigured) {
		t.Fatalf("no tool log: %v", err)
	}
	root := t.TempDir()
	t.Cleanup(Configure(root, "n0"))
	ctx := WithRecord(context.Background(), "ck1")
	w, err := NewWork(ctx, "restore")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(w.Dir(), filepath.Join(root, WorkDir)+"/") || w.File("restore.log") != filepath.Join(w.Dir(), "restore.log") {
		t.Fatalf("work directory %s, file %s: not in %s", w.Dir(), w.File("restore.log"), filepath.Join(root, WorkDir))
	}
	for _, d := range []string{filepath.Join(root, WorkDir), w.Dir()} {
		if fi, err := os.Lstat(d); err != nil || fi.Mode().Perm() != 0o700 || !fi.IsDir() {
			t.Fatalf("%s: %v %v, want a 0700 directory", d, fi, err)
		}
	}
	w2, err := NewWork(ctx, "restore")
	if err != nil || w2.Dir() == w.Dir() {
		t.Fatalf("a second run shares %s (%v)", w.Dir(), err)
	}
	// An empty work directory and a big log in it survive a bounds pass.
	big := make([]byte, MaxTotalBytes/4)
	for i := range 5 {
		if err := os.WriteFile(filepath.Join(w2.Dir(), "big"+string(rune('a'+i))), big, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	WriteBytes(ctx, "step", []byte("x"))
	if _, err := os.Stat(w.Dir()); err != nil {
		t.Errorf("a bounds pass removed the empty work directory of a running tool: %v", err)
	}
	if ents, _ := os.ReadDir(w2.Dir()); len(ents) != 5 {
		t.Errorf("a bounds pass removed %d of a running tool's files", 5-len(ents))
	}
	w2.Remove()
	if _, err := os.Stat(w2.Dir()); !os.IsNotExist(err) {
		t.Errorf("Remove left %s", w2.Dir())
	}
	var nilWork *Work
	nilWork.Remove()
	// A work directory a crash left (an earlier process made it) goes
	// with age; a live run's stays.
	crashed := filepath.Join(root, WorkDir, "ck1.restore.crashed")
	if err := os.Mkdir(crashed, 0o700); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-8 * 24 * time.Hour)
	for _, d := range []string{w.Dir(), crashed} {
		if err := os.Chtimes(d, old, old); err != nil {
			t.Fatal(err)
		}
	}
	Sweep(time.Now().Add(-7*24*time.Hour), func(string) bool { return true })
	if _, err := os.Stat(crashed); !os.IsNotExist(err) {
		t.Errorf("Sweep left a work directory a week old: %v", err)
	}
	if _, err := os.Stat(w.Dir()); err != nil {
		t.Errorf("Sweep removed a live run's work directory: %v", err)
	}
	w.Remove()
}
