// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/agent"
)

// The startup check leaves the agent with the one resolved path it
// judged: with logs -> checkpoints/ck1, --tool-log-dir=<base>/logs/../private
// is the kernel's checkpoints/private from then on, refused when the
// checkpoints are served and, served elsewhere, what the tool log uses.
func TestCheckPrivateDirs_LeavesTheResolvedPath(t *testing.T) {
	base, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	ck := filepath.Join(base, "checkpoints")
	if err := os.MkdirAll(filepath.Join(ck, "ck1"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join("checkpoints", "ck1"), filepath.Join(base, "logs")); err != nil {
		t.Fatal(err)
	}
	raw := filepath.Join(base, "logs") + "/../private"
	want := filepath.Join(ck, "private")
	served := agent.Config{CheckpointDir: ck, ToolLogDir: raw}
	if err := checkPrivateDirs(&served); err == nil {
		t.Error("a tool log directory the kernel puts under the checkpoints: accepted")
	}
	elsewhere := agent.Config{CheckpointDir: filepath.Join(base, "served"), ToolLogDir: raw}
	if err := checkPrivateDirs(&elsewhere); err != nil {
		t.Fatalf("served elsewhere: %v", err)
	}
	if elsewhere.ToolLogDir != want {
		t.Errorf("tool log dir after the check %s, want the kernel's %s", elsewhere.ToolLogDir, want)
	}
}
