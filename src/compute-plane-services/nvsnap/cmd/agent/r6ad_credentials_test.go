// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
)

// A serialized plan loses both the initial file versions and the final
// process check. Refuse the plan before publishing even its first source.
func TestRunCaptureWriteRefusesSerializedCachedir(t *testing.T) {
	host, dest := t.TempDir(), t.TempDir()
	if err := os.WriteFile(filepath.Join(host, "late"), []byte("private"), 0o600); err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(capturePlan{Hash: "h", HostRoot: host, DestRoot: dest, Sources: []checkpointstore.CaptureSource{
		{SrcPath: "/", DstSubpath: "first"},
		{SrcPath: "/", DstSubpath: "cachedir", SkipCredentials: true, BeforeCommit: func(context.Context) error { return context.Canceled }},
	}})
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("NVSNAP_CAPTURE_PLAN", base64.StdEncoding.EncodeToString(raw))
	if err := runCaptureWrite(t.Context(), silentLogger()); err == nil {
		t.Error("accepted cachedir without live checks")
	}
	if entries, err := os.ReadDir(dest); err != nil || len(entries) != 0 {
		t.Fatalf("plan published %v, err=%v", entries, err)
	}
}
