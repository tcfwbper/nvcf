// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package checkpointstore

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
)

// A capture canceled after the walk queued every file, while a worker is
// still copying the first, is not committed: the workers skip the queued
// files, so the tree would hold one of three. Before, Put returned nil and
// the incomplete tree was published (review F13).
func TestPutCanceledAfterWalkCommitsNothing(t *testing.T) {
	t.Setenv("NVSNAP_TREECOPY_WORKERS", "1")
	src, store := t.TempDir(), t.TempDir()
	for _, name := range []string{"a-shard", "b-shard", "c-shard"} {
		if err := os.WriteFile(filepath.Join(src, name), []byte("synthetic data"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	// The producer creates directories inline, in lexical walk order.
	// Seeing this one proves it has enqueued all three files.
	if err := os.Mkdir(filepath.Join(src, "z-walked"), 0o700); err != nil {
		t.Fatal(err)
	}
	l, err := NewLocal(store)
	if err != nil {
		t.Fatal(err)
	}
	h := ComputeHash(HashInput{ModelID: "example"})
	// Keep the worker inside its first copy until the producer is
	// waiting for it. On every exit cancel before releasing the worker.
	// synctest.Test joins Put before the temporary directories go away.
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		release := make(chan struct{})
		defer close(release)
		defer cancel()
		l.beforeFileCopyForTest = func() { <-release }
		go func() {
			_, err = l.Put(ctx, h, []CaptureSource{{SrcPath: src}}, Manifest{CaptureMethod: "cachedir", CacheDir: "/work",
				Volumes: []VolumeMeta{{Name: "cachedir", Subpath: SubpathAt(""), FileCount: 3}}})
		}()
		synctest.Wait()
		staged, globErr := filepath.Glob(filepath.Join(store, h+".tmp.*", "tree", "*"))
		if globErr != nil || len(staged) != 2 || filepath.Base(staged[0]) != "a-shard" || filepath.Base(staged[1]) != "z-walked" {
			t.Fatalf("expected only a-shard and z-walked in staging, got %v, err %v", staged, globErr)
		}
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Put = %v, want context.Canceled", err)
	}
	if _, err := l.PathFor(h); !errors.Is(err, ErrNotFound) {
		t.Errorf("PathFor after a canceled Put = %v, want ErrNotFound: the incomplete tree was committed", err)
	}
	if left, _ := filepath.Glob(filepath.Join(store, h+".tmp.*")); len(left) != 0 {
		t.Errorf("staging left behind: %v", left)
	}
}
