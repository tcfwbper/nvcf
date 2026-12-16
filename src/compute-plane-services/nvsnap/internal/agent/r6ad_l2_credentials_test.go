// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
)

// Re-sweep of 6ad102c28 (P1-1): the L2 writer copies a cachedir captured
// whole as the local store does, credential files left out.
func TestAgentCopierLeavesOutCredentialFilesOfACachedir(t *testing.T) {
	hostRoot, destRoot := t.TempDir(), t.TempDir()
	seedFile(t, hostRoot, "vol/model/token", "SECRET", 0o600)
	seedFile(t, hostRoot, "vol/cache/.netrc", "SECRET", 0o600)
	seedFile(t, hostRoot, "vol/model/home/.aws/sso/cache/a.json", "SECRET", 0o600)
	seedFile(t, hostRoot, "vol/cache/torchinductor/k.py", "code", 0o644)
	src := []checkpointstore.CaptureSource{{Kind: checkpointstore.SourceKindRootfs, SrcPath: "/vol", DstSubpath: "out", SkipCredentials: true}}
	if _, _, err := newTestCopier(t, hostRoot).Copy(context.Background(), destRoot, src); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{"model/token", "cache/.netrc", "model/home/.aws/sso/cache/a.json"} {
		if _, err := os.Stat(filepath.Join(destRoot, "out", p)); !os.IsNotExist(err) {
			t.Errorf("%s copied, or cannot be checked: %v", p, err)
		}
	}
	if _, err := os.Stat(filepath.Join(destRoot, "out", "cache", "torchinductor", "k.py")); err != nil {
		t.Errorf("the compile cache was not copied: %v", err)
	}
}

// A login writes through model/token. The symlink itself can be
// excluded, yet the credential would still be copied as a cached file.
func TestCachedirCredentialAlias(t *testing.T) {
	for _, link := range []string{"relative", "absolute", "hard", "directory", "ssh-parent", "ssh-hardlink"} {
		t.Run(link, func(t *testing.T) {
			src := cacheTree(t)
			dir := filepath.Join(src, "model")
			if err := os.MkdirAll(dir, 0o755); err != nil {
				t.Fatal(err)
			}
			rel := "cache/torchinductor/hf_login"
			if link == "ssh-parent" {
				rel = "model/hub/id_ed25519"
			}
			if link == "directory" {
				// HF_HOME=model/login. The final component is regular,
				// but following the parent writes it into the compile cache.
				rel = "cache/torchinductor/token"
			}
			file := filepath.Join(src, rel)
			token := filepath.Join(dir, "token")
			plant(t, file, hostileToken)
			var err error
			switch link {
			case "relative":
				err = os.Symlink("../"+rel, token)
			case "absolute":
				err = os.Symlink("/opt/nvsnap/"+rel, token)
			case "directory":
				err = os.Symlink("../cache/torchinductor", filepath.Join(dir, "login"))
			case "ssh-parent":
				err = os.Symlink("hub", filepath.Join(dir, ".ssh"))
			case "ssh-hardlink":
				if err = os.Mkdir(filepath.Join(dir, ".ssh"), 0o700); err == nil {
					err = os.Link(file, filepath.Join(dir, ".ssh", "id_ed25519"))
				}
			case "hard":
				err = os.Link(file, token)
			}
			if err != nil {
				t.Fatal(err)
			}
			s := []checkpointstore.CaptureSource{{SrcPath: src, SkipCredentials: true}}
			local, err := checkpointstore.NewLocal(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			ctx := context.Background()
			if _, err = local.Put(ctx, "login", s, checkpointstore.Manifest{}); err == nil {
				t.Error("local store published a cache with a credential alias")
			}
			if _, _, err = newTestCopier(t, "/").Copy(ctx, t.TempDir(), s); err == nil {
				t.Error("L2 writer accepted a cache with a credential alias")
			}
			// A fallback already excludes multiply linked regular files.
			a := bundleAgent(t)
			id := "login"
			if _, err = a.writeCachedirCapture(src, "/opt/nvsnap", id, nil); err == nil {
				if b, err := os.ReadFile(filepath.Join(a.config.CheckpointDir, id, "tree", rel)); err == nil && string(b) == hostileToken {
					t.Error("fallback copied a credential alias")
				}
			}
		})
	}
}

// The mount-holder may reattach a writer after a failed capture.
// Leftovers from the failed copy must never be promoted on a retry.
func TestCachedirRetriedWriter(t *testing.T) {
	host, dst := t.TempDir(), t.TempDir()
	seedFile(t, host, "vol/cache/torchinductor/k.py", "code", 0o644)
	seedFile(t, dst, "cache/torchinductor/hf_login", hostileToken, 0o600)
	src := []checkpointstore.CaptureSource{{SrcPath: "/vol", SkipCredentials: true}}
	if _, _, err := newTestCopier(t, host).Copy(context.Background(), dst, src); err == nil {
		t.Error("accepted the previous writer's files for publication")
	}
}

// A live child appearing after a successful local capture must also
// stop the L2 copy, while its staged files can still be discarded.
func TestCachedirFailedWriter(t *testing.T) {
	host, dst := t.TempDir(), t.TempDir()
	const rel = "cache/torchinductor/hf_login"
	seedFile(t, host, "vol/"+rel, hostileToken, 0o600)
	seedFile(t, host, "vol/cache/torchinductor/k.py", "code", 0o644)
	if err := os.Mkdir(filepath.Join(dst, "lost+found"), 0o700); err != nil {
		t.Fatal(err)
	}
	refused := errors.New("late credential")
	s := []checkpointstore.CaptureSource{{SrcPath: "/vol", SkipCredentials: true, BeforeCommit: func(context.Context) error {
		if b, err := os.ReadFile(filepath.Join(dst, rel)); err != nil || string(b) != hostileToken {
			t.Errorf("expected staged file, got error %v", err)
		}
		return refused
	}}}
	if _, _, err := newTestCopier(t, host).Copy(context.Background(), dst, s); !errors.Is(err, refused) {
		t.Errorf("writer failed to refuse: %v", err)
	}
	if _, err := os.Lstat(filepath.Join(dst, rel)); !os.IsNotExist(err) {
		t.Errorf("writer left a credential: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dst, "lost+found")); err != nil {
		t.Fatal(err)
	}
	s[0].BeforeCommit = nil
	if err := os.Remove(filepath.Join(host, "vol", rel)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := newTestCopier(t, host).Copy(context.Background(), dst, s); err != nil {
		t.Errorf("writer could not recover: %v", err)
	}
}

func TestCachedirL2RefusesFilteredEmptyAndKeepsZeroByteFiles(t *testing.T) {
	host, dst := t.TempDir(), t.TempDir()
	seedFile(t, host, "vol/model/token", hostileToken, 0o600)
	src := []checkpointstore.CaptureSource{{SrcPath: "/vol", SkipCredentials: true}}
	c := newTestCopier(t, host)
	if _, _, err := c.Copy(t.Context(), dst, src); err == nil {
		t.Error("an L2 promotion could publish only empty directories")
	}
	if files, err := os.ReadDir(dst); err != nil || len(files) != 0 {
		t.Fatalf("L2 left unusable staging on disk: %v, %v", files, err)
	}
	seedFile(t, host, "vol/model/weights", "data", 0o644)
	seedFile(t, host, "vol/model/empty", "", 0o644)
	if size, _, err := c.Copy(t.Context(), dst, src); size != 4 || err != nil {
		t.Fatalf("retry got %d bytes, %v", size, err)
	}
	if st, err := os.Stat(filepath.Join(dst, "model", "empty")); err != nil || st.Size() != 0 {
		t.Errorf("lost zero-byte file: %v", err)
	}
}
