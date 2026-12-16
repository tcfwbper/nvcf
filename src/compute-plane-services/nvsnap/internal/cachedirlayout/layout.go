// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package cachedirlayout names the places in a pod's cachedir that the
// webhook points the compile caches at, the agent captures and the seed
// (nvsnap-helper seed) fills. It has no dependencies, so the static helper
// and the webhook share one list.
package cachedirlayout

import (
	"context"
	"errors"
	"io/fs"
	"maps"
	"os"
	"path"
	"slices"
	"strings"
	"syscall"
)

// CompileDirs are the compile caches by env name, each at its place under
// the cachedir: the only subtrees a cachedir capture holds and the only
// consumer paths a seed links to its current generation.
var CompileDirs = map[string]string{
	"TORCHINDUCTOR_CACHE_DIR": "cache/torchinductor", "TRITON_CACHE_DIR": "cache/.triton/cache",
	"VLLM_CACHE_ROOT": "cache/.cache/vllm", "CUDA_CACHE_PATH": "cache/.nv/ComputeCache",
}

// Consumers are the CompileDirs paths, sorted.
func Consumers() []string { return slices.Sorted(maps.Values(CompileDirs)) }

// GenerationRoot is the directory, at the top of the cachedir, that holds
// a seed's generations and its current pointer. It is outside every
// compile cache: never captured, never served.
const GenerationRoot = ".nvsnap-seed"

// CredentialFile covers credential names and entire login directories
// at any depth. For example AWS SSO writes tokens under generated names
// in .aws/sso/cache. Test every component so the same rule protects a
// flat manifest, a tree walk and the check for linked credentials.
func CredentialFile(rel string) bool {
	rel = path.Clean(strings.TrimPrefix(rel, "/"))
	for part := range strings.SplitSeq(rel, "/") {
		switch part {
		case ".ssh", ".gnupg", ".aws", ".azure", ".config", ".kube", ".docker", ".ngc", ".git":
			return true
		}
	}
	switch path.Base(rel) {
	case ".netrc", ".git-credentials", ".gitconfig", ".npmrc", ".pypirc", ".boto", ".s3cfg", ".curlrc", ".wgetrc":
		return true
	case "token", "stored_tokens":
		// HF_HOME may point anywhere below model/.
		dir := path.Dir(rel)
		p := path.Base(dir)
		return dir == "." || dir == "model" || strings.HasPrefix(dir, "model/") || p == "huggingface" || p == ".huggingface"
	}
	return false
}

// ErrCredentialAlias refuses a capture when omitting the name would still
// copy a credential under a different name. A link's target need not even
// have the same meaning in the agent's and the pod's mount namespaces.
var ErrCredentialAlias = errors.New("credential path in the cachedir is a link")

// CredentialLink includes links to a directory under which a tool can
// write a credential. A non-following walk would never see the file.
func CredentialLink(rel, target string) bool {
	if rel == "model" || CredentialFile(rel) {
		return true
	}
	switch path.Base(rel) {
	case "huggingface", ".huggingface":
		return true
	}
	if !strings.HasPrefix(rel, "model/") {
		return false
	}
	// HF_HOME may be any directory below model. Relative Hub links
	// such as ../../blobs/id stay inside that protected tree. An
	// absolute target depends on the pod's mounts, and a ".." after
	// another link could escape even when path.Clean stays inside.
	if path.IsAbs(target) {
		return true
	}
	depth := strings.Count(rel, "/") - 1
	for _, part := range strings.Split(target, "/") {
		switch part {
		case "", ".":
		case "..":
			if depth == 0 {
				return true
			}
			depth--
		default:
			depth = 0 // no parent steps are safe after another component
		}
	}
	return false
}

// Files records the file versions present before the first process
// check. A short-lived child can write a file and exit between process
// scans. Keep stable output, omitting additions and changed files.
type Files map[string]fileVersion

type fileVersion struct {
	dev, ino           uint64
	size, mtime, ctime int64
}

func version(info fs.FileInfo, st *syscall.Stat_t) fileVersion {
	return fileVersion{uint64(st.Dev), st.Ino, info.Size(), info.ModTime().UnixNano(), st.Ctim.Nano()} //nolint:unconvert // Stat_t.Dev is uint32 on Linux MIPS.
}

// Unchanged accepts all files when there is no live process check.
func (f Files) Unchanged(rel string, info fs.FileInfo) bool {
	if f == nil || info.IsDir() {
		return true
	}
	v, ok := f[rel]
	st, statOK := info.Sys().(*syscall.Stat_t)
	return ok && statOK && v == version(info, st)
}

// BeforeCheck records file versions without following links.
func BeforeCheck(ctx context.Context, src string) (Files, error) {
	root, err := os.OpenRoot(src)
	if err != nil {
		return nil, err
	}
	defer func() { _ = root.Close() }()
	f := Files{}
	return f, scan(ctx, root, f)
}

// CheckCredentialLinks examines the whole source, even entries excluded
// from the copy. Never resolve a pod's symlink through the host.
func CheckCredentialLinks(ctx context.Context, root *os.Root) error {
	return scan(ctx, root, nil)
}

func scan(ctx context.Context, root *os.Root, files Files) error {
	return fs.WalkDir(root.FS(), ".", func(rel string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if d.Type()&fs.ModeSymlink != 0 {
			target, err := root.Readlink(rel)
			if err != nil {
				return err
			}
			if CredentialLink(rel, target) {
				return ErrCredentialAlias
			}
		}
		// The version scan serves both writers. The fallback omits all
		// hardlinks when opening files. Only the whole-volume writer
		// (CheckCredentialLinks) needs to refuse the copy for one.
		credential := files == nil && d.Type().IsRegular() && CredentialFile(rel)
		if credential || files != nil && !d.IsDir() {
			info, err := root.Lstat(rel)
			if err != nil {
				return err
			}
			st, ok := info.Sys().(*syscall.Stat_t)
			if !ok || credential && st.Nlink > 1 {
				return ErrCredentialAlias
			}
			if files != nil {
				files[rel] = version(info, st)
			}
		}
		return nil
	})
}
