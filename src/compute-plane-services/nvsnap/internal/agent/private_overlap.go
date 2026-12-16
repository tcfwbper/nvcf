// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bufio"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// Whether two directories nest is decided on what the kernel resolves,
// never on their paths as written: a symlinked ancestor (logs ->
// checkpoints), a relative symlink or a bind mount makes two paths that
// read apart one tree. A path is resolved (resolvePath) and placed on its
// filesystem through the mount table (kernelPlace: the device and the
// path within it, as /proc/self/mountinfo names them); two places nest
// when they are on one device and one path is within the other.

// mountInfoPath is the mount table read; tests replace it.
var mountInfoPath = "/proc/self/mountinfo"

// resolvePath is p as the kernel resolves it (toollog.ResolvePath): every
// symlink of its longest existing prefix resolved, a ".." after a symlink
// taken from its target, and the rest (not made yet) as written.
func resolvePath(p string) string { return toollog.ResolvePath(p) }

// kernelMount is a mount table line's device, root within it, and mount
// point.
type kernelMount struct{ dev, root, point string }

// readMounts reads the mount table. An error (it cannot be opened, or a
// line cannot be read whole) fails the check that needs it: without the
// table a bind-mount alias cannot be seen.
func readMounts() ([]kernelMount, error) {
	f, err := os.Open(mountInfoPath)
	if err != nil {
		return nil, fmt.Errorf("read the mount table: %w", err)
	}
	defer func() { _ = f.Close() }()
	var out []kernelMount
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20)
	for sc.Scan() {
		left, _, _ := strings.Cut(sc.Text(), " - ")
		fl := strings.Fields(left)
		if len(fl) < 5 {
			continue
		}
		out = append(out, kernelMount{dev: fl[2], root: unescapeMount(fl[3]), point: unescapeMount(fl[4])})
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read the mount table: %w", err)
	}
	if len(out) == 0 {
		return nil, errors.New("read the mount table: no mount in it")
	}
	return out, nil
}

// unescapeMount undoes the mount table's octal escapes (\040 a space).
func unescapeMount(s string) string {
	if !strings.Contains(s, `\`) {
		return s
	}
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] == '\\' && i+4 <= len(s) {
			if n, err := strconv.ParseUint(s[i+1:i+4], 8, 8); err == nil {
				b.WriteByte(byte(n))
				i += 3
				continue
			}
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

// kernelPlace is resolved path p's device and its path within that
// device's filesystem: the last-mounted mount point holding p, its root
// joined with the rest. With no mount table it is ("", p).
func kernelPlace(p string, mounts []kernelMount) (dev, fsPath string) {
	best := -1
	for i, m := range mounts {
		if pathWithin(p, m.point) && (best < 0 || len(m.point) >= len(mounts[best].point)) {
			best = i
		}
	}
	if best < 0 {
		return "", p
	}
	m := mounts[best]
	rel := strings.TrimPrefix(strings.TrimPrefix(p, m.point), "/")
	return m.dev, filepath.Join(m.root, rel)
}

// dirsNest reports whether directories p and q are one, or one holds the
// other, as the kernel resolves them: by their resolved paths, and by
// their places on their filesystems (a bind mount of one under the other).
func dirsNest(p, q string, mounts []kernelMount) bool {
	rp, rq := resolvePath(p), resolvePath(q)
	if pathWithin(rp, rq) || pathWithin(rq, rp) {
		return true
	}
	dp, fp := kernelPlace(rp, mounts)
	dq, fq := kernelPlace(rq, mounts)
	return dp != "" && dp == dq && (pathWithin(fp, fq) || pathWithin(fq, fp))
}

// fileID is a file's device and inode.
type fileID struct{ dev, ino uint64 }

// idOf is p's fileID, following symlinks.
func idOf(p string) (fileID, bool) {
	var st syscall.Stat_t
	if err := syscall.Stat(p, &st); err != nil {
		return fileID{}, false
	}
	return fileID{uint64(st.Dev), st.Ino}, true //nolint:unconvert // Dev is uint64 on amd64, not on every arch
}

// privateIDs are the fileIDs of the private directories that exist, and
// of the legacy private places that remain.
func (c Config) privateIDs() map[fileID]bool {
	ids := map[fileID]bool{}
	for _, d := range c.privateDirs() {
		if d == "" {
			continue
		}
		if id, ok := idOf(d); ok {
			ids[id] = true
		}
	}
	// The legacy private places that remain (<root>/<name>, where earlier
	// agents made them), by their own device and inode, no link followed:
	// the serve points then refuse them through any alias the path rule
	// (legacyPrivateAt) cannot see, such as a bind mount of the checkpoint
	// directory under another served one.
	for _, root := range append([]string{c.CheckpointDir}, c.PreviousCheckpointDirs...) {
		if root == "" {
			continue
		}
		for name := range legacyPrivateNames {
			var st syscall.Stat_t
			if syscall.Lstat(filepath.Join(root, name), &st) == nil {
				ids[fileID{uint64(st.Dev), st.Ino}] = true //nolint:unconvert // Dev is uint64 on amd64, not on every arch
			}
		}
	}
	return ids
}

// legacyPrivateNames are the directories earlier agents kept private
// output in under the served checkpoint directory (failed captures'
// logs, restored pods' stacks, CRIU restore work, rails jobs). Startup
// moves or removes them (moveLegacyToolOutput, the rails jobs cleanup),
// but one can remain (a read-only mount, a failed remove): the serve
// points refuse them only where an agent made them, <root>/<name>
// (legacyPrivateAt, privateIDs), never inside a checkpoint or a capture.
var legacyPrivateNames = map[string]bool{
	legacyFailedLogsDir: true, legacyDiagnosticsDir: true, legacyRestoreWorkDir: true, legacyRailsJobsDir: true,
}

// legacyPrivateAt reports whether p is at or under a legacy private
// directory's place, <root>/<name>, root the checkpoint directory or an
// earlier one, compared as written and as resolved. That is the only
// place earlier agents made them (each joined the name onto the
// checkpoint directory itself), and the places privateIDs holds by device
// and inode, so the path rule and the identity rule agree. Nothing below
// <root>/<id> matches: there the names are a checkpoint's own content.
func (c Config) legacyPrivateAt(p string) bool {
	for _, root := range append([]string{c.CheckpointDir}, c.PreviousCheckpointDirs...) {
		if root == "" {
			continue
		}
		for _, r := range []string{filepath.Clean(root), resolvePath(root)} {
			rel, err := filepath.Rel(r, p)
			if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, "../") {
				continue
			}
			els := strings.Split(filepath.ToSlash(rel), "/")
			if legacyPrivateNames[els[0]] {
				return true
			}
		}
	}
	return false
}

// inPrivateDir reports whether p, or a directory holding it as the kernel
// resolves it, is a private directory (by device and inode, so a symlink
// or bind mount that aliases one is caught), or a legacy private
// directory's place (legacyPrivateAt, as written or resolved): the serve point's check
// that nothing it hands a peer is the agent's private output. A path that
// cannot be resolved is treated as private.
func (c Config) inPrivateDir(p string) bool {
	if c.legacyPrivateAt(p) {
		return true
	}
	ids := c.privateIDs()
	r, err := filepath.EvalSymlinks(p)
	if err != nil {
		return !errors.Is(err, fs.ErrNotExist)
	}
	if c.legacyPrivateAt(r) {
		return true
	}
	if len(ids) == 0 {
		return false
	}
	for cur := r; ; cur = filepath.Dir(cur) {
		if id, ok := idOf(cur); !ok || ids[id] {
			return true
		}
		if cur == filepath.Dir(cur) {
			return false
		}
	}
}

// privateWalkDir is a filepath.Walk step for a served tree: a directory
// that is a private one (ids, by device and inode) or at a legacy private
// directory's place (legacyPrivateAt) is skipped whole.
func (c Config) privateWalkDir(ids map[fileID]bool, path string, info fs.FileInfo) error {
	if info == nil || !info.IsDir() {
		return nil
	}
	if c.legacyPrivateAt(path) {
		return filepath.SkipDir
	}
	if len(ids) == 0 {
		return nil
	}
	if id, ok := idOf(path); ok && ids[id] {
		return filepath.SkipDir
	}
	return nil
}
