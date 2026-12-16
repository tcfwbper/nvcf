// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"syscall"

	"golang.org/x/sys/unix"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/cachedirlayout"
)

// Every write of both seeds (the merge seed and a generation's tree) goes
// through copyInto: no path is resolved twice and none through a link.
//
//   - Each destination directory is reached beneath the destination root
//     (openat2 RESOLVE_BENEATH|RESOLVE_NO_SYMLINKS, or the noLinkAt walk):
//     a link anywhere on the way, the last name included, is refused, so a
//     directory link planted in the destination never redirects a copy.
//   - A file is written whole in a private directory of the helper's (a
//     copy directory in the generation root, 0700), synced, given its
//     owner, mode and times through its own descriptor (fchown, fchmod,
//     futimes), and only then renamed into place. Nothing is ever changed
//     through a path: a name swapped for a link by another writer is at
//     most what the rename moves, never what a chmod or chown reaches.
//   - A link is made with symlinkat and its owner given through an O_PATH
//     descriptor of the link itself.
//
// No temporary name is ever in the destination, so no file a seed
// installs can be taken for one.

// copyOpts: exact gives every entry its source's owner and full mode, past
// the umask, and reports a failure to give them; strict reports any entry
// that could not be read or copied, which is otherwise skipped. copied,
// if set, counts the regular files copied into place.
type copyOpts struct {
	exact, strict bool
	copied        *int
	// foreign collects the files whose name holds another writer's file
	// once copied (errForeign): left as they are, and not the seed's.
	foreign *[]string
	// made collects the inodes the copy made in this run (inodes): the
	// only ones the seed ever changes the owner or mode of. An entry that
	// was at a name before the copy is not the helper's, and is left.
	made inodes
}

// inodes is a set of inodes (device and number) the helper made in this
// run, each recorded through its own descriptor: a file written in the
// helper's copy directory and renamed into place, a directory or link
// made there and moved to a free name, a directory a generation seed made
// in its own tree. The owner and mode of nothing else are ever changed:
// an entry at the name before the seed, or a file another name links to,
// may be anyone's inode (a hard link to a file outside the cachedir).
// Never global: inode numbers are reused.
type inodes map[[2]uint64]bool

// add records the inode open at fd; a nil set records nothing.
func (s inodes) add(fd int) {
	var st unix.Stat_t
	if s != nil && unix.Fstat(fd, &st) == nil {
		s[[2]uint64{uint64(st.Dev), st.Ino}] = true //nolint:unconvert // Dev's type differs by arch
	}
}

// has: the inode of st was made in this run.
func (s inodes) has(st *unix.Stat_t) bool {
	return s[[2]uint64{uint64(st.Dev), st.Ino}] //nolint:unconvert // Dev's type differs by arch
}

// sameInode: what is at name in the directory open at dir is the inode
// open at fd.
func sameInode(fd, dir int, name string) error {
	var mine, got unix.Stat_t
	if err := unix.Fstat(fd, &mine); err != nil {
		return err
	}
	if err := unix.Fstatat(dir, name, &got, unix.AT_SYMLINK_NOFOLLOW); err != nil {
		return err
	}
	if got.Dev != mine.Dev || got.Ino != mine.Ino {
		return errors.New("another inode is at the name")
	}
	return nil
}

// errForeign: what is at a copied file's name is not the file written.
var errForeign = errors.New("another writer's file is at the name")

// afterCopyEntry runs after copyInto has handled each entry; tests set it
// to change the source while a copy is under way.
var afterCopyEntry = func(rel string) {}

// syncCopy syncs a copy before it is renamed into place; a variable so a
// test can make it fail.
var syncCopy = unix.Fsync

// atWriterCheck runs at each point where the writer has checked or made
// an entry (name in the directory open at dir) and is about to use it;
// race tests swap the entry there. Points: root-dir, gen-root, copy-dir,
// copy-link, copy-file-temp, copy-file-placed, open-to-all, gen-dir,
// gen-link, consumer-dir, consumer-link, index.
var atWriterCheck = func(point string, dir int, name string) {}

// copyDirRE names the private directories copies are written in.
var copyDirRE = regexp.MustCompile(`^copy-[0-9a-f]{16}$`)

// copyTree copies the tree at src into the directory dst, made if it is
// not there and never reached through a link (openRoot): copyTreeAt.
func copyTree(src, dst string, o copyOpts) error {
	fd, err := openRoot(dst, true)
	if err != nil {
		return err
	}
	b := &beneath{fd: fd}
	defer b.close()
	return copyTreeAt(src, b, o)
}

// copyTreeAt copies the tree at src into the root of b (copyInto), with a
// copy directory of its own in the root's generation root, under that
// root's lock: one seed of a cachedir at a time.
func copyTreeAt(src string, b *beneath, o copyOpts) error {
	gfd, err := openGenRoot(b.fd)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(gfd) }()
	if err := unix.Flock(gfd, unix.LOCK_EX); err != nil {
		return fmt.Errorf("cannot lock the generation root: %w", err)
	}
	sweepCopyDirs(gfd)
	return withCopyDir(gfd, func(tmp int) error { return copyInto(src, b, tmp, o) })
}

// sweepCopyDirs removes the copy directories a killed seed left in the
// generation root open at gfd. The caller holds the root's lock: no copy
// is in flight.
func sweepCopyDirs(gfd int) {
	names, err := dirNames(gfd)
	if err != nil {
		return
	}
	for _, n := range names {
		if copyDirRE.MatchString(n) {
			_ = removeAllAt(gfd, n)
		}
	}
}

// withCopyDir runs f with a fresh copy directory (0700) of the generation
// root open at gfd. After, what is in it is removed through its own
// descriptor, and the directory itself only while its name is still that
// directory: cleanup never goes by a name pattern.
func withCopyDir(gfd int, f func(tmp int) error) error {
	name := "copy-" + randomHex()
	if err := unix.Mkdirat(gfd, name, 0o700); err != nil {
		return fmt.Errorf("cannot make a copy directory: %w", err)
	}
	tmp, err := noLinkAt(gfd, name, unix.O_RDONLY|unix.O_DIRECTORY)
	if err != nil {
		return err
	}
	defer func() {
		if names, derr := dirNames(tmp); derr == nil {
			for _, n := range names {
				_ = removeAllAt(tmp, n)
			}
		}
		var mine, there unix.Stat_t
		if unix.Fstat(tmp, &mine) == nil && unix.Fstatat(gfd, name, &there, unix.AT_SYMLINK_NOFOLLOW) == nil &&
			mine.Dev == there.Dev && mine.Ino == there.Ino {
			_ = unix.Unlinkat(gfd, name, unix.AT_REMOVEDIR)
		}
		_ = unix.Close(tmp)
	}()
	return f(tmp)
}

// copyInto copies src's contents into the directory dst, keeping modes,
// times and links; existing directories are merged into. Files are
// written in tmp, a directory on dst's filesystem no one else writes.
func copyInto(src string, dst *beneath, tmp int, o copyOpts) error {
	var first error
	fail := func(err error, report bool) {
		if report && first == nil {
			first = err
		}
	}
	n := 0
	_ = filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			fail(err, o.exact || o.strict)
			return nil // best effort: skip what cannot be read
		}
		rel, _ := filepath.Rel(src, p)
		if rel == genRootName && d.IsDir() {
			return fs.SkipDir // the helper's own place in the destination
		}
		if rel != "." && cachedirlayout.CredentialFile(filepath.ToSlash(rel)) {
			// Never installed, whatever capture holds it: left out. A
			// generation whose manifest lists one is then refused, as
			// for any file its tree lacks.
			if d.IsDir() {
				return fs.SkipDir
			}
			return nil
		}
		defer afterCopyEntry(rel)
		info, err := d.Info()
		if err != nil {
			fail(err, o.strict)
			return nil
		}
		switch {
		case rel == ".":
			fd, err := dst.open(".", unix.O_RDONLY|unix.O_DIRECTORY)
			if err != nil {
				fail(err, true)
				return fs.SkipAll
			}
			// The root is the helper's only when it made it in this run
			// (a generation's tree); a merge seed's cachedir is not.
			var st unix.Stat_t
			if unix.Fstat(fd, &st) == nil && o.made.has(&st) {
				fail(setMeta(fd, info, o.exact, false), o.exact)
			}
			_ = unix.Close(fd)
		case d.IsDir():
			n++
			if err := copyDir(dst, rel, tmp, fmt.Sprintf("d%d", n), info, o); err != nil {
				fail(err, o.strict || o.exact)
				return fs.SkipDir
			}
		case info.Mode()&fs.ModeSymlink != 0:
			n++
			if err := copyLink(p, dst, rel, tmp, fmt.Sprintf("l%d", n), info, o); err != nil {
				if errors.Is(err, errForeign) && o.foreign != nil {
					*o.foreign = append(*o.foreign, rel) // another writer's, as for a file
				}
				fail(err, o.strict || o.exact)
			}
		case info.Mode().IsRegular():
			n++
			if err := copyFileInto(p, dst, rel, tmp, fmt.Sprintf("f%d", n), info, o); err != nil {
				fmt.Fprintln(os.Stderr, "nvsnap: seed:", err)
				if errors.Is(err, errForeign) && o.foreign != nil {
					*o.foreign = append(*o.foreign, rel)
				}
				fail(err, o.exact || o.strict)
				return nil
			}
			if o.copied != nil {
				*o.copied++
			}
		}
		return nil
	})
	return first
}

// copyDir makes directory rel under dst, never through a link: made as
// name in tmp and moved to rel only while no entry is there
// (RENAME_NOREPLACE), then given its source's owner and mode through its
// own descriptor. A directory already at rel is merged into and left as
// it is: it is not the helper's, and its owner and mode are not changed.
func copyDir(dst *beneath, rel string, tmp int, name string, info fs.FileInfo, o copyOpts) error {
	parent, base, err := dst.parent(rel)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(parent) }()
	// Its mode at the mkdirat (mkdirFinal): opened to the engine (it adds
	// to the directory), or the source's with exact (setMeta gives the
	// rest through the descriptor).
	mode := uint32(0o777)
	if o.exact {
		mode = uint32(info.Mode().Perm() | 0o700)
	}
	if err := mkdirFinal(tmp, name, mode); err != nil {
		return &fs.PathError{Op: "mkdirat", Path: name, Err: err}
	}
	fd, err := noLinkAt(tmp, name, unix.O_RDONLY|unix.O_DIRECTORY)
	if err != nil {
		_ = unix.Unlinkat(tmp, name, unix.AT_REMOVEDIR)
		return &fs.PathError{Op: "openat", Path: name, Err: err}
	}
	defer func() { _ = unix.Close(fd) }()
	if err := unix.Renameat2(tmp, name, parent, base, unix.RENAME_NOREPLACE); err != nil {
		_ = unix.Unlinkat(tmp, name, unix.AT_REMOVEDIR)
		if !errors.Is(err, unix.EEXIST) {
			return &fs.PathError{Op: "renameat2", Path: rel, Err: err}
		}
		atWriterCheck("copy-dir", parent, base)
		there, err := noLinkAt(parent, base, unix.O_PATH|unix.O_DIRECTORY)
		if err != nil {
			return &fs.PathError{Op: "openat", Path: rel, Err: err}
		}
		return unix.Close(there)
	}
	atWriterCheck("copy-dir", parent, base)
	if err := sameInode(fd, parent, base); err != nil {
		return fmt.Errorf("%s is not the directory made, left as it is (%v)", rel, err)
	}
	o.made.add(fd)
	return setMeta(fd, info, o.exact, false)
}

// copyLink makes link rel under dst with the target of the link at p: made
// as name in tmp and renamed over what is at rel (a directory there stays,
// and it fails), then given its owner through its own O_PATH descriptor.
func copyLink(p string, dst *beneath, rel string, tmp int, name string, info fs.FileInfo, o copyOpts) error {
	target, err := os.Readlink(p)
	if err != nil {
		return err
	}
	parent, base, err := dst.parent(rel)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(parent) }()
	if err := unix.Symlinkat(target, tmp, name); err != nil {
		return &fs.PathError{Op: "symlinkat", Path: name, Err: err}
	}
	fd, err := unix.Openat(tmp, name, unix.O_PATH|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		_ = unix.Unlinkat(tmp, name, 0)
		return &fs.PathError{Op: "openat", Path: name, Err: err}
	}
	defer func() { _ = unix.Close(fd) }()
	if err := unix.Renameat(tmp, name, parent, base); err != nil {
		_ = unix.Unlinkat(tmp, name, 0)
		return &fs.PathError{Op: "renameat", Path: rel, Err: err}
	}
	atWriterCheck("copy-link", parent, base)
	// What is at the name must be the link made, whoever runs the seed: a
	// name another writer swapped meanwhile fails the copy, and is left.
	if err := sameInode(fd, parent, base); err != nil {
		return fmt.Errorf("%s is no longer the link made (%v): %w", rel, err, errForeign)
	}
	o.made.add(fd)
	if os.Geteuid() != 0 {
		return nil
	}
	return setMeta(fd, info, o.exact, true)
}

// copyFileInto copies the regular file at p to rel under dst: written as
// name in tmp, synced, given its owner, mode and times through its
// descriptor, then renamed into place. A failure leaves rel as it was.
func copyFileInto(p string, dst *beneath, rel string, tmp int, name string, info fs.FileInfo, o copyOpts) error {
	exact := o.exact
	in, err := os.OpenFile(p, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return err
	}
	defer func() { _ = in.Close() }()
	if fi, err := in.Stat(); err != nil || !fi.Mode().IsRegular() {
		return fmt.Errorf("%s is no longer a regular file (%v)", rel, err)
	}
	fd, err := unix.Openat(tmp, name, unix.O_RDWR|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return &fs.PathError{Op: "openat", Path: name, Err: err}
	}
	out := os.NewFile(uintptr(fd), name)
	placed := false
	defer func() {
		_ = out.Close()
		if !placed {
			_ = unix.Unlinkat(tmp, name, 0)
		}
	}()
	if _, err := io.Copy(out, in); err != nil {
		return err
	}
	if err := syncCopy(fd); err != nil {
		return err
	}
	if err := setMeta(fd, info, exact, false); err != nil {
		return err
	}
	if !exact {
		// Readable by any user unless only its owner may read it
		// (openMode: the restoring engine's user is not part of the
		// capture's key, and the seed gives the file its source's owner).
		// Its final mode, through its descriptor, before the rename:
		// never by name after it.
		if err := unix.Fchmod(fd, openMode(uint32(info.Mode().Perm()))); err != nil {
			return err
		}
	}
	mt := unix.NsecToTimeval(info.ModTime().UnixNano())
	if err := unix.Futimes(fd, []unix.Timeval{mt, mt}); err != nil {
		return err
	}
	atWriterCheck("copy-file-temp", tmp, name)
	parent, base, err := dst.parent(rel)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(parent) }()
	if err := unix.Renameat(tmp, name, parent, base); err != nil {
		return &fs.PathError{Op: "renameat", Path: rel, Err: err}
	}
	placed = true
	atWriterCheck("copy-file-placed", parent, base)
	// What is at the name must be the file written, or the copy fails.
	// What is there otherwise is left as it is: another writer's file
	// (renamed over the name since, or swapped into the copy directory
	// before the rename) is not provably this copy's at an unlink, and a
	// check of the name cannot prove it. Never unlinked by name.
	if err := sameInode(fd, parent, base); err != nil {
		return fmt.Errorf("%s is not the file written, left as it is (%v): %w", rel, err, errForeign)
	}
	o.made.add(fd)
	return nil
}

// mkdirFinal makes directory name in dir with mode, past the umask: its
// final mode, given at the mkdirat. A mode given later by name could
// reach a directory another writer put there meanwhile.
func mkdirFinal(dir int, name string, mode uint32) error {
	umaskMu.Lock()
	defer umaskMu.Unlock()
	old := unix.Umask(0)
	defer unix.Umask(old)
	return unix.Mkdirat(dir, name, mode)
}

// umaskMu serializes mkdirFinal's change of the process umask.
var umaskMu sync.Mutex

// openMode is the mode a seed opened to every user gives a file of mode
// perm: readable by any user, writable only by its owner, executable by
// all when executable by someone. A file only its owner may read keeps
// its mode: the compile caches and the Hugging Face cache write theirs
// readable by all (umask), and a tool writes a secret owner-only.
func openMode(perm uint32) uint32 {
	if perm&0o077 == 0 {
		return perm
	}
	m := perm&^0o022 | 0o444
	if perm&0o111 != 0 {
		m |= 0o111
	}
	return m
}

// setMeta gives the entry open at fd (a link through O_PATH) its source's
// owner, as cp -a does, when the helper is root; with exact also its full
// mode, setuid, setgid and sticky included (not a link's), and reports
// what it could not give. Only through the descriptor, never a path.
func setMeta(fd int, info fs.FileInfo, exact, link bool) error {
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return nil
	}
	if os.Geteuid() == 0 {
		if err := unix.Fchownat(fd, "", int(st.Uid), int(st.Gid), unix.AT_EMPTY_PATH); err != nil && exact {
			return err
		}
	}
	if !exact || link {
		return nil
	}
	// After the chown, which clears setuid and setgid.
	return unix.Fchmod(fd, st.Mode&0o7777)
}

// openRoot opens the directory at path p for reading, every component of
// it reached from "/" without following a link (noLinkAt): a root that is
// a link, or is reached through one, is refused (ELOOP), never written
// through. With create, the components that are not there are made one by
// one (mkdirat), and the root, when made, is opened to every user, as an
// emptyDir is.
func openRoot(p string, create bool) (int, error) {
	abs, err := filepath.Abs(p)
	if err != nil {
		return -1, err
	}
	dir, err := unix.Open("/", unix.O_PATH|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if err != nil {
		return -1, err
	}
	parts := strings.Split(strings.TrimPrefix(abs, "/"), "/")
	if abs == "/" {
		parts = nil
	}
	for i, c := range parts {
		last := i == len(parts)-1
		if create {
			// The root, when made, is opened to every user at its mkdirat;
			// a directory on the way to it keeps the umask's mode.
			mk := unix.Mkdirat
			if last {
				mk = mkdirFinal
			}
			if err := mk(dir, c, 0o777); err == nil {
				atWriterCheck("root-dir", dir, c)
			} else if !errors.Is(err, unix.EEXIST) {
				_ = unix.Close(dir)
				return -1, &fs.PathError{Op: "mkdirat", Path: abs, Err: err}
			}
		}
		flags := unix.O_PATH | unix.O_DIRECTORY
		if last {
			flags = unix.O_RDONLY | unix.O_DIRECTORY
		}
		next, err := noLinkAt(dir, c, flags)
		_ = unix.Close(dir)
		if err != nil {
			return -1, &fs.PathError{Op: "open", Path: "/" + strings.Join(parts[:i+1], "/"), Err: err}
		}
		dir = next
	}
	if len(parts) == 0 {
		fd, err := unix.Openat(dir, ".", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
		_ = unix.Close(dir)
		return fd, err
	}
	return dir, nil
}
