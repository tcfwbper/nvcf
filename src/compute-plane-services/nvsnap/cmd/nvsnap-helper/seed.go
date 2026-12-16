// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The seed copies a cache into a pod's cachedir.
//
// A cache set or a restore's cache (no --marker, no --links) is merged
// into the destination as before: copied over what is there, then listed.
//
// A cachedir capture (--marker or --links: the CRIU fallback's seed) is
// seeded as one generation, under one invariant: everything a generation
// needs lives inside a fresh, private directory the helper makes itself,
// written and synced before anything points at it, and the only change
// to shared state is one rename(2) of the `current` pointer. With D the
// destination (--to, the app's own cachedir mount):
//
//	D/.nvsnap-seed/                       the generation root: the helper's (owner, not writable by others)
//	D/.nvsnap-seed/gen-<16 hex>/          a generation, mkdirat 0700 until it is whole
//	    tree/<consumer>/...               the capture's files, its links, every consumer directory
//	    .nvsnap-seeded                    the index of tree's files (--index)
//	    source                            the capture it was made of (marker identity, manifest digest)
//	D/.nvsnap-seed/current -> gen-<hex>   replaced by symlinkat + renameat, never written in place
//	D/<consumer> -> ../.nvsnap-seed/current/tree/<consumer>
//
// A consumer is a compile cache's fixed path (cachedirlayout.Consumers:
// cache/torchinductor, cache/.triton/cache, ...), where the webhook points
// the engine's env. Its link is made once, after a `current` exists, and
// never rewritten: a later seed changes only `current`. A consumer path
// that is anything else (the engine's own directory from a cold start, a
// link of another target) is left as it is, and that cache starts cold.
//
// No journal, no replay, no temporary name in a shared directory. Every
// file of a generation is written through the generation's descriptor
// (/proc/self/fd/N), which no rename of a parent can redirect; the index
// and the source are created O_EXCL beneath it, no link followed. A crash
// at any step leaves the old `current`, whole; a generation that never
// became current is removed by name by the next seed and never read.

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"golang.org/x/sys/unix"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/cachedirlayout"
)

// seedCmd copies a cache set into the pod's cachedir, then lists what it
// placed. With --keep-owners every entry gets the owner and full mode it
// has in the set, as the engine left it: a restored engine reopens these
// files, and CRIU refuses any whose mode differs from the dump. Without,
// the copy is opened to any user (it is the pod's scratch, not the shared
// volume), each mode given at the entry's making or through its own
// descriptor, never by name after. With --marker it first waits for the
// source to be brought to the node, and past --deadline copies nothing. It never fails the pod: a
// missing or broken source leaves the cache as it was and the engine
// compiles as it would have anyway.
//
// A cachedir capture (--marker or --links) is seeded only whole and
// current, as a generation (seedGeneration).
func seedCmd(args []string) {
	fs := flag.NewFlagSet("seed", flag.ExitOnError)
	from := fs.String("from", "", "source directory")
	to := fs.String("to", "", "destination directory")
	label := fs.String("label", "", "what is seeded, for the log")
	index := fs.String("index", "", "file listing the seeded paths: under --to, or in the generation")
	keepOwners := fs.Bool("keep-owners", false, "give every entry its owner and full mode in --from instead of opening the copy to any user")
	marker := fs.String("marker", "", "wait for this file before copying: --from is being brought to the node")
	links := fs.String("links", "", "JSON manifest of the capture: its files, directories and links")
	deadline := fs.Int("deadline", 900, "seconds to wait for --marker; past them nothing is copied")
	generation := fs.String("generation", "", "the generation of the capture the pod's rank record named at admission: the only one seeded")
	strict := fs.Bool("strict", false, "a cold namespace seed (seed_strict.go): --links is the capture's manifest, of generation --gen; the copy is given to --uid")
	gen := fs.String("gen", "", "with --strict: the generation the manifest must hash to")
	uid := fs.Int("uid", -1, "with --strict: the uid the engine runs as")
	gid := fs.Int("gid", -1, "with --strict: the group the copy belongs to")
	groups := fs.String("groups", "", "with --strict: the engine's groups, comma-separated")
	privileged := fs.Bool("privileged", false, "with --strict: the engine reads past permissions")
	_ = fs.Parse(args)
	if *strict {
		strictSeedCmd(*from, *to, *links, *gen, *label, *marker, *deadline, *uid, *gid, *groups, *privileged)
		return
	}
	if *marker != "" {
		if ok, why := awaitMarkerOf(*marker, *generation, time.Duration(*deadline)*time.Second, 2*time.Second); !ok {
			fmt.Printf("nvsnap: %s: %s; the engine starts without it\n", *label, why)
			*from = ""
		}
	}
	if *marker == "" && *links == "" {
		seedMerge(*from, *to, *label, *index, *keepOwners)
		return
	}
	n, reason := seedGeneration(genOpts{from: *from, to: *to, marker: *marker, manifest: *links, index: *index,
		generation: *generation, exact: *keepOwners, consumers: cachedirlayout.Consumers()})
	if reason == alreadySeeded {
		fmt.Printf("nvsnap: %s: %s; nothing to do\n", *label, reason)
		return
	}
	if reason != "" {
		fmt.Printf("nvsnap: %s is not seeded (%s); the cachedir keeps its current generation, if any, and the engine starts without this one\n", *label, reason)
		return
	}
	fmt.Printf("nvsnap: seeded %s, %d files\n", *label, n)
}

// seedMerge copies from into to over what is there, opens it to every
// user unless exact, and lists the files under to into index. The
// destination root is reached and made without a link (openRoot), and
// every write under it goes through its descriptor (copy.go).
func seedMerge(from, to, label, index string, exact bool) (copied int) {
	root, err := openRoot(to, true)
	if err != nil {
		fmt.Printf("nvsnap: %s is not seeded: %v\n", label, err)
		return 0
	}
	defer func() { _ = unix.Close(root) }()
	b := &beneath{fd: root}
	var foreign []string
	made := inodes{}
	if from != "" {
		if fi, err := os.Stat(from); err == nil && fi.IsDir() {
			// Only the files copied into place: a copy that fails (the
			// app's directory where the set has a file, a link on the
			// way) is not seeded. Copies are written in the helper's own
			// directory and renamed into place (copyTreeAt), so a native
			// sidecar already running beside this init can neither
			// redirect a write nor have a file of its taken for a copy.
			if err := copyTreeAt(from, b, copyOpts{exact: exact, copied: &copied, foreign: &foreign, made: made}); err != nil {
				fmt.Fprintln(os.Stderr, "nvsnap: seed:", err)
			}
		}
	}
	dir, err := fdPath(root)
	if err != nil {
		fmt.Fprintln(os.Stderr, "nvsnap: seed:", err)
		return copied
	}
	// "/.": the directory the magic link names, walked, not the link.
	// A name another writer's file holds (errForeign) is not the seed's.
	files := slices.DeleteFunc(listFiles(dir+"/.", index), func(f string) bool { return slices.Contains(foreign, f) })
	if index != "" {
		if err := writeNewBeneath(b, index, []byte(strings.Join(files, "\n")+"\n")); err != nil {
			fmt.Fprintln(os.Stderr, "nvsnap: seed index:", err)
		}
	}
	// The files of the seed, not what the cachedir held before it.
	fmt.Printf("nvsnap: seeded %s, %d files (%d in the cachedir)\n", label, copied, len(files))
	return copied
}

// writeNewBeneath writes data to name, a path under b's root reached
// without a link, as a new file: what was at the name (a file, or a link a
// previous writer planted) is unlinked, never opened, and the file is
// created O_EXCL, so nothing outside the root is ever written.
func writeNewBeneath(b *beneath, name string, data []byte) error {
	if !filepath.IsLocal(name) || filepath.Clean(name) != name {
		return fmt.Errorf("%q is not a path under the root", name)
	}
	dir, base, err := b.parent(name)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(dir) }()
	if err := unix.Unlinkat(dir, base, 0); err != nil && !errors.Is(err, unix.ENOENT) {
		return &fs.PathError{Op: "unlinkat", Path: name, Err: err}
	}
	atWriterCheck("index", dir, base)
	return createAt(dir, base, data)
}

// createAt creates name in dir (O_EXCL, no link followed) holding data.
func createAt(dir int, name string, data []byte) error {
	fd, err := unix.Openat(dir, name, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o644)
	if err != nil {
		return &fs.PathError{Op: "openat", Path: name, Err: err}
	}
	f := os.NewFile(uintptr(fd), name)
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

const (
	genRootName    = cachedirlayout.GenerationRoot
	genPrefix      = "gen-"
	currentName    = "current"
	currentTmpName = ".current-"
	genTree        = "tree"
	genSource      = "source"

	// maxManifestBytes caps a capture's manifest, maxSourceBytes a
	// generation's source record: read with the cap, a larger or sparse
	// file is refused, never allocated.
	maxManifestBytes = 64 << 20
	maxSourceBytes   = 4 << 10
	maxMarkerBytes   = 2 * sha256.Size
	nameMax          = cachedirlayout.NameMax
)

var (
	genNameRE    = regexp.MustCompile(`^gen-[0-9a-f]{16}$`)
	currentTmpRE = regexp.MustCompile(`^\.current-[0-9a-f]{16}$`)
)

// atSeedStep runs at each step of a generation seed; crash tests kill the
// helper there. Steps in order: locked, collected, made, copied, checked,
// linked, written, synced, pointed, renamed, consumers, done.
var atSeedStep = func(step string) {}

// afterSeedCheck runs once the new generation is current, before the
// consumer paths are made; tests set it.
var afterSeedCheck = func() {}

// genOpts is a generation seed's input. generation is the one the pod's
// rank record named at admission: the only one seeded.
type genOpts struct {
	from, to, marker, manifest, index string
	generation                        string
	exact                             bool
	consumers                         []string
}

// seedGeneration seeds the capture at o.from as a new generation of the
// cachedir o.to, made current, and returns how many files it holds; or
// why it did not, with o.to's `current` left as it was.
func seedGeneration(o genOpts) (files int, reason string) {
	// Not there: made empty and open, as an emptyDir is; reached through
	// a link: refused.
	dfd, err := openRoot(o.to, true)
	if err != nil {
		return 0, fmt.Sprintf("cannot open the cachedir %s: %v", o.to, err)
	}
	defer func() { _ = unix.Close(dfd) }()
	gfd, err := openGenRoot(dfd)
	if err != nil {
		return 0, err.Error()
	}
	defer func() { _ = unix.Close(gfd) }()
	// One seed of a cachedir at a time.
	if lerr := unix.Flock(gfd, unix.LOCK_EX); lerr != nil {
		return 0, fmt.Sprintf("cannot lock the generation root: %v", lerr)
	}
	atSeedStep("locked")
	cur := currentGen(gfd)
	// Other generations go only once what `current` names is durable
	// (an earlier seed's sync of its rename may have failed): while it is
	// not, the one a power loss may bring back is kept, with every other.
	durable := syncGenRoot(gfd) == nil
	if durable {
		collectGens(gfd, cur)
	}
	sweepCopyDirs(gfd)
	atSeedStep("collected")
	// Whatever happens below, a current generation (this seed's or an
	// earlier one's) has its consumer links, and the others go.
	defer func() {
		if cur != "" {
			linkConsumers(dfd, o.consumers)
		}
		atSeedStep("consumers")
		if durable {
			collectGens(gfd, cur)
		}
		atSeedStep("done")
	}()
	if o.from == "" {
		return 0, "no capture to seed"
	}
	if o.manifest == "" {
		return 0, "a capture is seeded only with its manifest (--links)"
	}
	// The marker tells two captures of one listing apart: without it a
	// retry could not keep what the engine added, nor a new capture be
	// told from an old one.
	if o.marker == "" {
		return 0, "a capture is seeded only with its ready marker (--marker)"
	}
	// The one gate: the generation the rank record named when the pod was
	// admitted. A marker alone never decides; without a generation the
	// engine starts cold.
	if o.generation == "" {
		return 0, "a capture is seeded only with the generation its rank record names (--generation)"
	}
	before, err := readSeedSource(o.marker, o.manifest)
	if err != nil {
		return 0, "the capture cannot be read: " + err.Error()
	}
	if why := before.notOf(o.generation); why != "" {
		return 0, why
	}
	m, err := parseSeedManifest(before.manifest, o.consumers)
	if err != nil {
		return 0, err.Error()
	}
	if !slices.ContainsFunc(o.consumers, func(c string) bool { return consumerFree(dfd, c) }) {
		return 0, "every compile cache path of the cachedir is the engine's own"
	}
	id := before.identity()
	if cur != "" && bytes.Equal(readGenSource(gfd, cur), id) {
		return 0, alreadySeeded
	}
	if fi, err := os.Stat(o.from); err != nil || !fi.IsDir() {
		return 0, fmt.Sprintf("%s is not a directory (%v)", o.from, err)
	}
	name, n, why := buildGen(gfd, o, before, m, id)
	if why != "" {
		return 0, why
	}
	// The flip: one rename of `current`, to a generation that is whole
	// and synced.
	tmp := currentTmpName + randomHex()
	if err := unix.Symlinkat(name, gfd, tmp); err != nil {
		return 0, fmt.Sprintf("cannot make the new pointer: %v", err)
	}
	atSeedStep("pointed")
	if err := unix.Renameat(gfd, tmp, gfd, currentName); err != nil {
		_ = unix.Unlinkat(gfd, tmp, 0)
		return 0, fmt.Sprintf("cannot make the generation current: %v", err)
	}
	prev := cur
	cur = name
	if err := syncGenRoot(gfd); err != nil {
		// The rename may not survive a power loss: the previous
		// generation stays, whole, until a sync of the root succeeds.
		durable = false
		fmt.Fprintf(os.Stderr, "nvsnap: seed: the generation root is not synced (%v); the previous generation %q is kept, and after a power loss it may be current again\n", err, prev)
	} else {
		durable = true
	}
	afterSeedCheck()
	atSeedStep("renamed")
	return n, ""
}

// syncGenRoot makes the rename of `current` durable; a test makes it
// fail.
var syncGenRoot = unix.Fsync

// syncGeneration makes a whole generation durable before anything names
// it (syncfs of its filesystem); a test makes it fail.
var syncGeneration = unix.Syncfs

// alreadySeeded is the reason of a seed whose capture is the current
// generation's: nothing to do. Its message says so.
const alreadySeeded = "the current generation is of this capture already"

// buildGen makes a generation of the capture: copied, checked, linked,
// indexed, opened to the engine and synced, under a fresh name in the
// generation root; its name and file count, or why not. A generation it
// does not finish is removed.
func buildGen(gfd int, o genOpts, before seedSource, m seedManifest, id []byte) (name string, files int, reason string) {
	made := genPrefix + randomHex()
	if err := unix.Mkdirat(gfd, made, 0o700); err != nil {
		return "", 0, fmt.Sprintf("cannot make a generation: %v", err)
	}
	name = made
	done := false
	defer func() {
		if !done {
			// By its own name: a return clears the result.
			_ = removeAllAt(gfd, made)
		}
	}()
	atSeedStep("made")
	gen, err := unix.Openat(gfd, name, unix.O_RDONLY|unix.O_DIRECTORY|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0)
	if err != nil {
		return "", 0, fmt.Sprintf("cannot open the generation: %v", err)
	}
	defer func() { _ = unix.Close(gen) }()
	root, err := fdPath(gen)
	if err != nil {
		return "", 0, err.Error()
	}
	tree := filepath.Join(root, genTree)
	// The tree is a directory of the generation's own, made here and
	// opened without following; every write into it goes through it
	// (copyInto), with copies written in a copy directory of the root.
	// Opened to the engine at its mkdirat (mkdirFinal), as every
	// directory the seed makes in it is.
	treeMode := uint32(0o777)
	if o.exact {
		treeMode = 0o755
	}
	if err := mkdirFinal(gen, genTree, treeMode); err != nil {
		return "", 0, fmt.Sprintf("cannot make the tree: %v", err)
	}
	tfd, terr := noLinkAt(gen, genTree, unix.O_RDONLY|unix.O_DIRECTORY)
	if terr != nil {
		return "", 0, fmt.Sprintf("the copied tree is not a directory of the generation: %v", terr)
	}
	tb := &beneath{fd: tfd}
	defer tb.close()
	// The tree is made here: it and what the seed makes in it are the
	// only inodes the seed changes the mode of.
	mine := inodes{}
	mine.add(tfd)
	cerr := withCopyDir(gfd, func(tmp int) error {
		return copyInto(o.from, tb, tmp, copyOpts{exact: o.exact, strict: true, made: mine})
	})
	atSeedStep("copied")
	if why := seedProblem(before, o.marker, o.manifest, tree, cerr); why != "" {
		return "", 0, why
	}
	atSeedStep("checked")
	// Each link resolves to the place the kernel resolved it to at
	// capture (SeedLinkTarget).
	root, rerr := filepath.Abs(o.to)
	if rerr != nil {
		return "", 0, rerr.Error()
	}
	links := make(map[string]string, len(m.Links))
	for l := range m.Links {
		links[l] = cachedirlayout.SeedLinkTarget(l, m, root)
	}
	for _, l := range sortedKeys(links) {
		if err := mkdirsOpen(tb, path.Dir(l)); err != nil {
			return "", 0, fmt.Sprintf("link %s: %v", l, err)
		}
		dir, base, err := tb.parent(l)
		if err != nil {
			return "", 0, fmt.Sprintf("link %s: %v", l, err)
		}
		atWriterCheck("gen-link", dir, base)
		err = unix.Symlinkat(links[l], dir, base)
		_ = unix.Close(dir)
		if err != nil {
			return "", 0, fmt.Sprintf("link %s: %v", l, err)
		}
	}
	for _, c := range o.consumers {
		if err := mkdirsOpen(tb, c); err != nil {
			return "", 0, fmt.Sprintf("compile cache %s: %v", c, err)
		}
	}
	atSeedStep("linked")
	// The tree as it is now, after its last change: every file, directory
	// and link of the capture as the manifest lists it.
	written := m
	written.Links = links
	if why := genTreeProblem(tree, written); why != "" {
		return "", 0, why
	}
	list := listFiles(tree, "")
	gb := &beneath{fd: gen}
	if o.index != "" && validGenFile(o.index) {
		if err := gb.create(o.index, []byte(strings.Join(list, "\n")+"\n")); err != nil {
			return "", 0, "cannot write the index: " + err.Error()
		}
	}
	if err := gb.create(genSource, id); err != nil {
		return "", 0, "cannot record the source: " + err.Error()
	}
	atSeedStep("written")
	// Open to the engine only now, whole; then durable.
	if err := unix.Fchmod(gen, 0o755); err != nil {
		return "", 0, err.Error()
	}
	if err := syncGeneration(gen); err != nil {
		return "", 0, "cannot sync the generation: " + err.Error()
	}
	atSeedStep("synced")
	done = true
	return name, len(list), ""
}

// validGenFile reports a name the index may have in a generation: one
// component, none of the generation's own.
func validGenFile(name string) bool {
	return name != "" && !strings.ContainsAny(name, "/\x00") && name != "." && name != ".." &&
		name != genTree && name != genSource && len(name) <= nameMax
}

// create makes rel under the root (O_EXCL, no link anywhere on the way)
// holding data.
func (b *beneath) create(rel string, data []byte) error {
	fd, err := b.open(rel, unix.O_WRONLY|unix.O_CREAT|unix.O_EXCL|unix.O_NOFOLLOW)
	if err != nil {
		return err
	}
	f := os.NewFile(uintptr(fd), rel)
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

// fdPath is the path of the directory open at fd that resolves through
// the descriptor (/proc/self/fd/N), checked to be that directory.
func fdPath(fd int) (string, error) {
	p := fmt.Sprintf("/proc/self/fd/%d", fd)
	var a, b unix.Stat_t
	if err := unix.Fstat(fd, &a); err != nil {
		return "", err
	}
	if err := unix.Stat(p, &b); err != nil || a.Dev != b.Dev || a.Ino != b.Ino {
		return "", fmt.Errorf("the generation cannot be reached through %s (%w)", p, err)
	}
	return p, nil
}

// mkdirsOpen makes rel's directories under the root one by one, no link
// followed; one it makes is opened to every user (the engine adds to it)
// at its mkdirat (mkdirFinal).
func mkdirsOpen(b *beneath, rel string) error {
	if rel == "." || rel == "" {
		return nil
	}
	cur := "."
	for _, c := range strings.Split(rel, "/") {
		dir, err := b.open(cur, unix.O_PATH|unix.O_DIRECTORY)
		if err != nil {
			return err
		}
		err = mkdirFinal(dir, c, 0o777)
		if err == nil {
			atWriterCheck("gen-dir", dir, c)
		}
		_ = unix.Close(dir)
		if err != nil && !errors.Is(err, unix.EEXIST) {
			return &fs.PathError{Op: "mkdirat", Path: path.Join(cur, c), Err: err}
		}
		cur = path.Join(cur, c)
	}
	fd, err := b.open(rel, unix.O_PATH|unix.O_DIRECTORY)
	if err != nil {
		return err
	}
	return unix.Close(fd)
}

// openGenRoot makes or opens the generation root under the cachedir: a
// directory, no link, the helper's, writable by no other user. Anything
// else is refused.
func openGenRoot(dfd int) (int, error) {
	if err := mkdirFinal(dfd, genRootName, 0o755); err == nil {
		atWriterCheck("gen-root", dfd, genRootName)
	} else if !errors.Is(err, unix.EEXIST) {
		return -1, fmt.Errorf("cannot make the generation root: %w", err)
	}
	fd, err := noLinkAt(dfd, genRootName, unix.O_RDONLY|unix.O_DIRECTORY)
	if err != nil {
		return -1, fmt.Errorf("the generation root is not a directory of the helper's: %w", err)
	}
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		_ = unix.Close(fd)
		return -1, err
	}
	if st.Uid != uint32(os.Geteuid()) || st.Mode&0o022 != 0 { //nolint:gosec // a uid fits
		_ = unix.Close(fd)
		return -1, fmt.Errorf("the generation root is owned by %d with mode %o: not the helper's", st.Uid, st.Mode&0o7777)
	}
	return fd, nil
}

// currentGen is the generation `current` names, a generation directory
// that is there; "" when there is none.
func currentGen(gfd int) string {
	name, err := readlinkAt(gfd, currentName)
	if err != nil || !genNameRE.MatchString(name) {
		return ""
	}
	fd, err := noLinkAt(gfd, name, unix.O_PATH|unix.O_DIRECTORY)
	if err != nil {
		return ""
	}
	_ = unix.Close(fd)
	return name
}

// readGenSource is the source record of generation name, read with its
// cap; nil when it cannot be read whole.
func readGenSource(gfd int, name string) []byte {
	gen, err := noLinkAt(gfd, name, unix.O_PATH|unix.O_DIRECTORY)
	if err != nil {
		return nil
	}
	defer func() { _ = unix.Close(gen) }()
	// O_NONBLOCK: a FIFO planted there is opened at once, not waited on,
	// and then refused by its fstat (readCappedFile).
	fd, err := noLinkAt(gen, genSource, unix.O_RDONLY|unix.O_NONBLOCK)
	if err != nil {
		return nil
	}
	f := os.NewFile(uintptr(fd), genSource)
	defer func() { _ = f.Close() }()
	b, err := readCappedFile(f, maxSourceBytes)
	if err != nil {
		return nil
	}
	return b
}

// collectGens removes, by name, the generations other than keep and the
// pointers a seed left unrenamed. Nothing in them is read.
func collectGens(gfd int, keep string) {
	names, err := dirNames(gfd)
	if err != nil {
		return
	}
	for _, n := range names {
		switch {
		case genNameRE.MatchString(n) && n != keep:
			if err := removeAllAt(gfd, n); err != nil {
				fmt.Fprintf(os.Stderr, "nvsnap: seed: cannot remove an old generation %s: %v\n", n, err)
			}
		case currentTmpRE.MatchString(n):
			_ = unix.Unlinkat(gfd, n, 0)
		}
	}
}

// consumerTarget is the link a consumer path holds: the consumer in the
// current generation, relative to the consumer's directory.
func consumerTarget(c string) string {
	return strings.Repeat("../", strings.Count(c, "/")) + path.Join(genRootName, currentName, genTree, c)
}

// consumerFree reports whether consumer c of the cachedir may hold the
// seed's link: it is not there, or is that link, and no directory on the
// way is a link or a file. Nothing is changed.
func consumerFree(dfd int, c string) bool {
	parts := strings.Split(c, "/")
	cur := dfd
	defer func() {
		if cur != dfd {
			_ = unix.Close(cur)
		}
	}()
	for _, p := range parts[:len(parts)-1] {
		next, err := noLinkAt(cur, p, unix.O_PATH|unix.O_DIRECTORY)
		if errors.Is(err, unix.ENOENT) {
			return true
		}
		if err != nil {
			return false
		}
		if cur != dfd {
			_ = unix.Close(cur)
		}
		cur = next
	}
	got, err := readlinkAt(cur, parts[len(parts)-1])
	return errors.Is(err, unix.ENOENT) || err == nil && got == consumerTarget(c)
}

// linkConsumers makes each consumer path that is not there the link to
// it in the current generation, with the directories on the way (open to
// every user). A path that is something else is left as it is, and said.
func linkConsumers(dfd int, consumers []string) {
	for _, c := range consumers {
		if err := linkConsumer(dfd, c); err != nil {
			fmt.Printf("nvsnap: %s is not the seed's link (%v); that cache is the engine's own and starts cold\n", c, err)
		}
	}
}

func linkConsumer(dfd int, c string) error {
	parts := strings.Split(c, "/")
	cur := dfd
	defer func() {
		if cur != dfd {
			_ = unix.Close(cur)
		}
	}()
	for _, p := range parts[:len(parts)-1] {
		_ = mkdirFinal(cur, p, 0o777)
		atWriterCheck("consumer-dir", cur, p)
		next, err := noLinkAt(cur, p, unix.O_RDONLY|unix.O_DIRECTORY)
		if err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		if cur != dfd {
			_ = unix.Close(cur)
		}
		cur = next
	}
	base, want := parts[len(parts)-1], consumerTarget(c)
	got, err := readlinkAt(cur, base)
	switch {
	case err == nil && got == want:
		return nil
	case err == nil:
		return fmt.Errorf("a link to %q", got)
	case errors.Is(err, unix.ENOENT):
		atWriterCheck("consumer-link", cur, base)
		if err := unix.Symlinkat(want, cur, base); err != nil {
			return err
		}
		return unix.Fsync(cur)
	default:
		return errors.New("not a link")
	}
}

// readlinkAt is readlinkat(2) of name in dir.
func readlinkAt(dir int, name string) (string, error) {
	buf := make([]byte, 4096)
	n, err := unix.Readlinkat(dir, name, buf)
	if err != nil {
		return "", err
	}
	if n == len(buf) {
		return "", unix.ENAMETOOLONG
	}
	return string(buf[:n]), nil
}

// dirNames lists the directory open at fd.
func dirNames(fd int) ([]string, error) {
	dup, err := unix.Openat(fd, ".", unix.O_RDONLY|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	f := os.NewFile(uintptr(dup), ".")
	defer func() { _ = f.Close() }()
	return f.Readdirnames(-1)
}

// removeAllAt removes name from dir, and everything under it, by
// descriptor: no link is followed, a link is removed itself.
func removeAllAt(dir int, name string) error {
	err := unix.Unlinkat(dir, name, 0)
	if err == nil || errors.Is(err, unix.ENOENT) {
		return nil
	}
	if !errors.Is(err, unix.EISDIR) && !errors.Is(err, unix.EPERM) {
		return err
	}
	fd, err := noLinkAt(dir, name, unix.O_RDONLY|unix.O_DIRECTORY)
	if err != nil {
		return err
	}
	_ = unix.Fchmod(fd, 0o700) // its entries can be removed
	names, err := dirNames(fd)
	var first error
	if err != nil {
		first = err
	}
	for _, n := range names {
		if err := removeAllAt(fd, n); err != nil && first == nil {
			first = err
		}
	}
	_ = unix.Close(fd)
	if err := unix.Unlinkat(dir, name, unix.AT_REMOVEDIR); err != nil && !errors.Is(err, unix.ENOENT) && first == nil {
		first = err
	}
	return first
}

func randomHex() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		panic(err) // crypto/rand does not fail on Linux
	}
	return hex.EncodeToString(b[:])
}

func sortedKeys(m map[string]string) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// seedSource is what identifies the capture a seed copies: its ready
// marker's identity and the generation it marks, and its manifest's
// bytes.
type seedSource struct {
	marker   markerID
	marked   string
	manifest []byte
}

// generationOf is the generation of a capture's manifest bytes: their
// digest, as the agent records it.
func generationOf(manifest []byte) string {
	sum := sha256.Sum256(manifest)
	return hex.EncodeToString(sum[:])
}

// notOf is why s is not generation gen, the one the rank record named at
// admission: the marker marks another, or the manifest is of another; ""
// when it is.
func (s seedSource) notOf(gen string) string {
	if s.marked != gen {
		return fmt.Sprintf("the node marks generation %.12s, the pod was admitted with %.12s", s.marked, gen)
	}
	if got := generationOf(s.manifest); got != gen {
		return fmt.Sprintf("the capture is of generation %.12s, the pod was admitted with %.12s", got, gen)
	}
	return ""
}

// identity is the source record a generation of s holds.
func (s seedSource) identity() []byte {
	sum := sha256.Sum256(s.manifest)
	return fmt.Appendf(nil, "marker %d %d %d\nmanifest %x\n", s.marker.dev, s.marker.ino, s.marker.mtime, sum)
}

// markerID is a file's identity and last change: a marker withdrawn and
// written again is another file, or the same one changed later.
type markerID struct {
	dev, ino uint64
	mtime    int64
}

func readMarkerID(p string) (markerID, error) {
	fi, err := os.Stat(p)
	if err != nil {
		return markerID{}, err
	}
	id := markerID{mtime: fi.ModTime().UnixNano()}
	if st, ok := fi.Sys().(*syscall.Stat_t); ok {
		id.dev, id.ino = uint64(st.Dev), st.Ino //nolint:unconvert // Dev is not uint64 on every platform
	}
	return id, nil
}

// readSeedSource reads the identity of the capture behind marker and
// manifest; either may be unset. The manifest is read with its cap.
func readSeedSource(marker, manifest string) (seedSource, error) {
	var s seedSource
	var err error
	if marker != "" {
		if s.marker, err = readMarkerID(marker); err != nil {
			return s, err
		}
		b, err := readCapped(marker, maxMarkerBytes)
		if err != nil {
			return s, err
		}
		s.marked = string(b)
	}
	if manifest != "" {
		if s.manifest, err = readCapped(manifest, maxManifestBytes); err != nil {
			return s, err
		}
	}
	return s, nil
}

// readCapped reads the regular file p whole, if it is at most max bytes:
// its size is checked before anything is read, and no more than max+1
// bytes are, so a large or sparse file is refused, not allocated.
func readCapped(p string, max int64) ([]byte, error) {
	// O_NONBLOCK: a FIFO is opened at once and refused by its fstat;
	// O_NOFOLLOW: a link is refused, not read through.
	f, err := os.OpenFile(p, os.O_RDONLY|syscall.O_NONBLOCK|syscall.O_NOFOLLOW, 0) //nolint:gosec // the init container's own read-only mount
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	return readCappedFile(f, max)
}

func readCappedFile(f *os.File, max int64) ([]byte, error) {
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is not a regular file", f.Name())
	}
	if fi.Size() > max {
		return nil, fmt.Errorf("%s is %d bytes, more than %d", f.Name(), fi.Size(), max)
	}
	b, err := io.ReadAll(io.LimitReader(f, max+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > max {
		return nil, fmt.Errorf("%s is more than %d bytes", f.Name(), max)
	}
	return b, nil
}

// seedManifest is what a seed reads of a capture's manifest.
type seedManifest = cachedirlayout.Manifest

// parseSeedManifest reads a capture's manifest and refuses one a
// generation cannot hold as it is (cachedirlayout.CheckManifest, the
// judgment the agent makes before it marks a capture ready).
func parseSeedManifest(b []byte, consumers []string) (seedManifest, error) {
	var m seedManifest
	if err := json.Unmarshal(b, &m); err != nil {
		return m, fmt.Errorf("the manifest cannot be read: %w", err)
	}
	return m, cachedirlayout.CheckManifest(m, consumers)
}

// seedProblem is why the copy at dst is not the whole, current capture
// read as before; "" when it is.
func seedProblem(before seedSource, marker, manifest, dst string, copyErr error) string {
	if copyErr != nil {
		return "the copy did not read every entry: " + copyErr.Error()
	}
	after, err := readSeedSource(marker, manifest)
	if err != nil {
		return "the capture was withdrawn during the copy: " + err.Error()
	}
	if after.marker != before.marker || after.marked != before.marked || !bytes.Equal(after.manifest, before.manifest) {
		return "the capture changed during the copy"
	}
	if manifest == "" {
		return ""
	}
	var m seedManifest
	if err := json.Unmarshal(after.manifest, &m); err != nil {
		return "the manifest cannot be read: " + err.Error()
	}
	for _, f := range m.Files {
		if !filepath.IsLocal(filepath.FromSlash(f.Path)) {
			return fmt.Sprintf("%q is outside the cache", f.Path)
		}
		fi, err := os.Lstat(filepath.Join(dst, filepath.FromSlash(f.Path)))
		switch {
		case err != nil:
			return fmt.Sprintf("%s is missing", f.Path)
		case !fi.Mode().IsRegular():
			return fmt.Sprintf("%s is not a regular file", f.Path)
		case fi.Size() != f.Size:
			return fmt.Sprintf("%s is %d bytes, the manifest lists %d", f.Path, fi.Size(), f.Size)
		}
	}
	return ""
}

// genTreeProblem is why the tree at dst does not hold the capture of m as
// its manifest lists it: each file a regular file of its size, each
// directory a directory, each link with its target; "" when it does.
func genTreeProblem(dst string, m seedManifest) string {
	at := func(p string) string { return filepath.Join(dst, filepath.FromSlash(p)) }
	for _, f := range m.Files {
		fi, err := os.Lstat(at(f.Path))
		if err != nil || !fi.Mode().IsRegular() || fi.Size() != f.Size {
			return fmt.Sprintf("%s is not the file the manifest lists (%v)", f.Path, err)
		}
	}
	for _, d := range m.Dirs {
		if fi, err := os.Lstat(at(d)); err != nil || !fi.IsDir() {
			return fmt.Sprintf("%s is not a directory (%v)", d, err)
		}
	}
	for l, target := range m.Links {
		if got, err := os.Readlink(at(l)); err != nil || got != target {
			return fmt.Sprintf("%s is not the link the manifest lists: %q (%v)", l, got, err)
		}
	}
	return ""
}

// beneath resolves paths under a root directory without following a
// symbolic link in any component (openat2 RESOLVE_BENEATH |
// RESOLVE_NO_SYMLINKS).
type beneath struct{ fd int }

const beneathResolve = unix.RESOLVE_BENEATH | unix.RESOLVE_NO_SYMLINKS | unix.RESOLVE_NO_MAGICLINKS

// openBeneath opens the directory root (openRoot: no link on the way) as
// the root of a beneath.
func openBeneath(root string) (*beneath, error) {
	fd, err := openRoot(root, false)
	if err != nil {
		return nil, err
	}
	return &beneath{fd: fd}, nil
}

func (b *beneath) close() { _ = unix.Close(b.fd) }

// openat2 is unix.Openat2; tests make it fail as a kernel or seccomp
// profile without it does.
var openat2 = unix.Openat2

// openat2Missing: openat2 failed with ENOSYS or EPERM once.
var openat2Missing atomic.Bool

// open opens rel under the root (flags as open(2)). Where openat2 is
// missing (ENOSYS: a kernel before 5.6) or denied (ENOSYS or EPERM: a
// seccomp profile), found once per process, rel is walked instead.
func (b *beneath) open(rel string, flags int) (int, error) {
	if !openat2Missing.Load() {
		how := &unix.OpenHow{Flags: uint64(flags | unix.O_CLOEXEC), Resolve: beneathResolve} //nolint:gosec // flags are non-negative
		if flags&unix.O_CREAT != 0 {
			how.Mode = 0o644
		}
		fd, err := openat2(b.fd, rel, how)
		if err == nil {
			return fd, nil
		}
		if !errors.Is(err, unix.ENOSYS) && !errors.Is(err, unix.EPERM) {
			return -1, &fs.PathError{Op: "openat2", Path: rel, Err: err}
		}
		openat2Missing.Store(true)
	}
	fd, err := b.walk(rel, flags)
	if err != nil {
		return -1, &fs.PathError{Op: "openat", Path: rel, Err: err}
	}
	return fd, nil
}

// walk opens rel one component at a time from the root, each directory
// with openat O_NOFOLLOW, as openat2 RESOLVE_BENEATH|RESOLVE_NO_SYMLINKS
// resolves it: a link anywhere on the way, the last component included,
// is refused with ELOOP, and ".." with EXDEV.
func (b *beneath) walk(rel string, flags int) (int, error) {
	if rel == "." {
		return unix.Openat(b.fd, ".", flags|unix.O_CLOEXEC, 0)
	}
	parts := strings.Split(rel, "/")
	dir := b.fd
	defer func() {
		if dir != b.fd {
			_ = unix.Close(dir)
		}
	}()
	for i, c := range parts {
		if c == "" || c == "." || c == ".." {
			return -1, unix.EXDEV
		}
		if i == len(parts)-1 {
			return noLinkAt(dir, c, flags)
		}
		next, err := noLinkAt(dir, c, unix.O_PATH|unix.O_DIRECTORY)
		if err != nil {
			return -1, err
		}
		if dir != b.fd {
			_ = unix.Close(dir)
		}
		dir = next
	}
	return -1, unix.EINVAL // not reached: rel has a last component
}

// noLinkAt opens name in dir without following it: a link is ELOOP,
// whatever the flags (O_PATH|O_NOFOLLOW would open the link itself,
// O_DIRECTORY|O_NOFOLLOW would say ENOTDIR). O_CREAT creates with 0644.
func noLinkAt(dir int, name string, flags int) (int, error) {
	isLink := func() bool {
		var st unix.Stat_t
		return unix.Fstatat(dir, name, &st, unix.AT_SYMLINK_NOFOLLOW) == nil && st.Mode&unix.S_IFMT == unix.S_IFLNK
	}
	fd, err := unix.Openat(dir, name, flags|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o644)
	if err != nil {
		if (errors.Is(err, unix.ENOTDIR) || errors.Is(err, unix.ELOOP)) && isLink() {
			return -1, unix.ELOOP
		}
		return -1, err
	}
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		_ = unix.Close(fd)
		return -1, err
	}
	if st.Mode&unix.S_IFMT == unix.S_IFLNK {
		_ = unix.Close(fd)
		return -1, unix.ELOOP
	}
	return fd, nil
}

// parent opens rel's directory (O_PATH) and returns it with rel's name.
func (b *beneath) parent(rel string) (int, string, error) {
	fd, err := b.open(filepath.Dir(rel), unix.O_PATH|unix.O_DIRECTORY)
	return fd, filepath.Base(rel), err
}
