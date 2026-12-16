// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// nvsnap-helper runs the small steps nvsnap adds to a workload's pod: wait
// for a shared model, write it, seed a cache, sweep a volume into the page
// cache. (Holding a container idle is cmd/nvsnap-idle, which must be
// single-threaded.) It is static and comes from the node's nvsnap bundle
// (the agent stages /criu-bundle there), mounted read-only, so a step runs
// in the workload's own image, needing no extra pull, yet depends on
// nothing in it: no shell, no coreutils, no particular architecture.
//
// Where a step runs a program of the workload (a chart's own download, the
// image's Hugging Face downloader), the helper executes it directly,
// without a shell, and finds it on the image's own PATH.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/cachedirlayout"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	cmd, args := os.Args[1], os.Args[2:]
	var err error
	code := 0
	switch cmd {
	case "skip":
		skipCmd(args)
		return
	case "wait":
		code, err = waitCmd(args)
	case "write":
		code, err = writeCmd(args)
	case "seed":
		seedCmd(args)
	case "model-cache":
		code, err = modelCacheCmd(args)
	case "prewarm":
		prewarmCmd(args)
	case "await-pid-floor":
		awaitPIDFloorCmd(args, "/proc/sys/kernel/ns_last_pid")
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "nvsnap:", err)
		if code == 0 {
			code = 1
		}
	}
	os.Exit(code)
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: nvsnap-helper skip | wait | write | seed | model-cache | prewarm | await-pid-floor [flags] [-- command...]")
	os.Exit(2)
}

// tryFlags collects repeated --try values: alternative program names, the
// first found on PATH runs.
type tryFlags []string

func (t *tryFlags) String() string     { return strings.Join(*t, ",") }
func (t *tryFlags) Set(v string) error { *t = append(*t, v); return nil }

// command resolves the program to run: the first --try found on PATH with
// args, else args as given. It returns nil when there is nothing to run.
func command(try []string, args []string) ([]string, error) {
	if len(try) == 0 {
		if len(args) == 0 {
			return nil, nil
		}
		return args, nil
	}
	for _, name := range try {
		if p, err := exec.LookPath(name); err == nil {
			return append([]string{p}, args...), nil
		}
	}
	return nil, fmt.Errorf("none of %s is on PATH", strings.Join(try, ", "))
}

// run executes argv with the helper's stdio and returns its exit code.
func run(argv []string) (int, error) {
	c := exec.Command(argv[0], argv[1:]...)
	c.Stdin, c.Stdout, c.Stderr = os.Stdin, os.Stdout, os.Stderr
	err := c.Run()
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		return exit.ExitCode(), fmt.Errorf("%s exited %d", argv[0], exit.ExitCode())
	}
	if err != nil {
		return 127, err
	}
	return 0, nil
}

// idle holds a restore placeholder until the restored process takes over:
// it reaps whatever is reparented to it, and every two seconds runs a
// short child, so a pid the agent reserves in the namespace shows up in
// it. SIGTERM ends it cleanly.
// skipCmd stands in for a step that does not run: it says why and exits 0.
func skipCmd(args []string) {
	fs := flag.NewFlagSet("skip", flag.ExitOnError)
	reason := fs.String("reason", "", "why the step does not run")
	_ = fs.Parse(args)
	fmt.Println("nvsnap: skipped:", *reason)
}

// waitCmd waits for a shared model's completion marker. On a recorded
// failure, or past the deadline, it falls back: with --in-place it runs
// the given download (none: it lets the engine download), else the
// landing is read-only here and it fails, so the pod is recreated on its
// own download.
func waitCmd(args []string) (int, error) {
	fs := flag.NewFlagSet("wait", flag.ExitOnError)
	marker := fs.String("marker", "", "completion marker")
	failed := fs.String("failed", "", "failure marker")
	deadline := fs.Int("deadline", 1800, "seconds")
	inPlace := fs.Bool("in-place", false, "the landing is writable: fall back to the download here")
	var try tryFlags
	fs.Var(&try, "try", "program to run the fallback with, first found on PATH")
	_ = fs.Parse(args)
	if *marker == "" {
		return 2, errors.New("wait: --marker is required")
	}
	start := time.Now()
	reason := ""
	for {
		if exists(*marker) {
			fmt.Println("nvsnap: model complete, skipping download")
			return 0, nil
		}
		if *failed != "" && exists(*failed) {
			b, _ := os.ReadFile(*failed)
			reason = "shared download failed: " + strings.TrimSpace(string(b))
			break
		}
		if time.Since(start) >= time.Duration(*deadline)*time.Second {
			reason = "marker deadline passed"
			break
		}
		time.Sleep(5 * time.Second)
	}
	fmt.Println("nvsnap:", reason)
	if !*inPlace {
		fmt.Println("nvsnap: the shared model volume is read-only here; the pod is recreated on its own download")
		return 1, nil
	}
	argv, err := command(try, fs.Args())
	if err != nil || argv == nil {
		fmt.Println("nvsnap: no download step to fall back to; the engine downloads the model itself")
		return 0, nil
	}
	fmt.Println("nvsnap: downloading locally")
	return run(argv)
}

// writeCmd runs a download into dir, then records completion: the marker
// holds the bytes written, also reported as the termination message.
func writeCmd(args []string) (int, error) {
	fs := flag.NewFlagSet("write", flag.ExitOnError)
	marker := fs.String("marker", "", "completion marker")
	failed := fs.String("failed", "", "failure marker to clear")
	dir := fs.String("dir", "", "landing directory")
	writable := fs.Int("writable-wait", 0, "seconds to wait for the landing to become writable")
	var try tryFlags
	fs.Var(&try, "try", "program to run, first found on PATH")
	_ = fs.Parse(args)
	if *marker == "" || *dir == "" {
		return 2, errors.New("write: --marker and --dir are required")
	}
	if exists(*marker) {
		fmt.Println("nvsnap: model already complete")
		return 0, nil
	}
	for waited := 0; syscall.Access(*dir, 2) != nil; waited += 2 { // W_OK
		if waited >= *writable {
			fmt.Fprintf(os.Stderr, "nvsnap: landing %s is not writable\n", *dir)
			break
		}
		time.Sleep(2 * time.Second)
	}
	if *failed != "" {
		_ = os.Remove(*failed)
	}
	argv, err := command(try, fs.Args())
	if err != nil {
		return 127, err
	}
	if argv == nil {
		return 2, errors.New("write: no command to run")
	}
	if code, err := run(argv); err != nil {
		return code, err
	}
	syscall.Sync()
	n := treeBytes(*dir)
	size := strconv.FormatInt(n, 10)
	if err := os.WriteFile(*marker, []byte(size), 0o644); err != nil {
		return 1, fmt.Errorf("write marker: %w", err)
	}
	_ = os.WriteFile("/dev/termination-log", []byte(size), 0o644)
	return 0, nil
}

// treeBytes is the apparent size of the files under dir.
func treeBytes(dir string) int64 {
	var n int64
	_ = filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			if fi, err := d.Info(); err == nil {
				n += fi.Size()
			}
		}
		return nil
	})
	return n
}

// awaitMarker waits for marker, polling every poll, for at most deadline.
func awaitMarker(marker string, deadline, poll time.Duration) bool {
	ok, _ := awaitMarkerOf(marker, "", deadline, poll)
	return ok
}

// otherMarkerGrace is how long a marker of another generation may stay
// before the seed gives up on its own: the time the node's agent takes to
// see the pod and withdraw a marker of a generation the record no longer
// names (ensureCachedirLocal withdraws it before it fetches). Not
// measured on a cluster; it bounds a wait that is otherwise the whole
// deadline.
var otherMarkerGrace = 30 * time.Second

// awaitMarkerOf waits for marker to mark generation gen (any marker when
// gen is ""), polling every poll, for at most deadline; why it stopped
// waiting when it did not get it. No marker, or one being replaced, is
// waited for. A marker of another generation that stays otherMarkerGrace
// ends the wait at once: the node holds a generation the agent is not
// replacing (the record moved on since the pod was admitted), and the
// engine starts cold rather than after the deadline.
func awaitMarkerOf(marker, gen string, deadline, poll time.Duration) (ok bool, why string) {
	start := time.Now()
	other, otherSince := "", time.Time{}
	for {
		if gen == "" && exists(marker) {
			return true, ""
		}
		b, err := readCapped(marker, maxMarkerBytes)
		switch {
		case gen != "" && err == nil && string(b) == gen:
			return true, ""
		case gen != "" && err == nil:
			if string(b) != other || otherSince.IsZero() {
				other, otherSince = string(b), time.Now()
			}
			if time.Since(otherSince) >= otherMarkerGrace {
				return false, fmt.Sprintf("the node marks generation %.12s, not %.12s, the pod's", other, gen)
			}
		default:
			other, otherSince = "", time.Time{}
		}
		if time.Since(start) >= deadline {
			return false, fmt.Sprintf("not ready after %s", deadline)
		}
		time.Sleep(poll)
	}
}

// listFiles returns the regular files under root, relative and sorted,
// without skip.
func listFiles(root, skip string) []string {
	var out []string
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err == nil && d.IsDir() && p == filepath.Join(root, cachedirlayout.GenerationRoot) {
			return fs.SkipDir // a generation seed's own (seed.go): not of this seed
		}
		if err != nil || !d.Type().IsRegular() {
			return nil
		}
		rel, _ := filepath.Rel(root, p)
		if rel != skip {
			out = append(out, rel)
		}
		return nil
	})
	sort.Strings(out)
	return out
}

// prewarmCmd reads a volume once so its pages are in the node's cache
// before the engine loads them. Parallelism comes from byte ranges, not
// files: a model is a dozen files, a few of them most of the bytes.
// Symlinks are followed (a Hugging Face snapshot is read through its entry
// names), original/ and blobs/ are skipped. Best effort, never fails.
// NVSNAP_PREWARM=0 in the environment turns it off.
func prewarmCmd(args []string) {
	fs := flag.NewFlagSet("prewarm", flag.ExitOnError)
	root := fs.String("root", "", "directory to read")
	workers := fs.Int("workers", 8, "parallel readers")
	chunk := fs.Int64("chunk", 256<<20, "bytes per range of a large file")
	_ = fs.Parse(args)
	if os.Getenv("NVSNAP_PREWARM") == "0" {
		return
	}
	type rng struct {
		path     string
		off, len int64
	}
	work := make(chan rng, 64)
	var wg sync.WaitGroup
	for range max(*workers, 1) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, 16<<20)
			for r := range work {
				f, err := os.Open(r.path)
				if err != nil {
					continue
				}
				for off, end := r.off, r.off+r.len; off < end; {
					n := int64(len(buf))
					if end-off < n {
						n = end - off
					}
					k, err := f.ReadAt(buf[:n], off)
					off += int64(k)
					if err != nil {
						break
					}
				}
				_ = f.Close()
			}
		}()
	}
	seen := map[[2]uint64]bool{}
	var walk func(dir string)
	walk = func(dir string) {
		ents, err := os.ReadDir(dir)
		if err != nil {
			return
		}
		for _, e := range ents {
			p := filepath.Join(dir, e.Name())
			if e.Name() == "original" || e.Name() == "blobs" {
				continue
			}
			fi, err := os.Stat(p) // follows symlinks
			if err != nil {
				continue
			}
			st, _ := fi.Sys().(*syscall.Stat_t)
			if fi.IsDir() {
				if st != nil {
					k := [2]uint64{st.Dev, st.Ino}
					if seen[k] {
						continue // a symlink loop
					}
					seen[k] = true
				}
				walk(p)
				continue
			}
			if !fi.Mode().IsRegular() {
				continue
			}
			for off := int64(0); off < fi.Size(); off += *chunk {
				work <- rng{path: p, off: off, len: min(*chunk, fi.Size()-off)}
			}
		}
	}
	walk(*root)
	close(work)
	wg.Wait()
}

func exists(p string) bool { _, err := os.Stat(p); return err == nil }
