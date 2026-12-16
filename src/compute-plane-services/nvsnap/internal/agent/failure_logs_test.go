// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// failedCaptureDir is a failed capture's directory: CRIU's dump.log, a
// nested log, an image, and a log that is a symlink to a file outside.
func failedCaptureDir(t *testing.T, name string) (dir, outside string) {
	t.Helper()
	dir = filepath.Join(t.TempDir(), name)
	for f, body := range map[string]string{"dump.log": "Error (criu/x.c:1): boom", "pages-1.img": "image", "sub/restore.log": "r"} {
		p := filepath.Join(dir, f)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	outside = filepath.Join(t.TempDir(), "host-file")
	if err := os.WriteFile(outside, []byte("HOSTSECRET"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(dir, "evil.log")); err != nil {
		t.Fatal(err)
	}
	return dir, outside
}

// A failed capture's logs are kept in the tool log, 0600 files in 0700
// directories under umask 002 and 022, images and symlinks left out, and
// its error is returned as it was.
func TestKeepFailedCapture_PrivateAndRegularOnly(t *testing.T) {
	for _, mask := range []int{0o002, 0o022} {
		root := t.TempDir()
		if err := os.Chmod(root, 0o755); err != nil { // as a hostPath DirectoryOrCreate makes it
			t.Fatal(err)
		}
		restore := toollog.Configure(root, "n0")
		dir, _ := failedCaptureDir(t, "abc__20261016-171936")
		old := syscall.Umask(mask)
		in := errors.New("capture failed")
		got := keepFailedCapture(dir, in, logrus.NewEntry(logrus.New()))
		syscall.Umask(old)
		restore()
		if got != in {
			t.Errorf("error became %v", got)
		}
		kept := filepath.Join(root, toollog.FailedDir, "abc__20261016-171936")
		if b, err := os.ReadFile(filepath.Join(kept, "dump.log")); err != nil || string(b) != "Error (criu/x.c:1): boom" {
			t.Errorf("umask %03o: dump.log not kept: %q %v", mask, b, err)
		}
		var files []string
		_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil || p == root {
				return nil
			}
			fi, _ := os.Lstat(p)
			want := fs.FileMode(0o600)
			if d.IsDir() {
				want = fs.ModeDir | 0o700
			} else {
				rel, _ := filepath.Rel(kept, p)
				files = append(files, rel)
			}
			if fi.Mode() != want {
				t.Errorf("umask %03o: %s is %v, want %v", mask, p, fi.Mode(), want)
			}
			return nil
		})
		if fmt.Sprint(files) != "[dump.log sub_restore.log]" {
			t.Errorf("umask %03o: kept %v, want the two regular logs", mask, files)
		}
	}
}

// With no tool log configured nothing is kept anywhere, and the error is
// returned as it was.
func TestKeepFailedCapture_Unconfigured(t *testing.T) {
	t.Cleanup(toollog.Configure("", "n0"))
	dir, _ := failedCaptureDir(t, "abc")
	in := errors.New("x")
	if got := keepFailedCapture(dir, in, logrus.NewEntry(logrus.New())); got != in {
		t.Errorf("error became %v", got)
	}
}

// legacyFixture lays out <ckpt>/.failed-logs as an earlier agent could
// leave it, every file holding the canary: a run with a log, a nested log,
// an image and a symlink out of it, a FIFO, and a file at the top. It
// returns the checkpoint directory and the symlink's target.
func legacyFixture(t *testing.T) (ckpt, outside string) {
	t.Helper()
	ckpt = t.TempDir()
	legacy := filepath.Join(ckpt, legacyFailedLogsDir)
	run, outside := failedCaptureDir(t, "abc__20261122-233816")
	if err := os.MkdirAll(legacy, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(run, filepath.Join(legacy, "abc__20261122-233816")); err != nil {
		t.Fatal(err)
	}
	for f, body := range map[string]string{"stray.log": "LEGACYCANARY top", "abc__20261122-233816/criu-extra.log": "LEGACYCANARY extra"} {
		if err := os.WriteFile(filepath.Join(legacy, f), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := syscall.Mkfifo(filepath.Join(legacy, "abc__20261122-233816", "pipe.log"), 0o644); err != nil {
		t.Fatal(err)
	}
	return ckpt, outside
}

// legacyLeft fails unless the legacy directory is gone, every kept file
// is in the tool log and nothing under the checkpoint directory holds the
// canary.
func legacyLeft(t *testing.T, ckpt, root, outside, at string) {
	t.Helper()
	if _, err := os.Lstat(filepath.Join(ckpt, legacyFailedLogsDir)); !os.IsNotExist(err) {
		t.Errorf("%s: the legacy directory is still in the served checkpoint directory (%v)", at, err)
	}
	if canaryUnder(t, ckpt, "LEGACYCANARY") {
		t.Errorf("%s: a file under the checkpoint directory holds the canary", at)
	}
	for _, want := range []string{"LEGACYCANARY top", "LEGACYCANARY extra"} {
		if !canaryUnder(t, root, want) {
			t.Errorf("%s: %q is not in the tool log", at, want)
		}
	}
	if b, _ := os.ReadFile(outside); string(b) != "HOSTSECRET" {
		t.Errorf("%s: the symlink's target was touched", at)
	}
}

// Failed captures' logs an earlier agent kept under the checkpoint
// directory move into the tool log, the top-level ones and the images
// too; symlinks and FIFOs are removed without being followed or opened;
// the legacy directory is gone after.
func TestMigrateLegacyFailedLogs(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(toollog.Configure(root, "n0"))
	ckpt, outside := legacyFixture(t)
	if n := migrateLegacyFailedLogs(ckpt, logrus.NewEntry(logrus.New())); n != 5 {
		t.Errorf("moved %d files, want 5 (dump.log, restore.log, criu-extra.log, pages-1.img, stray.log)", n)
	}
	if b, err := os.ReadFile(filepath.Join(root, toollog.FailedDir, "abc__20261122-233816", "dump.log")); err != nil || len(b) == 0 {
		t.Errorf("dump.log not in the tool log: %v", err)
	}
	legacyLeft(t, ckpt, root, outside, "one run")
	if n := migrateLegacyFailedLogs(t.TempDir(), logrus.NewEntry(logrus.New())); n != 0 {
		t.Errorf("moved %d from a directory without legacy logs", n)
	}
}

// The move stopped after any one of its steps, as by a crash, and run
// again at the next start, ends the same: the legacy directory gone, the
// canary in the tool log only, each file kept once.
func TestMigrateLegacyFailedLogs_StoppedAtEveryStep(t *testing.T) {
	steps := 0
	func() {
		root := t.TempDir()
		t.Cleanup(toollog.Configure(root, "n0"))
		ckpt, _ := legacyFixture(t)
		prev := legacyMoveStep
		defer func() { legacyMoveStep = prev }()
		legacyMoveStep = func() { steps++ }
		migrateLegacyFailedLogs(ckpt, logrus.NewEntry(logrus.New()))
	}()
	if steps < 10 {
		t.Fatalf("only %d steps counted", steps)
	}
	type stop struct{}
	for k := 1; k <= steps; k++ {
		root := t.TempDir()
		restore := toollog.Configure(root, "n0")
		ckpt, outside := legacyFixture(t)
		prev := legacyMoveStep
		n := 0
		legacyMoveStep = func() {
			if n++; n == k {
				panic(stop{})
			}
		}
		func() {
			defer func() {
				if r := recover(); r != nil {
					if _, ok := r.(stop); !ok {
						panic(r)
					}
				}
			}()
			migrateLegacyFailedLogs(ckpt, logrus.NewEntry(logrus.New()))
		}()
		legacyMoveStep = prev
		migrateLegacyFailedLogs(ckpt, logrus.NewEntry(logrus.New()))
		at := fmt.Sprintf("stopped after step %d of %d", k, steps)
		legacyLeft(t, ckpt, root, outside, at)
		// Each file once: the rerun found its earlier copies.
		var names []string
		_ = filepath.WalkDir(filepath.Join(root, toollog.FailedDir), func(p string, d fs.DirEntry, err error) error {
			if err == nil && !d.IsDir() {
				names = append(names, filepath.Base(p))
			}
			return nil
		})
		if len(names) != 5 {
			t.Errorf("%s: tool log holds %v, want the 5 files once each", at, names)
		}
		restore()
	}
}

// A file the tool log cannot keep (here every name it may take is held
// by other content) is still removed from the served checkpoint
// directory: the move ends with the legacy directory gone, and counts
// the file as not kept.
func TestMigrateLegacyFailedLogs_RemovesWhatItCannotKeep(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(toollog.Configure(root, "n0"))
	taken := filepath.Join(root, toollog.FailedDir, "legacy")
	if err := os.MkdirAll(taken, 0o700); err != nil {
		t.Fatal(err)
	}
	for i := range 64 {
		n := "stray.log"
		if i > 0 {
			n = fmt.Sprintf("stray.log.%d", i)
		}
		if err := os.WriteFile(filepath.Join(taken, n), []byte("other"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	ckpt, outside := legacyFixture(t)
	if n := migrateLegacyFailedLogs(ckpt, logrus.NewEntry(logrus.New())); n != 4 {
		t.Errorf("moved %d files, want 4 (stray.log has no free name)", n)
	}
	if _, err := os.Lstat(filepath.Join(ckpt, legacyFailedLogsDir)); !os.IsNotExist(err) {
		t.Errorf("the legacy directory is still in the served checkpoint directory (%v)", err)
	}
	if canaryUnder(t, ckpt, "LEGACYCANARY") {
		t.Error("a file under the checkpoint directory holds the canary")
	}
	if b, _ := os.ReadFile(outside); string(b) != "HOSTSECRET" {
		t.Error("the symlink's target was touched")
	}
}

// At startup the legacy logs move out of every checkpoint directory the
// agent serves, the earlier ones too, and an earlier agent's restore work
// directories (CRIU's restore.log) go.
func TestMoveLegacyToolOutput_EveryCheckpointDir(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(toollog.Configure(root, "n0"))
	a := &Agent{log: logrus.New()}
	var ckpts []string
	for range 3 {
		ckpt, _ := legacyFixture(t)
		work := filepath.Join(ckpt, legacyRestoreWorkDir, "4242")
		if err := os.MkdirAll(work, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(work, "restore.log"), []byte("LEGACYCANARY restore"), 0o644); err != nil {
			t.Fatal(err)
		}
		diag := filepath.Join(ckpt, legacyDiagnosticsDir)
		if err := os.MkdirAll(diag, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(diag, "fn_p_20261201-000000.txt"), []byte("LEGACYCANARY stacks"), 0o644); err != nil {
			t.Fatal(err)
		}
		ckpts = append(ckpts, ckpt)
	}
	a.config.CheckpointDir, a.config.PreviousCheckpointDirs = ckpts[0], ckpts[1:]
	a.moveLegacyToolOutput()
	for _, ckpt := range ckpts {
		for _, d := range []string{legacyFailedLogsDir, legacyRestoreWorkDir, legacyDiagnosticsDir} {
			if _, err := os.Lstat(filepath.Join(ckpt, d)); !os.IsNotExist(err) {
				t.Errorf("%s is still in the served checkpoint directory %s (%v)", d, ckpt, err)
			}
		}
		if canaryUnder(t, ckpt, "LEGACYCANARY") {
			t.Errorf("a file under %s holds the canary", ckpt)
		}
	}
	if !canaryUnder(t, filepath.Join(root, toollog.FailedDir, "legacy-diagnostics"), "LEGACYCANARY stacks") {
		t.Error("the earlier stacks are not in the tool log")
	}
}

// A failed capture whose logs the tool log could not keep says so in the
// agent's log, with how many, before the capture's directory goes.
func TestKeepFailedCapture_LogsWhatItCouldNotKeep(t *testing.T) {
	t.Cleanup(toollog.Configure("", ""))
	dir := filepath.Join(t.TempDir(), "ck1")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"dump.log", "restore.log"} {
		if err := os.WriteFile(filepath.Join(dir, n), []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	var buf bytes.Buffer
	l := logrus.New()
	l.SetOutput(&buf)
	want := errors.New("dump failed")
	if err := keepFailedCapture(dir, want, logrus.NewEntry(l)); err != want {
		t.Fatalf("err %v", err)
	}
	if out := buf.String(); !strings.Contains(out, "could not keep") || !strings.Contains(out, "logs=2") {
		t.Errorf("no warning naming the 2 logs not kept: %q", out)
	}
}
