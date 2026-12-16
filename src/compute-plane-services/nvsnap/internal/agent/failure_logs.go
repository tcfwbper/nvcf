// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A failed capture's directory is removed at once: nothing in it can be
// restored. Its logs (criu's dump.log above all) are tool output, so the
// tool log keeps them (toollog.KeepFailed): on the node only, 0600 files
// in 0700 directories, no symlink followed, bounded. The output of the
// tool that failed it is in the tool log too, which its error names.

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// legacyFailedLogsDir is where agents before the tool log directory kept
// failed captures' logs: under the checkpoint directory, which the node's
// rails serve exports.
const legacyFailedLogsDir = ".failed-logs"

// keepFailedCapture keeps the logs of the failed capture in dir (failed
// with err) in the tool log and returns err.
func keepFailedCapture(dir string, err error, log *logrus.Entry) error {
	kept, missed := toollog.KeepFailed(filepath.Base(dir), dir, isLogFile)
	if len(kept) > 0 {
		log.WithField("logs", len(kept)).Info("kept the failed capture's logs in the tool log")
	}
	if missed > 0 {
		log.WithField("logs", missed).Warn("could not keep some of the failed capture's logs in the tool log (no tool log, past the per-run bound, an unreadable entry or a failed write)")
	}
	return err
}

func isLogFile(name string) bool { return strings.HasSuffix(name, ".log") }

// moveLegacyToolOutput moves the tool output an earlier agent kept under a
// checkpoint directory, this one or an earlier one (all served), into the
// tool log: failed captures' logs and restored pods' stacks. It removes
// the restore work directories it left there.
func (a *Agent) moveLegacyToolOutput() {
	for _, d := range append([]string{a.config.CheckpointDir}, a.config.PreviousCheckpointDirs...) {
		migrateLegacyFailedLogs(d, logrus.NewEntry(a.log))
		migrateLegacyDir(d, legacyDiagnosticsDir, "legacy-diagnostics", logrus.NewEntry(a.log))
		removeLegacyRestoreWork(d, logrus.NewEntry(a.log))
	}
}

// legacyRestoreWorkDir is where agents before toollog.NewWork gave a v2
// restore's CRIU its work directory (its restore.log), under the served
// checkpoint directory; a crash mid-restore left it there.
const legacyRestoreWorkDir = ".restore-work"

// removeLegacyRestoreWork removes <checkpointDir>/.restore-work, links
// not followed. What it cannot remove is logged, and the peer routes
// refuse it all the same: by its place (legacyPrivateAt) and by its
// device and inode (privateIDs), whatever path reaches it.
func removeLegacyRestoreWork(checkpointDir string, log *logrus.Entry) {
	if err := os.RemoveAll(filepath.Join(checkpointDir, legacyRestoreWorkDir)); err != nil {
		log.WithError(err).Warn("could not remove an earlier agent's restore work directory; peers are refused it")
	}
}

// legacyMoveStep runs after each step of migrateLegacyFailedLogs (a file
// kept, an entry removed): tests stop the move there, as a crash would.
var legacyMoveStep = func() {}

// migrateLegacyFailedLogs empties and removes <checkpointDir>/.failed-logs,
// which an earlier agent kept failed captures' logs in, inside the
// directory the node serves. Each regular file is kept in the tool log
// (toollog.KeepFile: <run>/<name>; a file at the top under run "legacy")
// before it is removed; symlinks and other entries are removed without
// being followed. The move can stop at any step and be run again: a file
// kept before the stop is found by its content (KeepFile), so each run
// ends with the directory gone. Nothing moves while no tool log is
// configured. It returns how many files it kept.
func migrateLegacyFailedLogs(checkpointDir string, log *logrus.Entry) int {
	return migrateLegacyDir(checkpointDir, legacyFailedLogsDir, "legacy", log)
}

// legacyDiagnosticsDir is where agents before the tool log kept restored
// pods' stacks (py-spy's output), under the served checkpoint directory.
const legacyDiagnosticsDir = ".diagnostics"

// migrateLegacyDir is migrateLegacyFailedLogs of <checkpointDir>/<dirName>,
// a file at its top kept under run topRun.
func migrateLegacyDir(checkpointDir, dirName, topRun string, log *logrus.Entry) int {
	root := filepath.Join(checkpointDir, dirName)
	fi, err := os.Lstat(root)
	if err != nil {
		return 0
	}
	if !fi.IsDir() {
		if os.Remove(root) == nil {
			legacyMoveStep()
		}
		return 0
	}
	var dirs []string
	moved, dropped, stopped := 0, 0, false
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			dirs = append(dirs, p)
			return nil
		}
		if d.Type().IsRegular() {
			rel, _ := filepath.Rel(root, p)
			run, name := topRun, rel
			if r, rest, ok := strings.Cut(rel, string(filepath.Separator)); ok {
				run, name = r, strings.ReplaceAll(rest, string(filepath.Separator), "_")
			}
			_, kerr := toollog.KeepFile(run, name, p)
			if errors.Is(kerr, toollog.ErrNotConfigured) {
				stopped = true
				return fs.SkipAll
			}
			if kerr != nil {
				dropped++
			} else {
				moved++
			}
			legacyMoveStep()
		}
		if os.Remove(p) == nil {
			legacyMoveStep()
		}
		return nil
	})
	if stopped {
		return moved
	}
	for i := len(dirs) - 1; i >= 0; i-- {
		if os.Remove(dirs[i]) == nil {
			legacyMoveStep()
		}
	}
	if moved > 0 || dropped > 0 {
		log.WithFields(logrus.Fields{"dir": dirName, "files": moved, "notKept": dropped}).Info("moved an earlier agent's tool output from the checkpoint directory into the tool log")
	}
	return moved
}
