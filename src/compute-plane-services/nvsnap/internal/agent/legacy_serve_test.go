// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"github.com/sirupsen/logrus"
	logtest "github.com/sirupsen/logrus/hooks/test"
)

const legacyCanary = "LEGACY-PRIVATE-CANARY-9d3a"

// An earlier agent's private output that startup could not remove (here a
// .restore-work it may not unlink, as on a read-only mount) is logged,
// and no peer route lists or serves a legacy private directory where an
// agent made one, <root>/<name> (reached as a checkpoint ID), as written
// or through a symlink either way. Every earlier agent joined these names
// onto the checkpoint directory itself and none ever wrote one inside a
// checkpoint, so the same names under <root>/<id> (a checkpoint's top
// level, its rootfs-diff) and in a capture are that checkpoint's or
// capture's own content: listed and served.
func TestPeerHandlers_RefuseLegacyPrivateDirsLeftBehind(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root removes from a 0500 directory")
	}
	base := t.TempDir()
	ck := filepath.Join(base, "checkpoints")
	cache := filepath.Join(base, "cache")
	write := func(p, body string) {
		t.Helper()
		mkdirs(t, filepath.Dir(p))
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(filepath.Join(ck, legacyRestoreWorkDir, "4242", "restore.log"), legacyCanary)
	write(filepath.Join(ck, "ck1", "pages-1.img"), "image")
	write(filepath.Join(cache, "h1", "pages-1.img"), "image")
	// Agent-made places: refused.
	for name := range legacyPrivateNames {
		if name != legacyRestoreWorkDir {
			write(filepath.Join(ck, name, "r", "dump.log"), legacyCanary)
		}
	}
	// A plain name resolving into a legacy place, and a legacy place that
	// is a link to plain data (refused as written).
	linkTo(t, filepath.Join("..", legacyFailedLogsDir), filepath.Join(ck, "ck1", "alias"))
	write(filepath.Join(ck, "ck2", "r", "dump.log"), "plain")
	// The earlier checkpoint directory nested in the current one, so it is
	// also served as checkpoint "old".
	prev := filepath.Join(ck, "old")
	mkdirs(t, prev)
	linkTo(t, filepath.Join("..", "ck2"), filepath.Join(prev, legacyDiagnosticsDir))
	// The tenant's own files under the same names: served.
	tenant := map[string]map[string]string{} // handler kind -> rel -> body
	tenant["ck1"] = map[string]string{}
	tenant["h1"] = map[string]string{}
	for name := range legacyPrivateNames {
		tenant["ck1"][filepath.Join(name, "r", "data.bin")] = "own-ck1-" + name
		tenant["ck1"][filepath.Join("rootfs-diff", "home", name, "state")] = "tenant-ck-" + name
		tenant["h1"][filepath.Join("tree", "app", name, "model.bin")] = "tenant-cap-" + name
	}
	for rel, body := range tenant["ck1"] {
		write(filepath.Join(ck, "ck1", rel), body)
	}
	for rel, body := range tenant["h1"] {
		write(filepath.Join(cache, "h1", rel), body)
	}
	locked := filepath.Join(ck, legacyRestoreWorkDir, "4242")
	if err := os.Chmod(locked, 0o500); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(locked, 0o700) })

	log, hook := logtest.NewNullLogger()
	removeLegacyRestoreWork(ck, logrus.NewEntry(log))
	if _, err := os.Stat(filepath.Join(locked, "restore.log")); err != nil {
		t.Fatalf("the leftover was removed after all (%v): the test needs one that stays", err)
	}
	if e := hook.LastEntry(); e == nil || e.Level != logrus.WarnLevel || e.Data[logrus.ErrorKey] == nil {
		t.Errorf("a remove that failed was not logged with its error: %v", e)
	}

	a := &Agent{log: logrus.New()}
	a.config.CheckpointDir = ck
	a.config.PreviousCheckpointDirs = []string{prev}
	a.config.RootfsCapture.CacheDir = cache
	a.config.ToolLogDir = filepath.Join(base, "tool-logs")
	ckv := func(id string) map[string]string { return map[string]string{"id": id} }
	hv := map[string]string{"hash": "h1"}
	type req struct {
		name string
		h    http.HandlerFunc
		vars map[string]string
		path string
	}
	reqs := []req{
		{"the leftover as a checkpoint: listing of its run", a.listCheckpointFilesHandler, ckv(legacyRestoreWorkDir), "4242"},
		{"the leftover as a checkpoint: file", a.readCheckpointFileHandler, ckv(legacyRestoreWorkDir), "4242/restore.log"},
		{"a plain name resolving into a legacy place: listing", a.listCheckpointFilesHandler, ckv("ck1"), "alias/r"},
	}
	for name := range legacyPrivateNames {
		reqs = append(reqs,
			req{"root " + name + " as a checkpoint: manifest", a.checkpointManifestHandler, ckv(name), "-"},
			req{"root " + name + " as a checkpoint: listing", a.listCheckpointFilesHandler, ckv(name), "-"})
		if name != legacyRestoreWorkDir {
			reqs = append(reqs, req{"root " + name + " as a checkpoint: file", a.readCheckpointFileHandler, ckv(name), "r/dump.log"})
		}
	}
	for _, q := range reqs {
		path := q.path
		if path == "-" {
			path = ""
		}
		code, body := peerAt(q.h, q.vars, path)
		if strings.Contains(body, legacyCanary) || strings.Contains(body, "dump.log") || strings.Contains(body, "restore.log") ||
			strings.Contains(body, "plain") {
			t.Errorf("%s: %d serves legacy private output: %s", q.name, code, body)
		}
		if code == http.StatusOK {
			t.Errorf("%s: 200 for legacy private output: %s", q.name, body)
		}
	}
	// A legacy place in an earlier checkpoint directory that is a link to
	// plain data: refused as written, though it resolves to no legacy place.
	if p := filepath.Join(prev, legacyDiagnosticsDir, "r", "dump.log"); !a.config.legacyPrivateAt(p) || !a.config.inPrivateDir(p) {
		t.Error("a legacy place that links to plain data is not refused as written")
	}
	// The earlier directory's listing does not name its legacy place,
	// though the link leads to plain data (no device and inode to match).
	if code, body := peerAt(a.listCheckpointFilesHandler, ckv("old"), ""); strings.Contains(body, legacyDiagnosticsDir) {
		t.Errorf("the earlier checkpoint directory's listing names its legacy place: %d %s", code, body)
	}
	// A checkpoint's manifest leaves no legacy place out of it (there is
	// none in it), and lists its own top-level directories of those names.
	if code, body := peerAt(a.checkpointManifestHandler, ckv("ck1"), ""); code != http.StatusOK || strings.Contains(body, "dump.log") {
		t.Errorf("a checkpoint's manifest: %d %s", code, body)
	}
	for kind, files := range tenant {
		manifest, file := a.checkpointManifestHandler, a.readCheckpointFileHandler
		vars := ckv("ck1")
		if kind == "h1" {
			manifest, file, vars = a.captureManifestHandler, a.captureFileHandler, hv
		}
		_, mbody := peerAt(manifest, vars, "")
		for rel, body := range files {
			if !strings.Contains(mbody, filepath.ToSlash(rel)) {
				t.Errorf("%s manifest leaves out the tenant's %s: %s", kind, rel, mbody)
			}
			if code, got := peerAt(file, vars, filepath.ToSlash(rel)); code != http.StatusOK || got != body {
				t.Errorf("%s file %s: %d %q, want the tenant's %q", kind, rel, code, got, body)
			}
		}
	}
	if code, body := peerAt(a.listCheckpointFilesHandler, ckv("ck1"), "rootfs-diff/home"); code != http.StatusOK ||
		!strings.Contains(body, `"`+legacyDiagnosticsDir+`"`) {
		t.Errorf("a checkpoint's rootfs-diff listing leaves out the tenant's %s: %d %s", legacyDiagnosticsDir, code, body)
	}
	if code, body := peerAt(a.readCheckpointFileHandler, ckv("ck1"), "pages-1.img"); code != http.StatusOK || body != "image" {
		t.Errorf("a checkpoint's own file: %d %q", code, body)
	}
}

// The checkpoint directory bind-mounted from under the rootfs cache (a
// layout the chart accepts: checkpoints=/a/c/ck, nvsnapCache=/a/c): the
// capture route reaches <root>/.failed-logs by a path the path rule
// cannot relate to the checkpoint directory. Its device and inode
// (privateIDs) refuse it all the same, and a tenant's .failed-logs in a
// capture is still served. Needs CAP_SYS_ADMIN for the bind mount.
func TestPeerHandlers_LegacyPlaceRefusedThroughABindAlias(t *testing.T) {
	base := t.TempDir()
	cache := filepath.Join(base, "a", "c")
	hostCk := filepath.Join(cache, "ck")
	ck := filepath.Join(base, "ckmount")
	mkdirs(t, hostCk, ck)
	if err := syscall.Mount(hostCk, ck, "", syscall.MS_BIND, ""); err != nil {
		t.Skipf("no bind mount here (%v): run as root or with CAP_SYS_ADMIN", err)
	}
	t.Cleanup(func() { _ = syscall.Unmount(ck, syscall.MNT_DETACH) })
	write := func(p, body string) {
		t.Helper()
		mkdirs(t, filepath.Dir(p))
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(filepath.Join(ck, legacyFailedLogsDir, "r", "dump.log"), legacyCanary)
	write(filepath.Join(ck, "ck1", "pages-1.img"), "image")
	write(filepath.Join(cache, "h1", "tree", "app", legacyFailedLogsDir, "model.bin"), "tenant-cap")
	a := &Agent{log: logrus.New()}
	a.config.CheckpointDir = ck
	a.config.RootfsCapture.CacheDir = cache
	a.config.ToolLogDir = filepath.Join(base, "tool-logs")
	alias := map[string]string{"hash": "ck"}
	if code, body := peerAt(a.captureManifestHandler, alias, ""); strings.Contains(body, "dump.log") ||
		!strings.Contains(body, "ck1/pages-1.img") {
		t.Errorf("the capture manifest of the aliased checkpoint directory: %d %s", code, body)
	}
	if code, body := peerAt(a.captureFileHandler, alias, legacyFailedLogsDir+"/r/dump.log"); code != http.StatusNotFound ||
		strings.Contains(body, legacyCanary) {
		t.Errorf("the leftover through the capture route: %d %q, want 404 without its bytes", code, body)
	}
	if code, body := peerAt(a.readCheckpointFileHandler, map[string]string{"id": legacyFailedLogsDir}, "r/dump.log"); code == http.StatusOK ||
		strings.Contains(body, legacyCanary) {
		t.Errorf("the leftover through the checkpoint route: %d %q", code, body)
	}
	hv := map[string]string{"hash": "h1"}
	if code, body := peerAt(a.captureFileHandler, hv, "tree/app/"+legacyFailedLogsDir+"/model.bin"); code != http.StatusOK || body != "tenant-cap" {
		t.Errorf("a tenant's %s in a capture: %d %q", legacyFailedLogsDir, code, body)
	}
}
