// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gorilla/mux"
	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// mkdirs makes each directory.
func mkdirs(t *testing.T, dirs ...string) {
	t.Helper()
	for _, d := range dirs {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
}

// linkTo makes link pointing at target (as written: relative or not).
func linkTo(t *testing.T, target, link string) {
	t.Helper()
	mkdirs(t, filepath.Dir(link))
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
}

// aliases are tool log directories that read apart from served (base/s1/s2/s3)
// but resolve into it: a symlink at every level of served, absolute and
// relative, deeper in the tool log's own path, and the tool log made yet
// or not.
func aliases(t *testing.T, base string) map[string]string {
	t.Helper()
	served := filepath.Join(base, "s1", "s2", "s3")
	mkdirs(t, served)
	out := map[string]string{}
	levels := []struct{ target, rest string }{
		{served, ""},
		{filepath.Join(base, "s1", "s2"), "s3"},
		{filepath.Join(base, "s1"), filepath.Join("s2", "s3")},
	}
	for i, l := range levels {
		n := string(rune('a' + i))
		abs := filepath.Join(base, "abs"+n)
		linkTo(t, l.target, abs)
		out["absolute symlink, level "+n] = filepath.Join(abs, l.rest, "private")
		rel := filepath.Join(base, "x", "rel"+n)
		r, err := filepath.Rel(filepath.Dir(rel), l.target)
		if err != nil {
			t.Fatal(err)
		}
		linkTo(t, r, rel)
		out["relative symlink, level "+n] = filepath.Join(rel, l.rest, "private", "not-made-yet")
		deep := filepath.Join(base, "p1", "p2", "deep"+n)
		linkTo(t, l.target, deep)
		out["symlink deep in the tool log's path, level "+n] = filepath.Join(deep, l.rest, "logs")
	}
	// The served directory itself, by another name.
	linkTo(t, served, filepath.Join(base, "same"))
	out["the served directory by another name"] = filepath.Join(base, "same")
	return out
}

// A tool log directory that resolves under, or onto, a served directory is
// refused, for every served directory, whatever symlink makes the paths
// read apart; and a served directory that resolves under the tool log
// directory is refused too.
func TestCheckToolLogDir_RefusesWhatResolvesIntoAServedDir(t *testing.T) {
	for _, field := range servedFields {
		base := t.TempDir()
		for name, tl := range aliases(t, base) {
			c := Config{ToolLogDir: tl}
			c.ModelVolume.Enabled = true
			setField(t, &c, field, filepath.Join(base, "s1", "s2", "s3"))
			if err := c.CheckToolLogDir(); err == nil {
				t.Errorf("Config.%s, %s (%s): accepted", field, name, tl)
			}
		}
		// The other way: the served directory's path goes through a
		// symlink into the tool logs.
		tl := filepath.Join(base, "tool-logs")
		mkdirs(t, tl)
		linkTo(t, tl, filepath.Join(base, "into-logs"))
		c := Config{ToolLogDir: tl}
		c.ModelVolume.Enabled = true
		setField(t, &c, field, filepath.Join(base, "into-logs", "served"))
		if err := c.CheckToolLogDir(); err == nil {
			t.Errorf("Config.%s under the tool logs through a symlink: accepted", field)
		}
		// A directory of its own stays accepted.
		c = Config{ToolLogDir: filepath.Join(base, "own", "tool-logs")}
		c.ModelVolume.Enabled = true
		setField(t, &c, field, filepath.Join(base, "s1", "s2", "s3"))
		if err := c.CheckToolLogDir(); err != nil {
			t.Errorf("Config.%s, a tool log directory of its own: %v", field, err)
		}
	}
	// The rails jobs directory under the tool logs through a symlink.
	base := t.TempDir()
	tl := filepath.Join(base, "tool-logs")
	mkdirs(t, tl)
	linkTo(t, tl, filepath.Join(base, "j"))
	c := Config{ToolLogDir: tl}
	c.Rails.Image, c.Rails.JobsDir, c.Rails.JobsHostDir = "img", filepath.Join(base, "j", "jobs"), "/h/jobs"
	if err := c.CheckToolLogDir(); err == nil {
		t.Error("the rails jobs directory under the tool logs through a symlink: accepted")
	}
}

// A bind mount makes two directories one tree with no symlink: the mount
// table places each path on its filesystem, and two places that nest on
// one device are refused.
func TestCheckToolLogDir_RefusesABindMountAlias(t *testing.T) {
	mi := filepath.Join(t.TempDir(), "mountinfo")
	write := func(body string) {
		if err := os.WriteFile(mi, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	defer func(p string) { mountInfoPath = p }(mountInfoPath)
	mountInfoPath = mi
	// The checkpoints and the tool logs are two mounts; the tool logs'
	// root on the device is under the checkpoints' root.
	const head = "1 0 0:30 / / rw - overlay overlay rw\n"
	write(head +
		"2 1 259:1 /data/ckpt /nvsnap-test-ck rw - ext4 /dev/nvme0n1 rw\n" +
		"3 1 259:1 /data/ckpt/private /nvsnap-test-tl rw - ext4 /dev/nvme0n1 rw\n")
	c := Config{CheckpointDir: "/nvsnap-test-ck", ToolLogDir: "/nvsnap-test-tl"}
	if err := c.CheckToolLogDir(); err == nil {
		t.Error("a tool log directory bind-mounted from under the checkpoints: accepted")
	}
	// The same, with an escaped space in the mount point.
	write(head +
		"2 1 259:1 /data/ckpt /nvsnap\\040ck rw - ext4 /dev/nvme0n1 rw\n" +
		"3 1 259:1 /data/ckpt/private /nvsnap-test-tl rw - ext4 /dev/nvme0n1 rw\n")
	if err := (Config{CheckpointDir: "/nvsnap ck", ToolLogDir: "/nvsnap-test-tl"}).CheckToolLogDir(); err == nil {
		t.Error("an escaped mount point: accepted")
	}
	// Another device, or a sibling root on the same one: accepted.
	for name, body := range map[string]string{
		"another device": "2 1 259:1 /data/ckpt /nvsnap-test-ck rw - ext4 /dev/nvme0n1 rw\n" +
			"3 1 259:2 /data/ckpt/private /nvsnap-test-tl rw - ext4 /dev/nvme1n1 rw\n",
		"a sibling root": "2 1 259:1 /data/ckpt /nvsnap-test-ck rw - ext4 /dev/nvme0n1 rw\n" +
			"3 1 259:1 /data/tool-logs /nvsnap-test-tl rw - ext4 /dev/nvme0n1 rw\n",
	} {
		write(head + body)
		if err := c.CheckToolLogDir(); err != nil {
			t.Errorf("%s: refused: %v", name, err)
		}
	}
}

// peerAt serves h for checkpoint or capture vars, with path.
func peerAt(h http.HandlerFunc, vars map[string]string, path string) (int, string) {
	target := "/peer"
	if path != "" {
		target += "?path=" + url.QueryEscape(path)
	}
	req := mux.SetURLVars(httptest.NewRequest(http.MethodGet, target, http.NoBody), vars)
	rec := httptest.NewRecorder()
	h(rec, req)
	return rec.Code, rec.Body.String()
}

const privateCanary = "TOOL-OUTPUT-CANARY-5c1e"

// The serve point refuses the agent's private output whatever aliases it
// under a served tree, even when the startup check was passed by (the
// defence behind CheckToolLogDir): the tool log reached through a
// symlinked ancestor as a checkpoint of its own, and nested in a real
// checkpoint, through the peer manifest, listing and file handlers, for
// checkpoints and captures. What is not private is still served.
func TestPeerHandlers_RefuseThePrivateDirsWhateverAliasesThem(t *testing.T) {
	for _, tc := range []struct {
		name string
		// logs is where the tool logs' parent links to, under base.
		logs string
		// id and rel are what a peer asks for to reach the canary.
		id, rel string
	}{
		{"the tool logs as a checkpoint of their own", "checkpoints", "private", "rec/step.log"},
		{"the tool logs inside a checkpoint", "checkpoints/ck1", "ck1", "private/rec/step.log"},
		{"the tool logs as a capture of their own", "cache", "private", "rec/step.log"},
		{"the tool logs inside a capture", "cache/h1", "h1", "private/rec/step.log"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base := t.TempDir()
			mkdirs(t, filepath.Join(base, "checkpoints", "ck1"), filepath.Join(base, "cache", "h1"))
			for _, d := range []string{"checkpoints/ck1", "cache/h1"} {
				if err := os.WriteFile(filepath.Join(base, d, "pages-1.img"), []byte("image"), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			r, err := filepath.Rel(base, filepath.Join(base, tc.logs))
			if err != nil {
				t.Fatal(err)
			}
			linkTo(t, r, filepath.Join(base, "logs")) // relative: logs -> checkpoints...
			tl := filepath.Join(base, "logs", "private")
			mkdirs(t, filepath.Join(tl, "rec"))
			if err := os.WriteFile(filepath.Join(tl, "rec", "step.log"), []byte(privateCanary), 0o600); err != nil {
				t.Fatal(err)
			}
			a := &Agent{log: logrus.New()}
			a.config.CheckpointDir = filepath.Join(base, "checkpoints")
			a.config.RootfsCapture.CacheDir = filepath.Join(base, "cache")
			a.config.ToolLogDir = tl
			capture := strings.HasPrefix(tc.logs, "cache")
			type req struct {
				name string
				h    http.HandlerFunc
				vars map[string]string
				path string
			}
			var reqs []req
			if capture {
				v := map[string]string{"hash": tc.id}
				reqs = []req{{"capture manifest", a.captureManifestHandler, v, ""}, {"capture file", a.captureFileHandler, v, tc.rel}}
			} else {
				v := map[string]string{"id": tc.id}
				reqs = []req{
					{"checkpoint manifest", a.checkpointManifestHandler, v, ""},
					{"checkpoint listing", a.listCheckpointFilesHandler, v, ""},
					{"checkpoint listing of the directory", a.listCheckpointFilesHandler, v, filepath.Dir(tc.rel)},
					{"checkpoint file", a.readCheckpointFileHandler, v, tc.rel},
				}
			}
			for _, q := range reqs {
				code, body := peerAt(q.h, q.vars, q.path)
				if strings.Contains(body, privateCanary) || strings.Contains(body, "step.log") || strings.Contains(body, `"private"`) {
					t.Errorf("%s: %d serves the private output: %s", q.name, code, body)
				}
				if code == http.StatusOK && (q.path != "" || tc.id == "private") {
					t.Errorf("%s: 200 for the private output", q.name)
				}
			}
			// What is not private is still served.
			if capture {
				if code, body := peerAt(a.captureFileHandler, map[string]string{"hash": "h1"}, "pages-1.img"); code != http.StatusOK || body != "image" {
					t.Errorf("a capture's own file: %d %q", code, body)
				}
			} else if code, body := peerAt(a.readCheckpointFileHandler, map[string]string{"id": "ck1"}, "pages-1.img"); code != http.StatusOK || body != "image" {
				t.Errorf("a checkpoint's own file: %d %q", code, body)
			}
		})
	}
}

// A symlink made after the startup check, where the private directory
// was still to be made, is caught when SecurePrivateDirs has made it.
func TestSecurePrivateDirs_JudgesAgainOnceMade(t *testing.T) {
	base := t.TempDir()
	served := filepath.Join(base, "checkpoints")
	mkdirs(t, served)
	c := Config{CheckpointDir: served, ToolLogDir: filepath.Join(base, "later", "tool-logs")}
	if err := c.CheckToolLogDir(); err != nil {
		t.Fatalf("apart at the first check: %v", err)
	}
	linkTo(t, served, filepath.Join(base, "later"))
	if err := c.SecurePrivateDirs(); err == nil {
		t.Error("a tool log directory made under a served one through a symlink made since the first check: accepted")
	}
}

// Without the mount table a bind-mount alias cannot be seen: a table that
// cannot be opened, holds no mount, or has a line it cannot read whole
// refuses the check instead of passing it.
func TestCheckToolLogDir_RefusesWithoutTheMountTable(t *testing.T) {
	dir := t.TempDir()
	defer func(p string) { mountInfoPath = p }(mountInfoPath)
	c := Config{CheckpointDir: filepath.Join(dir, "ck"), ToolLogDir: filepath.Join(dir, "tl")}
	const root = "1 0 0:30 / / rw - overlay overlay rw\n"
	for name, body := range map[string]*string{
		"missing":        nil,
		"empty":          new(string),
		"a line of 2MiB": ptr(root + "2 1 259:1 /" + strings.Repeat("a", 2<<20) + " /x rw - ext4 /dev/x rw\n"),
	} {
		mountInfoPath = filepath.Join(dir, strings.ReplaceAll(name, " ", "-"))
		if body != nil {
			if err := os.WriteFile(mountInfoPath, []byte(*body), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		if err := c.CheckToolLogDir(); err == nil || !strings.Contains(err.Error(), "mount table") {
			t.Errorf("mount table %s: %v, want a refusal naming the mount table", name, err)
		}
	}
	// A table it can read: the same directories are accepted.
	mountInfoPath = filepath.Join(dir, "ok")
	if err := os.WriteFile(mountInfoPath, []byte(root), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := c.CheckToolLogDir(); err != nil {
		t.Errorf("a readable mount table: %v", err)
	}
}

func ptr[T any](v T) *T { return &v }

// A ".." after a symlink is the kernel's: with logs -> checkpoints/ck1,
// <base>/logs/../private is checkpoints/private, under a served directory.
// The check refuses it, and the one path every user is given
// (ResolvePrivateDirs) is the one the kernel opens.
func TestCheckToolLogDir_DotDotAfterASymlinkIsTheKernels(t *testing.T) {
	base, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	served := filepath.Join(base, "checkpoints")
	mkdirs(t, filepath.Join(served, "ck1"))
	linkTo(t, filepath.Join("checkpoints", "ck1"), filepath.Join(base, "logs"))
	raw := filepath.Join(base, "logs") + "/../private"
	c := Config{CheckpointDir: served, ToolLogDir: raw}
	if err := c.CheckToolLogDir(); err == nil {
		t.Error("--tool-log-dir=<base>/logs/../private, the kernel's checkpoints/private: accepted")
	}
	c.Rails.Image, c.Rails.JobsDir, c.Rails.JobsHostDir = "img", filepath.Join(base, "logs")+"/../jobs", "/h/jobs"
	c.ResolvePrivateDirs()
	if want := filepath.Join(served, "private"); c.ToolLogDir != want {
		t.Errorf("resolved tool log dir %s, want %s", c.ToolLogDir, want)
	}
	if want := filepath.Join(served, "jobs"); c.Rails.JobsDir != want {
		t.Errorf("resolved rails jobs dir %s, want %s", c.Rails.JobsDir, want)
	}
	if err := c.CheckToolLogDir(); err == nil {
		t.Error("resolved: accepted")
	}
	if err := c.SecurePrivateDirs(); err == nil {
		t.Error("SecurePrivateDirs: accepted")
	}
	// Served elsewhere, the same path is accepted, and the tool log, its
	// bounds and its sweep are in the directory the kernel opens, never
	// in the lexical <base>/private.
	c = Config{CheckpointDir: filepath.Join(base, "served"), ToolLogDir: raw}
	c.ResolvePrivateDirs()
	if err := c.CheckToolLogDir(); err != nil {
		t.Fatalf("served elsewhere: %v", err)
	}
	if err := c.SecurePrivateDirs(); err != nil {
		t.Fatalf("served elsewhere: SecurePrivateDirs: %v", err)
	}
	t.Cleanup(ConfigureToolLog(c))
	if got, want := toollog.Root(), filepath.Join(served, "private"); got != want {
		t.Errorf("tool log root %s, want %s", got, want)
	}
	if _, err := os.Stat(filepath.Join(base, "private")); err == nil {
		t.Error("the lexical <base>/private was made")
	}
}
