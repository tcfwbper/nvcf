// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The tool logs hold bytes the agent did not write; they stay on the node
// (docs/design/FAILURE-VISIBILITY.md, I1). Everything that serves or
// copies data off the node reads under a served directory (servedDirs):
// the node rails serve exports checkpointHostDir (rails_serve.go,
// railsServePod), L2 promote copies <CheckpointDir>/<id> (checkpoint.go,
// checkpointHostPath), the shared filesystem publish copies the same
// (checkpoint.go, fsStore.publish), the cascade fetch writes
// <CheckpointDir>/<validated id> (cascade_fetch.go), and the reaper,
// record retire, bundle scan and list read or remove entries of
// CheckpointDir (checkpoint_reaper.go, record_retire.go,
// bundle_versions.go, agent.go listCheckpointsHandler). A failed
// capture's own logs (CRIU's dump.log) are tool output too, kept under the
// tool log directory (failure_logs.go). So the logs stay
// on the node exactly when their directory is under none of the served
// ones, which these tests hold.

import (
	"bytes"
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// servedFields are the Config fields servedDirs returns: served
// directories, by their path in the agent container, the one the tool log
// directory is compared with there. ModelVolume.HostRoot and
// Webhook.HostBundleRoot are host directories the chart mounts into the
// agent at the same path, so they are container paths too.
var servedFields = []string{
	"CheckpointDir", "PreviousCheckpointDirs",
	"RootfsCapture.CacheDir", "OverlayRoot", "FSStorePath",
	"ModelVolume.HostRoot", "NodeModelCache.Root", "NodeModelCache.PodsRoot",
	"Webhook.HostBundleRoot", "Rails.ToolsDir",
}

// hostServed are served directories the agent knows only by their host
// path. The agent cannot compare them with its in-container tool log
// directory; the chart compares the host tool log directory with them,
// each under the key named here (nvsnap.agent.servedHostPaths in
// deploy/helm/nvsnap/templates/_helpers.tpl, checked in
// scripts/test-helm-chart.sh).
var hostServed = map[string]string{
	"CheckpointHostDir": "agent.hostPaths.checkpoints",
}

// notServed are the other path fields of Config, each with why the tool
// logs may sit beside it.
var notServed = map[string]string{
	"RootfsCapture.PodCacheDir":     "a path inside the workload pod, not a directory of the agent container",
	"Rails.JobsDir":                 "the rails jobs (what fetches print): private like the tool logs, kept apart from every served directory and the tool logs (CheckToolLogDir, privateDirs)",
	"Rails.JobsHostDir":             "the rails jobs' host path, mounted by the agent and the rails pod alone; the chart keeps it apart from every served host directory and the tool logs",
	"ToolLogDir":                    "the tool log directory itself",
	"RecordDir":                     "recovery records: the agent's own, mounted by no other pod",
	"ContainerdSocket":              "a socket, not a directory",
	"CudaCheckpointPath":            "a binary",
	"CRIUPath":                      "a binary",
	"RootfsCapture.PodCacheEnvFile": "a file the agent reads",
	"Webhook.Path":                  "an HTTP path",
	"Webhook.CertFile":              "a file the agent reads",
	"Webhook.KeyFile":               "a file the agent reads",
	"Rails.SecretFile":              "a file the agent reads",
}

// pathField matches the names of Config fields that hold a path.
var pathField = regexp.MustCompile(`(Dir|Dirs|Root|Path|Paths|File|Socket)$`)

// configPathFields is every string or []string field of Config, nested
// structs included, whose name says it holds a path, by dotted name.
func configPathFields() []string {
	var out []string
	var walk func(prefix string, ty reflect.Type)
	walk = func(prefix string, ty reflect.Type) {
		for i := range ty.NumField() {
			f := ty.Field(i)
			name := prefix + f.Name
			switch {
			case f.Type.Kind() == reflect.Struct && f.Type.PkgPath() != "time":
				walk(name+".", f.Type)
			case f.Type.Kind() == reflect.Ptr && f.Type.Elem().Kind() == reflect.Struct:
				walk(name+".", f.Type.Elem())
			case (f.Type.Kind() == reflect.String || f.Type == reflect.TypeOf([]string(nil))) && pathField.MatchString(f.Name):
				out = append(out, name)
			}
		}
	}
	walk("", reflect.TypeOf(Config{}))
	return out
}

// setField sets c's dotted field to v.
func setField(t *testing.T, c *Config, name, v string) {
	t.Helper()
	f := reflect.ValueOf(c).Elem()
	for _, part := range strings.Split(name, ".") {
		if f.Kind() == reflect.Ptr {
			if f.IsNil() {
				f.Set(reflect.New(f.Type().Elem()))
			}
			f = f.Elem()
		}
		f = f.FieldByName(part)
		if !f.IsValid() {
			t.Fatalf("Config has no field %s", name)
		}
	}
	if f.Kind() == reflect.Slice {
		f.Set(reflect.ValueOf([]string{v}))
		return
	}
	f.SetString(v)
}

// A new path field of Config is classified, exactly once: container-served
// (servedDirs, which the tool logs must stay out of), host-served (the
// chart's check, under the key cited) or not served, with a reason. Each
// container-served field is what servedDirs returns, and no other.
func TestConfigPathFields_Classified(t *testing.T) {
	for _, name := range configPathFields() {
		_, host := hostServed[name]
		_, quiet := notServed[name]
		n := 0
		for _, in := range []bool{slices.Contains(servedFields, name), host, quiet} {
			if in {
				n++
			}
		}
		if n != 1 {
			t.Errorf("Config.%s is in %d classes: put it in servedFields (and servedDirs) if it is a served directory by its path in the agent container; in hostServed, naming the chart key that checks it, if only by its host path; else in notServed, with the reason", name, n)
		}
	}
	listed := slices.Concat(servedFields, slices.Collect(maps.Keys(hostServed)), slices.Collect(maps.Keys(notServed)))
	for _, name := range listed {
		if !slices.Contains(configPathFields(), name) {
			t.Errorf("%s is listed but is no path field of Config", name)
		}
	}
	for _, name := range configPathFields() {
		var c Config
		c.ModelVolume.Enabled = true
		setField(t, &c, name, "/probe/"+name)
		if got := slices.Contains(c.servedDirs(), "/probe/"+name); got != slices.Contains(servedFields, name) {
			t.Errorf("servedDirs() includes Config.%s = %v; servedFields says %v", name, got, !got)
		}
	}
}

// The tool log root the agent configures is under no served directory,
// nor contains one: for the defaults the agent and chart use, and for
// any tool log directory CheckToolLogDir accepts.
func TestToolLogRoot_OutsideServedDirs(t *testing.T) {
	chart := Config{
		CheckpointDir:          "/var/lib/nvsnap/checkpoints",
		CheckpointHostDir:      "/var/lib/kubelet/nvsnap/checkpoints",
		PreviousCheckpointDirs: []string{"/var/lib/nvsnap/previous-checkpoints/0"},
		OverlayRoot:            "/var/lib/kubelet/nvsnap/overlays",
		NodeName:               "n0",
	}
	chart.RootfsCapture.CacheDir = "/var/lib/kubelet/nvsnap/cache"
	chart.RootfsCapture.PodCacheDir = "/opt/nvsnap"
	chart.NodeModelCache.Root = "/var/lib/kubelet/nvsnap/model-cache"
	chart.NodeModelCache.PodsRoot = "/var/lib/kubelet/pods"
	chart.Webhook.HostBundleRoot = "/var/lib/containerd/nvsnap-bundle"
	chart.Rails.ToolsDir = "/run/nvsnap-rails"
	own := chart
	own.ToolLogDir = "/mnt/nvme/nvsnap/tool-logs"
	for name, c := range map[string]Config{"flag defaults": {CheckpointDir: "/var/lib/nvsnap/checkpoints", NodeName: "n0"},
		"chart": chart, "own directory": own} {
		if err := c.CheckToolLogDir(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		restore := ConfigureToolLog(c)
		root := toollog.Root()
		restore()
		if root == "" {
			t.Fatalf("%s: no tool log root configured", name)
		}
		for _, d := range c.servedDirs() {
			if d != "" && (pathWithin(root, d) || pathWithin(d, root)) {
				t.Errorf("%s: tool log root %s and served %s nest", name, root, d)
			}
		}
	}
}

// CheckToolLogDir refuses a tool log directory under, equal to or above
// any container-served directory, and a relative one. A host path is not
// compared with it: the reviewer's case, checkpoints on the host at
// /var/lib/nvsnap, is the chart's to judge (it accepts it: the host tool
// logs are elsewhere), and the agent accepts it too. A model volume root
// counts only when model volumes are on (the chart mounts it only then).
func TestCheckToolLogDir_Refuses(t *testing.T) {
	for _, name := range servedFields {
		for _, tl := range []string{"/srv/x/.logs", "/srv/x", "/srv"} {
			c := Config{ToolLogDir: tl}
			c.ModelVolume.Enabled = true
			setField(t, &c, name, "/srv/x")
			if err := c.CheckToolLogDir(); err == nil {
				t.Errorf("Config.%s=/srv/x, ToolLogDir=%s accepted", name, tl)
			}
		}
	}
	for name := range hostServed {
		c := Config{ToolLogDir: "/var/lib/nvsnap/tool-logs"}
		setField(t, &c, name, "/var/lib/nvsnap")
		if err := c.CheckToolLogDir(); err != nil {
			t.Errorf("host path Config.%s=/var/lib/nvsnap compared with the in-container tool log directory: %v", name, err)
		}
	}
	off := Config{ToolLogDir: "/var/lib/nvsnap/tool-logs"}
	off.ModelVolume.HostRoot = "/var/lib/nvsnap"
	if err := off.CheckToolLogDir(); err != nil {
		t.Errorf("model volumes off, their root still compared: %v", err)
	}
	// The rails jobs directory, with rails on, under the same rule, apart
	// from the tool logs too, and with a host path for the rails pod.
	rails := func(jobs string) Config {
		c := Config{ToolLogDir: "/var/lib/nvsnap/tool-logs"}
		c.Rails.Image, c.Rails.JobsDir, c.Rails.JobsHostDir = "img", jobs, "/h/rails-jobs"
		return c
	}
	if err := rails("/var/lib/nvsnap/rails-jobs").CheckToolLogDir(); err != nil {
		t.Errorf("the chart's rails jobs directory was refused: %v", err)
	}
	for _, name := range servedFields {
		for _, jobs := range []string{"/srv/x/jobs", "/srv/x", "/srv"} {
			c := rails(jobs)
			c.ModelVolume.Enabled = true
			setField(t, &c, name, "/srv/x")
			if err := c.CheckToolLogDir(); err == nil {
				t.Errorf("Config.%s=/srv/x, Rails.JobsDir=%s accepted", name, jobs)
			}
		}
	}
	for _, jobs := range []string{"/var/lib/nvsnap/tool-logs/jobs", "/var/lib/nvsnap/tool-logs", "/var/lib/nvsnap", "jobs", ""} {
		if err := rails(jobs).CheckToolLogDir(); err == nil {
			t.Errorf("Rails.JobsDir=%q accepted beside the tool logs at /var/lib/nvsnap/tool-logs", jobs)
		}
	}
	noHost := rails("/var/lib/nvsnap/rails-jobs")
	noHost.Rails.JobsHostDir = ""
	if err := noHost.CheckToolLogDir(); err == nil {
		t.Error("rails on without the jobs directory's host path was accepted")
	}
	if err := (Config{ToolLogDir: "tool-logs"}).CheckToolLogDir(); err == nil {
		t.Error("a relative tool log directory was accepted")
	}
	if err := (Config{CheckpointDir: "/srv/x", ToolLogDir: "/srv/xy"}).CheckToolLogDir(); err != nil {
		t.Errorf("a sibling sharing a name prefix was refused: %v", err)
	}
}

// The node rails serve pod (the one way the node exports a directory to
// other nodes) mounts no directory holding a tool log: a failed tool's
// output, written under the agent's configuration, is not under the serve
// pod's host path, and no file there holds it.
func TestRailsServe_ExportsNoToolLog(t *testing.T) {
	c := newRailsCluster(t)
	a, _ := railsAgent(t, "", c)
	// The host path and the agent's path of the checkpoints are one here,
	// so what the serve pod exports is what the test can walk.
	a.config.CheckpointDir = t.TempDir()
	a.config.CheckpointHostDir = a.config.CheckpointDir
	a.config.ToolLogDir = t.TempDir()
	a.config.NodeName = "n0"
	t.Cleanup(ConfigureToolLog(a.config))
	out := []byte("TOOL-OUTPUT-7f3a\n")
	te, _ := failingTool(t, "ckpt-a", out)
	logFile := toollog.Path(te.LogRef)
	if b, err := os.ReadFile(logFile); err != nil || !bytes.Contains(b, out) { //nolint:gosec // the test's own temp dir
		t.Fatalf("tool log %s = %q, %v", logFile, b, err)
	}
	if _, err := a.acquireServePod(t.Context(), "n0", time.Now().Add(time.Minute)); err != nil {
		t.Fatal(err)
	}
	var serve []string
	c.mu.Lock()
	created := slices.Clone(c.created)
	c.mu.Unlock()
	for _, p := range created {
		if p.Labels[railsLabelComponent] != "rails-serve" {
			continue
		}
		for _, v := range p.Spec.Volumes {
			if v.HostPath != nil {
				serve = append(serve, v.HostPath.Path)
			}
		}
	}
	if !slices.Contains(serve, a.config.CheckpointHostDir) {
		t.Fatalf("serve pod host paths %v lack the checkpoints %s", serve, a.config.CheckpointHostDir)
	}
	for _, d := range serve {
		if pathWithin(logFile, filepath.Clean(d)) {
			t.Errorf("the serve pod exports %s, which holds the tool log %s", d, logFile)
		}
		_ = filepath.WalkDir(d, func(p string, e os.DirEntry, err error) error {
			if err != nil || e.IsDir() {
				return nil
			}
			if b, rerr := os.ReadFile(p); rerr == nil && bytes.Contains(b, out) { //nolint:gosec // the test's own temp dir
				t.Errorf("served file %s holds a tool's output", p)
			}
			return nil
		})
	}
}

// The tool log is the only writer into its directory. Outside
// internal/toollog, no production code names it: nothing reads
// toollog.Root, and the tool log directory setting (ToolLogDir,
// toolLogDir) is read only where it is configured, resolved, checked or measured,
// never where a file could be made under it.
func TestToolLogDir_OnlyToollogWrites(t *testing.T) {
	allowed := map[string]bool{
		"ConfigureToolLog": true, "toolLogDir": true, "CheckToolLogDir": true, "DataDirs": true, "privateDirs": true,
		"registerPathFlags":  true, // the --tool-log-dir flag
		"ResolvePrivateDirs": true, // resolves the setting; makes nothing
	}
	var files []string
	for _, dir := range []string{".", "../../cmd/agent"} {
		m, err := filepath.Glob(filepath.Join(dir, "*.go"))
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, m...)
	}
	fset := token.NewFileSet()
	seen := 0
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, f, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok {
				continue
			}
			ast.Inspect(fn, func(n ast.Node) bool {
				switch x := n.(type) {
				case *ast.SelectorExpr:
					if exprString(x) == "toollog.Root" {
						t.Errorf("%s: %s reads toollog.Root: only internal/toollog writes under the tool log directory", fset.Position(x.Pos()), fn.Name.Name)
					}
					if x.Sel.Name == "ToolLogDir" || x.Sel.Name == "toolLogDir" {
						seen++
						if !allowed[fn.Name.Name] {
							t.Errorf("%s: %s reads the tool log directory: only internal/toollog writes under it", fset.Position(x.Pos()), fn.Name.Name)
						}
					}
				}
				return true
			})
		}
	}
	if seen == 0 {
		t.Error("no read of the tool log directory found: the check went stale")
	}
}

// SecurePrivateDirs makes every private directory 0700, however it was
// made (the kubelet makes a DirectoryOrCreate hostPath 0755), and refuses
// one that is a symlink.
func TestSecurePrivateDirs(t *testing.T) {
	dir := t.TempDir()
	var c Config
	c.CheckpointDir = filepath.Join(dir, "ckpt")
	c.ToolLogDir = filepath.Join(dir, "tool-logs")
	c.Rails = testRailsConfig()
	c.Rails.JobsDir = filepath.Join(dir, "rails-jobs")
	c.Rails.JobsHostDir = c.Rails.JobsDir
	for _, d := range []string{c.ToolLogDir, c.Rails.JobsDir} {
		if err := os.Mkdir(d, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := c.SecurePrivateDirs(); err != nil {
		t.Fatal(err)
	}
	for _, d := range []string{c.ToolLogDir, c.Rails.JobsDir} {
		fi, err := os.Lstat(d)
		if err != nil {
			t.Fatal(err)
		}
		if fi.Mode().Perm() != 0o700 {
			t.Errorf("%s: mode %v, want 0700", d, fi.Mode().Perm())
		}
	}
	link := filepath.Join(dir, "link")
	if err := os.Symlink(c.ToolLogDir, link); err != nil {
		t.Fatal(err)
	}
	c.ToolLogDir = link
	if err := c.SecurePrivateDirs(); err == nil {
		t.Error("a symlinked tool log directory was accepted")
	}
}

// A private directory already 0700 but not writable (a read-only mount)
// is refused at startup: restores and net-unlock need a work directory in
// the tool log. The probe stands in for the mount (making one needs root).
func TestSecurePrivateDirs_ProvesWritable(t *testing.T) {
	dir := t.TempDir()
	c := Config{CheckpointDir: filepath.Join(dir, "ckpt"), ToolLogDir: filepath.Join(dir, "tool-logs")}
	if err := os.Mkdir(c.ToolLogDir, 0o700); err != nil {
		t.Fatal(err)
	}
	probed := map[string]bool{}
	orig := probeDir
	t.Cleanup(func() { probeDir = orig })
	probeDir = func(d string) error {
		probed[d] = true
		return syscall.EROFS
	}
	err := c.SecurePrivateDirs()
	if !errors.Is(err, syscall.EROFS) || !probed[c.ToolLogDir] {
		t.Fatalf("a read-only tool log: %v (probed %v)", err, probed)
	}
	if v := PrivateDirsVerdict(err); v.Ready || v.Result != DataFSPrivateDirUnsafe {
		t.Errorf("verdict %+v: want blocked, %s", v, DataFSPrivateDirUnsafe)
	}
	probeDir = orig
	if err := c.SecurePrivateDirs(); err != nil {
		t.Errorf("a writable tool log: %v", err)
	}
}
