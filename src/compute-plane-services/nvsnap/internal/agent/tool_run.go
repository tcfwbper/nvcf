// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Running the tools the agent does not write (the GPU tool, CRIU, the
// network tools): what they print is kept on the node, in the tool log
// (internal/toollog), and only a failure's Code, its step, its exit and
// the log's ref leave it (docs/design/FAILURE-VISIBILITY.md, I1 and I3).

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// toolError is a failed run of a tool: what failed (Code), the step (the
// tool's verb), how it ended (Exit: its exit code, 128+signal, -1 when it
// did not run) and where its output is kept (LogRef). Its text is those;
// never the output.
type toolError struct {
	Tool   string
	Step   string
	Code   report.Code
	Exit   int
	LogRef report.LogRef
	// codes are every catalogue Code the output showed, most specific
	// first (Code is codes[0] when there is one): a decision reads them
	// (hasCode), not the output.
	codes []report.Code
	// dropped: the output was longer than the capture keeps and its
	// middle is lost; a line there was not read (toollog.Capture.Dropped).
	dropped     bool
	result      toolResult
	resultState resultState
	err         error
}

func (e *toolError) Error() string { return e.Safe().String() }

// Safe is "<tool> <step> failed: <code> exit=<n> log=<ref>".
func (e *toolError) Safe() report.Safe {
	parts := []report.Safe{report.Name(e.Tool), report.Name(e.Step), report.Msg("failed:"), e.Code.Safe(), report.KV("exit", report.Int(e.Exit))}
	if !e.LogRef.IsZero() {
		parts = append(parts, e.LogRef.Safe())
	}
	return report.Join(parts...)
}

// Refs is the tool log.
func (e *toolError) Refs() []report.LogRef {
	if e.LogRef.IsZero() {
		return nil
	}
	return []report.LogRef{e.LogRef}
}

// Unwrap is the run's error and, for report.CodeOf, an Error of its Code.
func (e *toolError) Unwrap() []error {
	return []error{report.New(e.Code).WithRefs(e.Refs()...), e.err}
}

// hasCode is whether the output showed code.
func (e *toolError) hasCode(code report.Code) bool {
	for _, c := range e.codes {
		if c == code {
			return true
		}
	}
	return e.Code == code
}

// toolOutputDropped is whether a toolError in err's chain lost the middle
// of its output: a decision that is safe only on a line's absence must
// not take it as absent.
func toolOutputDropped(err error) bool {
	var te *toolError
	return errors.As(err, &te) && te.dropped
}

// errorHasToolCode is whether a toolError in err's chain, or a Coded
// error, is or showed code.
func errorHasToolCode(err error, code report.Code) bool {
	var te *toolError
	if errors.As(err, &te) && te.hasCode(code) {
		return true
	}
	return report.HasCode(err, code)
}

// toolFailed is the toolError of a run of tool's step that failed with
// err, its output in c: the output goes to the tool log of ctx's record.
func toolFailed(ctx context.Context, tool, step string, err error, c *toollog.Capture) *toolError {
	codes := captureCodes(c, tool == gpushareToolName && step == "suspend")
	code := runCode(err)
	if len(codes) > 0 {
		code = codes[0]
	}
	var ref report.LogRef
	if c.Len() > 0 {
		ref = toollog.Write(ctx, step, c)
	}
	return &toolError{Tool: tool, Step: step, Code: code, Exit: runExit(err), LogRef: ref, codes: codes, dropped: c.Dropped(), err: err}
}

// errToolStdoutCut is a run that exited 0 with a stdout longer than
// toolOutputMax: what it returns is only stdout's end. A caller that reads
// no result from stdout (a suspend) still has a run that finished.
var errToolStdoutCut = report.Sentinel(codeToolStdoutCut)

// toolOutputMax bounds the stdout a run returns for its caller to parse.
const toolOutputMax = 4 << 20

// gpushareNoProgress is how long a run of nvsnap-gpu-suspend may print
// nothing before it is taken as stalled and stopped. The tool prints a line
// per pid as each step ends; the longest legitimate silence is one pid's
// release or load of its share of the store (seconds here, minutes for a
// large model from a cold store). A resume that waited on a process whose
// CUDA restore had been skipped printed nothing for 51 minutes, with the
// workload frozen, until the pod was deleted. A variable for tests.
var gpushareNoProgress = 10 * time.Minute

// errToolStalled is a run stopped for printing nothing for too long.
var errToolStalled = report.Sentinel(codeToolStalled)

// runTool runs cmd, the GPU tool with args (cmd's context carries the
// run's deadline; ctx the record its log is kept under): a run that prints
// nothing on stdout or stderr for gpushareNoProgress is stopped as
// stalled, its whole process group killed. It returns stdout's end, for
// the caller to parse; a failure is a toolError.
func runTool(ctx context.Context, cmd *exec.Cmd, args []string) (string, error) {
	// nsenter -p forks the tool: a deadline or a cancel must stop the tool
	// itself, not leave it running unseen behind a killed nsenter.
	killGroupOnCancel(cmd)
	c := toollog.NewCapture(toolOutputMax)
	p := &progress{last: time.Now()}
	cmd.Stdout, cmd.Stderr = &progressWriter{c.Out(), p}, &progressWriter{c.Err(), p}
	verb := toolVerb(args)
	if err := cmd.Start(); err != nil {
		return "", toolFailed(ctx, gpushareToolName, verb, err, c)
	}
	stalled := make(chan struct{})
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	tick := time.NewTicker(min(gpushareNoProgress/10, 10*time.Second))
	defer tick.Stop()
	for {
		select {
		case err := <-done:
			res, state := capturedResult(c, err, args...)
			if err == nil && (state == resultMalformed || state == resultValid && res.Outcome != resultOK) {
				err = errToolResult
			}
			// A run that exited on its own in the instant the limit fired
			// keeps its success; only a failure is the stall's.
			if err != nil {
				te := toolFailed(ctx, gpushareToolName, verb, err, c)
				te.result, te.resultState = res, state
				// A failed wait or an invalid status can follow exit 0.
				// Keep it distinct from a command that never started.
				if te.Code == codeToolNotStarted {
					te.Code = codeToolResultUnknown
				}
				if cmd.ProcessState != nil && cmd.ProcessState.Success() {
					te.Exit = 0
				}
				select {
				case <-stalled:
					if len(te.codes) == 0 {
						te.Code = codeToolStalled
					}
					te.err = errors.Join(errToolStalled, err)
				default:
				}
				return c.Stdout(), te
			}
			if c.Cut() {
				te := toolFailed(ctx, gpushareToolName, verb, errToolStdoutCut, c)
				te.Code, te.Exit = codeToolStdoutCut, 0
				return c.Stdout(), te
			}
			return c.Stdout(), nil
		case <-tick.C:
			if p.since() >= gpushareNoProgress {
				select {
				case <-stalled:
				default:
					close(stalled)
					_ = cmd.Cancel()
				}
			}
		}
	}
}

// progress is when a tool run last printed.
type progress struct {
	mu   sync.Mutex
	last time.Time
}

func (p *progress) since() time.Duration {
	p.mu.Lock()
	defer p.mu.Unlock()
	return time.Since(p.last)
}

// progressWriter records a write to w as progress.
type progressWriter struct {
	w io.Writer
	p *progress
}

func (pw *progressWriter) Write(b []byte) (int, error) {
	pw.p.mu.Lock()
	pw.p.last = time.Now()
	n, err := pw.w.Write(b)
	pw.p.mu.Unlock()
	return n, err
}

// toolVerb is the tool's command among args: the first that is not a flag
// or a flag's value.
func toolVerb(args []string) string {
	for i := 0; i < len(args); i++ {
		a := args[i]
		if strings.HasPrefix(a, "--") {
			if !strings.Contains(a, "=") && !toolBoolFlags[a] {
				i++ // its value
			}
			continue
		}
		return a
	}
	return ""
}

// toolBoolFlags are the tool's flags that take no value.
var toolBoolFlags = map[string]bool{"--hold-gate": true}

// runCaptured runs cmd, tool's step, whose output the agent does not
// read: a failure's output goes to the tool log of ctx's record and it is
// a toolError.
func runCaptured(ctx context.Context, tool, step string, cmd *exec.Cmd) error {
	c := toollog.NewCapture(0)
	cmd.Stdout, cmd.Stderr = c.Out(), c.Err()
	if err := cmd.Run(); err != nil {
		return toolFailed(ctx, tool, step, err, c)
	}
	return nil
}

// logFileFailure is err, the failure of tool's step, with the log file it
// left at path in the tool log too: CRIU's dump.log names what it could
// not dump. The file's head and end are kept, as a run's output is.
func logFileFailure(ctx context.Context, err error, tool, step, path string) error {
	f, oerr := os.Open(path) //nolint:gosec // a log the tool wrote in the agent's own directory
	if oerr != nil {
		return logFailure(ctx, err, tool, step, nil)
	}
	defer func() { _ = f.Close() }()
	return logFailure(ctx, err, tool, step, f)
}

// logFailure is logFileFailure of the log read from r (nil: none).
func logFailure(ctx context.Context, err error, tool, step string, r io.Reader) error {
	var te *toolError
	if !errors.As(err, &te) {
		te = toolFailed(ctx, tool, step, err, toollog.NewCapture(0))
		err = te
	}
	if r == nil {
		return err
	}
	c := toollog.NewCapture(0)
	_, _ = io.Copy(c.Out(), r)
	if c.Len() == 0 {
		return err
	}
	codes := captureCodes(c, false)
	ref := toollog.Write(ctx, step+".log", c)
	te.codes = append(codes, te.codes...)
	if len(codes) > 0 {
		te.Code = codes[0]
	}
	if te.LogRef.IsZero() {
		te.LogRef = ref
		return err
	}
	return &logFileError{err: err, ref: ref}
}

// logFileError is a failure with a second tool log: the log file the tool
// left beside its output.
type logFileError struct {
	err error
	ref report.LogRef
}

func (e *logFileError) Error() string { return e.Safe().String() }
func (e *logFileError) Unwrap() error { return e.err }
func (e *logFileError) Refs() []report.LogRef {
	if e.ref.IsZero() {
		return nil
	}
	return []report.LogRef{e.ref}
}

// Safe is the failure's and the second log's ref.
func (e *logFileError) Safe() report.Safe {
	return report.Join(report.SafeOf(e.err, codeToolExit), e.ref.Safe())
}

// peerBodyFailure reads a peer's failure reply b (status st): its Failure
// when it is one, else the body kept in the tool log of ctx's record under
// step and a PEER_FAILED naming it. A peer's text never leaves this node.
func peerBodyFailure(ctx context.Context, step string, status int, b []byte) error {
	if f, ok := parseFailure(b); ok {
		return report.New(f.Code, report.KV("status", report.Int(status))).WithRefs(f.Refs...).Wrap(f.Err())
	}
	ref := report.LogRef{}
	if len(b) > 0 {
		ref = toollog.WriteBytes(ctx, step, b)
	}
	return report.New(codePeerFailed, report.KV("status", report.Int(status))).WithRefs(ref)
}

// parseFailure reads a Failure reply body.
func parseFailure(b []byte) (report.Failure, bool) {
	var f report.Failure
	if err := f.UnmarshalJSON(b); err != nil || f.Code == report.Unknown {
		return report.Failure{}, false
	}
	return f, true
}

// toolStep is a step name for the tool log: cmd's base name.
func toolStep(name string) string {
	if i := strings.LastIndexByte(name, '/'); i >= 0 {
		name = name[i+1:]
	}
	if name == "" {
		return "tool"
	}
	return name
}

// DefaultToolLogDir is the tool log directory when the configuration
// names none (--tool-log-dir).
const DefaultToolLogDir = "/var/lib/nvsnap/tool-logs"

// ConfigureToolLog puts the tool log in cfg.ToolLogDir
// (DefaultToolLogDir when empty), named for its node (the host's name
// when cfg names none). It returns a func that restores the
// configuration before it, for tests.
func ConfigureToolLog(cfg Config) (restore func()) {
	node := cfg.NodeName
	if node == "" {
		node, _ = os.Hostname()
	}
	return toollog.Configure(cfg.toolLogDir(), node)
}

// toolLogDir is cfg.ToolLogDir, DefaultToolLogDir when empty.
func (c Config) toolLogDir() string {
	if c.ToolLogDir != "" {
		return c.ToolLogDir
	}
	return DefaultToolLogDir
}

// servedDirs are the agent container's directories whose contents leave
// the node or reach a pod, by their path in the agent container (the path
// the tool log directory has there): the checkpoints the node rails serve
// and L2 copies, earlier checkpoint directories, the rootfs cache peers
// fetch, the pods' overlays, the shared filesystem, the model volumes
// (when on) and node model cache peers read, the kubelet pods directory,
// and the bundle and rails tools mounted into pods. The tool logs must be
// under none of them (CheckToolLogDir). Host paths (CheckpointHostDir) are
// not compared with an in-container path: the chart compares the host
// directories (nvsnap.agent.servedHostPaths). Every path field of Config
// is classified in toollog_root_test.go: container-served (here),
// host-served or not served, with its reason.
func (c Config) servedDirs() []string {
	dirs := []string{c.CheckpointDir, c.RootfsCapture.CacheDir, c.OverlayRoot, c.FSStorePath,
		c.NodeModelCache.Root, c.NodeModelCache.PodsRoot, c.Webhook.HostBundleRoot, c.Rails.ToolsDir}
	if c.ModelVolume.Enabled {
		modelRoot := c.ModelVolume.HostRoot
		if modelRoot == "" {
			modelRoot = defaultModelVolumeHostRoot
		}
		dirs = append(dirs, modelRoot)
	}
	return append(dirs, c.PreviousCheckpointDirs...)
}

// privateDirs are the agent's directories of bytes it did not write,
// which stay on the node, by their path in the agent container: the tool
// logs, and the rails jobs (what fetches print) when rails is on.
func (c Config) privateDirs() map[string]string {
	dirs := map[string]string{"--tool-log-dir": c.toolLogDir()}
	if c.Rails.Image != "" {
		dirs["--rails-jobs-dir"] = c.Rails.JobsDir
	}
	return dirs
}

// ResolvePrivateDirs puts each private directory (privateDirs) as
// toollog.ResolveDir resolves it: every element but the last as the
// kernel resolves it (a ".." after a symlink taken from its target). It
// runs once at startup, before CheckToolLogDir, so the checks, SecureDir,
// the tool log and the rails jobs all use that one path. A relative path
// is left as written, for CheckToolLogDir to refuse.
func (c *Config) ResolvePrivateDirs() {
	if d := c.toolLogDir(); filepath.IsAbs(d) {
		c.ToolLogDir = toollog.ResolveDir(d)
	}
	if d := c.Rails.JobsDir; d != "" && filepath.IsAbs(d) {
		c.Rails.JobsDir = toollog.ResolveDir(d)
	}
}

// CheckToolLogDir refuses a private directory (privateDirs) that is
// relative or missing, or whose nesting cannot be judged (the mount table
// unreadable), that contains or lies under a served directory
// (servedDirs), or that nests with another private one: the files there
// hold bytes the agent did not write, which stay on the node. Nesting is
// judged as the kernel resolves the paths (dirsNest: symlinked ancestors,
// relative symlinks, bind mounts), not as written. With rails on, the
// rails pod needs the jobs directory's host path too.
func (c Config) CheckToolLogDir() error {
	private := c.privateDirs()
	flags := slices.Sorted(maps.Keys(private))
	if c.Rails.Image != "" && c.Rails.JobsHostDir == "" {
		return errors.New("--rails-jobs-host-dir is required with --rails-image: the rails pod mounts the jobs directory from there")
	}
	mounts, err := readMounts()
	if err != nil {
		return fmt.Errorf("cannot judge whether the private directories nest with a served one: %w", err)
	}
	// Each path is judged as written: dirsNest resolves it as the kernel
	// does, and a lexical Clean first would take a ".." before the symlink
	// it follows.
	for _, f := range flags {
		p := private[f]
		if p == "" || !filepath.IsAbs(p) {
			return fmt.Errorf("%s %q is not an absolute path", f, p)
		}
		for _, d := range c.servedDirs() {
			if d == "" {
				continue
			}
			if dirsNest(p, d, mounts) {
				return fmt.Errorf("%s %s and %s must not contain one another: %s is served or copied off the node, what is under %s never is", f, p, d, d, f)
			}
		}
		for _, g := range flags {
			if q := private[g]; g != f && q != "" && dirsNest(p, q, mounts) {
				return fmt.Errorf("%s %s and %s %s must not contain one another: each is a directory of its own", f, p, g, q)
			}
		}
	}
	return nil
}

// SecurePrivateDirs makes every private directory (privateDirs) private
// whatever created it (a hostPath volume is made 0755 by the kubelet):
// owned by the agent's user (root in the chart), mode 0700, set through a
// descriptor of the directory (toollog.SecureDir); then it proves each
// takes a directory and a file (toollog.Probe): a read-only mount already
// 0700 passes the first and fails the second. An error means the agent
// must not start (private_dir_unsafe): restores and net-unlock need a
// work directory in the tool log.
func (c Config) SecurePrivateDirs() error {
	private := c.privateDirs()
	for _, f := range slices.Sorted(maps.Keys(private)) {
		if err := toollog.SecureDir(private[f]); err != nil {
			return fmt.Errorf("%s: %w", f, err)
		}
		if err := probeDir(private[f]); err != nil {
			return fmt.Errorf("%s: not writable: %w", f, err)
		}
	}
	// Judged again now that every private directory exists: a path made
	// under a symlink or a mount since the first check is resolved whole.
	return c.CheckToolLogDir()
}

// probeDir is toollog.Probe; tests stand in a read-only mount.
var probeDir = toollog.Probe

// criuDumpFailed is the failure err of a pid-namespace dump into dir, with
// CRIU's dump.log there in the tool log.
func criuDumpFailed(ctx context.Context, err error, dir string) error {
	return fmt.Errorf("criu-v2 pid-namespace dump: %w", logFileFailure(ctx, err, "criu", "dump", filepath.Join(dir, "dump.log")))
}

// criuRestoreFailed is the failure err of a CRIU restore, with its
// restore.log (read from log; nil: none) in the tool log.
func criuRestoreFailed(ctx context.Context, err error, log io.Reader) error {
	return fmt.Errorf("criu-v2 restore: %w", logFailure(ctx, err, "criu", "restore", log))
}

// capturedResult is the typed boundary for the final GPU status.
// Only the validated result crosses it. Never include the raw diagnostic.
func capturedResult(c *toollog.Capture, err error, args ...string) (toolResult, resultState) {
	stderr, truncated := c.ResultTail()
	res, state, _ := checkToolResult(stderr, err, args...)
	if truncated && !strings.Contains(strings.TrimRight(stderr, " \t\r\n"), "\n") {
		return toolResult{}, resultMalformed
	}
	if state != resultValid {
		return toolResult{}, state
	}
	return res, state
}
