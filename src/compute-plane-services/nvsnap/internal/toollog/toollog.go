// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package toollog keeps what a tool printed, and other bytes the agent did
// not write, on the node and nowhere else (docs/design/FAILURE-VISIBILITY.md,
// invariant I1).
//
// A command's stdout and stderr are collected in a Capture, bounded. When
// the run fails, Write puts what was collected in one file of its own,
// <root>/<record>/<step>.log, mode 0600, and returns the
// report.LogRef that names it. That ref is all an error, a record or a
// reply carries of the output. An operator reads the file on the node
// (kubectl exec into the agent, then cat). The record GC removes a
// record's logs with it (Remove, Sweep).
package toollog

import (
	"bytes"
	"context"
	"errors"
	"io"
	"math/bits"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

// MaxBytes bounds one log: its first and its last MaxBytes/2 bytes are
// kept, and a line between them says how much was left out.
const MaxBytes = 8 << 20

// Unattributed is the record of a log whose run named none.
const Unattributed = "unattributed"

type config struct{ dir, node string }

var cur atomic.Pointer[config]

// Configure puts the logs under root, a directory of their own that
// nothing serves or copies off the node (the agent's --tool-log-dir),
// and names them for node. Until it is called, or with an empty root,
// Write keeps nothing. root is kept as ResolveDir resolves it, so the
// writes, the bounds and the sweep all open the directory the checks
// judged. It returns a func that restores the configuration before it,
// for tests.
func Configure(root, node string) (restore func()) {
	var next *config
	if root != "" {
		next = &config{dir: ResolveDir(root), node: node}
	}
	prev := cur.Swap(next)
	return func() { cur.Store(prev) }
}

// Root is the directory the logs are under; "" when none is configured.
func Root() string {
	if cfg := cur.Load(); cfg != nil {
		return cfg.dir
	}
	return ""
}

type recordKey struct{}

// WithRecord is ctx naming the record (a checkpoint ID, a pod's UID) the
// logs of its runs belong to and go with.
func WithRecord(ctx context.Context, record string) context.Context {
	return context.WithValue(ctx, recordKey{}, record)
}

// RecordOf is ctx's record: Unattributed when it names none or one that
// is not a plain name.
func RecordOf(ctx context.Context) string {
	if r, ok := ctx.Value(recordKey{}).(string); ok {
		if _, valid := report.NewLogRef("n", r, "s"); valid {
			return r
		}
	}
	return Unattributed
}

// Capture collects a command's output: stdout and stderr as written, in
// one stream, within MaxBytes (its head and its end), and stdout's last
// stdoutMax bytes apart, for the caller to parse.
type Capture struct {
	mu        sync.Mutex
	head      []byte
	tail      tailBuf
	total     int64
	stdout    tailBuf
	stderr    tailBuf
	stdoutMax int
}

// NewCapture is an empty Capture keeping stdoutMax bytes of stdout.
func NewCapture(stdoutMax int) *Capture {
	return &Capture{tail: tailBuf{max: MaxBytes / 2}, stdout: tailBuf{max: stdoutMax}, stderr: tailBuf{max: min(stdoutMax, 64<<10)}, stdoutMax: stdoutMax}
}

type captureWriter struct {
	c      *Capture
	stdout bool
}

func (w captureWriter) Write(p []byte) (int, error) {
	c := w.c
	c.mu.Lock()
	defer c.mu.Unlock()
	c.total += int64(len(p))
	b := p
	if room := MaxBytes/2 - len(c.head); room > 0 {
		k := min(room, len(b))
		c.head = appendCapped(c.head, b[:k], MaxBytes/2)
		b = b[k:]
	}
	if len(b) > 0 {
		c.tail.write(b)
	}
	if w.stdout {
		// An all-stdout prefix fitting both limits needs only one
		// buffer. Clip capacity so the next separate stdout write
		// allocates before it can overwrite interleaved stderr.
		if c.total == int64(len(c.head)) && len(c.head) <= c.stdout.max && len(c.stdout.b) == len(c.head)-len(p) {
			c.stdout.b = c.head[:len(c.head):len(c.head)]
		} else {
			c.stdout.write(p)
		}
	} else {
		c.stderr.write(p)
	}
	return len(p), nil
}

// Out is the writer for the command's stdout, Err for its stderr.
func (c *Capture) Out() io.Writer { return captureWriter{c, true} }
func (c *Capture) Err() io.Writer { return captureWriter{c, false} }

// Stdout is the last stdoutMax bytes of stdout; when more was written,
// from the first line that starts in them.
func (c *Capture) Stdout() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	b := c.stdout.bytes()
	if !c.stdout.dropped() {
		return string(b)
	}
	for i := range b {
		if b[i] == '\n' {
			return string(b[i+1:])
		}
	}
	return ""
}

// ResultTail is the bounded end of stderr, separate from stdout so a
// status line on stdout cannot masquerade as the tool's final verdict.
func (c *Capture) ResultTail() (string, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return string(c.stderr.bytes()), c.stderr.dropped()
}

// Cut is whether stdout was longer than stdoutMax.
func (c *Capture) Cut() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.stdout.dropped()
}

// Dropped is whether bytes were dropped from the middle (more than
// MaxBytes was written): what is kept is the head and the end, apart.
func (c *Capture) Dropped() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.droppedLocked()
}

// Len is how many bytes were written in all.
func (c *Capture) Len() int64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.total
}

// Contains is whether what was kept holds key: a whole-output test before
// a scan of its lines. When nothing was dropped the head and the end are
// one stream, and a key across their join is found; when the middle was
// dropped (Dropped) they are not joined, so a key the gap cut is not.
func (c *Capture) Contains(key []byte) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	tail := c.tail.bytes()
	if bytes.Contains(c.head, key) || bytes.Contains(tail, key) {
		return true
	}
	if c.droppedLocked() || len(key) < 2 {
		return false
	}
	// Only the bytes a match across the join could use.
	h := c.head[max(0, len(c.head)-len(key)+1):]
	e := tail[:min(len(tail), len(key)-1)]
	return bytes.Contains(append(append(make([]byte, 0, len(h)+len(e)), h...), e...), key)
}

// Lines calls f on each line kept, the head's then the end's. When
// nothing was dropped they are one stream: the line across their join is
// given whole. When the middle was dropped (Dropped) the head's last
// line and the end's first are fragments, each given as it is. f must not
// keep or modify the line.
func (c *Capture) Lines(f func(line []byte)) {
	c.mu.Lock()
	defer c.mu.Unlock()
	head, tail := c.head, c.tail.bytes()
	if !c.droppedLocked() && len(head) > 0 && len(tail) > 0 && head[len(head)-1] != '\n' {
		// The head's last line runs on into the end: give it whole.
		i := bytes.LastIndexByte(head, '\n') + 1
		j := bytes.IndexByte(tail, '\n')
		if j < 0 {
			j = len(tail)
		}
		eachLine(head[:i], f)
		f(append(append(make([]byte, 0, len(head)-i+j), head[i:]...), tail[:j]...))
		if j < len(tail) {
			eachLine(tail[j+1:], f)
		}
		return
	}
	eachLine(head, f)
	eachLine(tail, f)
}

// eachLine calls f on each line of part ("" after a final newline is no
// line).
func eachLine(part []byte, f func(line []byte)) {
	for len(part) > 0 {
		i := bytes.IndexByte(part, '\n')
		if i < 0 {
			f(part)
			return
		}
		f(part[:i])
		part = part[i+1:]
	}
}

// droppedLocked is Dropped with c.mu held.
func (c *Capture) droppedLocked() bool {
	return c.total > int64(len(c.head)+len(c.tail.bytes()))
}

// kept is what was collected, with the gap marked, in parts: the head,
// the gap's line and the end (not copied: c must not be written to while
// they are in use).
func (c *Capture) kept() [][]byte {
	c.mu.Lock()
	defer c.mu.Unlock()
	return bounded(c.head, c.tail.bytes(), c.total)
}

// tailBuf keeps the last max bytes written to it, in at most 2*max: the
// kept bytes are moved down only when that fills, so writing n bytes
// costs O(n).
type tailBuf struct {
	b   []byte
	max int
	cut bool
}

func (t *tailBuf) write(p []byte) {
	if t.max <= 0 {
		t.cut = t.cut || len(p) > 0
		return
	}
	if len(p) > t.max {
		p, t.cut = p[len(p)-t.max:], true
	}
	if len(t.b)+len(p) > 2*t.max {
		keep := t.max - len(p)
		t.b, t.cut = append(t.b[:0], t.b[len(t.b)-keep:]...), true
	}
	t.b = appendCapped(t.b, p, 2*t.max)
}

// appendCapped is append(b, p...) for a slice that never holds more than
// limit: its capacity doubles up to limit, so filling it allocates about
// 2*limit in all, not the many copies of append's slower growth.
func appendCapped(b, p []byte, limit int) []byte {
	if need := len(b) + len(p); need > cap(b) {
		// A short first read just below a power of two would otherwise
		// double to just shy of the limit and require one more copy.
		n := min(limit, max(4096, 1<<bits.Len(uint(need-1))))
		b = append(make([]byte, 0, max(n, need)), b...)
	}
	return append(b, p...)
}

func (t *tailBuf) bytes() []byte { return t.b[max(0, len(t.b)-t.max):] }

func (t *tailBuf) dropped() bool { return t.cut || len(t.b) > t.max }

var seq atomic.Uint64

// Write keeps what c collected as the log of step (a tool's verb: a
// plain name) of ctx's record, in a file of its own, and returns its ref.
// The zero ref when no log is configured or the file cannot be written.
func Write(ctx context.Context, step string, c *Capture) report.LogRef {
	return write(ctx, step, c.kept()...)
}

// WriteBytes is Write of b: a log file the tool left, a peer's reply
// body. b past MaxBytes keeps its head and its end.
func WriteBytes(ctx context.Context, step string, b []byte) report.LogRef {
	if len(b) > MaxBytes {
		return write(ctx, step, bounded(b[:MaxBytes/2], b[len(b)-MaxBytes/2:], int64(len(b)))...)
	}
	return write(ctx, step, b)
}

// write keeps parts, already bounded, as a log of its own.
func write(ctx context.Context, step string, parts ...[]byte) report.LogRef {
	cfg := cur.Load()
	if cfg == nil {
		return report.LogRef{}
	}
	// Each failure its own file: the step's name, when, and a sequence.
	name := step + "." + strconv.FormatInt(time.Now().UnixNano(), 36) + "." + strconv.FormatUint(seq.Add(1), 36)
	ref, ok := report.NewLogRef(cfg.node, RecordOf(ctx), name)
	if !ok {
		ref, ok = report.NewLogRef(cfg.node, RecordOf(ctx), "tool."+name[len(step)+1:])
		if !ok {
			return report.LogRef{}
		}
	}
	capMu.Lock()
	defer capMu.Unlock()
	dir, err := privateDir(cfg.dir, ref.Record())
	if err != nil {
		return report.LogRef{}
	}
	file := filepath.Join(dir, ref.Step()+".log")
	if writeFile(file, parts) != nil {
		return report.LogRef{}
	}
	// The record's directory is as recent as its last log (Sweep).
	now := time.Now()
	_ = os.Chtimes(dir, now, now)
	enforceBounds(cfg.dir, file)
	return ref
}

// Path is the file ref names on this node; "" when no log is configured.
func Path(ref report.LogRef) string {
	cfg := cur.Load()
	if cfg == nil || ref.IsZero() {
		return ""
	}
	return filepath.Join(cfg.dir, ref.Record(), ref.Step()+".log")
}

// Remove removes record's logs.
func Remove(record string) error {
	cfg := cur.Load()
	if cfg == nil {
		return nil
	}
	if _, ok := report.NewLogRef("n", record, "s"); !ok {
		return errors.New("toollog: not a record name")
	}
	return os.RemoveAll(filepath.Join(cfg.dir, record))
}

// Sweep removes the logs of every record last written before before,
// unless keep says the record is still there. It returns how many records
// it removed.
func Sweep(before time.Time, keep func(record string) bool) int {
	cfg := cur.Load()
	if cfg == nil {
		return 0
	}
	ents, err := os.ReadDir(cfg.dir)
	if err != nil {
		return 0
	}
	n := 0
	for _, e := range ents {
		if e.Name() == FailedDir || e.Name() == WorkDir {
			// Failed runs' files, and work directories a crash left, go
			// by age alone: no record keeps them. A live run's work
			// directory stays.
			dir := filepath.Join(cfg.dir, e.Name())
			n += sweepDir(dir, before, func(name string) bool {
				capMu.Lock()
				defer capMu.Unlock()
				return liveWork[filepath.Join(dir, name)]
			})
			continue
		}
		info, err := e.Info()
		if err != nil || !e.IsDir() || !info.ModTime().Before(before) || keep(e.Name()) {
			continue
		}
		if os.RemoveAll(filepath.Join(cfg.dir, e.Name())) == nil {
			n++
		}
	}
	return n
}

// sweepDir removes each directory under dir last written before before,
// unless keep says otherwise, and returns how many it removed.
func sweepDir(dir string, before time.Time, keep func(string) bool) int {
	ents, err := os.ReadDir(dir)
	if err != nil {
		return 0
	}
	n := 0
	for _, e := range ents {
		info, err := e.Info()
		if err != nil || !e.IsDir() || !info.ModTime().Before(before) || keep(e.Name()) {
			continue
		}
		if os.RemoveAll(filepath.Join(dir, e.Name())) == nil {
			n++
		}
	}
	return n
}
