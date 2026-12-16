// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The catalogue of tool failures: the lines CRIU, the GPU tool
// (nvsnap-gpu-suspend) and the network tools print when they fail, each
// mapped to a report.Code. It is the only reader of a tool's raw output
// besides the tool log (internal/toollog): the Code is what leaves the
// node, the output stays in the log (docs/design/FAILURE-VISIBILITY.md,
// I3). Every line the "first errors" quoting showed in our records has a
// row (testdata/failure_lines.txt).

import (
	"bytes"
	"context"
	"errors"
	"os/exec"
	"regexp"
	"regexp/syntax"
	"syscall"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// The catalogue's Codes a decision reads.
var (
	codeRollbackFailed = report.NewCode("GPUSHARE_ROLLBACK_FAILED")
	codeOpenUnsynced   = report.NewCode("GPUSHARE_OPEN_UNSYNCED")
	codeMXVersion      = report.NewCode("GPUSHARE_MX_VERSION")
	codeHostMemory     = report.NewCode("GPUSHARE_HOST_MEMORY")
	codeNoReply        = report.NewCode("GPUSHARE_NO_REPLY")
	codeConnReset      = report.NewCode("GPUSHARE_CONNECTION_RESET")
	codeAddrExists     = report.NewCode("IP_ADDRESS_EXISTS")
	codeIPNoSuchEntry  = report.NewCode("IP_NO_SUCH_ENTRY")
)

// toolRow is a catalogue row: a failure, and the lines that show it.
// Rows are in order of specificity: a run's Code is its most specific
// line's (outputCode).
type toolRow struct {
	code report.Code
	re   string
}

var toolCatalogue = []toolRow{
	// The GPU tool's decisions, read from its output by the agent.
	{codeRollbackFailed, regexp.QuoteMeta(suspendRollbackFailed)},
	{codeOpenUnsynced, regexp.QuoteMeta(openUnsyncedText)},
	{report.NewCode("GPUSHARE_FD_IDENTITY"), `^pid=\d+ [^:]+: err fd-identity-unavailable`},
	{codeHostMemory, `refused: the checkpoint would copy`},
	// The GPU tool's per-process replies and its own account.
	{report.NewCode("GPUSHARE_LOAD_OOM"), `^pid=\d+ load: err .*CUDA_ERROR_OUT_OF_MEMORY`},
	{report.NewCode("GPUSHARE_RDMA_DEVICE_MISSING"), `^pid=\d+ [^:]+: err RDMA device \S+ is not here`},
	{report.NewCode("GPUSHARE_LOAD_FAILED"), `^pid=\d+ load: err load `},
	{report.NewCode("GPUSHARE_UCX_RELEASE"), `^pid=\d+ [^:]+: err UCX cannot be released`},
	{report.NewCode("GPUSHARE_NIXL_UCX_VERSION"), `^pid=\d+ [^:]+: err RuntimeError: UCX \S+ is not`},
	{codeMXVersion, `^pid=\d+ [^:]+: err RuntimeError: needs ModelExpress`},
	{report.NewCode("GPUSHARE_RDMA_STILL_OPEN"), `^pid=\d+ [^:]+: err .*RDMA device file(?:s|\(s\)) still open`},
	{report.NewCode("GPUSHARE_NIXL_BACKEND"), `^pid=\d+ [^:]+: err nixlBackendError`},
	{report.NewCode("GPUSHARE_BUSY"), `^pid=\d+ quiesce: err busy`},
	{codeNoReply, `^pid=\d+ [^:]+: err no reply`},
	{codeConnReset, `Connection reset by peer`},
	{report.NewCode("GPUSHARE_VOTE_ABORTED"), `the vote was aborted`},
	{report.NewCode("GPUSHARE_ROLLED_BACK"), `^suspend failed; rolled back`},
	{report.NewCode("GPUSHARE_PROCESS_ERROR"), `^pid=\d+ [^:]+: err `},
	// CRIU's, by the file that reports it, then its message.
	{report.NewCode("CRIU_ROOT_TASK_GONE"), `Error \(criu/seize\.c:\d+\): The root task \d+ does not exist`},
	{report.NewCode("CRIU_CGROUP_UNREADABLE"), `Error \(criu/seize\.c:\d+\): Unable to open `},
	{report.NewCode("CRIU_CGROUPD"), `Error \(criu/cgroup\.c:\d+\): cg: cgroupd`},
	{report.NewCode("CRIU_TUN"), `Error \(criu/tun\.c:\d+\)`},
	{report.NewCode("CRIU_DUMP_FILES"), `Error \(criu/cr-dump\.c:\d+\): Dump files \(pid: \d+\) failed`},
	{report.NewCode("CRIU_VM_ID"), `Error \(criu/cr-dump\.c:\d+\): Can't make VM id`},
	{report.NewCode("CRIU_FILE_MISSING"), `Error \(criu/files-reg\.c:\d+\)`},
	{report.NewCode("CRIU_FILE_TYPE"), `Error \(criu/files-ext\.c:\d+\)`},
	{report.NewCode("CRIU_FD_OPEN"), `Error \(criu/files\.c:\d+\): Unable to open fd=`},
	{report.NewCode("CRIU_DETACH"), `Error \(compel/src/lib/infect\.c:\d+\): Unable to detach`},
	{report.NewCode("CRIU_MOUNT_SHARING"), `Error \(criu/mount\.c:\d+\): .*unreachable sharing`},
	{report.NewCode("CRIU_ACTION_SCRIPT"), `Error \(criu/action-scripts\.c:\d+\)|Error \(criu/util\.c:\d+\): \S*action\.sh`},
	{report.NewCode("CRIU_IO_URING"), `Error \(criu/io_uring\.c:\d+\)`},
	{report.NewCode("CRIU_TASK_EXITED"), `Error \(criu/cr-restore\.c:\d+\): \d+ exited, status=`},
	{report.NewCode("CRIU_DEVICE_MAPPING"), `Error \(criu/proc_parse\.c:\d+\)`},
	{report.NewCode("CRIU_SOCKET"), `Error \(criu/sk-[a-z]+\.c:\d+\)`},
	{codeAddrExists, `RTNETLINK answers: File exists`},
	{codeIPNoSuchEntry, `RTNETLINK answers: No such file or directory`},
	{codeIPTablesNoRule, `No chain/target/match by that name|does a matching rule exist in that chain`},
	// The summaries every failed dump or restore ends with.
	{report.NewCode("CRIU_DUMP_FAILED"), `Dumping FAILED`},
	{report.NewCode("CRIU_RESTORE_FAILED"), `Restoring FAILED`},
	{codeCRIUError, `Error \((?:criu|compel)/`},
}

// toolCatalogueRow is a compiled row, with the literals one of which its
// every match holds (requiredLiterals): a row's pattern runs only on a
// line holding one of them.
type toolCatalogueRow struct {
	code report.Code
	re   *regexp.Regexp
	keys [][]byte
}

var toolCatalogueRows = func() []toolCatalogueRow {
	rows := make([]toolCatalogueRow, len(toolCatalogue))
	for i, r := range toolCatalogue {
		rows[i] = toolCatalogueRow{code: r.code, re: regexp.MustCompile(r.re)}
		parsed, err := syntax.Parse(r.re, syntax.Perl)
		if err != nil {
			panic(err)
		}
		for _, k := range requiredLiterals(parsed) {
			rows[i].keys = append(rows[i].keys, []byte(k))
		}
	}
	return rows
}()

// lineRow is the index of the first row line matches; -1 for none.
func lineRow(line []byte) int { return lineRowIn(line, nil) }

// lineRowIn is lineRow over the rows in active (nil: every row), in
// order.
func lineRowIn(line []byte, active []bool) int {
	for i := range toolCatalogueRows {
		if active != nil && !active[i] {
			continue
		}
		r := &toolCatalogueRows[i]
		if r.keys != nil {
			hit := false
			for _, k := range r.keys {
				if bytes.Contains(line, k) {
					hit = true
					break
				}
			}
			if !hit {
				continue
			}
		}
		if r.re.Match(line) {
			return i
		}
	}
	return -1
}

// lineCode is the Code of one line of a tool's output, if it has one.
// A CRIU log line's timestamp prefix ("(00.012345) ") does not matter.
func lineCode(line []byte) (report.Code, bool) {
	if i := lineRow(bytes.TrimSpace(line)); i >= 0 {
		return toolCatalogueRows[i].code, true
	}
	return report.Code{}, false
}

// outputCode is the Code of b, a tool's output or log: its most specific
// line's; the zero Code when no line is in the catalogue.
func outputCode(b []byte) report.Code {
	best := -1
	for len(b) > 0 {
		i := bytes.IndexByte(b, '\n')
		line := b
		if i >= 0 {
			line, b = b[:i], b[i+1:]
		} else {
			b = nil
		}
		if r := lineRow(bytes.TrimSpace(line)); r >= 0 && (best < 0 || r < best) {
			best = r
		}
	}
	if best < 0 {
		return report.Code{}
	}
	return toolCatalogueRows[best].code
}

// captureCodes is every Code a line c kept has, most specific first.
func captureCodes(c *toollog.Capture, suspend bool) []report.Code {
	// A row none of whose keys is anywhere in the output matches no line:
	// a scan of megabytes of progress tries only the rows that could.
	// Rule out keys containing bytes absent from the entire capture.
	// A byte search is cheap even for long runs of repetitive progress
	// where many lines start with the same prefix as a catalogue key.
	var checked, present [256]bool
	contains := func(k []byte) bool {
		for i, b := range k {
			if !checked[b] {
				present[b] = c.Contains(k[i : i+1])
				checked[b] = true
			}
			if !present[b] {
				return false
			}
		}
		return c.Contains(k)
	}
	active := make([]bool, len(toolCatalogueRows))
	some := false
	for i, r := range toolCatalogueRows {
		active[i] = r.keys == nil
		for _, k := range r.keys {
			if contains(k) {
				active[i] = true
				break
			}
		}
		some = some || active[i]
	}
	seen := make([]bool, len(toolCatalogueRows))
	var class report.Code
	wantQuiesce := suspend && c.Contains([]byte("pid="))
	if !some && !wantQuiesce {
		return nil
	}
	c.Lines(func(line []byte) {
		if wantQuiesce && (class.IsZero() || class == codeQuiesceRDMA || class == codeQuiesceChurn) && bytes.Contains(line, []byte("pid=")) {
			if v := quiesceCode(string(line)); !v.IsZero() && (v != codeQuiesceChurn || class.IsZero()) {
				class = v
			}
		}
		if r := lineRowIn(bytes.TrimSpace(line), active); r >= 0 {
			seen[r] = true
		}
	})
	var out []report.Code
	if !class.IsZero() {
		out = append(out, class)
	}
	for i, ok := range seen {
		if ok {
			out = append(out, toolCatalogueRows[i].code)
		}
	}
	return out
}

// runCode is the Code of a failed run whose output names none: how it
// ended.
func runCode(err error) report.Code {
	var ee *exec.ExitError
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return codeToolTimeout
	case errors.As(err, &ee) && !ee.Exited():
		return codeToolKilled
	case errors.As(err, &ee):
		return codeToolExit
	}
	return codeToolNotStarted
}

// runExit is a failed run's exit code, or 128+signal, or -1 when it
// did not run.
func runExit(err error) int {
	var ee *exec.ExitError
	if !errors.As(err, &ee) {
		return -1
	}
	if ws, ok := ee.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
		return 128 + int(ws.Signal())
	}
	return ee.ExitCode()
}
