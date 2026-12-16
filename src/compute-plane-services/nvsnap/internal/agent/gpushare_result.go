// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"slices"
	"strings"
)

// The result line of nvsnap-gpu-suspend (docs/design/GPUSHARE.md, "Result
// line"): the last line of stderr of every run that exits on its own,
//
//	nvsnap-result v1 {"verb":"suspend","outcome":"failed","source":"resumed","class":"lock"}
//
// with the exit status 0 (ok), 10 (refused), 20 (failed, source resumed)
// or 30 (failed, source in any other state). The agent reads the outcome
// from it rather than from the tool's text, which can change between the
// agent's version and the tool's: a restore runs the tool of the bundle
// its checkpoint recorded, not the agent's own. A tool that prints no line
// (one that predates it, v0) is read from its text as before; that
// fallback stays for as long as a v0 checkpoint exists. A v0 tool never
// exits 10, 20 or 30, so a run with one of those and no line lost its
// line: its outcome is unknown.

// toolResultPrefix starts the result line; the version follows.
const toolResultPrefix = "nvsnap-result "

// toolResultVersion is the one version of the line this agent reads.
const toolResultVersion = "v1"

// toolResult is the result line's object. A newer tool may add fields and
// classes within v1; a new outcome or source needs v2.
type toolResult struct {
	Verb    string `json:"verb"`
	Outcome string `json:"outcome"`
	Source  string `json:"source"`
	Class   string `json:"class"`
}

// The outcomes, and the source states the line can report.
const (
	resultOK      = "ok"
	resultRefused = "refused"
	resultFailed  = "failed"

	sourceResumed = "resumed"
)

var (
	toolOutcomes = map[string]bool{resultOK: true, resultRefused: true, resultFailed: true}
	toolSources  = map[string]bool{sourceResumed: true, "suspended": true, "locked": true, "exited": true, "unknown": true}

	// okSources is the source a success of each verb reports (GPUSHARE.md,
	// "Result line"). state reports what it saw, and a verb not listed (a
	// newer tool's) is not checked.
	okSources = map[string]string{
		"suspend": "suspended", "stop": "suspended", "full-save": "suspended", "checkpoint": "suspended",
		"lock": "locked", "restore": "locked",
		"unlock": sourceResumed, "full-restore": sourceResumed, "resume": sourceResumed, "open": sourceResumed,
		"mx-pause": sourceResumed, "mx-resume": sourceResumed, "nixl-pause": sourceResumed, "nixl-resume": sourceResumed,
		"gpus": sourceResumed, "cache-prefetch": sourceResumed, "cache-gc": sourceResumed,
	}
)

// toolValuedOptions are the tool's options that take a value; --hold-gate
// takes none. The tool's verb follows its options (run in
// nvsnap-gpu-suspend.c), and an option it does not know ends them.
var toolValuedOptions = map[string]bool{
	"--timeout-ms": true, "--clock-at": true, "--gpu-map": true, "--store": true, "--ckpt-dir": true, "--cache": true,
	"--fabric-map": true, "--sync-open": true, "--memory-vote": true, "--libcuda": true, "--host": true,
}

// resultVerb is the verb a run of the tool with args prints in its result
// line, as the tool finds it: "" for one it does not know. known is false
// for a verb this agent does not know, which is not checked.
func resultVerb(args []string) (verb string, known bool) {
	for i := 0; i < len(args); i++ {
		if i+1 < len(args) && (args[i] == "--hold-gate" || toolValuedOptions[args[i]]) {
			if args[i] != "--hold-gate" {
				i++
			}
			continue
		}
		if _, ok := okSources[args[i]]; ok || args[i] == "state" {
			return args[i], true
		}
		return "", strings.HasPrefix(args[i], "--")
	}
	return "", false
}

// resultState is what a run's output says about its result line.
type resultState int

const (
	resultAbsent    resultState = iota // no line: a tool that predates it
	resultValid                        // a v1 line that agrees with the exit status
	resultMalformed                    // a line this agent cannot trust: the outcome is unknown
)

// exitCode is the status a tool that printed r exits with.
func (r toolResult) exitCode() int {
	switch {
	case r.Outcome == resultOK:
		return 0
	case r.Outcome == resultRefused:
		return 10
	case r.Source == sourceResumed:
		return 20
	default:
		return 30
	}
}

// parseToolResult reads the result line of out, the tool's stderr: its
// last line that is not blank. A line anywhere else is not the tool's
// result (the tool prints it last, after everything else). why says what
// is wrong with a malformed line.
func parseToolResult(out string) (r toolResult, st resultState, why string) {
	lines := strings.Split(strings.TrimRight(out, " \t\r\n"), "\n")
	line := strings.TrimSpace(lines[len(lines)-1])
	if !isToolResultLine(line) {
		return toolResult{}, resultAbsent, ""
	}
	version, body, _ := strings.Cut(strings.TrimSpace(strings.TrimPrefix(line, strings.TrimSpace(toolResultPrefix))), " ")
	if version != toolResultVersion {
		return toolResult{}, resultMalformed, fmt.Sprintf("result line of version %q, this agent reads %s: %q", version, toolResultVersion, line)
	}
	if err := json.Unmarshal([]byte(body), &r); err != nil {
		return toolResult{}, resultMalformed, fmt.Sprintf("unreadable result line %q: %v", line, err)
	}
	if !toolOutcomes[r.Outcome] || !toolSources[r.Source] {
		return toolResult{}, resultMalformed, fmt.Sprintf("result line with outcome %q and source %q: %q", r.Outcome, r.Source, line)
	}
	// Every v1 line names a class (any value: a newer tool may add one).
	// Without it the line is not trusted, so a lost field never reads as a
	// verified rollback.
	if r.Class == "" {
		return toolResult{}, resultMalformed, fmt.Sprintf("result line with no class: %q", line)
	}
	if want, known := okSources[r.Verb]; known && r.Outcome == resultOK && r.Source != want {
		return toolResult{}, resultMalformed, fmt.Sprintf("result line says %s succeeded with the source %s, not %s: %q", r.Verb, r.Source, want, line)
	}
	return r, resultValid, ""
}

// checkToolResult reads the result line of a run's stderr and checks it
// against how the run ended (runErr): a line whose exit status is not the
// run's is not trusted. A run that did not exit on its own (killed) keeps
// its line as printed; suspendFailure decides on the kill first.
func checkToolResult(stderr string, runErr error, args ...string) (toolResult, resultState, string) {
	r, st, why := parseToolResult(stderr)
	// The line must be this run's: one of another verb (a log the tool
	// copied, a wrapper's) says nothing about where this run left the
	// workload.
	if verb, known := resultVerb(args); st == resultValid && known && r.Verb != verb {
		return toolResult{}, resultMalformed, fmt.Sprintf("result line of the verb %q from a run of %q", r.Verb, verb)
	}
	if st == resultAbsent {
		// Only a tool that prints the line exits 10, 20 or 30: without the
		// line, its outcome was lost, not left to the text.
		var ee *exec.ExitError
		if errors.As(runErr, &ee) && ee.Exited() && slices.Contains([]int{10, 20, 30}, ee.ExitCode()) {
			return toolResult{}, resultMalformed, fmt.Sprintf("exit status %d without a result line", ee.ExitCode())
		}
	}
	if st != resultValid {
		return r, st, why
	}
	code := 0
	if runErr != nil {
		var ee *exec.ExitError
		if !errors.As(runErr, &ee) || !ee.Exited() {
			return r, st, ""
		}
		code = ee.ExitCode()
	}
	if code != r.exitCode() {
		return toolResult{}, resultMalformed, fmt.Sprintf("result line says %s with the source %s (exit status %d) but the tool exited with %d",
			r.Outcome, r.Source, r.exitCode(), code)
	}
	return r, st, ""
}

// errToolResult is a run that exited 0 with a result line that is not a
// readable "ok": its outcome is unknown, so it is not a success.
var errToolResult = errors.New("the tool's result line does not report success")

// isToolResultLine reports whether l (trimmed) is a result line, or what
// is left of one.
func isToolResultLine(l string) bool {
	return strings.HasPrefix(l, toolResultPrefix) || l == strings.TrimSpace(toolResultPrefix)
}

// sourceFromResult is suspendFailure's answer from a result line: nil when
// the line leaves the decision to the text (there is none).
func sourceFromResult(err error) (error, bool) {
	var te *toolError
	if !errors.As(err, &te) {
		return nil, false
	}
	switch te.resultState {
	case resultValid:
		if te.result.Source == sourceResumed {
			return err, true
		}
		return fmt.Errorf("%w: the tool reports the source %s (%s %s): %w",
			errSourceLeftSuspended, te.result.Source, te.result.Outcome, te.result.Class, err), true
	case resultMalformed:
		return fmt.Errorf("%w: the source's state is unknown (%s): %w", errSourceLeftSuspended, te.resultWhy, err), true
	}
	return nil, false
}
