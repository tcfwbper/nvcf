// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bufio"
	"os"
	"strings"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// Every failure line the old "first errors" quoting showed in our
// records (testdata/failure_lines.txt) maps to its own Code, not to the
// generic one a tool's exit falls back to: what an operator read in the
// quote, the Code now says.
func TestCatalogue_EveryRecordedFailureLineHasACode(t *testing.T) {
	f, err := os.Open("testdata/failure_lines.txt")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	n := 0
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		want, text, ok := strings.Cut(line, "\t")
		if !ok {
			t.Fatalf("malformed line %q", line)
		}
		n++
		wc, known := report.ParseCode(want)
		if !known {
			t.Errorf("%s is no Code", want)
			continue
		}
		got, matched := lineCode([]byte(text))
		if !matched || got == codeToolExit || got == codeCRIUError {
			t.Errorf("%q maps to %v (matched %v), want a specific code", text, got, matched)
			continue
		}
		// Also check the whole-capture prefilter on split writes.
		c := toollog.NewCapture(0)
		_, _ = c.Out().Write([]byte(text[:len(text)/2]))
		_, _ = c.Err().Write([]byte(text[len(text)/2:]))
		if codes := captureCodes(c, false); len(codes) == 0 || codes[0] != wc {
			t.Errorf("capture of %q maps to %v, want %s", text, codes, wc)
		}
		if got != wc {
			t.Errorf("%q maps to %s, want %s", text, got, wc)
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	if n < 40 {
		t.Fatalf("only %d lines read", n)
	}
}

// A run's Code is its most specific line's, whatever line comes first: the
// cause, not the summary ("Dumping FAILED" follows every dump failure).
func TestCatalogue_RunCodeIsTheMostSpecific(t *testing.T) {
	out := "(00.1) Error (criu/seize.c:1073): The root task 7 does not exist\n(00.2) Error (criu/cr-dump.c:2040): Dumping FAILED.\n"
	if got := outputCode([]byte(out)); got != codeOf(t, "CRIU_ROOT_TASK_GONE") {
		t.Errorf("code = %s, want CRIU_ROOT_TASK_GONE", got)
	}
	if got := outputCode([]byte("nothing the catalogue knows\n")); !got.IsZero() {
		t.Errorf("code = %s, want none", got)
	}
}

func codeOf(t *testing.T, s string) report.Code {
	t.Helper()
	c, ok := report.ParseCode(s)
	if !ok {
		t.Fatalf("%s is no Code", s)
	}
	return c
}
