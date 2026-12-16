// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"errors"
	"flag"
	"io"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	"github.com/sirupsen/logrus/hooks/test"
)

// runMainEnv makes the test binary run main() with the arguments after "--"
// (TestMain_AcceptsRemovedFlags).
const runMainEnv = "NVSNAP_AGENT_TEST_RUN_MAIN"

func TestMain(m *testing.M) {
	if os.Getenv(runMainEnv) == "1" {
		for i, a := range os.Args {
			if a == "--" {
				os.Args = append([]string{"nvsnap-agent"}, os.Args[i+1:]...)
				break
			}
		}
		main()
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// An image-only upgrade keeps the previous chart's DaemonSet args: the agent
// must still start when they carry a flag this release removed, in every
// form the chart or an operator could pass it. -h stops main right after
// flag parsing: 0 when every flag parsed, 2 when one is not defined.
func TestMain_AcceptsRemovedFlags(t *testing.T) {
	for _, args := range [][]string{
		{"--webhook-gpushare-ibv=true"},
		{"--webhook-gpushare-ibv=false"},
		{"--webhook-gpushare-ibv"},
		{"--webhook-skip-unused-inits=true"},
	} {
		cmd := exec.Command(os.Args[0], append(append([]string{"-test.run=^$", "--"}, args...), "-h")...)
		cmd.Env = append(os.Environ(), runMainEnv+"=1")
		out, err := cmd.CombinedOutput()
		code := 0
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			code = ee.ExitCode()
		} else if err != nil {
			t.Fatalf("%v: %v", args, err)
		}
		if code != 0 {
			t.Errorf("%v: agent exited %d, want 0 (flag parsing):\n%s", args, code, out)
		}
		// -h printed the usage, so main reached flag.Parse (not an early return).
		if !strings.Contains(string(out), "webhook-gpushare-ibv") {
			t.Errorf("%v: no usage naming the removed flag; main did not parse the flags:\n%s", args, out)
		}
	}
}

// A removed flag that was passed gets one warning naming it and its value;
// none is logged when the args do not pass one.
func TestWarnRemovedFlags(t *testing.T) {
	for _, tc := range []struct {
		args []string
		want string
	}{
		{[]string{"--webhook-gpushare-ibv=true"}, "--webhook-gpushare-ibv=true"},
		{[]string{"--webhook-gpushare-ibv"}, "--webhook-gpushare-ibv=true"},
		{[]string{"--webhook-gpushare-ibv=false"}, "--webhook-gpushare-ibv=false"},
		{[]string{"--webhook-skip-unused-inits=true"}, "--webhook-skip-unused-inits=true"},
		{nil, ""},
	} {
		fs := flag.NewFlagSet("agent", flag.ContinueOnError)
		fs.SetOutput(io.Discard)
		registerRemovedFlags(fs)
		if err := fs.Parse(append(tc.args, "next")); err != nil {
			t.Fatalf("%v: %v", tc.args, err)
		}
		if got := fs.Args(); len(got) != 1 || got[0] != "next" {
			t.Errorf("%v: the flag took the next argument: remaining %v", tc.args, got)
		}
		log, hook := test.NewNullLogger()
		warnRemovedFlags(fs, log)
		entries := hook.AllEntries()
		if tc.want == "" {
			if len(entries) != 0 {
				t.Errorf("no removed flag passed, got %d log entries", len(entries))
			}
			continue
		}
		if len(entries) != 1 || entries[0].Level != logrus.WarnLevel || entries[0].Data["flag"] != tc.want ||
			!strings.Contains(entries[0].Message, "removed flag") {
			t.Errorf("%v: want one warning for %s, got %+v", tc.args, tc.want, entries)
		}
	}
}
