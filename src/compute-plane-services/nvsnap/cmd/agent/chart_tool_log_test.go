// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"flag"
	"io"
	"os"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/agent"
)

// chartToolLogCase is one helm render of scripts/test-helm-chart.sh: the
// chart's verdict on the tool log directory (ok; container: it nests with
// a directory the agent serves, in the agent container; mount: with a
// directory the agent mounts but has no flag for (staging), in the agent
// container; host: on the host only) and the agent args and env a chart
// without that check renders.
type chartToolLogCase struct {
	Name  string            `json:"name"`
	Helm  string            `json:"helm"`
	Chart string            `json:"chart"`
	Args  []string          `json:"args"`
	Env   map[string]string `json:"env"`
}

// The chart accepts a tool log directory exactly when the agent does, as
// far as the agent can see: the agent, given what the chart renders,
// refuses exactly the cases the chart refuses for the agent container,
// and accepts those it accepts, those it refuses on the host only (host
// directories the agent knows by no path of its own) and those it
// refuses for a mount the agent has no flag for (staging). The
// reviewer's cases: checkpoints on the host at /var/lib/nvsnap (both
// accept) and model volumes at /var/lib/nvsnap (both refuse).
func TestChartAndAgentAgreeOnToolLogDir(t *testing.T) {
	b, err := os.ReadFile("testdata/chart-tool-log-cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []chartToolLogCase
	if err := json.Unmarshal(b, &cases); err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"reviewer-checkpoints-host": "ok", "reviewer-model-volume-on": "container",
		"container-cache": "container", "host-0": "host",
	}
	seen := map[string]bool{}
	for _, c := range cases {
		if v, ok := want[c.Name]; ok {
			seen[c.Name] = true
			if c.Chart != v {
				t.Errorf("%s: the chart says %s, want %s", c.Name, c.Chart, v)
			}
		}
		var cfg agent.Config
		fs := flag.NewFlagSet(c.Name, flag.ContinueOnError)
		fs.SetOutput(io.Discard)
		registerPathFlags(fs, &cfg, func(string) string { return "" })
		// The rest of main's flags are not registered here.
		var args []string
		for _, a := range c.Args {
			if fs.Lookup(strings.TrimPrefix(strings.SplitN(a, "=", 2)[0], "--")) != nil {
				args = append(args, a)
			}
		}
		if err := fs.Parse(args); err != nil {
			t.Fatalf("%s: the agent does not parse %v: %v", c.Name, c.Args, err)
		}
		log := logrus.New()
		log.SetOutput(io.Discard)
		configurePodHolds(&cfg, func(k string) string { return c.Env[k] }, logrus.NewEntry(log))
		agentErr := cfg.CheckToolLogDir()
		chartAccepts := c.Chart == "ok" || c.Chart == "host" || c.Chart == "mount"
		if (agentErr == nil) != chartAccepts {
			t.Errorf("%s (%s): the chart says %s, the agent: %v", c.Name, c.Helm, c.Chart, agentErr)
		}
	}
	for name := range want {
		if !seen[name] {
			t.Errorf("case %s is missing from the fixture", name)
		}
	}
}

// Every flag registerPathFlags registers is one the chart test keeps in
// the fixture (a name ending in -dir, -root or -path, --model-volume or
// --rails-image):
// a path flag it dropped would leave the agent's view of a case short.
func TestRegisterPathFlags_KeptByTheChartTest(t *testing.T) {
	fs := flag.NewFlagSet("x", flag.ContinueOnError)
	registerPathFlags(fs, &agent.Config{}, func(string) string { return "" })
	fs.VisitAll(func(f *flag.Flag) {
		if f.Name != "model-volume" && f.Name != "rails-image" && !strings.HasSuffix(f.Name, "-dir") && !strings.HasSuffix(f.Name, "-root") && !strings.HasSuffix(f.Name, "-path") {
			t.Errorf("--%s is not kept by scripts/test-helm-chart.sh (TL_CASE_JSON)", f.Name)
		}
	})
}
