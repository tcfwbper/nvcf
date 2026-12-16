// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/agent"
)

// The blocked startup path thaws a pod the agent's earlier run held frozen
// before it serves: a capture cut short by the restart must not leave the
// workload frozen while the agent is blocked.
func TestBlockedStartupThawsHoldsBeforeServing(t *testing.T) {
	ckpt := t.TempDir()
	cg := filepath.Join(t.TempDir(), "kubepods", "pod1", "cri-main")
	if err := os.MkdirAll(cg, 0o755); err != nil {
		t.Fatal(err)
	}
	freeze := filepath.Join(cg, "cgroup.freeze")
	if err := os.WriteFile(freeze, []byte("1"), 0o644); err != nil {
		t.Fatal(err)
	}
	rec := filepath.Join(ckpt, ".pod-holds", "s1_ns_p.json")
	if err := os.MkdirAll(filepath.Dir(rec), 0o755); err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal([]string{cg})
	if err := os.WriteFile(rec, b, 0o644); err != nil {
		t.Fatal(err)
	}
	served := false
	serve := func(_ context.Context, _ string, v agent.DataFSVerdict) error {
		served = true
		if got, _ := os.ReadFile(freeze); string(got) != "0" {
			t.Errorf("serving while the held pod is still frozen (cgroup.freeze=%q)", got)
		}
		if _, err := os.Stat(rec); !os.IsNotExist(err) {
			t.Errorf("serving while the hold record remains: %v", err)
		}
		return nil
	}
	cfg := agent.Config{CheckpointDir: ckpt, ListenAddr: "127.0.0.1:0"}
	v := agent.DataFSVerdict{Result: agent.DataFSOnImage}
	if err := runDataFSBlocked(context.Background(), cfg, v, nil, logrus.NewEntry(logrus.New()), serve); err != nil {
		t.Fatal(err)
	}
	if !served {
		t.Error("the blocked agent did not serve its probes")
	}
}

// The startup wiring after a data root move: an older agent held a pod
// under its checkpoint directory, which the chart mounts into the agent
// and names in the env; startup (configurePodHolds, then the blocked path)
// thaws the pod.
func TestStartupThawsAHoldUnderAPreviousCheckpointDir(t *testing.T) {
	oldRoot := t.TempDir()
	oldHolds := filepath.Join(oldRoot, ".pod-holds")
	if err := os.MkdirAll(oldHolds, 0o755); err != nil {
		t.Fatal(err)
	}
	cg := filepath.Join(t.TempDir(), "kubepods", "pod1", "cri-main")
	if err := os.MkdirAll(cg, 0o755); err != nil {
		t.Fatal(err)
	}
	freeze := filepath.Join(cg, "cgroup.freeze")
	if err := os.WriteFile(freeze, []byte("1"), 0o644); err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal([]string{cg})
	if err := os.WriteFile(filepath.Join(oldHolds, "s1_ns_p.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	env := map[string]string{
		"NVSNAP_RECORD_DIR":               t.TempDir(),
		"NVSNAP_PREVIOUS_CHECKPOINT_DIRS": oldRoot,
	}
	log := logrus.NewEntry(logrus.New())
	cfg := agent.Config{CheckpointDir: t.TempDir(), ListenAddr: "127.0.0.1:0"}
	configurePodHolds(&cfg, func(k string) string { return env[k] }, log)
	serve := func(context.Context, string, agent.DataFSVerdict) error { return nil }
	if err := runDataFSBlocked(context.Background(), cfg, agent.DataFSVerdict{Result: agent.DataFSOnImage}, nil, log, serve); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(freeze); string(got) != "0" {
		t.Errorf("the pod an older agent held stays frozen after startup (cgroup.freeze=%q)", got)
	}
}

// A private directory that cannot be made private blocks the agent: up,
// not ready, as for its data on the image filesystem, not a crash loop.
func TestStartupVerdict_PrivateDirUnsafeBlocks(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "elsewhere")
	if err := os.Mkdir(target, 0o755); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "tool-logs")
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	cfg := agent.Config{CheckpointDir: filepath.Join(dir, "ckpt"), ToolLogDir: link + "/"}
	v := startupVerdict(cfg, agent.DataFSCheck{})
	if v.Ready || v.Result != agent.DataFSPrivateDirUnsafe {
		t.Fatalf("verdict %+v: want blocked, %s", v, agent.DataFSPrivateDirUnsafe)
	}
	served := false
	serve := func(_ context.Context, _ string, got agent.DataFSVerdict) error {
		served = got.Result == agent.DataFSPrivateDirUnsafe
		return nil
	}
	if err := runDataFSBlocked(context.Background(), cfg, v, nil, logrus.NewEntry(logrus.New()), serve); err != nil || !served {
		t.Fatalf("the blocked agent did not serve its probes with the verdict (%v)", err)
	}
	if fi, err := os.Stat(target); err != nil || fi.Mode().Perm() != 0o755 {
		t.Errorf("the symlink's target was changed: %v %v", fi.Mode(), err)
	}
	// A tool log it can make private goes on to the data filesystem check.
	if v := startupVerdict(agent.Config{CheckpointDir: filepath.Join(dir, "ckpt"), ToolLogDir: filepath.Join(dir, "tl")}, agent.DataFSCheck{}); v.Result == agent.DataFSPrivateDirUnsafe {
		t.Errorf("a private tool log blocked the agent: %+v", v)
	}
}

// The startup log names the event the verdict recorded, by its reason.
func TestRecordDataFSEvent_LogsTheReasonRecorded(t *testing.T) {
	for _, res := range []string{agent.DataFSOnImage, agent.DataFSPrivateDirUnsafe} {
		v := agent.DataFSVerdict{Result: res}
		kc := fake.NewSimpleClientset()
		var out bytes.Buffer
		l := logrus.New()
		l.SetOutput(&out)
		recordDataFSEvent(context.Background(), kc, "node-a", v, l)
		evs, err := kc.CoreV1().Events("default").List(context.Background(), metav1.ListOptions{})
		if err != nil || len(evs.Items) != 1 {
			t.Fatalf("%s: events %v, %v", res, evs, err)
		}
		want := agent.DataFSEventReason(v)
		if got := evs.Items[0].Reason; got != want {
			t.Errorf("%s: event reason %s, want %s", res, got, want)
		}
		if !strings.Contains(out.String(), "recorded Warning event "+want+" on the node") {
			t.Errorf("%s: the log does not name %s:\n%s", res, want, out.String())
		}
	}
}
