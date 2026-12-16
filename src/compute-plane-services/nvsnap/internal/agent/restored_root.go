// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The restored engine is the restored process tree. A restore records the
// tree's root (host pid and start time) for the container it restored
// into, and the restored-pod watch (restored_watch.go) checks that exact
// process: any other GPU process of the pod (a CUDA sidecar sharing its pid
// namespace) is not the engine.

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// restoredRootsDir holds one record per container restored into, under
// the agent's checkpoint dir; node-local, like the lone restore records.
const restoredRootsDir = ".restored-roots"

// restoredRoot is the root of a restored tree.
type restoredRoot struct {
	PID   int    `json:"pid"`
	Start uint64 `json:"start"` // field 22 of /proc/<pid>/stat
	// Namespace and Pod name the pod restored into, for the sweep.
	Namespace string `json:"namespace"`
	Pod       string `json:"pod"`
}

func (c *criuAutoRestorer) restoredRootPath(containerID string) (string, error) {
	if containerID == "" || strings.ContainsAny(containerID, "/.") {
		return "", fmt.Errorf("container ID %q cannot name a record", containerID)
	}
	return filepath.Join(c.a.config.CheckpointDir, restoredRootsDir, containerID+".json"), nil
}

// recordRestoredRoot records r as the restored root of container
// containerID.
func (c *criuAutoRestorer) recordRestoredRoot(containerID string, r restoredRoot) error {
	path, err := c.restoredRootPath(containerID)
	if err != nil {
		return err
	}
	b, err := json.Marshal(r)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// restoredRootOf returns the restored root recorded for containerID.
func (c *criuAutoRestorer) restoredRootOf(containerID string) (restoredRoot, bool) {
	var r restoredRoot
	path, err := c.restoredRootPath(containerID)
	if err != nil {
		return r, false
	}
	b, err := os.ReadFile(path)
	if err != nil || json.Unmarshal(b, &r) != nil || r.PID <= 0 || r.Start == 0 {
		return restoredRoot{}, false
	}
	return r, true
}

func (c *criuAutoRestorer) dropRestoredRoot(containerID string) {
	if path, err := c.restoredRootPath(containerID); err == nil {
		_ = os.Remove(path)
	}
}

// sweepRestoredRoots drops the records of pods ("<namespace>/<pod>") no
// longer on this node.
func (c *criuAutoRestorer) sweepRestoredRoots(onNode map[string]bool) {
	dir := filepath.Join(c.a.config.CheckpointDir, restoredRootsDir)
	ents, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	for _, e := range ents {
		id := strings.TrimSuffix(e.Name(), ".json")
		r, ok := c.restoredRootOf(id)
		if !ok || !onNode[r.Namespace+"/"+r.Pod] {
			_ = os.Remove(filepath.Join(dir, e.Name()))
		}
	}
}
