// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

// The webhook's patch is checked as the pod it makes before it is
// returned: a patch that would give the pod two volumes of one name, two
// containers of one name (init, regular and ephemeral containers share
// one namespace of names), two mounts at one path in a container, or a
// mount of a volume the pod does not declare is not returned, and the pod is admitted as it came (the
// API server would reject the patched pod, and with it the pod's
// creation). Each builder checks the names and paths it adds; this is the
// guard behind all of them.

import (
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
)

// podVolumeProblems lists what pod breaks of the API server's rules on
// names, volumes and mounts: container names unique across the pod's
// init, regular and ephemeral containers, volume names unique in the pod,
// mount paths unique in each container, and each mount of a volume the
// pod declares.
func podVolumeProblems(pod *corev1.Pod) []string {
	var out []string
	named := map[string]bool{}
	name := func(n string) {
		if named[n] {
			out = append(out, "two containers named "+n)
		}
		named[n] = true
	}
	for _, c := range pod.Spec.InitContainers {
		name(c.Name)
	}
	for _, c := range pod.Spec.Containers {
		name(c.Name)
	}
	for _, c := range pod.Spec.EphemeralContainers {
		name(c.Name)
	}
	declared := map[string]bool{}
	for _, v := range pod.Spec.Volumes {
		if declared[v.Name] {
			out = append(out, "two volumes named "+v.Name)
		}
		declared[v.Name] = true
	}
	check := func(kind, name string, mounts []corev1.VolumeMount) {
		at := map[string]bool{}
		for _, vm := range mounts {
			mp := path.Clean(vm.MountPath)
			if at[mp] {
				out = append(out, kind+" "+name+" mounts two volumes at "+mp)
			}
			at[mp] = true
			if !declared[vm.Name] {
				out = append(out, kind+" "+name+" mounts volume "+vm.Name+", which the pod does not declare")
			}
		}
	}
	for _, c := range pod.Spec.InitContainers {
		check("init container", c.Name, c.VolumeMounts)
	}
	for _, c := range pod.Spec.Containers {
		check("container", c.Name, c.VolumeMounts)
	}
	for _, c := range pod.Spec.EphemeralContainers {
		check("ephemeral container", c.Name, c.VolumeMounts)
	}
	return out
}

// errPatchUnappliable: the webhook's patch does not apply to the pod.
var errPatchUnappliable = errors.New("the patch cannot be applied")

// patchedPodProblems applies patches to pod (unchanged) and returns an
// error naming what the patched pod breaks of podVolumeProblems that pod
// did not break already, or why the patch cannot be applied.
func patchedPodProblems(pod *corev1.Pod, patches []PatchOp) error {
	patched, err := applyPatchOps(pod, patches)
	if err != nil {
		return fmt.Errorf("%w: %w", errPatchUnappliable, err)
	}
	had := map[string]bool{}
	for _, p := range podVolumeProblems(pod) {
		had[p] = true
	}
	var made []string
	for _, p := range podVolumeProblems(patched) {
		if !had[p] {
			made = append(made, p)
		}
	}
	if len(made) > 0 {
		return errors.New(strings.Join(made, "; "))
	}
	return nil
}

// applyPatchOps applies a JSON patch (RFC 6902: add, replace, remove) to a
// copy of pod.
func applyPatchOps(pod *corev1.Pod, ops []PatchOp) (*corev1.Pod, error) {
	raw, err := json.Marshal(pod)
	if err != nil {
		return nil, err
	}
	var doc any
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, err
	}
	for _, op := range ops {
		var v any
		if op.Op != "remove" {
			vraw, err := json.Marshal(op.Value)
			if err != nil {
				return nil, err
			}
			if err := json.Unmarshal(vraw, &v); err != nil {
				return nil, err
			}
		}
		if !strings.HasPrefix(op.Path, "/") {
			return nil, fmt.Errorf("%s %q: not a JSON pointer", op.Op, op.Path)
		}
		parts := strings.Split(op.Path[1:], "/")
		for i := range parts { // RFC 6901: "~1" is "/", "~0" is "~"
			parts[i] = strings.ReplaceAll(strings.ReplaceAll(parts[i], "~1", "/"), "~0", "~")
		}
		if doc, err = patchNode(doc, parts, op.Op, v); err != nil {
			return nil, fmt.Errorf("%s %s: %w", op.Op, op.Path, err)
		}
	}
	out, err := json.Marshal(doc)
	if err != nil {
		return nil, err
	}
	var res corev1.Pod
	if err := json.Unmarshal(out, &res); err != nil {
		return nil, err
	}
	return &res, nil
}

// patchNode applies op at parts below node and returns the updated node.
func patchNode(node any, parts []string, op string, v any) (any, error) {
	switch op {
	case "add", "replace", "remove":
	default:
		return nil, fmt.Errorf("op %q is not applied here", op)
	}
	key := parts[0]
	last := len(parts) == 1
	switch c := node.(type) {
	case map[string]any:
		child, exists := c[key]
		if !last {
			if !exists {
				return nil, fmt.Errorf("no member %q", key)
			}
			n, err := patchNode(child, parts[1:], op, v)
			if err != nil {
				return nil, err
			}
			c[key] = n
			return c, nil
		}
		switch {
		case op == "add":
			c[key] = v
		case !exists:
			return nil, fmt.Errorf("%s of missing member %q", op, key)
		case op == "remove":
			delete(c, key)
		default:
			c[key] = v
		}
		return c, nil
	case []any:
		if key == "-" {
			if !last || op != "add" {
				return nil, errors.New(`"-" is only the last token of an add`)
			}
			return append(c, v), nil
		}
		i, err := strconv.Atoi(key)
		if err != nil || i < 0 || i > len(c) || (i == len(c) && !(last && op == "add")) {
			return nil, fmt.Errorf("bad array index %q", key)
		}
		if !last {
			n, err := patchNode(c[i], parts[1:], op, v)
			if err != nil {
				return nil, err
			}
			c[i] = n
			return c, nil
		}
		switch op {
		case "add":
			return append(c[:i], append([]any{v}, c[i:]...)...), nil
		case "remove":
			return append(c[:i], c[i+1:]...), nil
		}
		c[i] = v
		return c, nil
	default:
		return nil, fmt.Errorf("cannot descend into %T at %q", node, key)
	}
}
