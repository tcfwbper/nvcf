// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// kubelet with the systemd driver and a cgroup root
// (kind runs --cgroup-root=/kubelet) names its slices kubelet-kubepods-*:
// no element starts with "kubepods". containerCgroup returned the init's
// leaf as it was, and the walk missed the sibling workers without an
// error (it failed open).

import "testing"

func TestContainerCgroupUnderASystemdCgroupRoot(t *testing.T) {
	in := "/kubelet.slice/kubelet-kubepods.slice/kubelet-kubepods-burstable.slice/kubelet-kubepods-burstable-pod1a2b.slice/cri-containerd-abc.scope/init"
	want := "/kubelet.slice/kubelet-kubepods.slice/kubelet-kubepods-burstable.slice/kubelet-kubepods-burstable-pod1a2b.slice/cri-containerd-abc.scope"
	if got, err := containerCgroup(in); got != want || err != nil {
		t.Errorf("containerCgroup = %q, want %q (or an error): the walk starts at the init's leaf", got, want)
	}
}
