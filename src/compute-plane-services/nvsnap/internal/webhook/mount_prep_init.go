/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// mount_prep_init.go — emits the nvsnap-mount-prep init container patch.
// See docs/ARCHITECTURE.md §2.

package webhook

import (
	"encoding/json"
	"fmt"
	"strings"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
)

const (
	// MountPrepContainerName is the canonical name of the injected
	// init container; surfaces in `kubectl describe pod` and logs.
	MountPrepContainerName = "nvsnap-mount-prep"

	// MountPrepDefaultAgentPort is the default agent HTTP port
	// (matches the agent's --listen=:8081 default).
	MountPrepDefaultAgentPort = 8081

	// MountPrepDeadline caps polling. Init container exits 2 if
	// the agent doesn't report ready by then. 15 min covers the
	// largest captures we've benchmarked with headroom.
	MountPrepDeadline = "15m"
)

// emitMountPrepInitContainer appends the nvsnap-mount-prep init
// container patches to *patches. Caller has already collected
// initMounts (the VolumeMeta list the init container should POST to
// /v1/restore/prep) during the section-1/2 loops, and has already
// emitted the hostPath volumes referencing the deterministic merged
// mountpoints those mounts will eventually expose.
//
// The init container list is created once across the admission by
// appendInits (reader_steps.go), whichever emitter gets there first.
func (m *Mutator) emitMountPrepInitContainer(
	pod *corev1.Pod,
	patches *[]PatchOp,
	podUID, captureHash, captureNode string,
	initMounts []checkpointstore.VolumeMeta,
) error {
	if m.MountPrepInitImage == "" {
		return fmt.Errorf("MountPrepInitImage is empty; init-container strategy requires an image ref")
	}

	mountsJSON, err := json.Marshal(initMounts)
	if err != nil {
		return fmt.Errorf("encode initMounts JSON: %w", err)
	}

	agentPort := m.AgentHostPort
	if agentPort == 0 {
		agentPort = MountPrepDefaultAgentPort
	}
	// Both forms reach the agent on the pod's OWN node; cross-node peer
	// routing is the agent's job, driven by captureNode in the POST body.
	//
	// Default is the downward-API host IP, which depends on the agent
	// binding hostPort. AgentBaseURL replaces it with the
	// internalTrafficPolicy:Local Service under pod networking, which routes
	// to the node-local endpoint with no node-wide listener (GH #490).
	agentURL := fmt.Sprintf("http://$(NVSNAP_HOST_IP):%d", agentPort)
	if m.AgentBaseURL != "" {
		agentURL = strings.TrimRight(m.AgentBaseURL, "/")
	}

	c := corev1.Container{
		Name:            MountPrepContainerName,
		Image:           m.MountPrepInitImage,
		ImagePullPolicy: corev1.PullIfNotPresent,
		Command:         []string{"/nvsnap-mount-prep"},
		Env: []corev1.EnvVar{
			{
				Name: "NVSNAP_HOST_IP",
				ValueFrom: &corev1.EnvVarSource{
					FieldRef: &corev1.ObjectFieldSelector{FieldPath: "status.hostIP"},
				},
			},
			{Name: "NVSNAP_POD_UID", Value: podUID},
			{Name: "NVSNAP_RESTORE_HASH", Value: captureHash},
			{Name: "NVSNAP_AGENT_URL", Value: agentURL},
			{Name: "NVSNAP_CAPTURE_NODE", Value: captureNode},
			{Name: "NVSNAP_PREP_MOUNTS", Value: string(mountsJSON)},
			{Name: "NVSNAP_PREP_DEADLINE", Value: MountPrepDeadline},
		},
		Resources: corev1.ResourceRequirements{
			Requests: corev1.ResourceList{
				corev1.ResourceCPU:    resource.MustParse("10m"),
				corev1.ResourceMemory: resource.MustParse("32Mi"),
			},
			Limits: corev1.ResourceList{
				corev1.ResourceCPU:    resource.MustParse("500m"),
				corev1.ResourceMemory: resource.MustParse("128Mi"),
			},
		},
	}

	if m.SignMountPrep != nil {
		token, err := m.SignMountPrep(pod, podUID, captureHash, captureNode, initMounts)
		if err != nil {
			return err
		}
		if token == "" {
			return fmt.Errorf("missing mount-prep credential")
		}
		c.Env = append(c.Env,
			corev1.EnvVar{Name: "NVSNAP_PREP_TOKEN", Value: token},
			corev1.EnvVar{Name: "NVSNAP_PREP_NAME", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.name"}}},
			corev1.EnvVar{Name: "NVSNAP_PREP_UID", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.uid"}}},
		)
	}
	*patches = appendInits(pod, *patches, c)
	return nil
}
