// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"fmt"
	"strings"
	"time"

	"k8s.io/apimachinery/pkg/labels"
)

// Config is everything controller- or platform-specific namespace capture
// knows. Adding a controller is adding to these lists, never code.
type Config struct {
	// ScopeLabels are the namespace labels that name the function version
	// a namespace runs, most specific first. A namespace without one is
	// never captured: its scope would be the namespace alone, and no other
	// namespace could restore from it.
	ScopeLabels []string
	// IndexLabelKeys are the pod labels a controller sets to a pod's index
	// among its pods, in order of preference; the first one a pod carries
	// is its index. A value ending in "-<n>" (a pod-name label) gives n.
	IndexLabelKeys []string
	// Exclude are the pods of a namespace that are never members.
	Exclude ExcludeRules
	// EdgeServiceSelector, when set, overrides how the edge is found: the
	// pods of the Services it selects. Empty: the edge is the pods of the
	// Service the NVCF worker health-checks (EdgeServiceEnv), or the pod
	// of a worker that names none (a container function).
	EdgeServiceSelector string
	// EdgeServiceEnv are the worker container env vars that name the
	// Service it health-checks, in order of preference.
	EdgeServiceEnv []string
	// ScaleResources maps a controller ("<group>/<Kind>", group empty for
	// the core group) to its resource name, whose /scale subresource gives
	// the controller's desired pods.
	ScaleResources map[string]string
	// WarmFor is how long every member must have been warm before a
	// capture starts.
	WarmFor time.Duration
	// RestoreWait bounds how long a restore session waits, with no
	// placeholder advancing, for every slot to be held by a running
	// placeholder. RestoreLimit bounds the whole wait.
	RestoreWait time.Duration
	// EdgeDependencyWait is how long the edge may be held, its own
	// containers ready, while another member has not started: such a
	// member waits on the edge, and the hold is released.
	EdgeDependencyWait time.Duration
	// TransientWait bounds how long a namespace held for its capture stays
	// held after a refusal that clears on its own (Waits): an agent
	// rollout, a member still coming up, a record being written. It runs
	// from when the namespace could first have been captured (every member
	// warm for WarmFor; for a member not started, from when the edge
	// became ready), read from the pods, so an agent restart does not
	// extend it. Past it, the namespace is released and serves cold. Zero
	// waits for none: every refusal releases at once.
	TransientWait time.Duration
	// RestoreTimeout bounds one group restore of a namespace's
	// placeholders. A session left restoring past it and RestoreWait (its
	// driver stopped: an agent restart) ends cold.
	RestoreTimeout time.Duration
	// IdentityAnnotations are the pod annotations that make a member's
	// admission identity, which a container that starts cold in a
	// restored pod reads (through the downward API) and nvsnap checks:
	// recorded for each member at capture (Record.Identity), and required
	// of its placeholder at restore (IdentityDrift).
	IdentityAnnotations []string
	// IdentityValues are the IdentityAnnotations whose value the verify
	// restore requires unchanged (IdentityDrift); of the others only
	// presence is required. A value belongs here only when it is a function
	// of the pod's spec alone: nvsnap.io/admitted-config folds in the
	// tenant, which admission reads from the API and, when the read fails,
	// takes to be the namespace (the isolation-safe answer), so one failed
	// read would fail a sound verify. Whether the configuration is the
	// record's is the restore's trust check (cache-uri), not this one.
	IdentityValues []string
}

// DefaultIdentityAnnotations are the admission-identity annotations the
// webhook stamps (webhook.AdmittedConfigAnnotation,
// webhook.ProcessConfigAnnotation).
var DefaultIdentityAnnotations = []string{"nvsnap.io/admitted-config", "nvsnap.io/process-config"}

// DefaultIdentityValues are the identity annotations compared by value:
// nvsnap.io/process-config, a hash of the pod's spec.
var DefaultIdentityValues = []string{"nvsnap.io/process-config"}

// ExcludeRules are the pods a namespace runs that are not the function's
// own: the platform's, or opted out. They are never held, frozen,
// captured or deleted by a capture.
type ExcludeRules struct {
	// Label excludes a pod that carries it with the value "true".
	Label string
	// Annotations exclude a pod that carries any of them, whatever value.
	Annotations []string
	// PodNames exclude a pod by name in any namespace.
	PodNames []string
	// NamespacePrefixPodNames exclude a pod by name in a namespace whose
	// name starts with the key.
	NamespacePrefixPodNames map[string][]string
	// WorkerContainers exclude a pod with a container of one of these
	// names that has the env variable WorkerEnv.
	WorkerContainers []string
	WorkerEnv        string
	// Selector excludes the pods it matches (a label selector); empty
	// matches none.
	Selector string
}

// ExcludeLabel is the label a pod opts out of namespace capture with.
const ExcludeLabel = "nvsnap.io/exclude"

// DefaultConfig is the configuration for NVCF function namespaces.
func DefaultConfig() Config {
	return Config{
		ScopeLabels: []string{"function-version-id", "FUNCTION_VERSION_ID"},
		IndexLabelKeys: []string{
			"apps.kubernetes.io/pod-index",
			"statefulset.kubernetes.io/pod-name",
			"grove.io/podclique-pod-index",
			"leaderworkerset.sigs.k8s.io/worker-index",
		},
		Exclude:        DefaultExclude(),
		EdgeServiceEnv: []string{"HELM_CHART_INFERENCE_SERVICE_NAME", "INFERENCE_SERVICE_NAME"},
		ScaleResources: map[string]string{
			"apps/StatefulSet":                         "statefulsets",
			"apps/ReplicaSet":                          "replicasets",
			"apps/Deployment":                          "deployments",
			"grove.io/PodClique":                       "podcliques",
			"grove.io/PodCliqueScalingGroup":           "podcliquescalinggroups",
			"leaderworkerset.x-k8s.io/LeaderWorkerSet": "leaderworkersets",
		},
		WarmFor:            60 * time.Second,
		RestoreWait:        10 * time.Minute,
		EdgeDependencyWait: 5 * time.Minute,
		TransientWait:      30 * time.Minute,
		RestoreTimeout:     60 * time.Minute,

		IdentityAnnotations: DefaultIdentityAnnotations,
		IdentityValues:      DefaultIdentityValues,
	}
}

// DefaultExclude is the NVCA platform's own pods in a function namespace
// (the agent's nvcaPlatformPod): one NVCA annotated as its infrastructure,
// its SMB server, and its utils pod (named so in a function namespace, or
// by its worker container, which alone carries the instance ID); plus any
// pod labelled nvsnap.io/exclude=true.
func DefaultExclude() ExcludeRules {
	return ExcludeRules{
		Label:                   ExcludeLabel,
		Annotations:             []string{"nvca.nvcf.nvidia.io/nvca-infra-object"},
		PodNames:                []string{"nvcf-smb-server"},
		NamespacePrefixPodNames: map[string][]string{"sr-": {"utils"}},
		WorkerContainers:        []string{"utils", "llm-worker"},
		WorkerEnv:               "INSTANCE_ID",
	}
}

// Validate reports a configuration namespace capture cannot run with.
func (c Config) Validate() error {
	if len(c.ScopeLabels) == 0 {
		return fmt.Errorf("namespace capture: no scope labels")
	}
	if c.EdgeServiceSelector != "" {
		if _, err := labels.Parse(c.EdgeServiceSelector); err != nil {
			return fmt.Errorf("namespace capture: edge service selector: %w", err)
		}
	}
	if c.Exclude.Selector != "" {
		if _, err := labels.Parse(c.Exclude.Selector); err != nil {
			return fmt.Errorf("namespace capture: exclude selector: %w", err)
		}
	}
	if c.TransientWait < 0 {
		return fmt.Errorf("namespace capture: transient wait %s is negative", c.TransientWait)
	}
	if c.RestoreTimeout <= 0 {
		return fmt.Errorf("namespace capture: restore timeout %s is not positive", c.RestoreTimeout)
	}
	for k, v := range c.ScaleResources {
		if !strings.Contains(k, "/") || v == "" {
			return fmt.Errorf("namespace capture: scale resource %q=%q: want <group>/<Kind>=<resource>", k, v)
		}
	}
	return nil
}

// ParseScaleResources reads "<group>/<Kind>=<resource>,..." into a map.
func ParseScaleResources(s string) (map[string]string, error) {
	out := map[string]string{}
	for _, f := range strings.Split(s, ",") {
		f = strings.TrimSpace(f)
		if f == "" {
			continue
		}
		k, v, ok := strings.Cut(f, "=")
		if !ok || !strings.Contains(k, "/") || v == "" {
			return nil, fmt.Errorf("scale resource %q: want <group>/<Kind>=<resource>", f)
		}
		out[k] = v
	}
	return out, nil
}

// SplitList reads a comma-separated list, dropping empty fields.
func SplitList(s string) []string {
	var out []string
	for _, f := range strings.Split(s, ",") {
		if f = strings.TrimSpace(f); f != "" {
			out = append(out, f)
		}
	}
	return out
}

// RestoreLimit bounds a restore session's whole wait, however its
// placeholders advance: TransientWait, or RestoreWait when that is
// longer.
func (c Config) RestoreLimit() time.Duration {
	return max(c.TransientWait, c.RestoreWait)
}
