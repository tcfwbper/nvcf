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

// Package webhook implements the customer-facing surface for transparent
// rootfs-only restore: a mutating admission webhook that injects cache
// volumes + mounts into pods marked with the nvsnap.io/restore-from
// annotation. See docs/ARCHITECTURE.md §2.
//
// This file is the pure-logic Mutator (pod in → JSON Patch ops out). The
// HTTPS / cert / AdmissionReview transport layer lives separately so the
// mutation rules are unit-testable without a running server.
package webhook

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	"go.opentelemetry.io/otel/attribute"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/client-go/kubernetes"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/election"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelid"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/tracing"
)

// RestoreFromAnnotation is the customer-facing opt-in. Value forms:
//
//	"auto"           webhook computes the hash from the pod spec
//	"<hash>"         pin to a specific full sha256 hex (rollback / debug)
//	"<short-hash>"   12-hex-char prefix; resolved by the backend
const RestoreFromAnnotation = "nvsnap.io/restore-from"

// InjectLabel on a pod (or, via the registration's namespaceSelector, on
// its namespace) set to InjectDisabled opts the pod out of every nvsnap
// mutation. The MutatingWebhookConfiguration filters on it so labelled
// pods are never sent here; Mutate checks it again so a stale
// registration still admits them unchanged.
const InjectLabel = "nvsnap.io/inject"

// InjectDisabled is the InjectLabel value that opts a pod out.
const InjectDisabled = "false"

// TargetNodeAnnotation overrides the auto-pin to manifest.CapturedOnNodes.
// When set, the webhook injects nodeAffinity to this single node instead.
// Used for cross-node restore demos (showcases tier-2/tier-3 cascade fetch)
// and any case where the operator wants control over scheduling rather than
// letting nvsnap pin to the capture-source node.
//
// A direct hostPath mount cannot fetch or validate the capture on the
// destination node. Such a restore starts cold if the node is not a holder.
const TargetNodeAnnotation = "nvsnap.io/target-node"

// CaptureLabel is the opt-in marker for capture-side injection. cachedir
// capture (the /opt/nvsnap emptyDir + cache-env redirect) is only injected
// into pods carrying nvsnap.io/capture: "true" — the SAME label the rootfs
// capture watcher gates on (rootfsonly.DefaultCaptureLabel). Without it the
// webhook would inject into every cold pod in scope, including unrelated
// system/infra pods (e.g. helm-chart NVCF miniservice pods), which both
// pollutes those pods and can wedge controllers that re-apply the pod spec
// (volume-order change → forbidden pod update). Opt-in keeps nvsnap generic:
// no orchestrator-specific knowledge — whoever deploys (a human, Helm, or
// NVCA, which knows container-function vs helm/miniservice) sets the label
// only on workloads it wants captured. Default (no label) = no injection.
const CaptureLabel = "nvsnap.io/capture"

// PatchOp is one entry in a JSON Patch (RFC 6902) document.
//
// K8s admission webhooks return base64(JSON([]PatchOp)) in
// AdmissionResponse.Patch + PatchType=JSONPatch. Encoding lives in the
// HTTP layer.
type PatchOp struct {
	Op    string `json:"op"`
	Path  string `json:"path"`
	Value any    `json:"value,omitempty"`
}

// mergeableArrayRe matches the per-container appendable arrays whose
// bootstrap (`add <array> []`) the inject and restore builders each
// compute independently from the original pod.
var mergeableArrayRe = regexp.MustCompile(`^/spec/containers/\d+/(volumeMounts|env)$`)

// isMergeableArray reports whether path addresses one of the pod arrays
// that multiple builders may bootstrap (so the plan must be normalized).
func isMergeableArray(path string) bool {
	return path == "/spec/volumes" || path == "/spec/initContainers" || mergeableArrayRe.MatchString(path)
}

// sliceElems returns the elements of a slice value of any element type:
// patchers write typed slices ([]corev1.EnvVar, []corev1.Volume), and a
// second whole-array add of the same path must become appends, not replace
// the first (the gpushare variables were lost to the debug variables on a
// container with no env of its own).
func sliceElems(v any) ([]any, bool) {
	rv := reflect.ValueOf(v)
	if rv.Kind() != reflect.Slice {
		return nil, false
	}
	out := make([]any, rv.Len())
	for i := range out {
		out[i] = rv.Index(i).Interface()
	}
	return out, true
}

// patchElementKey is what makes two elements of array arr the same
// element. A volume, an env var or an init container is one per name. A
// volume mount is the whole mount: one volume can be mounted at several
// paths (cachedir's subdirectories), and two builders' mounts of one name
// must not be merged into whichever came first, dropping the other's
// path, subPath, subPathExpr or read-only flag. Mounts that clash on a
// path are left for the API to refuse.
func patchElementKey(arr string, v any) string {
	if strings.HasSuffix(arr, "/volumeMounts") {
		b, err := json.Marshal(v)
		if err != nil {
			return ""
		}
		return string(b)
	}
	return patchElementName(v)
}

// patchElementName pulls the "name" field out of a patch value (volume,
// volumeMount, initContainer, env). JSON round-trip so it works for both
// map[string]any and typed corev1 values (restore builders).
// Returns "" when there's no name (then the element can't be deduped).
func patchElementName(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	var named struct {
		Name string `json:"name"`
	}
	if json.Unmarshal(b, &named) != nil {
		return ""
	}
	return named.Name
}

// mergePatchPlan reconciles the concatenation of inject + restore
// patches so they don't clobber each other (nvsnap#93). Both sides build
// array bootstraps from the ORIGINAL pod, so a pod with empty spec.volumes
// (or empty main-container volumeMounts/env) gets TWO `add <array> [..]`
// ops — and under JSON Patch the second REPLACES the first, dropping the
// injected volume/mount. The same arrays can also receive a
// duplicate element (two nvsnap-lib volumes).
//
// Normalization, preserving order:
//   - the FIRST bootstrap `add <array> [..]` for a mergeable array is kept
//     (its own elements deduped by name);
//   - any LATER bootstrap of the same array is rewritten into per-element
//     `add <array>/- <elem>` appends;
//   - `add <array>/- <elem>` ops are dropped when an element of that name
//     was already emitted for the array;
//   - an `add` of a label or annotation already added with the same value
//     is dropped (two parts of one plan stamping the same key).
//
// Non-mergeable paths (command, args, securityContext, annotations, …) and
// non-add ops pass through untouched.
// isMetadataMap reports whether path is one of the pod metadata maps a
// metaPatcher bootstraps.
func isMetadataMap(path string) bool {
	return path == "/metadata/labels" || path == "/metadata/annotations"
}

// metaConflict is called when one plan adds a label or annotation twice
// with different values. Tests make it fail.
var metaConflict = func(path, first, second string) {
	logrus.WithFields(logrus.Fields{"path": path, "first": first, "second": second}).
		Warn("webhook: two admission patches set one key to different values; the later wins")
}

func mergePatchPlan(patches []PatchOp) []PatchOp {
	bootstrapped := map[string]bool{}    // array path -> already has a bootstrap add
	seen := map[string]map[string]bool{} // array path -> element names emitted
	markSeen := func(arr, name string) {
		if name == "" {
			return
		}
		if seen[arr] == nil {
			seen[arr] = map[string]bool{}
		}
		seen[arr][name] = true
	}
	metaAdded := map[string]string{} // label or annotation path -> value added
	metaKey := func(path string) bool {
		return strings.HasPrefix(path, "/metadata/annotations/") || strings.HasPrefix(path, "/metadata/labels/")
	}
	out := make([]PatchOp, 0, len(patches))
	for _, p := range patches {
		if p.Op != "add" {
			// A remove or replace of a key ends what an earlier add set.
			if metaKey(p.Path) {
				delete(metaAdded, p.Path)
			}
			out = append(out, p)
			continue
		}
		if metaKey(p.Path) {
			if v, ok := p.Value.(string); ok {
				if prev, seen := metaAdded[p.Path]; seen {
					if prev == v {
						continue
					}
					// Two parts of one plan disagree on a key: the later
					// wins, as JSON Patch applies it; a bug to surface.
					metaConflict(p.Path, prev, v)
				}
				metaAdded[p.Path] = v
			}
		}
		// Metadata maps: a patcher bootstraps /metadata/labels or
		// /metadata/annotations with an empty map when the pod has none.
		// Several patchers take part in one admission (model volume, cache
		// set, election), and a second bootstrap would replace the map and
		// drop every key the first one set (a Deployment pod with no
		// annotations lost nvsnap.io/model-uri, OCI FSS 2026-10-02). Keep
		// the first bootstrap only.
		if isMetadataMap(p.Path) {
			if m, ok := p.Value.(map[string]string); ok && len(m) == 0 {
				if bootstrapped[p.Path] {
					continue
				}
				bootstrapped[p.Path] = true
			}
			out = append(out, p)
			continue
		}
		// Element-append form: /spec/volumes/- etc.
		if base := strings.TrimSuffix(p.Path, "/-"); base != p.Path && isMergeableArray(base) {
			name := patchElementKey(base, p.Value)
			if name != "" && seen[base][name] {
				continue // duplicate element (e.g. a second nvsnap-lib) — drop
			}
			markSeen(base, name)
			out = append(out, p)
			continue
		}
		// Whole-array bootstrap form: /spec/volumes with a slice value.
		if isMergeableArray(p.Path) {
			elems, ok := sliceElems(p.Value)
			if !ok {
				out = append(out, p) // not the bootstrap shape we manage
				continue
			}
			if !bootstrapped[p.Path] {
				bootstrapped[p.Path] = true
				kept := make([]any, 0, len(elems))
				for _, e := range elems {
					name := patchElementKey(p.Path, e)
					if name != "" && seen[p.Path][name] {
						continue
					}
					markSeen(p.Path, name)
					kept = append(kept, e)
				}
				out = append(out, PatchOp{Op: "add", Path: p.Path, Value: kept})
				continue
			}
			// Array already exists — append each fresh element instead of
			// replacing the array.
			for _, e := range elems {
				name := patchElementKey(p.Path, e)
				if name != "" && seen[p.Path][name] {
					continue
				}
				markSeen(p.Path, name)
				out = append(out, PatchOp{Op: "add", Path: p.Path + "/-", Value: e})
			}
			continue
		}
		out = append(out, p)
	}
	return out
}

// Mutator decides what to inject into a pod based on its
// nvsnap.io/restore-from annotation.
//
// Concurrency: safe; the underlying Backend must be safe for concurrent
// Stat/Mount calls (Local is, GPD-ROX in #99 will be).
type Mutator struct {
	// Backend is the L1/L3 storage backend (rootfs hostPath + peer
	// cascade). Required. Must satisfy checkpointstore.Backend (Store
	// + Mounter).
	Backend checkpointstore.Backend

	// L2Backend is the optional per-capture PVC backend (nvsnap#63).
	// When set, Mutate calls its Mount() first; on success the
	// pod gets a PVC volumeMount instead of the L1 hostPath +
	// nodeAffinity. On ErrNotFound (rox-<hash> not Bound yet, or no
	// L2 promote for this hash) the mutator falls through to the
	// L1 path.
	L2Backend checkpointstore.Backend

	// L2MountPath is where the rox-<hash> PVC mounts inside the
	// restored pod's main container. The restore reads from
	// $CHECKPOINT_PATH, which the mutator points at this directory.
	// Default "/nvsnap-checkpoint".
	L2MountPath string

	// CacheDir enables "cachedir" mode (the ember cache-reuse path) when
	// non-empty (e.g. "/opt/nvsnap"). On capture pods the webhook injects
	// the cache/model env vars + an emptyDir here; on restore pods whose
	// manifest.CaptureMethod=="cachedir" it mounts the rox read-only here
	// directly (no overlayfs) + the prewarm shim. MUST match the agent's
	// --pod-cache-dir. Empty = standard rootfs/criu paths only.
	CacheDir string

	// CacheEnvFile is the path to a mounted ConfigMap file holding the
	// cachedir env template (NAME=value lines, {root}/{cache}/{model}
	// placeholders). Read on CAPTURE inject only — lets ops add/remove
	// cache env vars without an agent rebuild. Empty or unreadable →
	// built-in default template (fail-safe). Restore never reads it; it
	// replays the env stamped into the manifest at capture. Wired from
	// the agent's --cachedir-env-file flag (a mounted ConfigMap).
	CacheEnvFile string

	// StorageProfile is the profile resolved for the L2 StorageClass
	// (nil when L2 is off or nothing matched). The cachedir restore takes
	// its page-cache prewarm policy from here: whether to add the
	// nvsnap-prewarm init container and how many readers it runs. A pod's
	// own NVSNAP_PREWARM=0/1 overrides the profile either way.
	StorageProfile *checkpointstore.StorageProfile

	// Elector, when set, turns on the one-downloader-per-hash election
	// for model workloads that carry no nvsnap.io/restore-from: the
	// webhook composes the hash, restores when a promoted capture exists,
	// otherwise elects a leader to capture and gates the followers'
	// scheduling until the promote binds. nil keeps the label-driven
	// capture and explicit-hash restore paths only. See election.go.
	Elector election.Elector
	// ArchScope establishes the GPU architecture an elected pod will run
	// on; the election needs it, and is off without it.
	ArchScope election.ArchScope

	// ModelVolume, when set, turns on the write-once model volume for
	// Helm-function pods (docs/design/helm-shared-model-volume.md):
	// the download lands in a per-identity shared volume, one writer,
	// readers wait for the completion marker. Takes precedence over the
	// gate-and-promote election above. Groups resolves identity for
	// group members that name no model (LWS workers); may be nil.
	// ModelWaitDeadline bounds a reader's wait before it downloads itself.
	ModelVolume *modelvolume.Provisioner
	// NodeModelCache, when set, seeds a cold pod's model download from
	// the node's local copy (docs/design/node-model-cache.md). Never
	// together with ModelVolume.
	NodeModelCache *NodeModelCache
	// CacheVolume shares compile caches between Helm pods on block storage
	// (KindCache provisioner); nil disables.
	CacheVolume       *modelvolume.Provisioner
	Groups            modelid.GroupResolver
	ModelWaitDeadline time.Duration
	// ModelHostRoot is the host directory where hostPath-mode readers get
	// their landing and the agent binds completed model volumes:
	// <root>/<identity key>.
	ModelHostRoot string
	// ViewMinter exposes a primary volume in the admitted pod's namespace:
	// the read-only view readers mount, and on storage shared while
	// written the read-write view the download Job writes through. nil
	// leaves readers pending for the agent to serve.
	ViewMinter ViewMinter

	// L2WaitImage is the nvsnap-l2-wait init-container image ref
	// (nvsnap#147). When non-empty, tryL2Mount prepends a
	// nvsnap-l2-wait init container that polls nvsnap-server's
	// /pvc-state endpoint until the L2 promote reaches a terminal
	// state. Without it the rox PVC reference would be in the pod
	// spec but kubelet would try to mount it before the agent's
	// snap+clone finished — racing the WaitForFirstConsumer
	// binder. Empty disables the inject (back-compat for clusters
	// where nvsnap-l2-wait isn't deployed yet); pods will Pending
	// until the rox PVC binds, which works on already-promoted
	// hashes but stalls on in-flight ones.
	L2WaitImage string

	// AgentPlacement is the agent DaemonSet's node placement; the download
	// Job runs within it.
	AgentPlacement AgentPlacement

	// DynamoNamespace is the fixed Dynamo namespace the webhook gives
	// every Dynamo component whose etcd and NATS are its instance's own
	// (dynamo.go). Empty leaves the operator's.
	DynamoNamespace string
	// DynamoLeaseTTL, in seconds, is the etcd lease TTL (ETCD_LEASE_TTL)
	// those components get unless they set one; 0 leaves Dynamo's default.
	DynamoLeaseTTL int
	// KeepsDynamoNamespace reports a Dynamo component that keeps its own
	// Dynamo namespace and prefix (dynamoNamespacePatches):
	// with the agent's identity restore on, every component that registers
	// in an etcd it names, worker and frontend alike, so a worker restored
	// as itself and the frontend that routes to it never resolve
	// differently. Nil: none does.
	KeepsDynamoNamespace func(pod *corev1.Pod) bool
	// KeepsDynamoIdentity reports, among the components that keep their
	// Dynamo namespace, a worker the agent's identity restore captures
	// alone with its registry identity: it keeps its own lease TTL too.
	// Every other one gets DynamoLeaseTTL, so a capture that freezes it
	// does not let its lease expire. Nil: none does.
	KeepsDynamoIdentity func(pod *corev1.Pod) bool
	// CaptureLivenessBudget, in seconds, is the silence the liveness
	// probes of a pod a capture may freeze are widened to tolerate, so the
	// freeze does not get the pod restarted (liveness.go); 0 leaves probes
	// as they are.
	CaptureLivenessBudget int
	// CaptureCandidate reports whether a pod without GPUs may be frozen by
	// a capture: a companion of an instance opted into capture. A GPU pod
	// is a candidate whenever it is set. Nil (captures do not freeze
	// processes: the capture method is not CRIU) widens no probe.
	CaptureCandidate func(ctx context.Context, pod *corev1.Pod) bool
	// CaptureHold keeps a pod a capture may freeze out of service until
	// the agent settles its capture (capture_hold.go). It needs the
	// agent of the pod's node to release the pod.
	CaptureHold bool
	// CaptureHoldAdmits reports whether pod may be held for its capture:
	// not a pod of a StatefulSet that creates its pods in order. Nil
	// admits.
	CaptureHoldAdmits func(ctx context.Context, pod *corev1.Pod) (bool, string)

	// CRIUCompanionAdmits reports whether a pod without GPUs may be admitted
	// as a companion of group g's restore: not while a GPU rank of its
	// namespace already runs (one g lists as leaving does not). Nil admits.
	CRIUCompanionAdmits func(ctx context.Context, pod *corev1.Pod, g CRIUGroup) (bool, string)
	// CRIUCompanionSlot claims for pod one of slots, the slots of identical
	// companions of group g, that no other placeholder of its instance
	// holds; two pods admitted together never get the same one. Nil
	// leaves identical companions to start cold.
	CRIUCompanionSlot func(ctx context.Context, pod *corev1.Pod, g CRIUGroup, slots []int) (int, error)

	// NvSnapServerURL is the in-cluster URL the nvsnap-l2-wait init
	// container POSTs to. Typically
	// http://nvsnap-server.<ns>.svc.cluster.local:8080. Empty
	// disables the L2 wait inject (paired with empty L2WaitImage).
	NvSnapServerURL string

	// L2WaitTimeout caps the nvsnap-l2-wait deadline. Empty defaults
	// to the binary's own 15 min default. Operators bump this for
	// very large checkpoints (~200 GiB+ on the slow default
	// snapshot class — not the hdml-images one).
	L2WaitTimeout string

	// HostBundleRoot is the on-host directory where the nvsnap-agent
	// DaemonSet stages the restore bundle. Function pods mount
	// {root}/nvsnap + {root}/nvsnap-lib via hostPath. Empty → default
	// "/var/lib/nvsnap/bundle" (DefaultHostBundleRoot in
	// bundle_mount.go).
	//
	// Changing this path requires coordinated edits in:
	//   - the agent DaemonSet's host-bundle hostPath volume
	//   - the DaemonSet's nvsnap-bundle-stage initContainer env vars
	//   - this field
	// Operators don't get a Helm knob, by design: a single
	// config value can't safely span all three.
	HostBundleRoot string
	// BundleID is the node bundle version the agent staged
	// (<root>/current-bundle); pods mount <root>/versions/<BundleID>.
	// Empty mounts the legacy <root>/nvsnap.
	BundleID string

	// GPUShareHostRoot is the node directory holding per-pod gpushare chunk
	// stores (gpushare.go). Empty = DefaultGPUShareHostRoot.
	GPUShareHostRoot string

	// Composer translates a pod spec to a checkpointstore.HashInput when
	// the annotation value is "auto". Required for "auto" handling; if
	// nil and the annotation is "auto", Mutate fails open (returns nil,
	// nil) so a misconfigured webhook doesn't break admission.
	Composer *rootfsonly.HashInputComposer

	// MainContainer is the index of the container the cache is injected
	// into. Most nvsnap workloads are single-container (0).
	MainContainer int

	// CheckpointHostRoot is the node directory holding CRIU checkpoints;
	// a CRIU restore pod mounts it at /checkpoints.
	CheckpointHostRoot string
	// CRIURestoreBlocked reports a checkpoint that failed to restore; its
	// pods start fresh instead. Nil: none is blocked.
	CRIURestoreBlocked func(ctx context.Context, checkpointID string) bool
	// GPUShareByDefault puts every GPU pod under the gpushare library
	// unless it is annotated nvsnap.io/gpushare: "false" (CRIU clusters).
	GPUShareByDefault bool
	// NIXLPause honors NIXLPauseAnnotation (the cluster's switch, chart
	// webhook.nixlPause.enabled, off by default): an opted-in gpushare pod
	// gets the env nixl-pause needs. Off, the annotation is ignored.
	NIXLPause bool
	// CRIUCapture is set when the cluster captures with CRIU (agent
	// captureMethod criu): a restore brings the whole process back, so the
	// cachedir capture and its compile-cache set do not run, and GPU pods
	// carry the identity an instance capture keys on (criu_identity.go).
	CRIUCapture bool
	// Kube reads what admission needs beyond the pod: the replicas of the
	// StatefulSet that owns it. Nil: such a pod counts as a group of one.
	Kube kubernetes.Interface
	// AdmissionContext lets the agent share a single namespace read
	// among the decisions for this pod. It runs once per Mutate call.
	AdmissionContext func(context.Context, string) context.Context
	// CRIUGroups returns the complete group capture recorded under a
	// configuration key (criu_group.go). Nil: multi-pod instances are not
	// restored with CRIU.
	// processConfig is the pod's (ProcessConfig): a configuration with an
	// identity pool restores only from a slot of the same one.
	CRIUGroups func(ctx context.Context, namespace, cacheURI, processConfig string) (CRIUGroup, bool)
	// CRIUFallback returns why a configuration CRIU cannot serve falls
	// back to the caches, and the cachedir capture of the pod's rank
	// (criu_fallback.go). Nil: none does.
	CRIUFallback func(ctx context.Context, namespace, cacheURI string, ordinal int, processConfig string) (CRIUFallback, bool)
	// CachedirSeed returns the complete cold namespace capture of rank
	// ordinal of configuration cacheURI in namespace's scope, with the
	// bytes and the source it recorded, for a GPU pod namespace capture
	// admitted cold although its function version has a record
	// (FallbackNSCold, nscold.go); a zero seed for none yet. ok is false
	// when the scope cannot be read: the pod is then admitted as it would
	// be without this. Nil: such pods get no cachedir.
	CachedirSeed func(ctx context.Context, namespace, cacheURI string, ordinal int) (seed CachedirSeed, ok bool)
	// CRIUScope returns the tenant scope of a namespace, the value a CRIU
	// capture records under checkpointstore.CRIUScopeMetaKey. Nil: the
	// scope is the namespace itself.
	CRIUScope func(ctx context.Context, namespace string) (string, error)
	// RestoreScope reads the destination namespace's live identity for
	// rootfs and cachedir admission. Without it a pod starts cold.
	RestoreScope func(ctx context.Context, namespace string) (checkpointstore.FilesystemScope, error)

	// CRIUGroupAdmits reports whether pod's instance of several ranks can
	// restore as a group, and why not: a group restore needs every rank to
	// arrive as a placeholder together (a pod g lists as leaving is not
	// running). Not asked for a single pod. nil admits.
	CRIUGroupAdmits func(ctx context.Context, pod *corev1.Pod, g CRIUGroup) (bool, string)
	// NamespaceCapture, when set (agent.namespaceCapture), admits the pods
	// of function namespaces for namespace capture v2 (ns_capture.go): the
	// v1 capture hold and group restore do not act on them. Nil: v1 only.
	NamespaceCapture *NamespaceCaptureAdmission
	// DebugEnv sets debug variables on the GPU containers of matching
	// pods (debug_env.go).
	DebugEnv []DebugEnv

	// EnsureLocal makes the capture's bytes available to the local
	// Backend BEFORE Backend.Mount is called. Without this, a webhook
	// call that lands on a node which doesn't have the capture cached
	// locally will fail Mount and the pod cold-starts. The agent wires
	// its own *agent.Agent.EnsureCaptureLocal here; on lookup miss it
	// peer-fetches from any node in Manifest.CapturedOnNodes before
	// returning. Nil is allowed — the Mutator skips the call and the
	// admission either succeeds (local hit) or fails open (Mount error).
	EnsureLocal func(ctx context.Context, hash string) error

	// Log is the structured logger; nil disables logging.
	Log logrus.FieldLogger

	// OverlayPreparer hands the webhook a per-restore-pod writable
	// OverlayFS union layered on top of any captured volume — both
	// rootfs-extract subpaths (nvsnap#194) AND hostPath/emptyDir
	// user-data volumes (nvsnap#88). Without it, those injections still
	// work but the resulting bind-mount is read-only — workloads that
	// write into the captured tree crash with EROFS. When set, the
	// webhook calls PrepareOverlay synchronously during admission, then
	// substitutes the merged overlay path into the patched volume so
	// kubelet's eventual bind picks up the union. Defined as an
	// interface (rather than *agent.OverlayManager) to keep the webhook
	// package free of an agent import.
	OverlayPreparer OverlayPreparer

	// RestorePrepStrategy chooses how restore-side OverlayFS mounts
	// are prepared (nvsnap#202).
	//
	//   "inline" (default): webhook calls PrepareOverlay
	//     synchronously during admission. Simple but blows the K8s
	//     mutating-webhook timeout budget for workloads with many
	//     extract paths (DeepSeek-V4-Flash produced 355 mounts ~70 s).
	//   "init-container": webhook emits a nvsnap-mount-prep init
	//     container into the restored pod plus hostPath volumes
	//     pointing at the deterministic merged paths. The init
	//     container POSTs the prep request to the agent's
	//     /v1/restore/prep, polls until ready, then exits. Mount
	//     work happens in pod lifecycle (minutes-long budget) instead
	//     of admission (seconds-long budget). Failure modes surface
	//     in kubectl describe pod, not silently.
	//
	// Wired through Helm: nvsnap.webhook.restorePrepStrategy.
	RestorePrepStrategy string

	// MountPrepInitImage is the image ref for the nvsnap-mount-prep
	// init container the init-container strategy injects. Required
	// when RestorePrepStrategy is "init-container"; ignored
	// otherwise. Typically matches the nvsnap-agent version so the
	// init binary and agent API are in lockstep.
	MountPrepInitImage string

	// SignMountPrep returns the credential for one admitted prep job.
	// Absent when agent authentication is off.
	SignMountPrep func(*corev1.Pod, string, string, string, []checkpointstore.VolumeMeta) (string, error)

	// AgentHostPort is the agent's HTTP listen port (default 8081).
	// The nvsnap-mount-prep init container reads it from NVSNAP_AGENT_URL
	// = http://<host-ip>:<AgentHostPort>; host-ip is plumbed via
	// downward API in the patched pod spec.
	AgentHostPort int

	// AgentBaseURL overrides how the injected init container addresses the
	// agent (GH #490). Empty keeps the hostPort form,
	// http://$(NVSNAP_HOST_IP):<AgentHostPort>, which requires the API to be
	// bound to every node's IP. Under pod networking the chart sets this to
	// the internalTrafficPolicy:Local Service instead, which reaches the
	// agent on the caller's own node without any node-wide listener.
	AgentBaseURL string
}

// OverlayPreparer is implemented by *agent.Agent via PrepareOverlay.
// The webhook calls it during pod admission for each captured volume
// (rootfs-extract subpath OR hostPath/emptyDir user-data volume); the
// returned path is the merged OverlayFS mountpoint to bind into the
// pod, in place of the lower captured tree.
//
// targetNode is the node where the captured tree lives and where the
// restored pod will be scheduled (via nodeAffinity). When the
// admitting agent is on a different node, the implementation routes
// the prepare call via peer HTTP to the target node's agent so the
// overlay is mounted where kubelet will actually bind it. Empty
// targetNode = local prep on the admitting agent (single-node test
// path).
type OverlayPreparer interface {
	PrepareOverlay(podUID, captureHash string, vol checkpointstore.VolumeMeta, targetNode string) (string, error)

	// MountpointFor returns the merged-overlay hostPath path WITHOUT
	// doing any mount work. Used by the init-container strategy
	// (nvsnap#202) so the webhook can emit pod-spec hostPath
	// volumes referencing paths the nvsnap-mount-prep init container
	// will later make ready. Pure function of (overlayRoot, podUID,
	// vol.MountPath) — never returns an error for valid inputs in
	// the production *agent.Agent implementation.
	MountpointFor(podUID string, vol checkpointstore.VolumeMeta) (string, error)
}

// admissionIdentityPatches are the patches that make a pod's admission
// identity: what its processes, and a container that starts cold in a
// restored pod (a native sidecar, which CRIU does not restore), read from
// its spec and metadata. They are the configuration the pod was admitted
// with (nvsnap.io/admitted-config, which a workload reads through the
// downward API; nvsnap.io/process-config), the debug environment, the
// fixed and the shared Dynamo namespace, and GODEBUG multipathtcp=0. Every
// path of Mutate that admits a pod, cold or as a restore placeholder (v1
// single, v1 group, namespace capture v2), takes them from here, so a
// placeholder's identity is the captured pod's by construction.
func (m *Mutator) admissionIdentityPatches(ctx context.Context, pod *corev1.Pod) []PatchOp {
	var out []PatchOp
	out = append(out, m.admittedConfigPatches(pod)...)
	out = append(out, m.processConfigPatches(pod)...)
	out = append(out, m.debugEnvPatches(pod)...)
	out = append(out, m.dynamoNamespacePatches(ctx, pod)...)
	out = append(out, m.sharedNamespacePatches(ctx, pod)...)
	out = append(out, m.mptcpPatches(ctx, pod)...)
	return out
}

// Mutate returns the patch ops to apply to pod, or nil patches when the
// pod should be admitted unchanged.
//
// Fail-open philosophy: any internal error returns (nil, err) — the HTTP
// layer logs and admits the pod unchanged. The customer's pod must
// always be admittable; the webhook is an *optimization*, never a gate.
//
// Every path that admits the pod builds on its cold admission, computed
// once (admission_plan.go). Returns nil patches (no error) when the pod
// opts out (nvsnap.io/inject=false), mounts a volume it does not declare,
// or its cold admission is empty.
//
// A patch that would make the pod invalid (patchedPodProblems: two
// volumes of one name, two mounts at one path in a container) is an
// error: the pod is admitted unchanged rather than refused by the API
// server.
func (m *Mutator) Mutate(ctx context.Context, pod *corev1.Pod) ([]PatchOp, error) {
	if pod == nil {
		return nil, nil
	}
	if m.AdmissionContext != nil {
		ctx = m.AdmissionContext(ctx, pod.Namespace)
	}
	admitted := pod.DeepCopy()
	patches, err := m.mutate(ctx, pod)
	if err != nil || len(patches) == 0 {
		return patches, err
	}
	if err := patchedPodProblems(admitted, patches); err != nil {
		reason := metrics.PatchDroppedInvalidPod
		if errors.Is(err, errPatchUnappliable) {
			reason = metrics.PatchDroppedUnappliable
		}
		metrics.CountDroppedPatch(reason)
		return nil, fmt.Errorf("webhook: the patch would make pod %s/%s invalid; not patching it: %w", pod.Namespace, pod.Name, err)
	}
	return patches, nil
}

// mutate is Mutate without the check of the patched pod.
func (m *Mutator) mutate(ctx context.Context, pod *corev1.Pod) ([]PatchOp, error) {
	if pod == nil {
		return nil, nil
	}
	if m.Backend == nil {
		return nil, errors.New("webhook: Mutator.Backend is nil")
	}
	// One shared-Dynamo-namespace decision for the whole admission
	// (dynamo_shared_namespace.go).
	ctx = withSharedNamespaceDecision(ctx, pod)
	if pod.Labels[InjectLabel] == InjectDisabled {
		m.logger().WithField("pod", pod.Namespace+"/"+pod.Name).
			Info("nvsnap.io/inject=false; admitting pod unchanged")
		return nil, nil
	}
	// No placement for a pod that mounts a volume it does not declare
	// (tools_mount.go): only a volume the webhook adds could make that
	// mount valid. Unchanged, the API refuses it.
	if why := undeclaredMount(pod); why != "" {
		m.logger().WithField("pod", pod.Namespace+"/"+pod.Name).WithField("reason", why).
			Warn("the pod mounts a volume it does not declare; admitting it unchanged")
		return nil, nil
	}

	ctx, span := tracing.Tracer().Start(ctx, "webhook.mutate")
	defer span.End()
	if pod.Namespace != "" {
		span.SetAttributes(attribute.String("nvsnap.pod", pod.Namespace+"/"+pod.Name))
	}

	// Namespace capture v2 decides a pod without restore-from first: it may
	// be its slot's restore placeholder.
	var nsa nsAdmission
	if raw := pod.Annotations[RestoreFromAnnotation]; raw == "" {
		nsa = m.nsCaptureAdmission(ctx, pod)
	}

	// The pod's cold admission, computed once (admission_plan.go). Every
	// path below builds on it: a cold one takes every part, a restore
	// placeholder every part but those placeholderReplaces lists, ahead of
	// its own patches.
	plan := &admissionPlan{}
	// A configuration CRIU cannot serve falls back to the caches; one that
	// does not start under the gpushare library goes without it. Decided
	// once, by the first part that asks.
	var (
		fallback        CRIUFallback
		isFallback      bool
		fallbackDecided bool
		gpushareDecided bool
		gpushareOps     []PatchOp
		gpushareBundled bool
	)
	decideFallback := func() {
		if fallbackDecided {
			return
		}
		fallbackDecided = true
		fallback, isFallback = m.criuFallback(ctx, pod, nsa)
		if isFallback {
			ctx = withCRIUFallback(ctx, fallback)
			m.logger().WithFields(logrus.Fields{"pod": election.PodIdentity(pod), "reason": fallback.Reason, "capture": fallback.Capture}).
				Info("CRIU fallback: the configuration falls back to the cachedir")
			metrics.CountAdmission(metrics.AdmitFallback, fallback.Reason)
		}
	}
	// gpushare placement is independent of every other decision below and
	// rides along with whichever patches they return. Whether the pod
	// already runs from the node's nvsnap bundle (the gpushare library):
	// only then may the model cache add the helper, which comes from the
	// same bundle.
	decideGPUShare := func() {
		if gpushareDecided {
			return
		}
		gpushareDecided = true
		decideFallback()
		if !isFallback || (fallback.Reason != FallbackGPUShareFailed && fallback.Reason != FallbackDriver) {
			gpushareOps = m.gpusharePatches(ctx, pod)
			_, helperBundle := m.bundleHelperVolume(pod)
			gpushareBundled = len(gpushareOps) > 0 || podHasVolume(pod, gpushareLibVolume) || helperBundle
		}
	}
	plan.build[partIdentity] = func() []PatchOp { return m.admissionIdentityPatches(ctx, pod) }
	plan.build[partGPUShare] = func() []PatchOp { decideGPUShare(); return gpushareOps }
	plan.build[partCaptureHold] = func() []PatchOp {
		decideGPUShare()
		if nsa.owned || (isFallback && (fallback.Reason == FallbackGPUShareFailed || fallback.Reason == FallbackDriver)) {
			return nil
		}
		return m.captureHoldPatches(ctx, pod, len(gpushareOps) > 0)
	}
	plan.build[partNamespace] = func() []PatchOp { return nsa.patches }
	plan.build[partLivenessBudget] = func() []PatchOp { return m.livenessBudgetPatches(ctx, pod) }
	plan.build[partCompanionTools] = func() []PatchOp { return m.companionToolsPatches(ctx, pod) }
	plan.build[partCRIUIdentity] = func() []PatchOp { return m.criuIdentityPatches(ctx, pod) }
	plan.build[partModelCache] = func() []PatchOp { decideGPUShare(); return m.nodeModelCachePatches(ctx, pod, gpushareBundled) }
	plan.build[partCacheDir] = func() []PatchOp {
		decideFallback()
		if isFallback {
			return m.fallbackCacheDirPatches(pod, fallback)
		}
		return m.cacheDirCapturePatches(ctx, pod)
	}

	// Namespace capture v2: a member admitted as its slot's restore
	// placeholder.
	if nsa.placeholder != nil {
		return mergePatchPlan(append(plan.placeholder(), nsa.placeholder...)), nil
	}
	// Every other path reads the fallback decision from ctx.
	decideFallback()

	raw, ok := pod.Annotations[RestoreFromAnnotation]
	if !ok || raw == "" {
		// A rank of an instance whose group capture exists becomes its
		// restore placeholder; that carries the model volume too.
		var gp []PatchOp
		if !nsa.owned {
			gp = m.criuGroupRestorePatches(ctx, pod)
		}
		if gp != nil {
			return mergePatchPlan(append(plan.placeholder(), gp...)), nil
		}
		// One downloader per hash for chart-shaped workloads. Handles the
		// pod fully (restore, leader or follower) or declines with nil so
		// the label-driven capture inject below keeps its behaviour. An
		// error is logged and admits the pod cold: the election is an
		// optimisation, never a gate.
		if vp, err := m.modelVolumePatches(ctx, pod); err != nil {
			m.logger().WithError(err).WithField("pod", election.PodIdentity(pod)).
				Warn("model volume decision failed; admitting the pod cold")
		} else if vp != nil {
			return mergePatchPlan(append(plan.except(sourceReplaces), vp...)), nil
		}
		if ep, err := m.electionPatches(ctx, pod); err != nil {
			m.logger().WithError(err).WithField("pod", election.PodIdentity(pod)).
				Warn("election failed; admitting the pod cold")
		} else if ep != nil {
			return mergePatchPlan(append(plan.except(sourceReplaces), ep...)), nil
		}
		// No restore-from: a cold pod, with every part, its model download
		// seeding from the node's copy (node_model_cache.go) and, in
		// cachedir mode, the cache env and emptyDir the agent captures.
		patches := plan.cold()
		if len(patches) == 0 {
			return nil, nil
		}
		m.logger().WithField("pod", pod.Namespace+"/"+pod.Name).
			WithField("patches", len(patches)).
			Info("inject only")
		return mergePatchPlan(patches), nil
	}

	// coldStart admits a stamped pod that restores nothing: it keeps the
	// placement every cold pod gets, its model download seeding from the
	// node's copy among it.
	coldStart := func() ([]PatchOp, error) {
		patches := plan.except(coldStartReplaces)
		if len(patches) == 0 {
			return nil, nil
		}
		return mergePatchPlan(patches), nil
	}
	// injectPatches are the parts a rootfs or cachedir restore keeps.
	injectPatches := plan.except(sourceReplaces)

	span.SetAttributes(attribute.Bool("nvsnap.restore", true))
	resolveCtx, resolveSpan := tracing.Tracer().Start(ctx, "webhook.resolve_hash")
	hash, err := m.resolveHash(resolveCtx, pod, raw)
	if err != nil {
		resolveSpan.RecordError(err)
		resolveSpan.End()
		return nil, fmt.Errorf("resolve hash: %w", err)
	}
	resolveSpan.End()
	if hash == "" {
		// Nothing to resolve the stamp with (auto without a composer).
		return coldStart()
	}
	span.SetAttributes(attribute.String("nvsnap.hash", hash))

	// A CRIU capture: the pod becomes the placeholder the agent restores
	// the captured process into.
	plog := m.logger().WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "hash": checkpointstore.ShortHash(hash)})
	if id, cman := m.criuRestoreFor(ctx, pod, hash, plog); id != "" {
		cp, err := m.criuRestorePatches(pod, id, cman)
		if err != nil {
			plog.WithError(err).Warn("CRIU restore: cannot prepare the pod; cold start")
			return coldStart()
		}
		// The restored process keeps the mounts it was dumped with, so the
		// placeholder gets the model landing the captured pod had, as a
		// group rank's does (criuGroupRestorePatches); without it CRIU
		// cannot recreate the landing's mount and the restore fails. The
		// model gone: start cold rather than fail the restore.
		vp, err := m.placeholderModelPatches(ctx, pod)
		if err != nil {
			plog.WithError(err).Warn("CRIU restore: the captured pod's model landing is not available; cold start")
			return coldStart()
		}
		plog.WithField("checkpoint", id).Info("CRIU restore: pod admitted as the restore placeholder")
		cp = append(cp, m.placeholderModelCachePatches(ctx, pod, cp)...)
		return mergePatchPlan(withPIDReserve(pod, append(append(plan.placeholder(), cp...), vp...))), nil
	}

	// Resolve the manifest so the L2 dispatch can branch on the capture
	// TYPE, not merely on "does a rox PVC exist". A rootfs capture
	// promoted to an L2 PVC is a filesystem tree, NOT a CRIU dump —
	// routing it through the CRIU branch would hang the restore waiting
	// for inventory.img. See docs/ARCHITECTURE.md §2.
	//
	// ErrNotFound is tolerated here, NOT fatal: a CRIU capture lives only
	// on the L2 PVC, so the L1/ConfigMap Backend may legitimately not have
	// a manifest. In that case we can't read the type — preserve the
	// historical behavior (treat as CRIU) and only cold-admit after the L2
	// path also misses.
	manifest, statErr := m.Backend.Stat(ctx, hash)
	if statErr != nil && !errors.Is(statErr, checkpointstore.ErrNotFound) {
		return nil, fmt.Errorf("backend stat: %w", statErr)
	}
	haveManifest := statErr == nil
	// A CRIU capture that criuRestoreFor did not restore (it failed to
	// restore before, belongs to another scope, or the pod opted out)
	// leaves a cold start. Its record holds no volumes to mount, only the
	// capture node: the paths below would pin the pod there with a
	// required node affinity and nothing else, and a pod pinned to a busy
	// node never schedules (the platform kills it as "no capacity").
	if haveManifest && criuCheckpointID(manifest) != "" {
		plog.Info("CRIU capture not restored; cold start")
		return coldStart()
	}
	// The restore-from value is the pod author's to write, so the capture
	// it names must belong to the pod's tenant before any of its trees is
	// mounted, on the L2 and the L1 path alike.
	if haveManifest {
		if why := m.restoreScopeMismatch(ctx, pod, manifest); why != "" {
			plog.WithField("reason", why).Warn("restore refused: " + why + "; cold start")
			return coldStart()
		}
	}
	// Dispatch on the AUTHORITATIVE capture method stamped at capture
	// time (v0.0.56). Fall back to the shape heuristic only for
	// pre-v0.0.56 manifests with no CaptureMethod set.
	rootfs := haveManifest && (manifest.CaptureMethod == "rootfs" ||
		(manifest.CaptureMethod == "" && manifestIsRootfs(manifest)))
	// cachedir: the rox is a single cache+model tree; mount it RO at
	// m.CacheDir directly (no overlay) + prewarm shim (ember path).
	cachedir := haveManifest && manifest.CaptureMethod == "cachedir"

	// L2 per-capture rox PVC fast path — the fan-out hero. The rox PVC is
	// ReadOnlyMany so the SAME PVC mounts into N restore pods across N
	// nodes, with NO node pin and no per-node copy. Two capture types,
	// two restore mechanisms off the same PVC:
	//   - CRIU dump: restored by the agent into a placeholder pod from the
	//     node-local checkpoint dir; no L2 inject (see default branch).
	//   - rootfs: the engine WRITES into its warmed cache/model dirs, so
	//     wrap the rox in a per-pod OverlayFS (rox RO lower + emptyDir
	//     upper) — fan-out AND writable. See rootfs_l2_overlay.go.
	// Either falls through to the L1 host-overlay path (buildPatches,
	// pinned to the capture node) on ErrNotFound (rox not Bound).
	if m.L2Backend != nil {
		var patches []PatchOp
		var l2err error
		path := "l2-pvc-criu"
		switch {
		case cachedir:
			path = "l2-pvc-cachedir"
			patches, l2err = m.tryL2CacheDir(ctx, pod, hash, manifest)
		case rootfs:
			path = "l2-pvc-rootfs-overlay"
			patches, l2err = m.tryL2RootfsOverlay(ctx, pod, hash, manifest)
		default:
			// CRIU dump: there is no in-pod consumer for the rox PVC any
			// more (the go-criu restore-entrypoint is retired). criu-v2
			// images restore through the agent and the placeholder pod
			// (L1 below), so skip the L2 inject for this capture type.
			path = "l2-pvc-criu-skipped"
			m.logger().WithField("hash", checkpointstore.ShortHash(hash)).
				Debug("CRIU capture: L2 rox PVC not injected; agent restores criu-v2 via placeholder")
		}
		if errors.Is(l2err, errCachedirNotDecorated) {
			// Refused, not unavailable: no other restore of the capture,
			// the L1 mount at the cachedir included.
			m.logger().WithError(l2err).WithFields(logrus.Fields{"hash": checkpointstore.ShortHash(hash), "pod": pod.Namespace + "/" + pod.Name}).
				Info("cachedir restore refused; cold start")
			return coldStart()
		}
		if l2err == nil && patches != nil {
			patches = mergePatchPlan(append(injectPatches, patches...))
			m.logger().WithFields(logrus.Fields{
				"hash":    checkpointstore.ShortHash(hash),
				"pod":     pod.Namespace + "/" + pod.Name,
				"patches": len(patches),
				"path":    path,
			}).Info("L2 PVC mount injected")
			return patches, nil
		}
		// ErrNotFound (rox not Bound) → fall through to L1 below. Other
		// errors logged.
		if l2err != nil && !errors.Is(l2err, checkpointstore.ErrNotFound) {
			m.logger().WithError(l2err).WithField("hash", checkpointstore.ShortHash(hash)).
				Debug("L2 mount failed; falling back to L1 hostPath path")
		}
	}

	// L1 path needs the manifest. If L1 doesn't have it (CRIU-only-on-L2
	// that also missed the L2 branch, or a truly absent capture), cold-start.
	if !haveManifest {
		// Nothing to restore yet, but the pod is still what the first
		// capture will be taken from: keep the placement every cold pod
		// gets (the gpushare library and store, the tools, the admitted
		// configuration). Dropped, the platform's restore-from stamp on
		// a first deployment admits the pod bare and no capture can ever
		// be taken from it.
		m.logger().WithField("hash", checkpointstore.ShortHash(hash)).
			Info("no capture for hash; cold start")
		return coldStart()
	}

	// Note: we do NOT peer-fetch the capture bytes here. The webhook
	// answers AdmissionReview within a 5s timeout, far too short to
	// move a 100GB+ rootfs across nodes. Instead the Mutator emits a
	// nodeAffinity patch (below, via nodeAffinityPatches) pinning the
	// scheduled pod to a node in Manifest.CapturedOnNodes — where the
	// bytes already live. Kubelet on that node resolves the injected
	// hostPath volumeMounts against its own local /var/lib/nvsnap/cache.
	// EnsureLocal remains a hook on Mutator for "any GPU node" flows
	// where the scheduler may pick a node without the data and an
	// async init container needs to pull it before main starts — that
	// path is not exercised by today's CapturedOnNodes-pinned demo.
	if m.EnsureLocal != nil {
		if errEL := m.EnsureLocal(ctx, hash); errEL != nil {
			return nil, fmt.Errorf("ensure-local cascade: %w", errEL)
		}
	}

	if m.MainContainer < 0 || m.MainContainer >= len(pod.Spec.Containers) {
		return nil, fmt.Errorf("MainContainer index %d out of range (have %d containers)",
			m.MainContainer, len(pod.Spec.Containers))
	}

	patches, err := m.buildPatches(ctx, pod, hash, manifest)
	if errors.Is(err, ErrRestoreScope) {
		plog.WithError(err).Warn("restore mount refused; cold start")
		return coldStart()
	}
	if err != nil {
		return nil, err
	}
	// Prepend any inject patches so they're applied first by the
	// API server (in-order JSON Patch application). Restore mount
	// patches reference indices that the inject may also touch
	// (initContainers list, env list); doing inject-then-restore keeps
	// path math straightforward.
	patches = mergePatchPlan(append(injectPatches, patches...))
	if len(patches) > 0 {
		m.logger().WithFields(logrus.Fields{
			"hash":           checkpointstore.ShortHash(hash),
			"pod":            pod.Namespace + "/" + pod.Name,
			"patches":        len(patches),
			"inject_patches": len(injectPatches),
		}).Info("rootfs-only mutation applied")
	}
	return patches, nil
}

// resolveHash maps the annotation value to a full hash:
//   - "auto" → compose HashInput from pod, hash it
//   - "<full-or-short>" → canonicalize to the full sha256 via Backend.Stat
//     so all downstream callers (nvsnap-mount-prep, overlay paths, agent
//     /v1/captures endpoints, peer cascade) see the same form.
//     Concretely: the on-disk capture cache uses the full 64-char hash
//     (internal/checkpointstore/local.go), but the CM NAME uses the
//     short 32-char hash (DNS-1123 length limit). If we pass a short
//     hash to the init container, it builds <cache_dir>/<short>/...
//     which never exists — and the customer's restore fails with
//     "lowerDir ...: no such file or directory" (observed 2026-06-08
//     on whisper rootfs restore). Stat returns the canonical Manifest
//     whose Hash field is always the full form, regardless of input.
func (m *Mutator) resolveHash(ctx context.Context, pod *corev1.Pod, raw string) (string, error) {
	var seed string
	switch raw {
	case "auto":
		if m.Composer == nil {
			m.logger().Warn("annotation is 'auto' but Composer is nil; failing open")
			return "", nil
		}
		seed = checkpointstore.ComputeHash(m.Composer.Compose(pod, m.MainContainer))
	default:
		seed = raw
	}
	// Try to canonicalize to the full sha256 via Backend.Stat. On
	// success the caller gets manifest.Hash (always full) and passes it
	// downstream — nvsnap-mount-prep then finds the cache at
	// <cache_dir>/<full_hash>/... instead of <short>/... which doesn't
	// exist (observed 2026-06-08 on whisper rootfs restore).
	//
	// On ErrNotFound we return `seed` unchanged so the cold-start path
	// downstream still gets to inject the restore-bundle (nvsnap-tools +
	// nvsnap-lib hostPath, command rewrite, securityContext). Those
	// patches must apply regardless of capture presence — the pod waits
	// for the cascade to populate the cache. The next Stat call at the
	// rootfs-mount branch will then re-confirm ErrNotFound and admit
	// the pod unchanged for the rootfs path while restore-bundle
	// patches still fire.
	if manifest, err := m.Backend.Stat(ctx, seed); err == nil {
		return manifest.Hash, nil
	} else if !errors.Is(err, checkpointstore.ErrNotFound) {
		return "", err
	}
	return seed, nil
}

// buildPatches constructs the JSON Patch ops to transparently restore a
// captured workload into a customer pod, with two streams of inputs:
//
//  1. manifest.Volumes  — captured user-data volumes (hostPath / emptyDir).
//     The customer already has these volumes declared; we mount the
//     captured copy at the same MountPath, shadowing whatever was there.
//
//  2. manifest.RootfsExtractPaths — engine cache subpaths discovered
//     inside the rootfs upperdir at capture time (HF cache, Triton
//     cache, NIM workspace, etc.). Customer's pod yaml does NOT declare
//     these; the webhook adds the volume + readOnly mount itself,
//     shadowing the rootfs view of the path so the engine reads our
//     cached version.
//
// Whole-rootfs entries (Type="rootfs") are skipped — rootfs upperdir
// injection requires init-container tar-x + entrypoint wrapping; the
// catalog-driven RootfsExtractPaths flow covers the cacheable subset
// without modifying the customer's container.
//
// Customer-mount conflict policy: if the customer's main container
// already has a volumeMount at our target MountPath, skip our injection
// for that path. Customer intent always wins. The capture is then a
// no-op for that path, which is safe (cold-start fallback).
//
// Path-existence handling: K8s API server tolerates `add` to a missing
// array path by creating it. To keep behavior deterministic across
// admission engines, we still bootstrap empty slices when missing.
func (m *Mutator) buildPatches(
	ctx context.Context, pod *corev1.Pod, hash string, manifest checkpointstore.Manifest,
) ([]PatchOp, error) {
	var patches []PatchOp

	if m.MainContainer >= len(pod.Spec.Containers) {
		return nil, fmt.Errorf("MainContainer index %d out of range", m.MainContainer)
	}
	main := pod.Spec.Containers[m.MainContainer]

	// Build the set of MountPaths the customer's main container already
	// uses. Our injections must NOT collide — customer intent wins.
	customerMountPaths := make(map[string]struct{}, len(main.VolumeMounts))
	for _, vm := range main.VolumeMounts {
		customerMountPaths[vm.MountPath] = struct{}{}
	}

	// Bootstrap missing slices so subsequent `add /-` ops are unambiguous.
	if pod.Spec.Volumes == nil {
		patches = append(patches, PatchOp{Op: "add", Path: "/spec/volumes", Value: []any{}})
	}
	if main.VolumeMounts == nil {
		patches = append(patches, PatchOp{
			Op:    "add",
			Path:  fmt.Sprintf("/spec/containers/%d/volumeMounts", m.MainContainer),
			Value: []any{},
		})
	}

	// addedVolumes dedupes spec.volumes entries by Volume.Name. K8s
	// kubelet pod-worker treats each spec.volumes entry independently, but
	// CSI plugins mount once per (PV, pod). When two extract paths share
	// the same backing PVC (GPD-ROX backend: every mount on hash H goes
	// through the same reader PVC), emitting two spec.volumes with the
	// same name confuses pod-worker — kubelet creates ONE mount dir, then
	// loops "unmounted volumes=[<name>]" forever. Dedupe by name; emit
	// the volumeMount (with its subPath) every time.
	addedVolumes := map[string]struct{}{}
	directHostPath := false

	emitMount := func(vm checkpointstore.VolumeMeta) error {
		// Conflict check: customer already mounts something here? Skip.
		if _, conflict := customerMountPaths[vm.MountPath]; conflict {
			m.logger().WithFields(logrus.Fields{
				"hash":       checkpointstore.ShortHash(hash),
				"mountPath":  vm.MountPath,
				"volumeName": vm.Name,
				"volumeType": vm.Type,
			}).Info("skip injection: customer pod already has volumeMount at this path")
			return nil
		}
		pm, err := m.Backend.Mount(ctx, hash, vm)
		if err != nil {
			return fmt.Errorf("backend mount %s (%s): %w", vm.Name, vm.MountPath, err)
		}
		if _, dupe := addedVolumes[pm.Volume.Name]; !dupe {
			directHostPath = directHostPath || pm.Volume.HostPath != nil
			patches = append(patches, PatchOp{Op: "add", Path: "/spec/volumes/-", Value: pm.Volume})
			addedVolumes[pm.Volume.Name] = struct{}{}
		}
		patches = append(patches, PatchOp{
			Op:    "add",
			Path:  fmt.Sprintf("/spec/containers/%d/volumeMounts/-", m.MainContainer),
			Value: pm.VolumeMount,
		})
		patches = appendInits(pod, patches, pm.InitContainers...)
		// Track what we just added so a duplicate (e.g. extract path
		// matching a user-data path) doesn't double-mount.
		customerMountPaths[vm.MountPath] = struct{}{}
		return nil
	}

	overlayKey := restorePodKey(ctx, pod)

	// targetNode is the node where the captured tree lives. The pod
	// will be nodeAffinity-pinned to the same list via step 3, so
	// kubelet binds there — the overlay MUST live there too. Empty
	// list (e.g. shared-storage backends) falls back to local prep.
	overlayTargetNode := ""
	if len(manifest.CapturedOnNodes) > 0 {
		overlayTargetNode = manifest.CapturedOnNodes[0]
	}

	// Strategy selection: "init-container" defers mount work to the
	// nvsnap-mount-prep init container in the restored pod (nvsnap#202).
	// "inline" (default) does the mount work synchronously here.
	// init-container is only viable when all four prereqs are met;
	// missing any falls back to inline so the webhook stays correct
	// for partial-rollout clusters.
	useInitContainer := m.RestorePrepStrategy == "init-container" &&
		m.OverlayPreparer != nil && overlayKey != "" && m.MountPrepInitImage != ""
	// Mounts collected during the section-1/2 loops; passed to the
	// init container as a JSON env var so it knows what to prep.
	var initMounts []checkpointstore.VolumeMeta

	// tryOverlayMount attempts to wrap a captured volume in a per-pod
	// OverlayFS union and emit a writable bind. Returns true when the
	// overlay was successfully injected. Returns false (without erroring)
	// when there's no OverlayPreparer wired, the overlay key is empty,
	// or the prepare call fails. Only a scope refusal forbids a RO fallback.
	tryOverlayMount := func(vm checkpointstore.VolumeMeta) (bool, error) {
		if m.OverlayPreparer == nil || overlayKey == "" {
			return false, nil
		}
		if _, conflict := customerMountPaths[vm.MountPath]; conflict {
			m.logger().WithFields(logrus.Fields{
				"hash":      checkpointstore.ShortHash(hash),
				"mountPath": vm.MountPath,
			}).Info("skip overlay injection: customer pod already mounts this path")
			return true, nil // treated as handled; caller skips
		}
		// init-container path: predict the merged mountpoint with
		// MountpointFor (pure function), emit the hostPath volume
		// referencing it, queue the vm for the init container's
		// prep request. NO mount work in admission.
		if useInitContainer {
			mp, err := m.OverlayPreparer.MountpointFor(overlayKey, vm)
			if err != nil {
				m.logger().WithError(err).WithFields(logrus.Fields{
					"hash":       checkpointstore.ShortHash(hash),
					"overlayKey": overlayKey,
					"volumeType": vm.Type,
					"mountPath":  vm.MountPath,
				}).Warn("MountpointFor failed; falling back to RO bind for this path")
				return false, nil
			}
			m.emitOverlayMount(&patches, addedVolumes, vm, mp)
			initMounts = append(initMounts, vm)
			return true, nil
		}
		// Inline path: do the mount syscall now. See RestorePrepStrategy
		// for why this is the not-default path going forward.
		mp, err := m.OverlayPreparer.PrepareOverlay(overlayKey, hash, vm, overlayTargetNode)
		if errors.Is(err, ErrRestoreScope) {
			return false, err
		}
		if err != nil {
			m.logger().WithError(err).WithFields(logrus.Fields{
				"hash":       checkpointstore.ShortHash(hash),
				"overlayKey": overlayKey,
				"volumeType": vm.Type,
				"mountPath":  vm.MountPath,
			}).Warn("overlay prepare failed; falling back to RO bind for this path")
			return false, nil
		}
		m.logger().WithFields(logrus.Fields{
			"overlayKey": overlayKey,
			"volumeType": vm.Type,
			"mountPath":  vm.MountPath,
			"mountpoint": mp,
		}).Info("nvsnap#88: overlay prepared, injecting writable bind")
		m.emitOverlayMount(&patches, addedVolumes, vm, mp)
		return true, nil
	}

	// 1. Captured user-data volumes (hostPath / emptyDir). Whole-rootfs
	//    entries are skipped here. nvsnap#88: try OverlayFS wrap first
	//    so workloads that write into a captured hostPath cache (e.g.
	//    HF Transformers writing refs/main into the model cache) don't
	//    crash with EROFS. Falls back to the original RO bind when no
	//    OverlayPreparer is wired or the prepare call fails.
	for _, vm := range manifest.Volumes {
		if vm.Type == "rootfs" {
			continue
		}
		handled, err := tryOverlayMount(vm)
		if err != nil {
			return nil, err
		}
		if handled {
			continue
		}
		if err := emitMount(vm); err != nil {
			return nil, err
		}
	}

	// 2. Rootfs extract paths (engine cache subpaths). Each becomes a
	//    synthetic VolumeMeta keyed by the absolute MountPath; the
	//    Backend resolves to tree/rootfs/<path>. Same OverlayFS treatment
	//    as section 1 — see nvsnap#194 for the original motivation.
	// Coalesce extract paths sharing a parent (e.g. /root/.tilelang/cache/<hash>)
	// into one mount at the parent so runtime os.rename calls across siblings
	// stay on the same overlay (EXDEV avoidance — see extract_coalesce.go).
	for _, p := range coalesceExtractCacheRoots(manifest.RootfsExtractPaths) {
		vm := checkpointstore.VolumeMeta{
			Name:      "rootfs-extract-" + p.Category,
			MountPath: p.Path,
			Type:      "rootfs-extract",
			SizeBytes: p.SizeBytes,
			FileCount: p.FileCount,
		}
		handled, err := tryOverlayMount(vm)
		if err != nil {
			return nil, err
		}
		if handled {
			continue
		}
		if err := emitMount(vm); err != nil {
			return nil, err
		}
	}

	// 2b. Init-container mount-prep (nvsnap#202). When the
	//     init-container strategy was used, emit ONE nvsnap-mount-prep
	//     init container that POSTs the collected initMounts to the
	//     agent's /v1/restore/prep, polls until ready, exits. The
	//     hostPath volumes the loops above emitted reference the
	//     deterministic merged path the init container will set up.
	//     If initMounts is empty (nothing to prep), the init container
	//     would be a no-op so we just skip emitting it.
	if useInitContainer && len(initMounts) > 0 {
		if err := m.emitMountPrepInitContainer(
			pod, &patches,
			overlayKey, hash, overlayTargetNode, initMounts,
		); err != nil {
			return nil, fmt.Errorf("emit nvsnap-mount-prep init container: %w", err)
		}
		m.logger().WithFields(logrus.Fields{
			"hash":       checkpointstore.ShortHash(hash),
			"overlayKey": overlayKey,
			"mounts":     len(initMounts),
		}).Info("nvsnap#202: nvsnap-mount-prep init container injected")
	}

	// A bare hostPath requires a verified holder even when the manifest
	// lists none. Shared PVC mounts have no such requirement.
	if directHostPath {
		pin, err := directHostPathAffinity(pod, manifest.CapturedOnNodes)
		if err != nil {
			return nil, err
		}
		patches = append(patches, pin)
	} else {
		affinityNodes := manifest.CapturedOnNodes
		if target := pod.Annotations[TargetNodeAnnotation]; target != "" {
			affinityNodes = []string{target}
		}
		patches = append(patches, m.nodeAffinityPatches(pod, affinityNodes)...)
	}

	// 4. securityContext: runAsUser=0 for rootfs warm restore.
	//    The captured tree is root-owned, and the engine WRITES into its
	//    warmed cache/model dirs at startup through the per-pod OverlayFS
	//    (NIM/Riva rewrites the NGC filemap metadata, extracts engines).
	//    NVCA admits function pods with a hardened securityContext
	//    (capabilities drop ALL, no runAsUser), so the image's default
	//    non-root user can't write into the root-owned overlay and the
	//    engine aborts with "Permission denied (os error 13)"
	//    (whisper-large-v3, GCP-H100-a 2026-06-11). runAsUser=0 fixes
	//    that. We do NOT set privileged (see the privileged=false note
	//    below). Gated to rootfs captures only.
	if manifest.CaptureMethod == "rootfs" || manifestIsRootfs(manifest) {
		// privileged=false: the host overlay is mounted by the agent and
		// bind-mounted in via hostPath, so the main container only needs
		// runAsUser=0 to write. privileged here would expose all host
		// /dev/nvidiaN nodes and break single-GPU isolation (see
		// securityContextPatches doc).
		patches = append(patches, securityContextPatches(m.MainContainer, main.SecurityContext, false, rootfsWriteCaps)...)
	}

	return patches, nil
}

// A bare hash path may still hold a retired generation on a nonholder.
// Match the Node name exactly in every customer term (terms are ORed).
// spec.nodeName bypasses the scheduler, so check it at admission too.
func directHostPathAffinity(pod *corev1.Pod, holders []string) (PatchOp, error) {
	op := "replace"
	affinity := pod.Spec.Affinity.DeepCopy()
	if affinity == nil {
		op = "add"
		affinity = &corev1.Affinity{}
	}
	if affinity.NodeAffinity == nil {
		affinity.NodeAffinity = &corev1.NodeAffinity{}
	}
	required := affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution
	terms := []corev1.NodeSelectorTerm{{}}
	if required != nil {
		terms = required.NodeSelectorTerms
	}
	target := pod.Annotations[TargetNodeAnnotation]
	pinned := &corev1.NodeSelector{}
	for _, node := range holders {
		if node == "" || (target != "" && target != node) || (pod.Spec.NodeName != "" && pod.Spec.NodeName != node) {
			continue
		}
		// A metadata.name field selector accepts one name per term.
	alternatives:
		for i := range terms {
			term := terms[i].DeepCopy()
			if required != nil && len(term.MatchExpressions)+len(term.MatchFields) == 0 {
				continue // An empty term matches no nodes.
			}
			for _, field := range term.MatchFields {
				if field.Key == "metadata.name" && ((field.Operator == corev1.NodeSelectorOpIn && !slices.Contains(field.Values, node)) ||
					(field.Operator == corev1.NodeSelectorOpNotIn && slices.Contains(field.Values, node))) {
					continue alternatives
				}
			}
			term.MatchFields = append(term.MatchFields, corev1.NodeSelectorRequirement{
				Key: "metadata.name", Operator: corev1.NodeSelectorOpIn, Values: []string{node},
			})
			pinned.NodeSelectorTerms = append(pinned.NodeSelectorTerms, *term)
		}
	}
	if len(pinned.NodeSelectorTerms) == 0 {
		return PatchOp{}, fmt.Errorf("%w: direct hostPath requires a current capture holder", ErrRestoreScope)
	}
	affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution = pinned
	return PatchOp{Op: op, Path: "/spec/affinity", Value: affinity}, nil
}

// nodeAffinityPatches produces JSON Patch ops that ensure the FRESH pod
// only schedules on a node that holds the cache data. For backends where
// the cache is on per-node hostPath, scheduling elsewhere would result
// in an empty mount.
//
// Strategy: append a NodeSelectorTerm to
//
//	pod.spec.affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms
//
// matching kubernetes.io/hostname IN <nodes>. The whole nodeAffinity
// stanza is built up step by step depending on what already exists, so
// we don't clobber customer-set affinity.
//
// nodes empty → no patches. Existing customer affinity is preserved
// (we ADD a term; multiple terms within nodeSelectorTerms OR together,
// so customer's other constraints still match).
func (m *Mutator) nodeAffinityPatches(pod *corev1.Pod, nodes []string) []PatchOp {
	if len(nodes) == 0 {
		return nil
	}
	values := make([]any, 0, len(nodes))
	for _, n := range nodes {
		if n == "" {
			continue
		}
		values = append(values, n)
	}
	if len(values) == 0 {
		return nil
	}

	nvsnapTerm := map[string]any{
		"matchExpressions": []any{
			map[string]any{
				"key":      "kubernetes.io/hostname",
				"operator": "In",
				"values":   values,
			},
		},
	}

	var patches []PatchOp
	switch {
	case pod.Spec.Affinity == nil:
		patches = append(patches, PatchOp{
			Op:   "add",
			Path: "/spec/affinity",
			Value: map[string]any{
				"nodeAffinity": map[string]any{
					"requiredDuringSchedulingIgnoredDuringExecution": map[string]any{
						"nodeSelectorTerms": []any{nvsnapTerm},
					},
				},
			},
		})
	case pod.Spec.Affinity.NodeAffinity == nil:
		patches = append(patches, PatchOp{
			Op:   "add",
			Path: "/spec/affinity/nodeAffinity",
			Value: map[string]any{
				"requiredDuringSchedulingIgnoredDuringExecution": map[string]any{
					"nodeSelectorTerms": []any{nvsnapTerm},
				},
			},
		})
	case pod.Spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution == nil:
		patches = append(patches, PatchOp{
			Op:   "add",
			Path: "/spec/affinity/nodeAffinity/requiredDuringSchedulingIgnoredDuringExecution",
			Value: map[string]any{
				"nodeSelectorTerms": []any{nvsnapTerm},
			},
		})
	default:
		// Append to existing nodeSelectorTerms. Each term must match
		// independently for the pod to be schedulable; appending OUR
		// term to the list unions with existing terms (OR semantics
		// across nodeSelectorTerms is K8s standard, so customer's
		// existing terms are preserved as alternatives).
		patches = append(patches, PatchOp{
			Op:    "add",
			Path:  "/spec/affinity/nodeAffinity/requiredDuringSchedulingIgnoredDuringExecution/nodeSelectorTerms/-",
			Value: nvsnapTerm,
		})
	}
	return patches
}

// emitOverlayMount synthesises the volumes/volumeMounts patches for a
// RootfsExtractPath that's already been prepared as an OverlayFS union
// on the host (nvsnap#194). The merged mountpoint is bound directly
// (no init container, no backend resolution), readOnly=false so the
// pod can write into the cache at runtime.
func (m *Mutator) emitOverlayMount(
	patches *[]PatchOp,
	addedVolumes map[string]struct{},
	vm checkpointstore.VolumeMeta,
	mountpoint string,
) {
	// DirectoryOrCreate (not Directory): in init-container strategy
	// the merged dir doesn't exist at admission time — the agent's
	// async prep job creates and mounts it after the init container
	// POSTs. Kubelet runs the hostPath type check during volume
	// setup, before any container starts, so a strict Directory check
	// would fail with "is not a directory" and stall the pod.
	// DirectoryOrCreate lets kubelet make an empty dir as a
	// placeholder; the agent's later Mount() overlays on top, and the
	// main container's bind picks up the overlay at container start.
	// Safe for inline mode too: the agent's Prepare() already
	// MkdirAll'd the path, so kubelet finds it existing.
	hostPathType := corev1.HostPathDirectoryOrCreate
	vol := corev1.Volume{
		Name: vm.Name,
		VolumeSource: corev1.VolumeSource{
			HostPath: &corev1.HostPathVolumeSource{
				Path: mountpoint,
				Type: &hostPathType,
			},
		},
	}
	vMount := corev1.VolumeMount{
		Name:      vm.Name,
		MountPath: vm.MountPath,
		ReadOnly:  false,
	}
	if _, dupe := addedVolumes[vol.Name]; !dupe {
		*patches = append(*patches, PatchOp{Op: "add", Path: "/spec/volumes/-", Value: vol})
		addedVolumes[vol.Name] = struct{}{}
	}
	*patches = append(*patches, PatchOp{
		Op:    "add",
		Path:  fmt.Sprintf("/spec/containers/%d/volumeMounts/-", m.MainContainer),
		Value: vMount,
	})
}

func (m *Mutator) logger() logrus.FieldLogger {
	if m.Log != nil {
		return m.Log
	}
	return logrus.NewEntry(logrus.New()).WithField("subsys", "webhook.mutate")
}

// ViewMinter exposes a primary volume in a namespace as a static view PV
// pre-bound to a claim there (checkpointstore.SharedVolumePromoter
// implements it): read-only for readers, read-write for a download Job.
type ViewMinter interface {
	MintReadOnlyFromPV(ctx context.Context, primaryPV, roPVName, roClaim, ns, labelKey string) error
	MintReadOnlyFromPVLabels(ctx context.Context, primaryPV, roPVName, roClaim, ns string, labels map[string]string) error
	MintViewFromPVLabels(ctx context.Context, primaryPV, pvName, claim, ns string, labels map[string]string, readOnly bool) error
}
