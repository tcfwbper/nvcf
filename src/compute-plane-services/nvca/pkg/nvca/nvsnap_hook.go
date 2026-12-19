/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0
*/

package nvca

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	otelattr "go.opentelemetry.io/otel/attribute"
	oteltrace "go.opentelemetry.io/otel/trace"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/client-go/dynamic"

	nvcaotel "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/internal/otel"
	nvcav2beta1 "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/apis/nvca/v2beta1"
	nvsnapv1alpha1 "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/apis/nvsnap/v1alpha1"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/featureflag"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/nvca/nvsnap"
)

// inferenceContainerName is the canonical name of the inference
// container in an NVCF pod. Hook A reads its image/env/args to
// build the content-addressed lookup inputs.
const inferenceContainerName = "inference"

// Annotation keys NVCA stamps on workload pods to drive the NvSnap
// integration. NvSnap's mutating webhook reads RestoreFromAnnotation
// at admission time; Hook B's reconciler (PR-5) watches for pods
// with CheckpointOnWarmAnnotation to know which to checkpoint after
// readiness.
const (
	// NvSnapRestoreFromAnnotation, when present and non-empty, tells
	// NvSnap's mutating webhook to inject the restore mounts for
	// the given content-addressed checkpoint hash. NvSnap's webhook
	// resolves the hash to a manifest ConfigMap, picks a node where
	// the cache lives (or override target node), and injects the
	// rootfs volume + sitecustomize plumbing.
	NvSnapRestoreFromAnnotation = "nvsnap.io/restore-from"

	// NvSnapCheckpointOnWarmAnnotation marks pods that NVCA's
	// post-Ready reconciler (Hook B, PR-5) should checkpoint after
	// the warmup window. NVCA stamps this at pod-create time on
	// every function-version pod whose NvSnapFunctionState is not
	// opted out, so the reconciler doesn't need to re-resolve the
	// FV state at every Ready event.
	NvSnapCheckpointOnWarmAnnotation = "nvsnap.io/checkpoint-on-warm"

	// NvSnapFunctionVersionIDAnnotation is the bridge between
	// ICMSRequest-driven Hook A (which knows the FV id from
	// req.Spec.FunctionDetails) and the Pod-watching reconciler
	// (which doesn't see the originating ICMSRequest). Stamped at
	// the same time as CheckpointOnWarmAnnotation.
	NvSnapFunctionVersionIDAnnotation = "nvsnap.io/function-version-id"
)

// NvSnapCaptureLabel marks a pod as a capture candidate.
//
// Unlike the annotations above this has to be a LABEL and it has to be present
// at ADMISSION: NvSnap's mutating webhook gates the cachedir capture volume
// (/opt/nvsnap) on it, and a volume cannot be added to a running pod.
//
// nvsnap-server also applies this label once the pod reports warm, which is
// what drives the agent's rootfs capture watcher. That is correct for the
// watcher but far too late for the webhook, so cachedir capture was never
// injected into NVCA-created pods and the agent failed every capture with
// "cachedir mode: no volume mounted at /opt/nvsnap". Bench manifests never hit
// this because they carry the label from the start.
const NvSnapCaptureLabel = "nvsnap.io/capture"

// nvsnapFunctionStateGVR is the cluster-scoped CR holding per-cluster
// NvSnap state for one NGC function-version. Defined in
// pkg/apis/nvsnap/v1alpha1.
var nvsnapFunctionStateGVR = nvsnapv1alpha1.SchemeGroupVersion.WithResource("nvsnapfunctionstates")

// stampNvSnapAnnotations is Hook A (restore-on-create). For each pod
// CreatePodArtifactInstances is about to apply, if the NvSnap
// integration is enabled and the function-version has a usable
// checkpoint cached locally, stamp nvsnap.io/restore-from on the pod
// so NvSnap's webhook injects the restore mounts. Always stamps
// nvsnap.io/checkpoint-on-warm when not opted out so Hook B can pick
// up newly-Ready pods.
//
// Fail-open: any error short-circuits to "no stamping" — the pod is
// applied unchanged and cold-starts as before. The NvSnap integration
// is an optimization, never a gate.
//
// Gating (any false short-circuits):
//   - featureflag.NvSnapCheckpointRestore is the global kill switch.
//   - NvSnapFunctionState.spec.optOut is the per-function-version
//     opt-out.
//   - Per-cluster ClusterConfig.NvSnap gating is TODO; will land when
//     the NVCFBackend CR → NVCA agent runtime config wiring is
//     extended (separate PR). Today the global flag is the only
//     non-FV gate.
//
// req.Spec.FunctionDetails.FunctionVersionID is the canonical key
// for NvSnapFunctionState lookup — one CR per NGC function-version.
func (c K8sComputeBackend) stampNvSnapAnnotations(ctx context.Context, pod *corev1.Pod, req *nvcav2beta1.ICMSRequest, log *logrus.Entry) {
	if !featureflag.NvSnapCheckpointRestore.Enabled() {
		return
	}

	// Hook A span covers: CFS lookup, optional content-addressed
	// lookup RPC to nvsnap-server, annotation stamping decision. The
	// span attribute "nvsnap.decision" is set right before return —
	// stamped_restore_from | stamped_checkpoint_on_warm | skipped
	// — so trace consumers can quickly group by what Hook A
	// decided per admission.
	tracer := nvcaotel.NewTracer(nvcaotel.WithName("nvca.nvsnap.hook_a"))
	ctx, span := tracer.Start(ctx, "nvsnap.hook_a.stamp",
		oteltrace.WithSpanKind(oteltrace.SpanKindInternal),
		oteltrace.WithAttributes(
			otelattr.String("k8s.pod.name", pod.Name),
			otelattr.String("k8s.pod.namespace", pod.Namespace),
			// pod.UID is empty at admission time (assigned by apiserver
			// after the webhook returns), so we skip it here.
		),
	)
	defer span.End()

	fvID := req.Spec.FunctionDetails.FunctionVersionID
	if fvID == "" {
		span.SetAttributes(otelattr.String("nvsnap.decision", "skipped_no_fvid"))
		return // no function-version, nothing to look up
	}
	span.SetAttributes(otelattr.String("nvsnap.function_version_id", fvID))

	// A model served from the NVCA model cache is not checkpointed or
	// restored. The NvSnap capture redirects the engine's model path into
	// its own volume, so the pod would download the model a second time
	// and the checkpoint would carry a second copy next to the cache
	// claim: two claims for one model. The two mechanisms are alternatives
	// per function, not layers. The pod is the signal, not the request's
	// cache artifacts: setupContainerModelCaching rewrites the model
	// volume to the claim before this hook runs, and when caching was
	// requested but declined or failed the pod keeps its emptyDir model
	// and NvSnap is the mechanism that still applies.
	if modelServedFromCache(pod, req) {
		log.WithFields(logrus.Fields{
			"functionVersionID": fvID,
			"nca_id":            req.Spec.NCAId,
			"cluster":           c.clusterName(),
		}).Debug("nvsnap: model served from the NVCA model cache; pod is not stamped")
		span.SetAttributes(otelattr.String("nvsnap.decision", "skipped_model_cached"))
		return
	}

	cfsObj, err := c.dynClient.Resource(nvsnapFunctionStateGVR).Get(ctx, fvID, metav1.GetOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		log.WithError(err).WithField("functionVersionID", fvID).
			Debug("nvsnap: NvSnapFunctionState lookup failed; pod will cold-start")
		return
	}
	if apierrors.IsNotFound(err) {
		// First-touch for this function-version. Without this branch
		// we'd have a chicken-and-egg: Hook A skips stamping
		// checkpoint-on-warm because no CFS exists, Hook B never
		// sees a pod with the annotation so no checkpoint fires,
		// CFS never gets created. Materialize an empty CFS at
		// state=Cold so the next steps stamp the annotation and Hook B
		// can pick it up after PodReady.
		cfsObj, err = createInitialCFS(ctx, c.dynClient, fvID)
		if err != nil {
			log.WithError(err).WithField("functionVersionID", fvID).
				Debug("nvsnap: failed to create initial NvSnapFunctionState; pod will cold-start")
			return
		}
		log.WithField("functionVersionID", fvID).
			Info("nvsnap: created initial NvSnapFunctionState at Cold")
	}

	if optOut, _, _ := unstructured.NestedBool(cfsObj.Object, "spec", "optOut"); optOut {
		log.WithField("functionVersionID", fvID).Debug("nvsnap: function-version opted out; pod will cold-start")
		span.SetAttributes(otelattr.String("nvsnap.decision", "skipped_optout"))
		return
	}

	if pod.Annotations == nil {
		pod.Annotations = map[string]string{}
	}
	// FunctionVersionID is needed in both branches below — Hook A
	// (the nvsnap webhook reads it back when resolving the restore
	// manifest) and Hook B (the reconciler watches Pods, not
	// ICMSRequests, so it reads FV id off the pod).
	pod.Annotations[NvSnapFunctionVersionIDAnnotation] = fvID

	hash, _, _ := unstructured.NestedString(cfsObj.Object, "status", "checkpointHash")
	state, _, _ := unstructured.NestedString(cfsObj.Object, "status", "localCacheState")

	if hash != "" && state == string(nvsnapv1alpha1.LocalCacheStateWarm) {
		// The saved hash belongs to a cluster-wide function state.
		// Recheck the current namespace before restoring. On an
		// inconclusive read this pod starts cold and the saved status
		// stays intact for a later admission.
		if c.nvsnapClient == nil {
			return
		}
		vctx, cancel := context.WithTimeout(ctx, 2*time.Second)
		eligible, checkErr := c.nvsnapClient.CheckpointEligible(vctx, pod.Namespace, hash)
		cancel()
		if checkErr != nil {
			log.WithError(checkErr).WithField("functionVersionID", fvID).
				Debug("nvsnap: cannot verify warm checkpoint eligibility, preserving saved state")
			return
		}
		if !eligible {
			cfsObj, err = resetCFSToCold(ctx, c.dynClient, cfsObj)
			if err != nil {
				log.WithError(err).WithField("functionVersionID", fvID).
					Warn("nvsnap: could not reset stale warm checkpoint, skipping capture")
				return
			}
			span.SetAttributes(
				otelattr.String("nvsnap.decision", "warm_artifact_missing_recapture"),
				otelattr.String("nvsnap.hash", hash),
			)
			log.WithFields(logrus.Fields{
				"functionVersionID": fvID,
				"hash":              hash,
			}).Warn("nvsnap: saved checkpoint is unavailable in this namespace, reset to Cold")
			// fall through to the cold/capture path below (no return).
		} else {
			pod.Annotations[NvSnapRestoreFromAnnotation] = hash
			span.SetAttributes(
				otelattr.String("nvsnap.decision", "stamped_restore_from_fvid"),
				otelattr.String("nvsnap.hash", hash),
			)
			log.WithFields(logrus.Fields{
				"functionVersionID": fvID,
				"hash":              hash,
			}).Info("nvsnap: stamped nvsnap.io/restore-from (fvID-keyed)")
			return
		}
	}

	// Content-addressed dedup (nvnvsnap#59). The fvID-keyed lookup
	// missed — either this is a true cold start, or this fvID is new
	// but another fvID with the same canonical content has already
	// captured. Ask nvsnap-server "do you have a checkpoint for this
	// (image, model, flags, driver)?" — if yes, restore from it
	// instead of cold-starting + re-capturing.
	if match := c.lookupContentAddressedMatch(ctx, pod, fvID, log); match != nil {
		pod.Annotations[NvSnapRestoreFromAnnotation] = match.Hash
		span.SetAttributes(
			otelattr.String("nvsnap.decision", "stamped_restore_from_content_addressed"),
			otelattr.String("nvsnap.hash", match.Hash),
			otelattr.String("nvsnap.source_checkpoint_id", match.CheckpointID),
		)
		log.WithFields(logrus.Fields{
			"functionVersionID":  fvID,
			"hash":               match.Hash,
			"sourceCheckpointID": match.CheckpointID,
			"sourceNode":         match.CapturedOnNode,
		}).Info("nvsnap: stamped nvsnap.io/restore-from (content-addressed dedup across fvIDs)")
		// Update our CFS to Warm with the dedup'd hash so subsequent
		// pods for THIS fvID hit the fvID-keyed fast path above
		// (avoids one lookup RPC per admission once we know).
		if persistErr := markCFSWarmFromLookup(ctx, c.dynClient, cfsObj, match.Hash); persistErr != nil {
			// Non-fatal — the annotation is already stamped on this
			// pod; the next admission will just re-do the lookup.
			log.WithError(persistErr).Debug("nvsnap: failed to persist dedup'd hash into CFS; will re-lookup next admission")
		}
		return
	}

	// True cold start. Hook B trigger — cache is Cold / Fetching /
	// Failed / absent and no content-addressed match exists either.
	pod.Annotations[NvSnapCheckpointOnWarmAnnotation] = "true"
	// Capture candidate. Stamped here and not on the restore paths above
	// (which return early) on purpose: a restored pod must not be re-captured,
	// or N replicas each POST a redundant CreateCheckpoint and overwrite each
	// other's hash in CFS — the same reason checkpoint-on-warm is scoped this
	// way (Greptile P2 on MR !1698). See NvSnapCaptureLabel for why this must
	// be a label present at admission rather than an annotation.
	if pod.Labels == nil {
		pod.Labels = map[string]string{}
	}
	pod.Labels[NvSnapCaptureLabel] = "true"
	span.SetAttributes(otelattr.String("nvsnap.decision", "stamped_checkpoint_on_warm"))
}

// lookupContentAddressedMatch queries nvsnap-server for a checkpoint
// whose canonical content matches this pod's spec. Returns the
// freshest match if any, nil otherwise (or on any error — fail-open,
// the pod just cold-starts as before).
//
// Inputs derived from the pod:
//   - imageRef: the "inference" container's image string (NVCF
//     convention; falls back to pod.Spec.Containers[0] if absent)
//   - modelID: pulled from container env (NIM_MODEL_NAME,
//     HF_MODEL_ID, etc.) or --model args (vLLM/SGLang style)
//   - engineFlags: container.Args minus --model* (server canonicalizes)
//   - driverMajor: best-effort from node label; left 0 (= match any)
//     when we can't resolve it cheaply, so we don't gate the dedup
//     on perfect node info
func (c K8sComputeBackend) lookupContentAddressedMatch(ctx context.Context, pod *corev1.Pod, fvID string, log *logrus.Entry) *nvsnap.LookupMatch {
	if c.nvsnapClient == nil {
		return nil
	}
	target := inferenceContainer(pod)
	if target == nil || target.Image == "" {
		// No inference container, no canonical inputs — can't dedup.
		return nil
	}

	lookupCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()

	resp, err := c.nvsnapClient.LookupCheckpoints(lookupCtx, nvsnap.LookupRequest{
		Namespace:   pod.Namespace,
		Limit:       1, // Admission uses only the freshest authorized match.
		ImageRef:    target.Image,
		ModelID:     extractModelID(target),
		EngineFlags: canonicalizeArgs(target.Args),
		// DriverMajor left 0 → match any driver. Production wiring
		// will populate this from a node-label cache once the node
		// the pod will land on is known; admission-time we don't
		// have that, and partial-match-better-than-no-match.
	})
	if err != nil {
		log.WithError(err).WithField("functionVersionID", fvID).
			Debug("nvsnap: content-addressed lookup failed; pod will cold-start")
		return nil
	}
	if len(resp.Matches) == 0 {
		return nil
	}
	return &resp.Matches[0]
}

// createInitialCFS materializes a NvSnapFunctionState at state=Cold for
// the given function-version. Used by Hook A's first-touch path:
// before this, Hook A skipped stamping checkpoint-on-warm when no CFS
// existed, which left the function in a chicken-and-egg state with
// Hook B (no annotation -> no Hook B fire -> no checkpoint -> no CFS
// status update). Mirrors the controller-side getOrCreateCFS in
// pkg/nvca/nvsnap/reconciler/state.go (deliberately duplicated rather
// than imported, to avoid an import cycle: pkg/nvca depends on
// pkg/nvca/nvsnap/* via nvsnap_controller_start.go, and reconciler
// importing pkg/nvca would close the cycle).
//
// AlreadyExists on race: re-read the existing object — another
// caller materialized it between our Get and Create, the state we
// want is already there.
func createInitialCFS(ctx context.Context, dc dynamic.Interface, fvID string) (*unstructured.Unstructured, error) {
	fresh := &unstructured.Unstructured{
		Object: map[string]any{
			"apiVersion": nvsnapv1alpha1.SchemeGroupVersion.String(),
			"kind":       "NvSnapFunctionState",
			"metadata":   map[string]any{"name": fvID},
			"spec": map[string]any{
				"functionVersionID": fvID,
			},
			"status": map[string]any{
				"localCacheState": string(nvsnapv1alpha1.LocalCacheStateCold),
			},
		},
	}
	created, err := dc.Resource(nvsnapFunctionStateGVR).Create(ctx, fresh, metav1.CreateOptions{})
	if err == nil {
		return created, nil
	}
	if apierrors.IsAlreadyExists(err) {
		return dc.Resource(nvsnapFunctionStateGVR).Get(ctx, fvID, metav1.GetOptions{})
	}
	return nil, fmt.Errorf("create NvSnapFunctionState %s: %w", fvID, err)
}

// inferenceContainer returns the canonical inference container in
// pod.Spec.Containers — defaults to the one named "inference" (NVCF
// convention), falls back to the first GPU-requesting container,
// then the first container. Returns nil only if Containers is empty.
func inferenceContainer(pod *corev1.Pod) *corev1.Container {
	if pod == nil {
		return nil
	}
	for i := range pod.Spec.Containers {
		if pod.Spec.Containers[i].Name == inferenceContainerName {
			return &pod.Spec.Containers[i]
		}
	}
	for i := range pod.Spec.Containers {
		if _, ok := pod.Spec.Containers[i].Resources.Limits["nvidia.com/gpu"]; ok {
			return &pod.Spec.Containers[i]
		}
	}
	if len(pod.Spec.Containers) > 0 {
		return &pod.Spec.Containers[0]
	}
	return nil
}

// extractModelID inspects the container's env + args for the
// well-known model-identifier keys (NIM, vLLM, SGLang, TRT-LLM, HF).
// Mirrors the agent-side helper in nvsnap's internal/agent/catalog.go
// so both sides extract the same value from the same pod spec.
func extractModelID(c *corev1.Container) string {
	envKeys := []string{
		"NIM_MODEL_NAME",
		"MODEL_NAME",
		"MODEL_REPO",
		"HF_MODEL_ID",
		"HUGGINGFACE_MODEL",
	}
	for _, e := range c.Env {
		for _, key := range envKeys {
			if e.Name == key && e.Value != "" {
				return e.Value
			}
		}
	}
	for i, arg := range c.Args {
		if arg == "--model" || arg == "--model-path" {
			if i+1 < len(c.Args) {
				return c.Args[i+1]
			}
		}
		if strings.HasPrefix(arg, "--model=") {
			return strings.TrimPrefix(arg, "--model=")
		}
		if strings.HasPrefix(arg, "--model-path=") {
			return strings.TrimPrefix(arg, "--model-path=")
		}
	}
	return ""
}

// canonicalizeArgs strips --model* tokens (recorded separately as
// modelID) and sorts the remainder. Same logic the nvsnap agent and
// nvsnap-server use; the server canonicalizes again on its side, so
// any drift between the two implementations self-corrects to "no
// match". Mirroring keeps the round-trip free of false negatives.
func canonicalizeArgs(args []string) []string {
	if len(args) == 0 {
		return nil
	}
	out := make([]string, 0, len(args))
	skip := false
	for _, a := range args {
		if skip {
			skip = false
			continue
		}
		if a == "--model" || a == "--model-path" {
			skip = true
			continue
		}
		if strings.HasPrefix(a, "--model=") || strings.HasPrefix(a, "--model-path=") {
			continue
		}
		out = append(out, a)
	}
	sort.Strings(out)
	return out
}

// updateHookStatus applies a hook decision to the function state read before
// the network call. A fresh GET must not authorize an earlier decision to
// overwrite a concurrent capture or an object recreated under the same name.
func updateHookStatus(
	ctx context.Context, dc dynamic.Interface, observed *unstructured.Unstructured,
	state nvsnapv1alpha1.NvSnapFunctionStateLocalCacheState, hash string,
) (*unstructured.Unstructured, error) {
	states := dc.Resource(nvsnapFunctionStateGVR)
	cur, err := states.Get(ctx, observed.GetName(), metav1.GetOptions{})
	if err != nil {
		return nil, fmt.Errorf("get NvSnapFunctionState %s: %w", observed.GetName(), err)
	}
	if cur.GetUID() != observed.GetUID() || cur.GetResourceVersion() != observed.GetResourceVersion() || cur.GetDeletionTimestamp() != nil {
		return nil, errors.New("function state changed during checkpoint lookup")
	}
	status, _, err := unstructured.NestedMap(cur.Object, "status")
	if err != nil {
		return nil, fmt.Errorf("read function status: %w", err)
	}
	if status == nil {
		status = map[string]any{}
	}
	if state == nvsnapv1alpha1.LocalCacheStateCold {
		prior, _, _ := unstructured.NestedString(observed.Object, "status", "checkpointHash")
		if status["localCacheState"] != string(nvsnapv1alpha1.LocalCacheStateWarm) || status["checkpointHash"] != prior {
			return nil, errors.New("function state changed during warm checkpoint verification")
		}
	} else {
		status["capturedAt"] = time.Now().UTC().Format(time.RFC3339)
	}
	status["checkpointHash"] = hash
	status["localCacheState"] = string(state)
	status["capturedHere"] = false
	status["lastError"] = ""
	if err = unstructured.SetNestedField(cur.Object, status, "status"); err != nil {
		return nil, fmt.Errorf("set status: %w", err)
	}
	// Both writes retain the observed resourceVersion. A concurrent update
	// after the GET conflicts, including on CRDs without a status subresource.
	updated, err := states.UpdateStatus(ctx, cur, metav1.UpdateOptions{})
	if apierrors.IsNotFound(err) || apierrors.IsMethodNotSupported(err) {
		updated, err = states.Update(ctx, cur, metav1.UpdateOptions{})
	}
	if err != nil {
		return nil, fmt.Errorf("update status %s: %w", observed.GetName(), err)
	}
	return updated, nil
}

// resetCFSToCold returns the new version to guard the subsequent lookup.
func resetCFSToCold(ctx context.Context, dc dynamic.Interface, observed *unstructured.Unstructured) (*unstructured.Unstructured, error) {
	return updateHookStatus(ctx, dc, observed, nvsnapv1alpha1.LocalCacheStateCold, "")
}

// markCFSWarmFromLookup records the borrowed checkpoint for later admissions.
func markCFSWarmFromLookup(ctx context.Context, dc dynamic.Interface, observed *unstructured.Unstructured, hash string) error {
	_, err := updateHookStatus(ctx, dc, observed, nvsnapv1alpha1.LocalCacheStateWarm, hash)
	return err
}

// modelServedFromCache reports whether the pod's model volume was
// rewritten to the NVCA model cache claim (setupContainerModelCaching
// runs before Hook A and replaces the volume source with the read-only
// PVC). The claim has to be NVCA's: the request's recorded cache
// reference when it has one, else a claim named with the read-only cache
// suffix. A user's own PersistentVolumeClaim on the model volume is not
// a cache and does not switch NvSnap off.
func modelServedFromCache(pod *corev1.Pod, req *nvcav2beta1.ICMSRequest) bool {
	if pod == nil {
		return false
	}
	for i := range pod.Spec.Volumes {
		v := &pod.Spec.Volumes[i]
		if v.Name != ModelVolumeName || v.PersistentVolumeClaim == nil {
			continue
		}
		claim := v.PersistentVolumeClaim.ClaimName
		if req != nil && req.Status.CacheReferenceName != "" {
			return claim == req.Status.CacheReferenceName
		}
		return strings.HasSuffix(claim, ROPVCSuffix)
	}
	return false
}

// clusterName is the backend's cluster name for log context; empty when
// the backend cache is not wired (tests).
func (c K8sComputeBackend) clusterName() string {
	if c.bk8s == nil {
		return ""
	}
	return c.bk8s.clusterName
}
