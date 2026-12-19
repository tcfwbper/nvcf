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

package checkpointstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
)

// ConfigMapBackend wraps an inner Backend (typically Local) with K8s
// ConfigMap-backed manifest storage. The data tree (cache contents)
// stays where the inner Backend writes it (per-node hostPath for
// Local, per-capture PVC for GPDRox); the manifest goes into a
// ConfigMap so any pod with K8s API access can resolve a hash to
// metadata regardless of which node holds the data.
//
// This is the architectural fix for the cross-node visibility problem:
// the agent on node A captures + writes the manifest CM. Any agent
// (acting as the admission webhook) on any node reads the CM at
// admission time. The Mutator uses Manifest.CapturedOnNodes to inject
// nodeAffinity so the FRESH pod lands on a node whose local cache
// actually has the data.
//
// Naming: a capture under hash h is stored as a ConfigMap named
// "nvsnap-capture-<short-hash>" in Namespace, with the full JSON-encoded
// Manifest in data["manifest.json"]. ConfigMaps are cluster-readable
// by anyone with RBAC for the namespace; for production, restrict
// the read role to nvsnap's ServiceAccount.
type ConfigMapBackend struct {
	inner     Backend
	client    kubernetes.Interface
	namespace string
	log       logrus.FieldLogger
}

const (
	// CMLabelKind marks ConfigMaps managed by nvsnap so list/cleanup
	// queries can filter them.
	CMLabelKind = "nvsnap.io/kind"

	// CMLabelKindCapture is the value for capture manifest ConfigMaps.
	CMLabelKindCapture = "rootfs-capture-manifest"

	// CMLabelShortHash is the 32-char short hash (128 bits), suitable
	// for label selectors. K8s label values are ≤ 63 chars; full sha256
	// is 64 — too long. The 32-char prefix gives crypto-strength
	// uniqueness while staying inside the limit.
	CMLabelShortHash = "nvsnap.io/short-hash"

	// CMAnnotationHash is the full sha256 hex; annotations have a
	// per-object 256KiB total cap so 64 chars is fine.
	CMAnnotationHash = "nvsnap.io/capture-hash"

	// CMDataKey is the data field that holds the JSON manifest.
	CMDataKey = "manifest.json"

	// LabelSourceNamespace identifies the originating pod's namespace.
	// Lets `kubectl get pvc -l nvsnap.io/source-namespace=nvsnap-system`
	// find every capture from one namespace.
	LabelSourceNamespace = "nvsnap.io/source-namespace"

	// LabelSourceEngine is the engine type ("vllm", "sglang", "trtllm",
	// "nim"). Pulled from Manifest.SourcePodMeta["engine"]; empty if
	// the orchestrator didn't classify it.
	LabelSourceEngine = "nvsnap.io/source-engine"

	// LabelSourceImageBase is the base image name (no registry, no tag,
	// DNS-label-sanitized). e.g. "vllm/vllm-openai:v0.11.2" → "vllm-openai".
	// Lets `kubectl get pvc -l nvsnap.io/source-image-base=vllm-openai`
	// find every capture of that image family.
	LabelSourceImageBase = "nvsnap.io/source-image-base"
)

// SourceIdentityLabels derives the human-friendly identity labels from
// a Manifest's SourcePodMeta. Returns an empty map if no usable fields
// are present. Values are sanitized to DNS-1123 label rules and capped
// at 63 chars. Safe to merge into an existing label map.
func SourceIdentityLabels(m Manifest) map[string]string {
	out := map[string]string{}
	if m.SourcePodMeta == nil {
		return out
	}
	if ns := sanitizeLabelValue(m.SourcePodMeta["namespace"]); ns != "" {
		out[LabelSourceNamespace] = ns
	}
	if engine := sanitizeLabelValue(m.SourcePodMeta["engine"]); engine != "" {
		out[LabelSourceEngine] = engine
	}
	if base := sanitizeLabelValue(imageBase(m.SourcePodMeta["image"])); base != "" {
		out[LabelSourceImageBase] = base
	}
	return out
}

// imageBase returns the image's repo basename (no registry, no tag, no digest).
//
//	"vllm/vllm-openai:v0.11.2"        → "vllm-openai"
//	"stg.nvcr.io/zq9/nvsnap-agent:v1"   → "nvsnap-agent"
//	"nvcr.io/nim/llama3-8b-instruct"  → "llama3-8b-instruct"
func imageBase(image string) string {
	if image == "" {
		return ""
	}
	// Strip digest (@sha256:...)
	if i := strings.Index(image, "@"); i >= 0 {
		image = image[:i]
	}
	// Strip tag (last ':')
	if i := strings.LastIndex(image, ":"); i >= 0 {
		image = image[:i]
	}
	// Take the basename after last '/'.
	if i := strings.LastIndex(image, "/"); i >= 0 {
		image = image[i+1:]
	}
	return image
}

// sanitizeLabelValue conforms a string to DNS-1123 label rules (lowercase
// alphanumeric, '-', start/end alphanumeric, ≤63 chars). Empty input or
// fully-stripped input returns "".
func sanitizeLabelValue(s string) string {
	if s == "" {
		return ""
	}
	out := make([]byte, 0, len(s))
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'a' && c <= 'z', c >= '0' && c <= '9':
			out = append(out, c)
		case c >= 'A' && c <= 'Z':
			out = append(out, c+'a'-'A')
		default:
			out = append(out, '-')
		}
	}
	for len(out) > 0 && out[0] == '-' {
		out = out[1:]
	}
	for len(out) > 0 && out[len(out)-1] == '-' {
		out = out[:len(out)-1]
	}
	if len(out) > 63 {
		out = out[:63]
		for len(out) > 0 && out[len(out)-1] == '-' {
			out = out[:len(out)-1]
		}
	}
	return string(out)
}

// NewConfigMapBackend wraps inner with ConfigMap-backed manifests in
// namespace. The inner Backend keeps responsibility for data + Mount;
// only Put + Stat (the manifest-bearing operations) go through the CM.
func NewConfigMapBackend(inner Backend, client kubernetes.Interface, namespace string, log logrus.FieldLogger) *ConfigMapBackend {
	if log == nil {
		log = logrus.NewEntry(logrus.New()).WithField("subsys", "checkpointstore.cmregistry")
	}
	return &ConfigMapBackend{
		inner:     inner,
		client:    client,
		namespace: namespace,
		log:       log,
	}
}

// Compile-time assertion that *ConfigMapBackend satisfies Backend.
var _ Backend = (*ConfigMapBackend)(nil)

// CMNameFor returns the canonical ConfigMap name for a capture hash.
func CMNameFor(hash string) string {
	return "nvsnap-capture-" + ShortHash(hash)
}

// Put delegates to the inner Backend, then publishes the manifest to a ConfigMap.
func (c *ConfigMapBackend) Put(ctx context.Context, hash string, sources []CaptureSource, m Manifest) (Manifest, error) {
	stored, _, err := c.put(ctx, hash, sources, m)
	return stored, err
}

// put also tells a fan-out chain where to find the exact bytes of a
// resumed publication. The workload's sources can have changed on retry.
func (c *ConfigMapBackend) put(ctx context.Context, hash string, sources []CaptureSource, m Manifest) (Manifest, string, error) {
	local, ok := c.inner.(*Local)
	if !ok {
		stored, err := c.inner.Put(ctx, hash, sources, m)
		if err != nil {
			return Manifest{}, "", err
		}
		return stored, "", c.writeManifestCM(ctx, hash, stored)
	}
	mu := local.publicationLock(hash)
	mu.Lock()
	defer mu.Unlock()
	dir := filepath.Join(local.root, hash)
	marker := filepath.Join(dir, PendingPublicationFile)
	var replay string
	// Replica imports preserve the source timestamp. Re-importing the
	// same bytes must wait until their earlier retirement is complete.
	if !m.CapturedAt.IsZero() {
		if err := c.checkDeferredRetirement(ctx, hash, m); err != nil {
			return Manifest{}, "", err
		}
	}
	stored, err := local.putLocked(ctx, hash, sources, m, true)
	if errors.Is(err, ErrExists) {
		if _, statErr := os.Lstat(marker); os.IsNotExist(statErr) {
			// ErrExists lets the chain publish its next tier. A returning
			// peer may still have an unregistered copy of the old tree.
			previous, readErr := local.Stat(ctx, hash)
			if readErr != nil {
				return Manifest{}, "", readErr
			}
			previous.CapturedOnNodes = m.CapturedOnNodes
			if checkErr := c.checkDeferredRetirement(ctx, hash, previous); checkErr != nil {
				return Manifest{}, "", checkErr
			}
			return Manifest{}, "", ErrExists
		} else if statErr != nil {
			return Manifest{}, "", statErr
		}
		stored, err = local.Stat(ctx, hash)
		if err == nil {
			if stored.Hash != hash || stored.CaptureMethod != m.CaptureMethod || !slices.Equal(stored.CapturedOnNodes, m.CapturedOnNodes) {
				return Manifest{}, "", errors.New("pending capture identity differs")
			}
			for _, key := range []string{SourceNamespaceMetaKey, SourceNamespaceUIDMetaKey, SourceTenantMetaKey, SourceFunctionMetaKey} {
				if stored.SourcePodMeta[key] != m.SourcePodMeta[key] {
					return Manifest{}, "", errors.New("pending capture belongs to another scope")
				}
			}
			replay = filepath.Join(dir, "tree")
			err = verifyTreeMatchesManifest(replay, stored)
		}
	}
	if err != nil {
		return Manifest{}, "", err
	}
	if replay != "" {
		err = c.resumePublication(ctx, hash, stored)
	} else {
		err = c.writeManifestCM(ctx, hash, stored)
	}
	if err != nil {
		// An ambiguous Create can still commit after a missing read.
		// Preserve the pinned tree for a fresh Put in the same scope.
		// A retiring manifest must go through the agent's consumer checks.
		checkCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
		defer cancel()
		active, checkErr := c.readManifestCM(checkCtx, hash)
		if checkErr != nil {
			return Manifest{}, "", fmt.Errorf("cannot confirm publication (%w): %w", checkErr, err)
		}
		if !SameFilesystemCapture(active, stored) || !allNodesPresent(active, stored) {
			// Another generation already occupies this name. A competing
			// Create cannot replace it, and our unregistered copy can go.
			if !active.CapturedAt.Equal(stored.CapturedAt) && IsHash(hash) {
				err = errors.Join(err, local.retireLocked(checkCtx, hash, stored.CapturedAt))
			}
			return Manifest{}, "", fmt.Errorf("write manifest configmap: %w", err)
		}
	}
	if removeErr := os.Remove(marker); removeErr != nil {
		c.log.WithError(removeErr).Warn("cannot clear capture publication marker")
	}
	return stored, replay, nil
}

// A lost Create reply leaves a pending marker even for a published
// capture. If its registration still exists, confirm that write without
// another Create. If it is gone, check for a retirement recorded before
// the manifest was removed. The publication lock excludes local cleanup.
func (c *ConfigMapBackend) resumePublication(ctx context.Context, hash string, stored Manifest) error {
	existing, err := c.client.CoreV1().ConfigMaps(c.namespace).Get(ctx, CMNameFor(hash), metav1.GetOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	if checkErr := c.checkDeferredRetirement(ctx, hash, stored); checkErr != nil {
		return checkErr
	}
	if err == nil {
		return c.mergeManifestCM(ctx, existing, hash, stored)
	}
	return c.writeManifestCM(ctx, hash, stored)
}

func (c *ConfigMapBackend) checkDeferredRetirement(ctx context.Context, hash string, stored Manifest) error {
	for _, node := range stored.CapturedOnNodes {
		record := DeferredRetirement(c.namespace, node, hash, stored.CapturedAt)
		_, err := c.client.CoreV1().ConfigMaps(c.namespace).Get(ctx, record.Name, metav1.GetOptions{})
		if err == nil {
			return errRetiring
		}
		if !apierrors.IsNotFound(err) {
			return err
		}
	}
	return nil
}

var errRetiring = errors.New("capture is retiring")

// SameFilesystemCapture compares the registered generation and provenance.
// The registry has one provenance and one retirement timestamp for all
// holders. Only the list of nodes can differ between copies of a tree.
func SameFilesystemCapture(a, b Manifest) bool {
	a.CapturedOnNodes, b.CapturedOnNodes = nil, nil
	x, err := json.Marshal(a)
	if err != nil {
		return false
	}
	y, err := json.Marshal(b)
	return err == nil && bytes.Equal(x, y)
}

func allNodesPresent(active, stored Manifest) bool {
	for _, node := range stored.CapturedOnNodes {
		if !slices.Contains(active.CapturedOnNodes, node) {
			return false
		}
	}
	return true
}

// Get delegates to the inner Backend.
func (c *ConfigMapBackend) Get(ctx context.Context, hash, dstDir string) (Manifest, error) {
	return c.inner.Get(ctx, hash, dstDir)
}

// CMRetiring marks a capture whose copies are being removed. A failed
// retirement stays fenced for retry.
const CMRetiring = "nvsnap.io/retiring"

// Deferred retirements live outside the capture registry. A returning
// node can drain its old copies even if the hash has since been reused.
// Node names can be longer than the 63 bytes allowed in a label value.
const retirementNodeLabel = "nvsnap.io/retirement-node"

func retirementNodeID(node string) string {
	return fmt.Sprintf("%.16x", sha256.Sum256([]byte(node)))
}

// DeferredRetirementSelector selects only this agent's cleanup records.
func DeferredRetirementSelector(node string) string {
	return retirementNodeLabel + "=" + retirementNodeID(node)
}

// DeferredRetirement identifies one local tree, never a whole hash.
func DeferredRetirement(namespace, node, hash string, capturedAt time.Time) *corev1.ConfigMap {
	stamp := capturedAt.UTC().Format(time.RFC3339Nano)
	key := sha256.Sum256([]byte(node + "/" + hash + "/" + stamp))
	return &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{
			Name: fmt.Sprintf("nvsnap-retire-%.24x", key), Namespace: namespace,
			Labels: map[string]string{retirementNodeLabel: retirementNodeID(node)},
		},
		Data: map[string]string{"node": node, "hash": hash, "capturedAt": stamp},
	}
}

// ParseDeferredRetirement verifies the complete identity before cleanup.
func ParseDeferredRetirement(cm *corev1.ConfigMap, node string) (string, time.Time, bool) {
	hash := cm.Data["hash"]
	stamp, err := time.Parse(time.RFC3339Nano, cm.Data["capturedAt"])
	if err != nil || stamp.IsZero() || !IsHash(hash) || node == "" || cm.Data["node"] != node ||
		cm.DeletionTimestamp != nil || cm.Labels[retirementNodeLabel] != retirementNodeID(node) ||
		cm.Name != DeferredRetirement(cm.Namespace, node, hash, stamp).Name {
		return "", time.Time{}, false
	}
	return hash, stamp, true
}

// CMPeerNodes lists copies fetched by other agents. Their local trees
// must also be retired, but they do not become scheduling candidates.
const CMPeerNodes = "nvsnap.io/peer-nodes"

// CaptureHolders returns all holders that must acknowledge retirement.
func CaptureHolders(cm *corev1.ConfigMap, m Manifest) []string {
	return mergeNodeLists(m.CapturedOnNodes, strings.Split(cm.Annotations[CMPeerNodes], ","))
}

// Stat reads the authoritative registry. A peer can retain bytes after
// deletion, so a cache read cannot register them as a fresh capture.
func (c *ConfigMapBackend) Stat(ctx context.Context, hash string) (Manifest, error) {
	return c.readManifestCM(ctx, hash)
}

// Delete removes the manifest ConfigMap and then the inner data. A failed
// ConfigMap delete is returned, not only logged: a manifest left behind
// tells the webhook the hash was captured, and the hash never gets another
// election.
func (c *ConfigMapBackend) Delete(ctx context.Context, hash string) error {
	cmErr := c.deleteManifestCM(ctx, hash)
	if errors.Is(cmErr, ErrNotFound) {
		cmErr = nil
	}
	innerErr := c.inner.Delete(ctx, hash)
	if cmErr == nil {
		return innerErr
	}
	cmErr = fmt.Errorf("delete manifest ConfigMap: %w", cmErr)
	// Missing inner data must not turn a failed manifest delete into
	// ErrNotFound: callers stop retrying on ErrNotFound, and the stale
	// manifest would stay behind.
	if errors.Is(innerErr, ErrNotFound) {
		return cmErr
	}
	return errors.Join(cmErr, innerErr)
}

// Mount delegates to the inner Backend.
func (c *ConfigMapBackend) Mount(ctx context.Context, hash string, vol VolumeMeta) (PodMount, error) {
	return c.inner.Mount(ctx, hash, vol)
}

// RecordManifest stores a capture record without data: the capture's bytes
// live elsewhere (a CRIU checkpoint dir), and only the record has to be
// readable cluster-wide, so a restore can find it by hash.
func (c *ConfigMapBackend) RecordManifest(ctx context.Context, hash string, m Manifest) error {
	return c.writeManifestCM(ctx, hash, m)
}

// ManifestRecorder stores a capture record without data.
type ManifestRecorder interface {
	RecordManifest(ctx context.Context, hash string, m Manifest) error
}

func (c *ConfigMapBackend) writeManifestCM(ctx context.Context, hash string, m Manifest) error {
	data, err := json.Marshal(m)
	if err != nil {
		return err
	}
	labels := map[string]string{
		CMLabelKind:      CMLabelKindCapture,
		CMLabelShortHash: ShortHash(hash),
	}
	for k, v := range SourceIdentityLabels(m) {
		labels[k] = v
	}
	cm := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{
			Name:      CMNameFor(hash),
			Namespace: c.namespace,
			Labels:    labels,
			Annotations: map[string]string{
				CMAnnotationHash: hash,
			},
		},
		Data: map[string]string{CMDataKey: string(data)},
	}
	_, err = c.client.CoreV1().ConfigMaps(c.namespace).Create(ctx, cm, metav1.CreateOptions{})
	if apierrors.IsAlreadyExists(err) {
		// Update in place — captures are content-addressed, so an
		// existing CM with the same hash should hold equivalent data.
		// Update covers the case where CapturedOnNodes grows (a second
		// node also cached the same hash).
		existing, getErr := c.client.CoreV1().ConfigMaps(c.namespace).Get(ctx, CMNameFor(hash), metav1.GetOptions{})
		if getErr != nil {
			return fmt.Errorf("get existing cm: %w", getErr)
		}
		return c.mergeManifestCM(ctx, existing, hash, m)
	}
	return err
}

// Merge the holders on the resourceVersion we read. A retry must never
// recreate a registration that disappeared during the merge.
func (c *ConfigMapBackend) mergeManifestCM(ctx context.Context, existing *corev1.ConfigMap, hash string, m Manifest) error {
	if existing.Annotations[CMAnnotationHash] != hash || existing.Annotations[CMRetiring] != "" || existing.DeletionTimestamp != nil {
		return errors.New("capture is retiring or belongs to another hash")
	}
	var old Manifest
	if json.Unmarshal([]byte(existing.Data[CMDataKey]), &old) != nil || old.Hash != hash {
		return errors.New("invalid existing capture manifest")
	}
	// CRIU records track successive checkpoint directories. A filesystem
	// registration instead describes the exact generation to retire.
	if (old.CaptureMethod != "criu" || m.CaptureMethod != "criu") && !SameFilesystemCapture(old, m) {
		return errors.New("conflicting filesystem capture generation")
	}
	m.CapturedOnNodes = mergeNodeLists(old.CapturedOnNodes, m.CapturedOnNodes)
	newData, _ := json.Marshal(m)
	existing.Data = map[string]string{CMDataKey: string(newData)}
	if existing.Labels == nil {
		existing.Labels = map[string]string{}
	}
	existing.Labels[CMLabelKind] = CMLabelKindCapture
	existing.Labels[CMLabelShortHash] = ShortHash(hash)
	for k, v := range SourceIdentityLabels(m) {
		existing.Labels[k] = v
	}
	if existing.Annotations == nil {
		existing.Annotations = map[string]string{}
	}
	existing.Annotations[CMAnnotationHash] = hash
	_, err := c.client.CoreV1().ConfigMaps(c.namespace).Update(ctx, existing, metav1.UpdateOptions{})
	return err
}

func (c *ConfigMapBackend) readManifestCM(ctx context.Context, hash string) (Manifest, error) {
	cm, err := c.client.CoreV1().ConfigMaps(c.namespace).Get(ctx, CMNameFor(hash), metav1.GetOptions{})
	if err != nil {
		if apierrors.IsNotFound(err) {
			return Manifest{}, ErrNotFound
		}
		return Manifest{}, err
	}
	if cm.Annotations[CMRetiring] != "" || cm.DeletionTimestamp != nil {
		return Manifest{}, errRetiring
	}
	raw, ok := cm.Data[CMDataKey]
	if !ok || raw == "" {
		return Manifest{}, ErrNotFound
	}
	var m Manifest
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		return Manifest{}, fmt.Errorf("decode manifest from CM: %w", err)
	}
	if m.Hash != hash || cm.Annotations[CMAnnotationHash] != hash {
		return Manifest{}, errors.New("manifest hash mismatch")
	}
	return m, nil
}

func (c *ConfigMapBackend) deleteManifestCM(ctx context.Context, hash string) error {
	err := c.client.CoreV1().ConfigMaps(c.namespace).Delete(ctx, CMNameFor(hash), metav1.DeleteOptions{})
	if apierrors.IsNotFound(err) {
		return ErrNotFound
	}
	return err
}

// mergeNodeLists returns the union of a and b in order: a's entries
// first, then b's entries that aren't already present. Stable across
// callers so manifest diffs are minimal.
func mergeNodeLists(a, b []string) []string {
	seen := make(map[string]struct{}, len(a)+len(b))
	out := make([]string, 0, len(a)+len(b))
	for _, n := range a {
		if _, ok := seen[n]; ok || n == "" {
			continue
		}
		seen[n] = struct{}{}
		out = append(out, n)
	}
	for _, n := range b {
		if _, ok := seen[n]; ok || n == "" {
			continue
		}
		seen[n] = struct{}{}
		out = append(out, n)
	}
	return out
}
