// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
	"sync"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// A CRIU checkpoint holds the process's memory: its tokens, keys and
// request data. The configuration hash cannot tell two tenants apart (it
// hashes secret references, not their values), so a group record is keyed
// by the configuration and the tenant scope together, and a pod is only
// ever restored from a capture of its own scope.
//
// The scope comes from the namespace, never the pod: a pod's labels are
// the tenant's to write, the platform's namespace labels are not.

// criuScopeLabels name the namespace labels that identify the tenant
// workload, most specific first. NVCF labels each function namespace
// with its function version.
var criuScopeLabels = []string{"function-version-id", "FUNCTION_VERSION_ID"}

// Never share namespace identity between admissions, even if the caller
// reuses its context. The same name may refer to a new tenant or UID.
type admissionNamespaceKey struct {
	agent *Agent
	name  string
}

func (a *Agent) withAdmissionNamespace(ctx context.Context, ns string) context.Context {
	read := sync.OnceValues(func() (*corev1.Namespace, error) {
		return a.readAdmissionNamespace(ctx, ns)
	})
	return context.WithValue(ctx, admissionNamespaceKey{a, ns}, read)
}

func (a *Agent) readAdmissionNamespace(ctx context.Context, ns string) (*corev1.Namespace, error) {
	client := a.kubeClient.CoreV1().Namespaces()
	n, err := client.Get(ctx, ns, metav1.GetOptions{})
	// One brief outage should not pin an unseeded fallback for the
	// lifetime of a pod. Respect cancellation and server backoff.
	if err != nil && ctx.Err() == nil && transientAPIError(err) && !apierrors.IsTooManyRequests(err) {
		if _, wait := apierrors.SuggestsClientDelay(err); !wait {
			return client.Get(ctx, ns, metav1.GetOptions{})
		}
	}
	return n, err
}

// A ready seed may be mounted without another agent lookup. Recheck the
// identity after selecting a warm record. A replaced namespace must not
// receive the earlier lookup's data, even when it uses the same name.
func (a *Agent) admissionOwnerCurrent(ctx context.Context, ns string) bool {
	read, ok := ctx.Value(admissionNamespaceKey{a, ns}).(func() (*corev1.Namespace, error))
	if !ok {
		return true // Outside admission the lookup already read live state.
	}
	before, err := read()
	if err != nil {
		return false
	}
	now, err := a.readAdmissionNamespace(ctx, ns)
	if err != nil || now.DeletionTimestamp != nil || now.UID != before.UID ||
		namespaceCRIUIdentity(ns, now) != namespaceCRIUIdentity(ns, before) {
		return false
	}
	l := a.config.TenantLabel
	return l == "" || now.Labels[l] == before.Labels[l]
}

// namespaceView returns the same result (including a failure) to each
// admission lookup. Restore, capture and background work read live state.
func (a *Agent) namespaceView(ctx context.Context, ns string) (*corev1.Namespace, error) {
	if read, ok := ctx.Value(admissionNamespaceKey{a, ns}).(func() (*corev1.Namespace, error)); ok {
		return read()
	}
	return a.kubeClient.CoreV1().Namespaces().Get(ctx, ns, metav1.GetOptions{})
}

func (a *Agent) namespaceLabels(ctx context.Context, ns string) (map[string]string, error) {
	if a.kubeClient == nil || ns == "" {
		return nil, nil
	}
	n, err := a.namespaceView(ctx, ns)
	if err != nil {
		return nil, err
	}
	return n.Labels, nil
}

// criuGroupScope returns the tenant scope of namespace ns: its function
// version when the platform labelled it, else the namespace itself.
func (a *Agent) criuGroupScope(ctx context.Context, ns string) (string, error) {
	if a.kubeClient == nil {
		return criuScopeOf(ns, nil), nil
	}
	n, err := a.namespaceView(ctx, ns)
	if err != nil {
		return "", err
	}
	return namespaceCRIUIdentity(ns, n), nil
}

// criuGroupScopeFresh requires a Kubernetes client for the scope check.
func (a *Agent) criuGroupScopeFresh(ctx context.Context, ns string) (string, error) {
	if a.kubeClient == nil {
		return "", fmt.Errorf("namespace %s: no Kubernetes client to read its scope", ns)
	}
	n, err := a.kubeClient.CoreV1().Namespaces().Get(ctx, ns, metav1.GetOptions{})
	if err != nil {
		return "", err
	}
	return namespaceCRIUIdentity(ns, n), nil
}

func namespaceCRIUIdentity(ns string, n *corev1.Namespace) string {
	// Function versions intentionally share captures across deployments.
	// A namespace with no such label shares only with its own lifetime.
	scope := criuScopeOf(ns, n.Labels)
	if n.UID != "" && scope == webhook.CRIUNamespaceScope(ns) {
		scope += "/" + string(n.UID)
	}
	return scope
}

// criuCaptureScope supplies both manifests from the same verified pod,
// including deployments that use function versions without a tenant label.
func (a *Agent) criuCaptureScope(ctx context.Context, req CheckpointRequest) (map[string]string, *corev1.Pod, error) {
	if a.kubeClient == nil && a.config.TenantLabel == "" {
		return map[string]string{checkpointstore.CRIUScopeMetaKey: criuScopeOf(req.Namespace, nil)}, &corev1.Pod{}, nil
	}
	source, pod, err := a.captureSourcePod(ctx, req.Namespace, req.PodName, req.SourcePodUID)
	if err != nil {
		return nil, nil, err
	}
	scope := webhook.CRIUNamespaceScope(source.Namespace) + "/" + source.UID
	if source.Function != "" {
		scope = "function-version/" + source.Function
	}
	return map[string]string{
		checkpointstore.CRIUScopeMetaKey:    scope,
		checkpointstore.SourceTenantMetaKey: source.Tenant,
	}, pod, nil
}

func criuScopeOf(ns string, labels map[string]string) string {
	for _, l := range criuScopeLabels {
		if v := labels[l]; v != "" {
			return "function-version/" + v
		}
	}
	return webhook.CRIUNamespaceScope(ns)
}

// criuGroupKey is the group record key of a configuration (its cache URI)
// in a tenant scope.
func criuGroupKey(cacheURI, scope string) string {
	sum := sha256.Sum256([]byte(strings.TrimPrefix(cacheURI, "cache://") + "\x00" + scope))
	return hex.EncodeToString(sum[:8])
}

// lookupCRIUGroupFor is the webhook's view of the group records: the
// complete capture of uri in namespace ns's scope.
func (a *Agent) lookupCRIUGroupFor(ctx context.Context, ns, uri, processConfig string) (webhook.CRIUGroup, bool) {
	scope, err := a.criuGroupScope(ctx, ns)
	if err != nil {
		a.log.WithError(err).WithField("namespace", ns).Warn("CRIU group restore: cannot read the namespace's scope; cold start")
		return webhook.CRIUGroup{}, false
	}
	if why := a.driverGate(ctx); why != "" {
		// No restore under these drivers (driver_gate.go): GPU ranks fall
		// back to the cachedir, companions start cold.
		return webhook.CRIUGroup{}, false
	}
	key := criuGroupKeyDriver(uri, scope, a.keyDriver(ctx))
	// A configuration with an identity pool restores from a slot no pod of
	// the namespace holds (identity_pool.go); with every slot held, cold.
	if key = a.poolSlotForRestore(ctx, ns, key, processConfig); key == "" {
		return webhook.CRIUGroup{}, false
	}
	g, ok := a.lookupCRIUGroup(ctx, key)
	if ok && !a.admissionOwnerCurrent(ctx, ns) {
		return webhook.CRIUGroup{}, false
	}
	if ok {
		a.nameRecordLater(key, ns)
	}
	if ok && g.VerifyNamespace != "" && g.VerifyNamespace != ns {
		// Not verified yet: only its own instance restores from it.
		return webhook.CRIUGroup{}, false
	}
	return g, ok
}

// criuGroupAdmits reports whether pod, a rank of an instance of several
// pods, can be admitted as its rank's group restore placeholder. The restore runs once every rank of the instance
// is a placeholder, driven by rank 0, so it needs all of them created
// together and none already running:
//   - a rank replaced while the others run (a node lost, a pod deleted)
//     would wait for a restore no one starts;
//   - a StatefulSet that creates its pods in order waits for rank 0 to be
//     Ready before it creates rank 1, and rank 0's placeholder is not
//     Ready until the instance is restored.
//
// A pod of the instance that g, the record pod would restore from, lists
// as leaving (deleteInstance) is not running, whether or not its delete is
// visible yet: admission does not depend on the order of the deletes.
//
// A pod that cannot restore as a group starts cold.
func (a *Agent) criuGroupAdmits(ctx context.Context, pod *corev1.Pod, g webhook.CRIUGroup) (bool, string) {
	if time.Now().Before(g.ColdUntil[groupAttemptKey(pod)]) {
		return false, "the instance had a placeholder without a restore leader"
	}
	if c := metav1.GetControllerOf(pod); c != nil && c.Kind == "StatefulSet" && groveInstance(pod) == "" && pod.Labels[lwsGroupKeyLabel] == "" {
		sts, err := a.kubeClient.AppsV1().StatefulSets(pod.Namespace).Get(ctx, c.Name, metav1.GetOptions{})
		if err != nil {
			return false, fmt.Sprintf("cannot read StatefulSet %s: %v", c.Name, err)
		}
		if sts.Spec.PodManagementPolicy != appsv1.ParallelPodManagement {
			return false, fmt.Sprintf("StatefulSet %s creates its pods in order (%s); a group restore needs them together (Parallel)",
				c.Name, appsv1.OrderedReadyPodManagement)
		}
	}
	pods, err := a.kubeClient.CoreV1().Pods(pod.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return false, fmt.Sprintf("cannot list the instance's pods: %v", err)
	}
	// Admission is decided once, so an unreadable count fails closed: the
	// pod starts cold (grove_replicas.go).
	// A worker captured alone with its identity shares nothing it
	// restores (identity_etcd.go); the pod carries no record yet.
	if alone, err := a.identityRecordAlone(ctx, g.Key); err != nil {
		return false, err.Error()
	} else if !alone {
		if why, err := a.sharedCompanionsReason(ctx, pod, pods.Items); err != nil {
			return false, err.Error()
		} else if why != "" {
			return false, why
		}
	}
	companions := false
	for _, c := range g.Companion {
		companions = companions || c
	}
	if why, err := a.kubeSharedCompanions(ctx, pod, pods.Items, companions); err != nil {
		return false, err.Error()
	} else if why != "" {
		return false, why
	}
	now := time.Now()
	for i := range pods.Items {
		p := &pods.Items[i]
		if p.Name == pod.Name || p.DeletionTimestamp != nil || !sameInstance(pod, p) || a.leavingPod(g, p, now) {
			continue
		}
		if p.Annotations[webhook.CRIUGroupAnnotation] != "" && p.Annotations[webhook.CRIURestoredAnnotation] == "" {
			continue // another placeholder of this restore
		}
		return false, fmt.Sprintf("pod %s of the instance already runs; this pod replaces one rank", p.Name)
	}
	return true, ""
}
