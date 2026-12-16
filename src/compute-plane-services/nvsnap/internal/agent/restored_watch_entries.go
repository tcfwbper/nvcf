// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Which group and namespace restores the restored-pod watch acts on
// (restored_watch.go). A lone restore is on its own node's record
// (restore_trust.go); a rank of a group or namespace restore may run on
// any node, so the agent that drove the restore writes, for each pod it
// restored, a watch entry: one ConfigMap per restored pod in nvsnap's own
// namespace, which only agents write.
//
// The invariant: every restored instance with a published route is
// watched for as long as the route exists. So the entries are per
// restored pod, never per capture. One capture is restored into many
// instances (namespaces); when the watch read the capture's record
// (restoredPods, the last restore's pods), a second restore of the same
// capture replaced the first's pods there, and the first instance's
// engine was no longer checked while its route stayed (pass-16 review).
// The capture's record also outlives no instance: a recapture rewrites
// it, and retirement deletes it, while instances restored from it run on.
//
//   - A restore only creates or rewrites the entries of its own pods,
//     before their routes are written (or, a rank registered before its
//     restore, before the restore is declared done) and before the pods
//     are marked restored; never another pod's.
//   - An entry is removed only once its pod is proven gone: a Get of the
//     pod finds none, or another pod of its name (another UID), whatever
//     its node's state (sweepRestoredWatches). A pod whose engine died
//     has its route withdrawn and is deleted (failRestored), then its
//     entry goes.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	// restoredWatchPrefix names a watch entry: the prefix and a hash of
	// its pod's UID. Not criuGroupConfigMapPrefix: the record sweeps
	// never read an entry as a record.
	restoredWatchPrefix = "nvsnap-restored-pod-"
	// restoredWatchComponent labels the entries, for the sweep's list.
	restoredWatchComponent = "nvsnap-restored-pod"
	// restoredWatchGrace spares an entry younger than this, by its
	// creationTimestamp (the API server's clock, no agent's), from the
	// sweeps: its pod existed before its restore wrote it, so an entry
	// this old has a pod that the sweep's earlier pod list shows, unless
	// the pod is gone.
	restoredWatchGrace = 10 * time.Minute
	// restoredWatchSweepGets bounds the pod reads of one sweep, each
	// followed by at most one delete: one sweep makes at most 3 lists
	// (entries, nodes, and the caller's pods) and 2*restoredWatchSweepGets
	// other calls. What it leaves is swept the next time.
	restoredWatchSweepGets = 32
)

// restoredWatch is a restored pod's watch entry.
type restoredWatch struct {
	uid       types.UID
	record    string // the group or namespace record its restore ran under
	container string // the container restored
	namespace string
	pod       string
	node      string
	// instance is every pod of its restore, "UID/container" in slot
	// order, comma-separated; the first one's agent decides for all.
	instance string
	// A group restore's first rank may need to recover verification
	// after the commit. Bind its watch to the exact capture and attempt.
	checkpoint, attempt string
	at                  time.Time
	created             time.Time // the entry's creationTimestamp
}

// restoredWatchName is the entry name of pod uid.
func restoredWatchName(uid types.UID) string {
	h := sha256.Sum256([]byte(uid))
	return restoredWatchPrefix + hex.EncodeToString(h[:16])
}

// recordRestoredWatches writes the watch entries of pods, every pod of one
// restore under record key, in slot order: each pod's own entry only,
// created or, for a pod a restore of the same attempt recorded already,
// rewritten. Retried within groupRecordRetry; the first error that
// outlasts it is returned, and the caller does not route to the restore.
func (c *criuAutoRestorer) recordRestoredWatches(ctx context.Context, key string, pods []*corev1.Pod) error {
	if key == "" || len(pods) == 0 {
		return errors.New("a restored pod's watch entry needs its record and its pods")
	}
	members := make([]string, len(pods))
	for i, p := range pods {
		if p.UID == "" {
			return errors.New("a restored pod's watch entry needs its pod's UID")
		}
		members[i] = string(p.UID) + "/" + p.Annotations[webhook.CRIURestoreContainerAnnotation]
	}
	instance := strings.Join(members, ",")
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	at := time.Now().UTC().Format(time.RFC3339)
	for _, p := range pods {
		data := map[string]string{
			"uid": string(p.UID), "record": key, "container": p.Annotations[webhook.CRIURestoreContainerAnnotation],
			"namespace": p.Namespace, "pod": p.Name, "node": p.Spec.NodeName, "instance": instance, "at": at,
		}
		if phase, token := podClaim(p); phase == claimRestoring {
			data["attempt"] = token
			data["checkpoint"] = p.Annotations[webhook.CRIURestoreAnnotation]
		}
		name := restoredWatchName(p.UID)
		taken := false
		err := retryUntil(ctx, groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total, func() (bool, error) {
			wctx, cancel := context.WithTimeout(ctx, groupRecordWriteTimeout)
			defer cancel()
			cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: name, Labels: map[string]string{"app.kubernetes.io/component": restoredWatchComponent}}, Data: data}
			_, err := cms.Create(wctx, cm, metav1.CreateOptions{})
			if apierrors.IsAlreadyExists(err) {
				// The entry of the same pod (its name hashes the UID): a
				// retry, or another driver of the same restore. One that
				// names another pod is never rewritten: that pod would
				// lose its watch; the restore is refused instead.
				var cur *corev1.ConfigMap
				if cur, err = cms.Get(wctx, name, metav1.GetOptions{}); err == nil {
					if cur.Data["uid"] != string(p.UID) {
						taken = true
						return true, nil
					}
					cur.Data = data
					_, err = cms.Update(wctx, cur, metav1.UpdateOptions{})
				}
			}
			return err == nil, err
		})
		if err == nil && taken {
			err = errWatchNameTaken
		}
		metrics.CountRestoredWatchWrite(err == nil)
		if err != nil {
			return fmt.Errorf("pod %s/%s: %w", p.Namespace, p.Name, err)
		}
	}
	return nil
}

// errWatchNameTaken is a pod whose watch entry's name another pod's entry
// holds.
var errWatchNameTaken = errors.New("its watch entry's name is held by another pod's entry")

// restoredWatchOf returns pod uid's watch entry, false when it has none.
func (c *criuAutoRestorer) restoredWatchOf(ctx context.Context, uid types.UID) (restoredWatch, bool, error) {
	if uid == "" {
		return restoredWatch{}, false, nil
	}
	cm, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, restoredWatchName(uid), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return restoredWatch{}, false, nil
	}
	if err != nil {
		return restoredWatch{}, false, err
	}
	w := watchFrom(cm)
	if w.uid != uid || w.record == "" || w.container == "" {
		return restoredWatch{}, false, nil
	}
	return w, true, nil
}

func watchFrom(cm *corev1.ConfigMap) restoredWatch {
	d := cm.Data
	w := restoredWatch{uid: types.UID(d["uid"]), record: d["record"], container: d["container"], namespace: d["namespace"],
		pod: d["pod"], node: d["node"], instance: d["instance"], checkpoint: d["checkpoint"], attempt: d["attempt"]}
	w.at, _ = time.Parse(time.RFC3339, d["at"])
	w.created = cm.CreationTimestamp.Time
	return w
}

// sweepRestoredWatches removes the watch entries of pods proven gone (a
// Get of the pod finds none, or another UID), whatever their node's
// state; an entry younger than restoredWatchGrace by its creationTimestamp
// is never a candidate. It reads only:
//   - this node's entries whose pod is not among pods (this node's pods,
//     listed before the entries), and
//   - the entries of nodes absent from one list of the nodes (or of no
//     node): no agent sweeps those against its pods.
//
// Every agent may take the second kind; a delete bound to the entry read
// (UID and resourceVersion) lands once. One sweep makes at most
// restoredWatchSweepGets pod reads, each followed by at most one delete.
func (c *criuAutoRestorer) sweepRestoredWatches(ctx context.Context, pods []corev1.Pod, now time.Time) {
	node := c.a.config.NodeName
	onNode := make(map[types.UID]bool, len(pods))
	for i := range pods {
		onNode[pods[i].UID] = true
	}
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	list, err := cms.List(ctx, metav1.ListOptions{LabelSelector: "app.kubernetes.io/component=" + restoredWatchComponent})
	if err != nil {
		c.a.log.WithError(err).Warn("restored-pod watch: cannot list the watch entries; sweeping none this time")
		return
	}
	var mine, foreign []*corev1.ConfigMap
	for i := range list.Items {
		cm := &list.Items[i]
		if !strings.HasPrefix(cm.Name, restoredWatchPrefix) {
			continue
		}
		w := watchFrom(cm)
		if node != "" && w.node == node {
			mine = append(mine, cm)
		} else {
			foreign = append(foreign, cm)
		}
	}
	metrics.RestoredWatchEntries.Set(float64(len(mine)))
	var candidates []*corev1.ConfigMap
	for _, cm := range mine {
		if w := watchFrom(cm); !onNode[w.uid] {
			candidates = append(candidates, cm)
		}
	}
	if len(foreign) > 0 {
		nodes, err := c.a.kubeClient.CoreV1().Nodes().List(ctx, metav1.ListOptions{ResourceVersion: "0"})
		if err != nil {
			c.a.log.WithError(err).Warn("restored-pod watch: cannot list the nodes; sweeping only this node's entries this time")
		} else {
			live := make(map[string]bool, len(nodes.Items))
			for i := range nodes.Items {
				live[nodes.Items[i].Name] = true
			}
			for _, cm := range foreign {
				if w := watchFrom(cm); w.node == "" || !live[w.node] {
					candidates = append(candidates, cm)
				}
			}
		}
	}
	// By name, from just past the last entry the previous sweep read, so
	// entries whose pods live cannot take every sweep's reads: each
	// candidate is read within ceil(candidates/restoredWatchSweepGets)
	// sweeps.
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].Name < candidates[j].Name })
	c.mu.Lock()
	after := c.watchSweepCursor
	c.mu.Unlock()
	start := sort.Search(len(candidates), func(i int) bool { return candidates[i].Name > after })
	candidates = append(candidates[start:len(candidates):len(candidates)], candidates[:start]...)
	gets := 0
	for _, cm := range candidates {
		w := watchFrom(cm)
		// Young by the API server's clock, or with no creation time (never
		// one the API server returns): kept.
		if w.created.IsZero() || now.Sub(w.created) < restoredWatchGrace {
			continue
		}
		if gets == restoredWatchSweepGets {
			break
		}
		gets++
		c.mu.Lock()
		c.watchSweepCursor = cm.Name
		c.mu.Unlock()
		p, perr := c.a.kubeClient.CoreV1().Pods(w.namespace).Get(ctx, w.pod, metav1.GetOptions{})
		gone := apierrors.IsNotFound(perr) || (perr == nil && p.UID != w.uid)
		if !gone {
			continue
		}
		uid, rv := cm.UID, cm.ResourceVersion
		err := cms.Delete(ctx, cm.Name, metav1.DeleteOptions{Preconditions: &metav1.Preconditions{UID: &uid, ResourceVersion: &rv}})
		switch {
		case err == nil:
			metrics.CountRestoredWatchRemoval(true)
		case apierrors.IsNotFound(err) || apierrors.IsConflict(err):
			// Removed or rewritten since the list: left as it now is.
		default:
			metrics.CountRestoredWatchRemoval(false)
			c.a.log.WithError(err).WithField("pod", w.namespace+"/"+w.pod).Warn("restored-pod watch: cannot remove the watch entry of a pod gone; trying on the next sweep")
		}
	}
}
