// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// An agent that stops during an instance capture (a rollout sends it
// SIGTERM) takes the GPU suspend it was running with it: the instance's
// ranks may be left suspended, holding no GPU memory and serving nothing,
// while their pods read Ready. The driver owns the capture from the
// claim. Other agents, including a companion's, participate only after
// accepting a checkpoint request. An interrupted capture replaces
// the original pods.

import (
	"context"
	"encoding/json"
	"errors"
	"strconv"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/wait"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

const (
	captureMembersKey     = "captureMembers"
	captureCleanupKey     = "captureCleanup"
	captureDriverKey      = "captureDriverNode"
	captureDriverEpochKey = "captureDriverEpoch"
	captureDispatchKey    = "captureSession"
	captureEpochPrefix    = "captureEpoch."
)

// pendingCaptureCleanup distinguishes a failed capture with unfinished
// UID cleanup from a failed capture that another bundle can replace.
func pendingCaptureCleanup(d map[string]string) bool {
	return d["state"] == criuGroupStateFailed && d[nsClaimKey] != "" && d[captureCleanupKey] == d[nsClaimKey]
}

// captureMember is the original pod, even when another pod has taken
// its place by the time a restarted agent reads the claim.
type captureMember struct {
	Name string
	UID  types.UID
	Node string
}

// claimCapture writes the recovery identities in the claim itself,
// before either capture path can stop any process.
func (c *criuAutoRestorer) claimCapture(ctx context.Context, key string, drv int, members []*corev1.Pod, replaceIf ...func(map[string]string) bool) (*corev1.ConfigMap, error) {
	if len(members) == 0 {
		return nil, errors.New("no capture members")
	}
	ids := make([]captureMember, len(members))
	for i, p := range members {
		ids[i] = captureMember{Name: p.Name, UID: p.UID, Node: p.Spec.NodeName}
	}
	b, err := json.Marshal(ids)
	if err != nil {
		return nil, err
	}
	return c.takeGroupRecord(ctx, key, drv, members[0], len(members), func(d, _ map[string]string) {
		// LeaveOut can remove the elected driver from the final plan.
		d[captureMembersKey] = string(b)
		d[captureDriverKey] = c.a.config.NodeName
		d[captureDriverEpochKey] = c.a.markerEpoch()
	}, replaceIf...)
}

// captureDispatch binds a group checkpoint to the exact membership
// claimed by its driver. Only the record key and unique claim travel
// to the member, which checks both against the persisted session.
type captureDispatch struct {
	Key     string `json:"key"`
	Claim   string `json:"claim"`
	members string
}

func dispatchOf(key string, record *corev1.ConfigMap) *captureDispatch {
	return &captureDispatch{Key: key, Claim: record.Data[nsClaimKey], members: record.Data[captureMembersKey]}
}

func (c *criuAutoRestorer) markDispatch(ctx context.Context, dispatch *captureDispatch, session string) error {
	ctx, cancel := context.WithTimeout(ctx, groupRecordWriteTimeout)
	defer cancel()
	marked := false
	err := c.updateGroupRecord(ctx, dispatch.Key, func(d map[string]string) bool {
		marked = d["state"] == criuGroupStateCapturing && d[nsClaimKey] == dispatch.Claim &&
			d[captureMembersKey] == dispatch.members && d[captureDispatchKey] == "" &&
			d[captureDriverKey] == c.a.config.NodeName && d[captureDriverEpochKey] == c.a.markerEpoch()
		if marked {
			d[captureDispatchKey] = session
		}
		return marked
	})
	if err != nil {
		return err
	}
	if !marked {
		return errors.New("capture claim or membership changed before dispatch")
	}
	return nil
}

// One acknowledgement per node. Even if a checkpoint POST is delayed
// or lost, only an agent that accepted it can leave recovery work behind.
// The epoch belongs to this process and needs no cross-node clock.
func (a *Agent) acceptCapture(ctx context.Context, req CheckpointRequest) error {
	dispatch, group := req.Recovery, gpushareGroupInfo(req)
	if a.kubeClient == nil || a.config.NodeName == "" || !req.GroupFreeze || group == nil ||
		dispatch.Key == "" || dispatch.Claim == "" || req.SourcePodUID == "" {
		return errors.New("incomplete capture participant identity")
	}
	ctx, cancel := context.WithTimeout(ctx, groupRecordWriteTimeout)
	defer cancel()
	epoch := a.markerEpoch()
	accepted := false
	// All participants can race on the same resourceVersion. Allow a
	// conflict per peer before the seconds-long API error backoff.
	conflicts := wait.Backoff{Steps: min(max(group.Size, 5), 64), Duration: 50 * time.Millisecond, Jitter: 2}
	if conflicts.Steps > 32 {
		// At 50 ms per GET or PUT, 64 attempts cost 6.4 s. Jitter
		// waits over 10 to 50 ms so all 63 fit in the remaining time.
		conflicts.Duration, conflicts.Jitter = 10*time.Millisecond, 4
	}
	err := a.criuRestorer().updateRecordWithBackoff(ctx, criuGroupConfigMapName(dispatch.Key), conflicts, func(d map[string]string) bool {
		accepted = false
		if d["state"] != criuGroupStateCapturing || d[nsClaimKey] != dispatch.Claim || d[captureDispatchKey] != group.Session {
			return false
		}
		var members []captureMember
		if json.Unmarshal([]byte(d[captureMembersKey]), &members) != nil || len(members) != group.Size || group.Index < 0 || group.Index >= len(members) {
			return false
		}
		m := members[group.Index]
		if d["source"] != req.Namespace+"/"+members[0].Name || m.Name != req.PodName ||
			m.Node != a.config.NodeName || string(m.UID) != req.SourcePodUID {
			return false
		}
		if m.Node == d[captureDriverKey] {
			accepted = epoch == d[captureDriverEpochKey]
			return false
		}
		k := captureEpochPrefix + strconv.Itoa(captureNodeSlot(members, m.Node))
		if prior := d[k]; prior != "" {
			accepted = prior == epoch
			return false
		}
		d[k] = epoch
		accepted = true
		return true
	})
	if err != nil {
		return err
	}
	if !accepted {
		return errors.New("capture claim, participant or session changed")
	}
	return nil
}

func captureNodeSlot(members []captureMember, node string) int {
	for i, m := range members {
		if m.Node != "" && m.Node == node && m.UID != "" {
			return i
		}
	}
	return -1
}

func (c *criuAutoRestorer) recoverInterruptedCaptures(ctx context.Context, started time.Time) {
	a := c.a
	var cms *corev1.ConfigMapList
	// The records must be read, however long the API server takes to answer.
	if err := retryUntil(ctx, recoverRetry.first, recoverRetry.max, recoverRetry.total, func() (bool, error) {
		var err error
		cms, err = a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).List(ctx, metav1.ListOptions{LabelSelector: "app.kubernetes.io/managed-by=nvsnap"})
		if err != nil {
			a.log.WithError(err).Warn("CRIU group capture: cannot list the group records to recover interrupted captures yet; retrying")
		}
		return err == nil, err
	}); err != nil {
		return
	}
	for i := range cms.Items {
		c.recoverCapture(ctx, &cms.Items[i], started)
	}
}

// A sweep uses the same startup boundary as the initial recovery, in
// case even the failure transition could not be written at startup.
// Any node can finish an already failed claim after a partial delete.
func (c *criuAutoRestorer) recoverCapture(ctx context.Context, cm *corev1.ConfigMap, started time.Time) {
	a := c.a
	key, ok := strings.CutPrefix(cm.Name, criuGroupConfigMapPrefix)
	claim, raw := cm.Data[nsClaimKey], cm.Data[captureMembersKey]
	pending := pendingCaptureCleanup(cm.Data)
	if !ok || claim == "" || raw == "" || (!pending && (started.IsZero() || cm.Data["state"] != criuGroupStateCapturing)) {
		return
	}
	ns, _, ok := strings.Cut(cm.Data["source"], "/")
	var members []captureMember
	if !ok || ns == "" || json.Unmarshal([]byte(raw), &members) != nil || len(members) == 0 {
		return
	}
	if !pending && !a.captureInterruptedOn(cm.Data, members, started) {
		return
	}
	log := a.log.WithFields(logrus.Fields{"criuGroup": key, "pod": cm.Data["source"]})
	// Persist the pending cleanup with the failure. A sweep or a
	// second restart can finish this exact claim after a partial delete.
	same := func(d map[string]string) bool {
		return d[nsClaimKey] == claim && d[captureMembersKey] == raw && d["source"] == cm.Data["source"] &&
			d["startedAt"] == cm.Data["startedAt"] && d[captureDispatchKey] == cm.Data[captureDispatchKey] &&
			d[captureDriverKey] == cm.Data[captureDriverKey] && d[captureDriverEpochKey] == cm.Data[captureDriverEpochKey]
	}
	cleanup := false
	if err := c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		cleanup = same(d) && (pendingCaptureCleanup(d) ||
			(!pending && d["state"] == criuGroupStateCapturing && a.captureInterruptedOn(d, members, started)))
		if !cleanup || pendingCaptureCleanup(d) {
			return false
		}
		d["state"] = criuGroupStateFailed
		d[captureCleanupKey] = claim
		setFailure(d, "reason", report.Join(codeCaptureAbandoned.Safe(), report.Msg("the capturing agent restarted during the capture")))
		return true
	}); err != nil {
		log.WithError(err).Warn("CRIU group capture: cannot fail the interrupted capture's record")
		return
	}
	if !cleanup {
		return
	}
	log.Warn("CRIU group capture interrupted; replacing its original members")
	done := true
	for _, m := range members {
		if m.UID == "" || m.Name == "" {
			continue
		}
		if err := a.replaceCaptureMember(ctx, ns, m); err != nil {
			done = false
			log.WithError(err).WithField("rank", m.Name).Error("cannot replace an interrupted capture member")
		}
	}
	if done {
		if err := c.clearCaptureCleanup(ctx, dispatchOf(key, cm)); err != nil {
			log.WithError(err).Warn("CRIU group capture: cannot clear the recovery marker")
		}
	}
}

func (c *criuAutoRestorer) clearCaptureCleanup(ctx context.Context, dispatch *captureDispatch) error {
	return c.updateGroupRecord(ctx, dispatch.Key, func(d map[string]string) bool {
		if !pendingCaptureCleanup(d) || d[nsClaimKey] != dispatch.Claim || d[captureMembersKey] != dispatch.members {
			return false
		}
		delete(d, captureCleanupKey)
		delete(d, captureMembersKey)
		delete(d, captureDriverKey)
		delete(d, captureDriverEpochKey)
		delete(d, captureDispatchKey)
		for k := range d {
			if strings.HasPrefix(k, captureEpochPrefix) {
				delete(d, k)
			}
		}
		return true
	})
}

// The driver owns a local claim even before dispatch. A remote agent
// must have accepted work in a previous process. A delayed startup scan
// must never interrupt work accepted by this process.
func (a *Agent) captureInterruptedOn(data map[string]string, members []captureMember, started time.Time) bool {
	node := a.config.NodeName
	if node == "" {
		return false
	}
	driver := data[captureDriverKey]
	if driver == "" {
		driver = members[0].Node // Claims written before driver identity was recorded.
	}
	if node == driver {
		at, err := time.Parse(time.RFC3339Nano, data["startedAt"])
		return err == nil && at.Before(started)
	}
	slot := captureNodeSlot(members, node)
	epoch := data[captureEpochPrefix+strconv.Itoa(slot)]
	return slot >= 0 && data[captureDispatchKey] != "" && epoch != "" && epoch != a.markerEpoch()
}

// A replacement never inherits its predecessor's cleanup. Check both
// at read time and in the delete precondition.
func (a *Agent) replaceCaptureMember(ctx context.Context, ns string, m captureMember) error {
	b := deleteRetryBounds()
	ctx, cancel := context.WithTimeout(ctx, b.total)
	defer cancel()
	pods := a.kubeClient.CoreV1().Pods(ns)
	opts := metav1.DeleteOptions{Preconditions: &metav1.Preconditions{UID: &m.UID}}
	var terminal error
	err := retryUntil(ctx, b.first, b.max, b.total, func() (bool, error) {
		p, readErr := pods.Get(ctx, m.Name, metav1.GetOptions{})
		if readErr != nil {
			if apierrors.IsNotFound(readErr) {
				return true, nil
			}
			if !retriableAPIError(readErr) {
				terminal = readErr
				return true, nil
			}
			return false, readErr
		}
		if p.UID != m.UID || p.DeletionTimestamp != nil {
			return true, nil
		}
		// A conflict can be a concurrent write to this same pod.
		// Re-read its identity before counting it as replaced.
		deleteErr := pods.Delete(ctx, m.Name, opts)
		return deleteErr == nil || apierrors.IsNotFound(deleteErr), deleteErr
	})
	return errors.Join(err, terminal)
}
