// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// CRIU auto-restore. With CRIU as the cluster's capture method, the webhook
// admits a pod whose nvsnap.io/restore-from names a CRIU capture as its own
// restore placeholder (internal/webhook/criu_restore.go). This controller,
// on the pod's node, restores the checkpoint into it once its container
// runs. A failed restore marks the checkpoint blocked, so the webhook starts
// the pod's replacements fresh, and deletes the pod so its controller
// creates that replacement.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os/exec"
	"strconv"
	"sync"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/util/retry"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	// criuRestoreFailedConfigMap lists checkpoints that failed to restore
	// (key: checkpoint id, value: when and why).
	criuRestoreFailedConfigMap = "nvsnap-criu-restore-failed"
	// criuAutoRestoreTimeout bounds a restore, the fetch of a checkpoint
	// from another node's copy included (a rank of a large model holds
	// its GPU memory: a TB and more).
	criuAutoRestoreTimeout = 60 * time.Minute
	criuBlockedCacheTTL    = 10 * time.Second
)

// criuIsDefault reports whether CRIU is this cluster's capture method
// (chart value agent.captureMethod).
func criuIsDefault() bool { return !RootfsIsDefault() }

// criuRestoreTarget returns the checkpoint and container of a pod the
// webhook prepared for a CRIU restore, once that container runs.
func criuRestoreTarget(pod *corev1.Pod) (checkpointID, container string, ready bool) {
	checkpointID = pod.Annotations[webhook.CRIURestoreAnnotation]
	container = pod.Annotations[webhook.CRIURestoreContainerAnnotation]
	// A pod a restore runs or ran into (a restoring claim) is never a
	// target, whoever's the claim: it may hold that restore's engine
	// (restore_claim.go).
	if phase, _ := podClaim(pod); phase == claimRestoring {
		return checkpointID, container, false
	}
	if checkpointID == "" || container == "" || pod.DeletionTimestamp != nil || pod.Status.Phase != corev1.PodRunning ||
		pod.Annotations[webhook.CRIURestoredAnnotation] != "" || coldStarted(pod) {
		return checkpointID, container, false
	}
	for _, cs := range pod.Status.ContainerStatuses {
		if cs.Name == container {
			return checkpointID, container, cs.State.Running != nil
		}
	}
	return checkpointID, container, false
}

// criuReservePIDArgs raises the next pid of the pod's pid namespace above
// the dumped range. The placeholder cannot: function pods are not
// privileged. ns_last_pid applies to the writer's own pid namespace, so
// entering only that namespace is enough.
func criuReservePIDArgs(hostPID int) []string {
	return []string{"-t", strconv.Itoa(hostPID), "-p", "--", "/bin/sh", "-c",
		fmt.Sprintf("echo %d > /proc/sys/kernel/ns_last_pid", reservedPIDFloor*2)}
}

// criuAutoRestorer restores CRIU checkpoints into the placeholder pods on
// this node.
type criuAutoRestorer struct {
	a *Agent
	// bundleWaitSince: leader pod UID -> when its capture first found a
	// companion's node bundle missing (companionBundlesPending).
	bundleWaitSince sync.Map
	// agentWaitSince: leader pod UID -> when its capture first found a
	// node of the instance whose agent is not running yet.
	agentWaitSince sync.Map
	// attemptsFullSince: leader pod UID -> when its group restore first
	// found the record's attempts full (errAttemptsFull).
	attemptsFullSince sync.Map
	// bundleMissSince: placeholder pod UID/version -> when a fetch first
	// found that version on no peer, unbroken since; bundleFailingSince:
	// -> when its fetch first failed, for any reason (bundle_versions.go).
	bundleMissSince    sync.Map
	bundleFailingSince sync.Map
	// bundleServed: placeholder pod UID/version -> struct{}: a peer served
	// the version while its fetch was failing, so it exists.
	bundleServed sync.Map
	// fetchBundle fetches a bundle version from a peer; nil: the agent's
	// own (tests stub it).
	fetchBundle func(ctx context.Context, id string) error
	attempted   sync.Map // pod UID -> struct{} or *pendingLoneMark
	// runningTokens: attempt token -> struct{}, for each group restore
	// attempt this agent drives now (restoreGroup); claimSweptAt: pod UID
	// -> when its restoring claim was last checked (restore_claim.go).
	runningTokens sync.Map
	claimSweptAt  sync.Map
	// begun: attempt token -> attemptBegun, for each attempt this agent
	// began (beginAttemptToken) and still runs.
	begun sync.Map
	// leaseSeen: group key and lease key -> leaseSighting, when this agent
	// first read each lease value (leaseLive); leaseRenewed: leader UID ->
	// leaseRenewal, the last lease write of the attempt the leader drives
	// here (attemptStillCurrent). Both on this agent's monotonic clock.
	leaseSeen    sync.Map
	leaseRenewed sync.Map
	goneSince    sync.Map // restored pod UID -> when its engine was first seen gone
	seenReady    sync.Map // pod UID -> struct{}: seen Ready, so its failures are not a failed start (criu_fallback.go)
	// pendingRefusals: group key -> a structural refusal whose commit
	// failed, written again by the recovery sweep (retryRefusals).
	pendingRefusals sync.Map
	// captureDecided: leader pod UID -> struct{}: whether its instance is
	// captured is settled (captured, failed or refused), so it is not
	// held out of service for it (capture_hold.go).
	captureDecided sync.Map
	// readyObserved: pod UID -> struct{}: its start was recorded
	// (lifecycle_metrics.go); pods Ready before watchStart are not.
	readyObserved sync.Map
	// companionFailures: leader pod UID -> int: its instance's companions
	// could not be told this many times in a row (criu_group.go).
	companionFailures sync.Map
	watchStart        time.Time

	mu        sync.Mutex
	blocked   map[string]bool
	blockedAt time.Time
	// watchSweepCursor is the last watch entry the previous sweep read
	// (sweepRestoredWatches), under mu.
	watchSweepCursor string
}

func (a *Agent) startCRIUAutoRestore(ctx context.Context) error {
	if !criuIsDefault() {
		return nil
	}
	if a.kubeClient == nil || a.config.NodeName == "" {
		return fmt.Errorf("CRIU auto-restore needs the kube client and the node name")
	}
	c := a.criuRestorer()
	c.watchStart = time.Now()
	a.publishBuildInfo()
	go c.recoverInterruptedCaptures(ctx, c.watchStart)
	factory := informers.NewSharedInformerFactoryWithOptions(a.kubeClient, 30*time.Second,
		informers.WithTweakListOptions(func(o *metav1.ListOptions) { o.FieldSelector = "spec.nodeName=" + a.config.NodeName }))
	informer := factory.Core().V1().Pods().Informer()
	if _, err := informer.AddEventHandler(c.podEvents(ctx)); err != nil {
		return fmt.Errorf("CRIU auto-restore: %w", err)
	}
	go factory.Start(ctx.Done())
	go func() {
		// Records of pods deleted while no agent ran.
		if cache.WaitForCacheSync(ctx.Done(), informer.HasSynced) {
			onNode, names := map[types.UID]bool{}, map[string]bool{}
			for _, obj := range informer.GetStore().List() {
				if pod, ok := obj.(*corev1.Pod); ok {
					onNode[pod.UID] = true
					names[pod.Namespace+"/"+pod.Name] = true
				}
			}
			c.sweepRestoreRecords(onNode)
			c.sweepRestoredRoots(names)
		}
	}()
	a.log.WithField("node", a.config.NodeName).Info("CRIU auto-restore: watching this node's pods")
	return nil
}

// podEvents handles this node's pod events. An update is never filtered
// for an unchanged object: the informer's periodic resync (old == new) is
// the only event a pod waiting on a clock gets (a lapsed worker hold,
// considerWorkerHoldLapse; an expired capture hold).
func (c *criuAutoRestorer) podEvents(ctx context.Context) cache.ResourceEventHandlerFuncs {
	handle := func(obj any) {
		if pod, ok := obj.(*corev1.Pod); ok {
			c.consider(ctx, pod)
		}
	}
	return cache.ResourceEventHandlerFuncs{
		AddFunc:    handle,
		UpdateFunc: func(_, obj any) { handle(obj) },
		DeleteFunc: func(obj any) {
			if t, ok := obj.(cache.DeletedFinalStateUnknown); ok {
				obj = t.Obj
			}
			if pod, ok := obj.(*corev1.Pod); ok {
				c.forgetPod(pod)
			}
		},
	}
}

func (a *Agent) criuRestorer() *criuAutoRestorer {
	a.criuRestoreOnce.Do(func() { a.criuRestore = &criuAutoRestorer{a: a} })
	return a.criuRestore
}

func (c *criuAutoRestorer) consider(ctx context.Context, pod *corev1.Pod) {
	c.ensurePlaceholderBundles(ctx, pod)
	c.considerFallback(ctx, pod)
	c.considerReservePIDs(ctx, pod)
	// A function namespace under namespace capture (ns_capture.go) is
	// captured and restored as one unit: none of the v1 instance paths
	// act on its pods.
	ns2 := c.considerNamespace(ctx, pod)
	if !ns2 {
		c.considerCaptureHold(ctx, pod, c.considerGroupCapture(ctx, pod))
		c.considerCompanionPlaceholder(ctx, pod)
	}
	c.considerRestoringClaim(ctx, pod)
	c.considerRestored(ctx, pod)
	c.considerRestoredCondition(ctx, pod)
	c.considerColdStart(ctx, pod)
	c.considerRestoredIdentity(ctx, pod)
	c.considerRestoredStacks(ctx, pod)
	c.considerTeardown(ctx, pod)
	c.observePodReady(ctx, pod)
	// Only this agent knows which publication was interrupted. A
	// restart still takes the normal path to recover the identity.
	if value, ok := c.attempted.Load(pod.UID); ok {
		if mark, pending := value.(*pendingLoneMark); pending {
			if c.attempted.CompareAndSwap(pod.UID, mark, struct{}{}) {
				go c.retryLoneMark(ctx, pod.UID, mark)
			}
			return
		}
	}
	if c.considerRefusing(ctx, pod) {
		return
	}
	if !c.admitted(ctx, pod) {
		if !ns2 && isGroupPlaceholder(pod) {
			c.recoverOrphanedRank(ctx, pod)
		} else {
			c.recoverFailedPublication(ctx, pod)
		}
		return
	}
	c.prefetch(ctx, pod)
	if ns2 {
		return // its namespace's restore driver restores it
	}
	if isGroupPlaceholder(pod) {
		c.considerGroupRestore(ctx, pod)
		return
	}
	id, container, ready := criuRestoreTarget(pod)
	if !ready {
		return
	}
	if _, done := c.attempted.LoadOrStore(pod.UID, struct{}{}); done {
		return
	}
	go c.restore(ctx, pod.Namespace, pod.Name, pod.UID, id, container, pod.Annotations[webhook.CRIUGroupAnnotation], kubeDiscoveryRank(pod))
}

// A superseded capture authorizes no new restore, but a failed
// publication for this exact UID can still need disposal after restart.
func (c *criuAutoRestorer) recoverFailedPublication(ctx context.Context, pod *corev1.Pod) {
	id, container, ready := criuRestoreTarget(pod)
	if !ready {
		return
	}
	rec, ok := c.restoredRecordOf(pod.UID)
	if !ok || !rec.Failed || !rec.UnmarkedFailure || rec.Namespace != pod.Namespace ||
		rec.Pod != pod.Name || rec.Container != container || rec.Checkpoint != id {
		return
	}
	if _, done := c.attempted.LoadOrStore(pod.UID, struct{}{}); !done {
		go c.retryLoneMark(ctx, pod.UID, &pendingLoneMark{record: rec, group: pod.Annotations[webhook.CRIUGroupAnnotation]})
	}
}

// admitted reports whether the restorer may act on pod's restore
// annotations (restore_trust.go). A refusal permits no prefetch or
// restore, including retries. Cleanup has separate identity checks.
func (c *criuAutoRestorer) admitted(ctx context.Context, pod *corev1.Pod) bool {
	if pod.DeletionTimestamp != nil || pod.Annotations[webhook.CRIURestoredAnnotation] != "" || coldStarted(pod) {
		return true // nothing to fetch or restore; considerRestored has its own check
	}
	why, err := c.targetRefusal(ctx, pod)
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name,
		"checkpoint": pod.Annotations[webhook.CRIURestoreAnnotation], "criuGroup": pod.Annotations[webhook.CRIUGroupAnnotation]})
	if err != nil {
		log.WithError(err).Warn("CRIU restore: cannot verify the pod's restore yet; trying again on its next event")
		return false
	}
	if why != "" {
		if _, logged := c.attempted.LoadOrStore("refused/"+string(pod.UID), struct{}{}); !logged {
			log.WithField("reason", why).Warn("CRIU restore refused: the pod names a restore it may not have")
		}
		return false
	}
	return true
}

// errCheckpointUnavailable marks a restore that did not run: the
// checkpoint could not be brought to the node. It says nothing about the
// checkpoint itself.
var errCheckpointUnavailable = report.Sentinel(report.NewCode("CHECKPOINT_UNAVAILABLE"), report.Msg("the checkpoint could not be brought to this node"))

// prefetch starts fetching the checkpoint of a placeholder scheduled on
// this node, while its containers start: the restore finds it local.
func (c *criuAutoRestorer) prefetch(ctx context.Context, pod *corev1.Pod) {
	id := pod.Annotations[webhook.CRIURestoreAnnotation]
	if id == "" || pod.Annotations[webhook.CRIURestoredAnnotation] != "" || coldStarted(pod) || pod.DeletionTimestamp != nil || pod.Spec.NodeName == "" {
		return
	}
	if localCheckpointComplete(c.a.config.CheckpointDir, id) {
		return
	}
	if _, busy := c.attempted.LoadOrStore("fetch/"+id, struct{}{}); busy {
		return
	}
	go func() {
		defer c.attempted.Delete("fetch/" + id)
		fctx, cancel := context.WithTimeout(ctx, criuAutoRestoreTimeout)
		defer cancel()
		// The pod was admitted for this checkpoint (admitted): the rails
		// may copy it over the pod's own NICs (rails_netns.go).
		fctx = withRailsPod(fctx, pod.DeepCopy())
		log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "checkpoint": id})
		t0 := time.Now()
		if err := c.a.EnsureLocal(fctx, id); err != nil {
			log.WithError(err).Warn("CRIU restore: prefetch of the checkpoint failed; the restore fetches it again")
			return
		}
		log.WithField("duration", time.Since(t0).Round(time.Second).String()).Info("CRIU restore: checkpoint fetched to this node")
	}()
}

// pendingLoneMark identifies the last write of an already resumed
// worker. Retain no keeper, registrations, contexts or undo callbacks.
type pendingLoneMark struct {
	record        restoreRecord
	group, writer string
	at            time.Time
}

// retryLoneMark finishes that mark and its original provisional writer,
// or only the disposal if the worker died before the mark. The reads
// and patch share one timeout per informer event.
// Keep the latch on any mismatch. A failed read or write can be
// retried on the next event unless forgetPod removed the latch.
func (c *criuAutoRestorer) retryLoneMark(ctx context.Context, uid types.UID, m *pendingLoneMark) {
	ctx, cancel := context.WithTimeout(ctx, markRestoredRetry.total)
	defer cancel()
	revisit := func() { c.attempted.CompareAndSwap(uid, struct{}{}, m) }
	rec, ok := c.restoredRecordOf(uid)
	if !ok {
		revisit()
		return
	}
	if rec != m.record || rec.Failed && !rec.UnmarkedFailure {
		return
	}
	p, err := c.a.kubeClient.CoreV1().Pods(rec.Namespace).Get(ctx, rec.Pod, metav1.GetOptions{})
	if err != nil {
		revisit()
		return
	}
	ann := p.Annotations
	if p.UID != uid || p.DeletionTimestamp != nil || coldStarted(p) ||
		ann[webhook.CRIURestoreAnnotation] != rec.Checkpoint || ann[webhook.CRIURestoreContainerAnnotation] != rec.Container ||
		ann[webhook.CRIUGroupAnnotation] != m.group || ann[restoreClaimAnnotation] != "" {
		return
	}
	if p.Status.Phase != corev1.PodRunning {
		if p.Status.Phase != corev1.PodFailed && p.Status.Phase != corev1.PodSucceeded {
			revisit()
		}
		return
	}
	stamp := m.at.UTC().Format(time.RFC3339)
	if marked := ann[webhook.CRIURestoredAnnotation]; marked == "" {
		// A new idle container on this same pod has no restored
		// engine. A marked pod is checked by considerRestored.
		if rec.Failed || restartedAfter(p, rec.Container, m.at) {
			c.failRestored(ctx, p, restoredRef{container: rec.Container, checkpoint: rec.Checkpoint, failed: rec.Failed, unmarked: true},
				fmt.Errorf("container %s restarted after the restore", rec.Container))
			// A failed disposal retains this record. The unmarked pod
			// gets no engine watch, so retry only that disposal here.
			rec.Failed, rec.UnmarkedFailure = true, true
			if failed, ok := c.restoredRecordOf(uid); ok && failed == rec {
				c.attempted.CompareAndSwap(uid, struct{}{}, &pendingLoneMark{record: rec, group: m.group})
			}
			return
		}
		// A changed pod, including a different mark, must win the race.
		patch := map[string]any{"metadata": map[string]any{"resourceVersion": p.ResourceVersion,
			"annotations": map[string]string{webhook.CRIURestoredAnnotation: stamp}}}
		found, _, patchErr := c.a.patchPodUIDFound(ctx, rec.Namespace, rec.Pod, uid, types.MergePatchType, patch, "")
		if patchErr != nil || !found {
			revisit()
			return
		}
	} else if rec.Failed || marked != stamp {
		return
	}
	if !restoredConditionTrue(p) {
		if err = c.a.setRestoredCondition(ctx, rec.Namespace, rec.Pod, uid); err != nil {
			c.a.log.WithError(err).Warn("CRIU restore: the restored condition will be retried on the next event")
		}
	}
	if m.writer != "" {
		if err = c.updateGroupRecord(ctx, m.group, func(d map[string]string) bool {
			return recordOf(d, rec.Checkpoint) && commitProvisionalRestoredPods(d, m.writer)
		}); err != nil && !apierrors.IsNotFound(err) {
			revisit()
		}
	}
}

func (c *criuAutoRestorer) restore(ctx context.Context, ns, pod string, uid types.UID, id, container, groupKey string, kube bool) {
	defer metrics.Active("restore")()
	a := c.a
	log := a.log.WithFields(logrus.Fields{"pod": ns + "/" + pod, "checkpoint": id, "container": container})
	rctx, cancel := context.WithTimeout(ctx, criuAutoRestoreTimeout)
	defer cancel()
	// A pod event that predates an unconfirmed mark can still show
	// the placeholder. A recorded restore is revisited only if the
	// live pod still needs publication, as after an agent restart.
	if rec, recorded := c.restoredRecordOf(uid); recorded {
		// Only an unmarked disposal bypasses normal startup recovery.
		// Never replay restore or publication for that UID.
		if rec.Failed && rec.UnmarkedFailure {
			if rec.Namespace == ns && rec.Pod == pod && rec.Container == container && rec.Checkpoint == id {
				c.retryLoneMark(rctx, uid, &pendingLoneMark{record: rec, group: groupKey})
			}
			return
		}
		cur, readErr := a.kubeClient.CoreV1().Pods(ns).Get(rctx, pod, metav1.GetOptions{})
		if readErr != nil {
			c.attempted.Delete(uid)
			return
		}
		if cur.UID != uid || cur.DeletionTimestamp != nil || coldStarted(cur) || cur.Annotations[webhook.CRIURestoredAnnotation] != "" {
			return
		}
	}
	t0 := time.Now()
	ref := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: pod, UID: uid}}
	// Registrations left for after the restore (kube_discovery.go).
	var laterRegs []pendingRegistration
	// Their instance claims are released unless the publication took them
	// over (restorePublish.claims).
	routed := false
	defer func() {
		if !routed {
			a.releaseClaimsOf(context.WithoutCancel(ctx), laterRegs)
		}
	}()
	var refusedPod *corev1.Pod
	// When the restore returned: the restored mark's time.
	var finished time.Time
	err := func() error {
		if why := c.driverMismatch(rctx, groupKey); why != "" {
			// Not run, and not held against the capture: the replacement is
			// admitted under the cluster's drivers as they are now.
			return fmt.Errorf("%w: %s", errCheckpointUnavailable, why)
		}
		// Before the restore, as a group's (kube_discovery.go): a worker
		// that registers through Kubernetes is routed to only once its
		// registration names this pod.
		if kube {
			if groupKey == "" {
				return fmt.Errorf("%w: a worker that registers through Kubernetes restores only from a group record, which keeps its registration", errCheckpointUnavailable)
			}
			p, gerr := a.kubeClient.CoreV1().Pods(ns).Get(rctx, pod, metav1.GetOptions{})
			if gerr == nil && p.UID != uid {
				gerr = fmt.Errorf("pod %s/%s was replaced", ns, pod)
			}
			if gerr != nil {
				return fmt.Errorf("%w: placeholder: %w", errCheckpointUnavailable, gerr)
			}
			// A lone restore has no attempt token of its own (a group's is
			// beginAttemptToken's): this call's nonce names the attempt that
			// holds the instance claims (claimInstanceID).
			later, werr := c.writeGroupRegistrations(rctx, newGroupWriteToken(), groupKey, []*corev1.Pod{p})
			if werr != nil {
				return fmt.Errorf("%w: registrations: %w", errCheckpointUnavailable, werr)
			}
			laterRegs = later
		}
		keeper, target, ierr := c.loneIdentityBeforeRestore(rctx, ctx, groupKey, ns, pod, uid, id, log)
		if ierr != nil {
			refusedPod = target
			return ierr
		}
		req := RestoreRequest{
			CheckpointID:             id,
			PlaceholderNamespace:     ns,
			PlaceholderPodName:       pod,
			PlaceholderPodUID:        string(uid),
			VerifyPlaceholder:        true,
			PlaceholderContainerName: container,
			ReservePIDs:              true,
		}
		if keeper != nil {
			// The identity is set up for pod uid, which the wait for the
			// captured lease may have outlived: the pod is read again, and
			// the restore takes only that pod's container.
			if _, serr := c.samePlaceholder(rctx, ns, pod, uid, id); serr != nil {
				keeper.restored(serr)
				refusedPod = target
				return serr
			}
		}
		_, err := restoreForRequest(a, rctx, req)
		finished = time.Now()
		keeper.restored(err)
		if errors.Is(err, errPlaceholderReplaced) {
			// Nothing restored: refused, so the replacement is left to its
			// own restore and nothing is counted.
			refusedPod = target
			return refuseIdentity(identityRefusedError, err)
		}
		// errNotPlaceholder: the pod runs its restored engine already, an
		// agent that restarted after the restore resumed the worker and
		// before it wrote the registration and marked the pod (a pod
		// named for a restore and not cold-started runs the placeholder
		// until restored: criuRestoreTarget). It is published now, as a
		// restore that just ran is (applyRegistration updates a
		// registration written already).
		return err
	}()
	record := func(change func(map[string]string) bool) {
		if groupKey != "" {
			if err := c.updateGroupRecord(context.WithoutCancel(ctx), groupKey, change); err != nil && !apierrors.IsNotFound(err) {
				log.WithError(err).Warn("CRIU auto-restore: cannot update the group record")
			}
		}
	}
	if err == nil || errors.Is(err, errNotPlaceholder) {
		// Restored, or found restored by an earlier agent (errNotPlaceholder),
		// whose record, when it wrote one, says when.
		found := err != nil
		if found {
			log.WithError(err).Warn("CRIU auto-restore: the pod already runs its workload; publishing it, not restoring it again")
		}
		var rec restoreRecord
		recorded := false
		at, took := finished, time.Since(t0)
		if found {
			rec, recorded = c.restoredRecordOf(uid)
			took = 0 // not known
			if recorded {
				at = rec.At
			}
		}
		// Observed once: by the agent that first records the restore.
		observe := !found || !recorded
		// Restored only once its commit lands: the pod's restored mark,
		// bound to its UID (restore_publish.go). Any failure before it
		// (a route not written, the mark refused, the pod replaced or
		// gone) undoes it all in one place: its routes are withdrawn, and
		// the pod, the one this restore ran in only, is disposed of so its
		// replacement restores again; the capture is not at fault.
		pub := c.beginPublish(ctx, publishEnd{
			failed: func(cause error) {
				if observe {
					c.observeRestore(groupKey, ref, a.nodeGPU(ctx, a.config.NodeName), 1, metrics.RestoreNotRun, cause, 0, log)
				}
				log.WithError(cause).Warn("CRIU auto-restore: restored, not published; disposing of the pod so its replacement restores again")
				record(func(d map[string]string) bool { return recordFailure(d, id, false, cause) })
				a.disposeFailedPlaceholder(context.WithoutCancel(ctx), ns, pod, uid, container, log)
			},
			restored: func() {
				if observe {
					log.WithField("duration", took.Round(time.Millisecond).String()).Info("CRIU auto-restore: restored")
					c.observeRestore(groupKey, ref, a.nodeGPU(ctx, a.config.NodeName), 1, metrics.RestoreRestored, nil, took, log)
				}
			},
		}, log)
		defer pub.undoUnlessCommitted()
		pub.claims(laterRegs)
		routed = true // the publication's undo releases the claims
		if werr := pub.routes(laterRegs); werr != nil {
			return
		}
		// Before the commit, each a step with its undo: the agent's record
		// of the restore, which the restored-pod watch acts on, and the
		// group record naming the pod, which verification reads. Written
		// first, an agent that stops after the mark leaves both behind
		// for its successor; the commit is the mark alone. A record that
		// exists is the earlier agent's, kept as it is (and not undone);
		// a restore recorded failed does not verify the capture.
		if !recorded {
			rec = restoreRecord{Checkpoint: id, Container: container, Namespace: ns, Pod: pod, At: time.Now().UTC()}
			if pub.step(func() error { return writeLoneRestoreRecord(c, uid, rec) }, func() {
				if derr := dropLoneRestoreRecord(c, uid); derr != nil {
					log.WithError(derr).Warn("CRIU auto-restore: cannot drop the record of a restore that was undone")
				}
			}) != nil {
				return
			}
		}
		// Before the commit, only what its undo puts back exactly: the
		// group record's naming of the pod. The history and the cleared
		// counters, which nothing puts back, come after it.
		entry, now := string(uid)+"/"+container, time.Now()
		var writer string
		if groupKey != "" && !rec.Failed {
			// The write's token keys what it replaced: the undo takes back
			// this write, not whatever value the record holds then.
			w := newGroupWriteToken()
			wrote := false
			if pub.step(func() error {
				err := c.updateGroupRecord(context.WithoutCancel(ctx), groupKey, func(d map[string]string) bool {
					wrote = provisionalRestoredPods(d, id, entry, w, now)
					return wrote
				})
				if apierrors.IsNotFound(err) {
					return nil // no group record to name the pod in
				}
				return err
			}, func() {
				if !wrote {
					return
				}
				if uerr := c.updateGroupRecord(context.WithoutCancel(ctx), groupKey, func(d map[string]string) bool {
					return undoProvisionalRestoredPods(d, w)
				}); uerr != nil && !apierrors.IsNotFound(uerr) {
					log.WithError(uerr).Warn("CRIU auto-restore: cannot take the undone restore's pod off the group record")
				}
			}) != nil {
				return
			}
			if wrote {
				writer = w
			}
		}
		_ = pub.commit(func() error {
			markErr := a.markRestoredConfirmed(context.WithoutCancel(ctx), ns, pod, uid, at, log)
			if errors.Is(markErr, errMarkUnsettled) {
				// Keep the restore latched. Running it again could
				// adopt and revoke the serving worker's own lease.
				c.attempted.CompareAndSwap(uid, struct{}{}, &pendingLoneMark{
					record: rec, group: groupKey, writer: writer, at: at,
				})
				return fmt.Errorf("%w: %w", errCommitUnsettled, markErr)
			}
			return markErr
		}, func() {
			// Bookkeeping, after the commit: the restore's history and the
			// capture's counters cleared. A failure is logged.
			if groupKey == "" || rec.Failed {
				return
			}
			record(func(d map[string]string) bool {
				changed := writer != "" && commitProvisionalRestoredPods(d, writer)
				changed = clearRestoreCounters(d, id) || changed
				if found {
					return changed
				}
				return recordRestoreHistory(d, id, now, took, uid) || changed
			})
		})
		return
	}
	if ctx.Err() != nil {
		return // the agent stops; the next one restores the pod
	}
	if errors.Is(err, errIdentityRefused) {
		// Nothing restored, nothing held against the capture.
		if refusedPod == nil || refusedPod.UID == "" {
			refusedPod = &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: pod, UID: uid,
				Annotations: map[string]string{webhook.CRIURestoreAnnotation: id, webhook.CRIURestoreContainerAnnotation: container}}}
		}
		c.identityRefused(context.WithoutCancel(ctx), groupKey, id, []*corev1.Pod{refusedPod}, err, func() { c.attempted.Delete(uid) }, log)
		return
	}
	outcome := metrics.RestoreFailed
	fault := onFaultyGPU(err)
	switch {
	case errors.Is(err, errCheckpointUnavailable):
		outcome = metrics.RestoreNotRun
	case fault != nil:
		outcome = metrics.RestoreGPUFault
	}
	c.observeRestore(groupKey, ref, a.nodeGPU(ctx, a.config.NodeName), 1, outcome, err, 0, log)
	// What the failure leaves on the record outlives the pod, deleted
	// below (gpushare_evidence.go).
	var evidence report.Safe
	if groupKey != "" {
		evidence = a.podEvidence(context.WithoutCancel(ctx), ns, pod, uid, log)
	}
	recordFailed := func(change func(map[string]string) bool) { record(withRestoreEvidence(evidence, change)) }
	inPlace := false
	switch {
	case errors.Is(err, errNIXLResumeUnavailable):
		// The node's, not the checkpoint's nor the configuration's: not a
		// stall (recordFailure). The pod starts cold in place, where a
		// replacement could land on this node again.
		log.WithError(err).Warn("CRIU auto-restore refused: this node cannot resume the pod's NIXL KV connector; the pod starts cold in place")
		recordFailed(func(d map[string]string) bool { return recordFailure(d, id, false, err) })
		inPlace = a.coldInPlaceAllowed(context.WithoutCancel(ctx), ns, uid, kube, log)
	case fault != nil:
		log.WithError(err).Warn("CRIU auto-restore failed on a faulty GPU; it is not counted against the checkpoint, and the pod is deleted so its replacement restores again")
		recordFailed(func(d map[string]string) bool { return recordGPUFault(d, id, fault) })
	case errors.Is(err, errCheckpointUnavailable):
		log.WithError(err).Warn("CRIU auto-restore did not run; deleting the pod so its replacement tries again")
		recordFailed(func(d map[string]string) bool { return recordFailure(d, id, false, err) })
	case c.failedRestoreBlocks(context.WithoutCancel(ctx), groupKey, id, err, evidence, log):
		log.WithError(err).Error("CRIU auto-restore failed; blocking the checkpoint and deleting the pod so its replacement starts fresh")
		if merr := c.markFailed(context.WithoutCancel(ctx), id, err); merr != nil {
			log.WithError(merr).Error("CRIU auto-restore: could not record the failed checkpoint; its next pods will try it again")
		}
	default:
		log.WithError(err).Error("CRIU auto-restore failed; its capture was verified, so it is kept and the replacement restores from it again")
	}
	if a.disposeFailedPlaceholderIn(context.WithoutCancel(ctx), ns, pod, uid, container, inPlace, log) {
		releaseNotServing(err)
	}
}

func (a *Agent) criuFailedNamespace() string {
	if ns := a.config.RootfsCapture.CMNamespace; ns != "" {
		return ns
	}
	return "nvsnap-system"
}

// markFailed records id in the blocked list.
func (c *criuAutoRestorer) markFailed(ctx context.Context, id string, cause error) error {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	// What the agent may say of the error (its Codes and tool logs),
	// bounded to 1 KiB.
	reason := time.Now().UTC().Format(time.RFC3339) + " " + report.SafeOf(cause, codeRestoreFailed).Cut(1000).String()
	err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
		cm, err := cms.Get(ctx, criuRestoreFailedConfigMap, metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			_, err = cms.Create(ctx, &corev1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{Name: criuRestoreFailedConfigMap, Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}},
				Data:       map[string]string{id: reason},
			}, metav1.CreateOptions{})
			return err
		}
		if err != nil {
			return err
		}
		if cm.Data == nil {
			cm.Data = map[string]string{}
		}
		cm.Data[id] = reason
		_, err = cms.Update(ctx, cm, metav1.UpdateOptions{})
		return err
	})
	c.mu.Lock()
	c.blocked = nil // reread on the next check
	c.mu.Unlock()
	return err
}

// Blocked reports whether id failed to restore before. The list is read at
// most every criuBlockedCacheTTL; an unreadable list blocks nothing.
func (c *criuAutoRestorer) Blocked(ctx context.Context, id string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.blocked == nil || time.Since(c.blockedAt) > criuBlockedCacheTTL {
		m := map[string]bool{}
		cm, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, criuRestoreFailedConfigMap, metav1.GetOptions{})
		if err != nil && !apierrors.IsNotFound(err) {
			c.a.log.WithError(err).Warn("CRIU restore: cannot read the failed-checkpoint list")
			return false
		}
		if cm != nil {
			for k := range cm.Data {
				m[k] = true
			}
		}
		c.blocked, c.blockedAt = m, time.Now()
	}
	return c.blocked[id]
}

// recordCRIUCapture makes a CRIU checkpoint findable by its hash: the
// webhook reads capture records to decide how a pod with
// nvsnap.io/restore-from restores. The checkpoint stays where it is; only
// the record is written. Return the same scope for the L2 manifest.
func (a *Agent) recordCRIUCapture(ctx context.Context, hash, checkpointID string, req CheckpointRequest, image string, gpushare bool, log *logrus.Entry) map[string]string {
	scope, pod, err := a.criuCaptureScope(ctx, req)
	if err != nil {
		log.WithError(err).Warn("CRIU capture not recorded: cannot verify the source pod and namespace")
		return nil
	}
	r, ok := a.captureBackend.(checkpointstore.ManifestRecorder)
	if !ok || hash == "" {
		log.Debug("CRIU capture not recorded: no capture record store")
		return scope
	}
	// The catalog is content-addressed: a later capture of the same hash
	// keeps the first checkpoint's id. Keep the record on that checkpoint
	// too, or a restore on another node asks the catalog for an id it
	// never registered.
	if prev, err := a.captureBackend.Stat(ctx, hash); err == nil {
		if id := prev.SourcePodMeta["checkpoint_id"]; id != "" && id != checkpointID && prev.CaptureMethod == "criu" {
			log.WithFields(logrus.Fields{"hash": checkpointstore.ShortHash(hash), "recorded": id, "new": checkpointID}).
				Info("CRIU capture of an already recorded hash; restores keep using the recorded checkpoint")
			return scope
		}
	}
	m := checkpointstore.Manifest{
		Hash:          hash,
		CaptureMethod: "criu",
		CapturedAt:    time.Now().UTC(),
		SourcePodMeta: map[string]string{
			"engine": "criu", "checkpoint_id": checkpointID,
			"namespace": req.Namespace, "pod": req.PodName, "image": image, "node": a.config.NodeName,
		},
	}
	maps.Copy(m.SourcePodMeta, scope)
	if gpushare || webhook.GPUShareMounted(pod, req.ContainerName) {
		// The restore mounts the checkpoint's chunk store and the library.
		// It must also when the pod had them mounted but its processes
		// never loaded the library (their GPU state went through the CUDA
		// plugin): the dump saved those mounts, and CRIU cannot restore a
		// mount whose mountpoint the placeholder lacks ("Can't stat
		// mountpoint .../nvsnap").
		m.SourcePodMeta["gpushare"] = "true"
	}
	if id := webhook.PodBundleID(pod); id != "" {
		// ... the library of the bundle version the pod ran with.
		m.SourcePodMeta[webhook.BundleMeta] = id
	}
	if entry := a.podColdEntrypoint(ctx, pod, req.ContainerName); len(entry) > 0 {
		// A placeholder whose restore fails, in a pod nothing would
		// recreate, starts the workload in place with it.
		if b, err := json.Marshal(entry); err == nil {
			m.SourcePodMeta[webhook.ColdEntrypointMeta] = string(b)
		}
	}
	pc := pod.Annotations[webhook.ProcessConfigAnnotation]
	if pc != "" {
		// A pod restores from it only with the same process configuration
		// of the checkpointed container (of every container when the
		// request names none).
		if req.ContainerName != "" {
			pc = webhook.ProcessConfigOf(pc, req.ContainerName)
		}
		if pc != "" {
			m.SourcePodMeta[webhook.ProcessConfigMeta] = pc
		}
	}
	if req.CaptureID != "" {
		m.SourcePodMeta[checkpointstore.InstanceCaptureMetaKey] = "true"
	}
	if a.config.NodeName != "" {
		m.CapturedOnNodes = []string{a.config.NodeName}
	}
	if err := r.RecordManifest(ctx, hash, m); err != nil {
		log.WithError(err).Warn("CRIU capture not recorded; pods restoring from it will start fresh")
		return scope
	}
	log.WithFields(logrus.Fields{"hash": checkpointstore.ShortHash(hash), "checkpoint": checkpointID}).Info("CRIU capture recorded for restore")
	return scope
}

// writeLoneRestoreRecord and dropLoneRestoreRecord write and drop the
// agent's record of a lone restore into pod uid (restore_trust.go); tests
// fail them.
var (
	writeLoneRestoreRecord = func(c *criuAutoRestorer, uid types.UID, rec restoreRecord) error { return c.recordRestore(uid, rec) }
	dropLoneRestoreRecord  = func(c *criuAutoRestorer, uid types.UID) error { return c.dropRestoreRecordErr(uid) }
)

// markRestoredRetry bounds the retries of markRestored's annotation write:
// as long as a group record write (groupRecordRetry).
var markRestoredRetry = struct{ first, most, total time.Duration }{time.Second, 4 * time.Second, time.Minute}

// markRestored annotates restored placeholder ns/pod, pod uid, so a
// restarted agent does not restore into it again (and, refused, delete
// it), and lets its readiness pass (restored_condition.go). The annotation
// comes first, and the condition only once it landed: the condition makes
// the pod Ready, the pod's start is recorded from the first event that
// shows it Ready (observePodReady), which must already say the pod was
// restored, and the condition reconciler sets the condition from the
// annotation alone. A write that may pass (retriableAPIError) is tried
// again within markRestoredRetry. One that never lands is returned, with
// the condition not set: the pod never serves unmarked, and the caller
// disposes of it as a restore that failed. A condition that fails after
// the annotation is set on the pod's next event, from the annotation.
// Both writes are bound to uid (patchPodUID): a pod replaced since the
// restore ran is not marked, and is left to its own restore (nil). The
// annotation holds at, when the restore finished, which the restored-pod
// watch compares a container restart with (restoredEngineGone): a restart
// while the restore's bookkeeping ran is after the restore.
func (a *Agent) markRestored(ctx context.Context, ns, pod string, uid types.UID, at time.Time, log *logrus.Entry) error {
	if err := a.markRestoredConfirmed(ctx, ns, pod, uid, at, log); !errors.Is(err, errRankNotMarked) {
		return err
	}
	return nil
}

var errMarkUnsettled = errors.New("cannot confirm the restored mark")

// restoredMarkLanded checks the mark after a PATCH may have landed.
// A terminal response can be the reply to a retry. Check the actual
// UID and stamp before deciding whether publication must be undone.
// A read outage has a separate, bounded budget.
func (a *Agent) restoredMarkLanded(ctx context.Context, ns, name string, uid types.UID, stamp string) (bool, error) {
	ctx, cancel := context.WithTimeout(ctx, markRestoredRetry.total)
	defer cancel()
	var cur *corev1.Pod
	err := retryUntil(ctx, markRestoredRetry.first, markRestoredRetry.most, markRestoredRetry.total, func() (bool, error) {
		var readErr error
		pods := a.kubeClient.CoreV1().Pods(ns)
		cur, readErr = pods.Get(ctx, name, metav1.GetOptions{})
		if apierrors.IsNotFound(readErr) {
			// Confirm absence independently before undoing a possible commit.
			cur, readErr = pods.Get(ctx, name, metav1.GetOptions{})
		}
		return readErr == nil || apierrors.IsNotFound(readErr), readErr
	})
	if err != nil {
		return false, fmt.Errorf("%w: %w", errMarkUnsettled, err)
	}
	if cur == nil || cur.UID != uid || cur.DeletionTimestamp != nil {
		return false, errRankNotMarked
	}
	return cur.Annotations[webhook.CRIURestoredAnnotation] == stamp, nil
}

// errRankNotMarked: the pod restored into was replaced or is gone, so it
// was not marked restored (markRestoredConfirmed).
var errRankNotMarked = errors.New("the pod restored into was replaced or is gone; it is not marked restored")

// markRestoredConfirmed is markRestored that reports a pod replaced or
// gone as errRankNotMarked: nil only when the pod of UID uid carries the
// mark. A group restore is restored only when every rank is.
func (a *Agent) markRestoredConfirmed(ctx context.Context, ns, pod string, uid types.UID, at time.Time, log *logrus.Entry) error {
	return a.markRestoredWith(ctx, ns, pod, uid, at, false, log)
}

// markRankRestored is markRestoredConfirmed for a rank of a group restore:
// the mark keeps the rank's restoring claim, which only the group's
// commit releases (restoreGroup). A mark is a step of the publication,
// not its commit: until the commit lands, the claim is what lets the
// sweep end the rank when the undo cannot (considerRestoringClaim).
func (a *Agent) markRankRestored(ctx context.Context, ns, pod string, uid types.UID, at time.Time, log *logrus.Entry) error {
	return a.markRestoredWith(ctx, ns, pod, uid, at, true, log)
}

// markRestoredWith is markRestoredConfirmed; keepClaim keeps the pod's
// restore claim, which the mark otherwise replaces.
func (a *Agent) markRestoredWith(ctx context.Context, ns, pod string, uid types.UID, at time.Time, keepClaim bool, log *logrus.Entry) error {
	stamp := at.UTC().Format(time.RFC3339)
	var err error
	var found, sent bool
	writeCtx, cancel := context.WithTimeout(ctx, markRestoredRetry.total)
	defer cancel()
	rerr := retryUntil(writeCtx, markRestoredRetry.first, markRestoredRetry.most, markRestoredRetry.total, func() (bool, error) {
		// The mark replaces the restore claim (restore_claim.go), but a
		// group rank's, which only its group's commit releases.
		ann := map[string]any{webhook.CRIURestoredAnnotation: stamp}
		if !keepClaim {
			ann[restoreClaimAnnotation] = nil
		}
		patch := map[string]any{"metadata": map[string]any{"annotations": ann}}
		var tried bool
		found, tried, err = a.patchPodUIDFound(writeCtx, ns, pod, uid, types.MergePatchType, patch, "")
		sent = sent || tried
		if err != nil && retriableAPIError(err) && !errors.Is(err, errPlaceholderReplaced) && !apierrors.IsConflict(err) {
			log.WithError(err).Info("CRIU restore: cannot mark the pod restored yet; trying again")
			return false, err
		}
		return true, nil
	})
	if rerr != nil {
		err = rerr
	}
	if sent && uid != "" && (err != nil || !found) {
		landed, checkErr := a.restoredMarkLanded(ctx, ns, pod, uid, stamp)
		if checkErr != nil {
			return fmt.Errorf("mark pod %s/%s restored: %w", ns, pod, checkErr)
		}
		if landed {
			found, err = true, nil
		} else if err == nil {
			return fmt.Errorf("pod %s/%s does not carry the restored mark", ns, pod)
		}
	}
	switch {
	case errors.Is(err, errPlaceholderReplaced):
		log.WithError(err).WithField("uid", uid).Info("CRIU restore: the pod restored into was replaced; its replacement is not marked restored")
		return fmt.Errorf("pod %s/%s: %w", ns, pod, errRankNotMarked)
	case err != nil:
		log.WithError(err).Error("CRIU restore: could not mark the pod restored; its restored condition is not set")
		return fmt.Errorf("mark pod %s/%s restored: %w", ns, pod, err)
	case !found:
		log.WithField("uid", uid).Info("CRIU restore: the pod restored into is gone; nothing is marked restored")
		return fmt.Errorf("pod %s/%s: %w", ns, pod, errRankNotMarked)
	}
	if err := a.setRestoredCondition(ctx, ns, pod, uid); err != nil {
		log.WithError(err).Warn("CRIU restore: could not set the pod's restored condition; the agent sets it on the pod's next event")
	}
	return nil
}

// considerReservePIDs raises the next pid of a restore placeholder's pid
// namespace while its webhook.PIDReserveInit step waits for it, before any
// of the pod's long-lived processes start (webhook.withPIDReserve).
func (c *criuAutoRestorer) considerReservePIDs(ctx context.Context, pod *corev1.Pod) {
	if pod.Annotations[webhook.CRIURestoreAnnotation] == "" || !initRunning(pod, webhook.PIDReserveInit) {
		return
	}
	if _, done := c.attempted.LoadOrStore("reserve-pids/"+string(pod.UID), struct{}{}); done {
		return
	}
	log := c.a.log.WithField("pod", pod.Namespace+"/"+pod.Name)
	info, err := c.a.runtime.FindContainerByPod(ctx, pod.Namespace, pod.Name, webhook.PIDReserveInit)
	if err != nil || info == nil || info.PID == 0 {
		log.WithError(err).Warn("CRIU restore: cannot find the placeholder's pid-reserve step; its sidecars may take pids the restore needs")
		c.attempted.Delete("reserve-pids/" + string(pod.UID))
		return
	}
	rctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	if err := runCaptured(rctx, "nsenter", "reserve-pids", exec.CommandContext(rctx, "nsenter", criuReservePIDArgs(int(info.PID))...)); err != nil { //nolint:gosec // fixed command; the pid comes from the runtime
		log.WithError(err).Warn("CRIU restore: cannot raise the placeholder's next pid")
		c.attempted.Delete("reserve-pids/" + string(pod.UID))
		return
	}
	log.Info("CRIU restore: placeholder's pid range reserved before its sidecars start")
}

// initRunning reports whether the pod's init container name runs.
func initRunning(pod *corev1.Pod, name string) bool {
	for i := range pod.Status.InitContainerStatuses {
		if s := &pod.Status.InitContainerStatuses[i]; s.Name == name {
			return s.State.Running != nil
		}
	}
	return false
}
