// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A configuration CRIU cannot serve falls back to the caches
// (docs/design/CRIU-CAPTURE-FALLBACK.md §2.2, §2.6, §2.7):
//   - the webhook asks criuFallbackFor whether the configuration of a pod
//     it admits falls back, and for the cachedir capture of its rank;
//   - the agent marks a configuration whose pods do not start under the
//     gpushare library (considerGPUShareFailure);
//   - the agent on a fallback rank's node captures that rank's cachedir
//     into the checkpoint directory (considerFallbackCapture), and the
//     agent on the node of a pod seeded from a capture fetches it there
//     the way it fetches a checkpoint (considerFallbackFetch).

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"math/rand/v2"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/sirupsen/logrus"
	"golang.org/x/sys/unix"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/retry"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/cachedirlayout"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/fsaccess"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	// criuGroupStateGPUShareFailed is a configuration whose pods do not
	// start under the gpushare library. groupGPUShareFailureKey holds the
	// last failed start; groupGPUSharePreviousKey the state it replaced
	// ("" for a record the mark created); groupGPUShareClearedKey the
	// bundle under which the mark was cleared, because pods without the
	// library failed the same way (clearedMark: the unknown bundle as
	// unknownBundleMark, so an absent key is no bundle's).
	criuGroupStateGPUShareFailed = webhook.FallbackGPUShareFailed
	groupGPUShareFailureKey      = "gpushareFailure"
	groupGPUSharePreviousKey     = "gpusharePreviousState"
	groupGPUShareClearedKey      = "gpushareCleared"
	// groupReconfiguredKey is set on a failed record, when a pod of another
	// process configuration than a slot's was admitted, to when it was:
	// the configuration changed, and no pod of the record's falls back
	// until a capture replaces the record or a failure under the library
	// marks it again (criuFallbackFor, markFailedConfiguration).
	groupReconfiguredKey = "reconfiguredAt"
	// gpushareFailedStarts is how many failed starts of a GPU container,
	// its pod never Ready, mark the configuration.
	gpushareFailedStarts = 2

	// cachedirRecordPrefix names the record of a configuration's cachedir
	// captures, one entry set per rank: rank.<n> (capturing, complete),
	// node.<n>, startedAt.<n>, bytes.<n>.
	cachedirRecordPrefix = "nvsnap-cachedir-"
	cachedirCapturing    = "capturing"
	cachedirComplete     = "complete"
	// cachedirFormat marks a capture, and its record rank (format.<n>), as
	// holding only the compile caches (cachedirAllowed). A capture or rank
	// without it was written when the cachedir was the pod's HOME and may
	// hold its credentials: it is never served.
	cachedirFormat = cachedirlayout.ManifestFormat
	// cachedirCaptureStale is how long a rank may be capturing before
	// another pod of it may take it over.
	cachedirCaptureStale = 30 * time.Minute
	// cachedirManifestFile, beside the tree in a capture, lists what the
	// capture holds. It is written last: a capture is complete when it
	// is there and every file it lists has its size.
	cachedirManifestFile = webhook.FallbackManifestFile
)

// cachedirWarmup is how long a fallback pod serves before its cachedir is
// captured, and cachedirSettle how long its tree must stay unchanged. The
// engine's first requests finish its lazy compiles. cachedirPodsRoot is
// the kubelet's pod directory in the agent's view of the host, where a
// pod's emptyDirs are. Variables for tests.
var (
	cachedirWarmup   = 60 * time.Second
	cachedirSettle   = 20 * time.Second
	cachedirPodsRoot = "/host/var/lib/kubelet/pods"
)

func cachedirRecordName(key string) string { return cachedirRecordPrefix + key }

// criuFallbackReason is the reason a configuration falls back, from its
// group record, for an agent of node bundle version bundle and a pod of
// the namespace of UID nsUID; "" when it does not. A capture or restore
// that failed, or a workload that does not start under the library, falls
// back once CRIU will not try it again under this bundle: a new bundle
// gets one more try while attempts remain (criuGroupMaxCaptures); once
// they are spent, it falls back under every bundle. It falls back exactly
// when the agent will not capture it again (criuGroupRecaptures, as
// groupRecaptures decides it), under an unknown bundle ("") as under a
// known one: a record neither captured again nor falling back would leave
// the configuration starting cold for good.
//
// A preflight refusal froze nothing, and what it found may be of one
// deployment only (a companion admitted before a webhook fix): it falls
// back only in the namespaces whose refusal is settled (refusalRetries:
// refused under this bundle, or under another with no attempt left). A
// pod of any other namespace, a later deployment of the configuration or
// its namespace recreated under the same name, is admitted for CRIU, and
// its instance's capture runs the preflight again. An unknown nsUID ("",
// the namespace could not be read) is not another namespace: it falls
// back.
func criuFallbackReason(d map[string]string, now time.Time, bundle, nsUID string) string {
	switch d["state"] {
	case criuGroupStateFailed, criuGroupStateRestoreFailed, criuGroupStateGPUShareFailed:
	case criuGroupStateCapturing:
		if claimAbandonedAtLimit(d, now) {
			return criuGroupStateFailed
		}
		return ""
	default:
		return ""
	}
	// A refusal first: an unknown bundle ("") is a bundle like any other
	// for it (refusedIn), so its namespace falls back as its capture is
	// settled (groupRecaptures).
	if isRefusal(d) {
		if nsUID != "" && refusalRetries(d, nsUID, bundle) {
			return ""
		}
		return d["state"]
	}
	// Whatever the bundle, an unknown one ("": the legacy tree staged, or
	// a current-bundle naming no staged version) included: the agent of
	// that bundle captures again exactly when criuGroupRecaptures says so
	// (groupRecaptures), so falling back on every other record leaves each
	// one exactly one exit, never none.
	if criuGroupRecaptures(d, now, bundle) {
		return ""
	}
	return d["state"]
}

// claimAbandonedAtLimit reports a capture's claim (state capturing) past
// its capture's time with no attempt left. No agent takes it over
// (criuGroupRecaptures takes over a stale claim only while attempts
// remain), and its capture may have failed where nothing wrote the
// failure (its pods deleted, its agent restarted): the claim expires as a
// failed capture, so the configuration falls back rather than start cold
// for good (invariant 7). As a failed capture with no attempt left, it
// does so under every bundle, an unknown one included: no bundle has an
// attempt to try.
func claimAbandonedAtLimit(d map[string]string, now time.Time) bool {
	n, _ := strconv.Atoi(d["captures"])
	if n < criuGroupMaxCaptures {
		return false
	}
	started, err := time.Parse(time.RFC3339, d["startedAt"])
	return err != nil || now.Sub(started) > criuGroupCaptureTimeout+10*time.Minute
}

// refusalKeyPrefix keys, on a record of a preflight refusal, each
// namespace the preflight refused: refused.<namespace UID> = the agent
// bundle it was last refused under, "/", and the token of the agent's
// write (recordRefusal: how it knows a write whose reply was lost for its
// own). A refusal is of a namespace (by UID, so a namespace recreated
// under its old name is a new one): once recorded, a namespace is not
// preflighted again under that bundle, under another bundle only while
// attempts remain (refusalRetries), and one namespace's refusal, of
// whatever bundle, does not displace another's.
const refusalKeyPrefix = "refused."

// A refusal record holds at most refusalEntriesMax entries and
// refusalBytesMax of data (recordRefusal). At the bound the entries of
// other bundles than the writer's go first; still at it, the record is
// full under the writer's bundle (refusalsFullKey), and every namespace
// falls back under that bundle rather than be preflighted into a record
// that cannot take its refusal. An agent of another bundle preflights
// again; at the bound its refusal drops the full bundle's entries and
// mark. A ConfigMap holds 1 MiB; an entry is some 130 bytes.
const (
	refusalEntriesMax = 2048
	refusalBytesMax   = 512 << 10
	refusalsFullKey   = "refusalsFull"
)

// refusalsFull reports whether refusal record data d holds as many
// entries, or as much data, as it may.
func refusalsFull(d map[string]string) bool {
	n, bytes := 0, 0
	for k, v := range d {
		bytes += len(k) + len(v)
		if strings.HasPrefix(k, refusalKeyPrefix) {
			n++
		}
	}
	return n >= refusalEntriesMax || bytes >= refusalBytesMax
}

// isRefusal reports a record of a preflight refusal (recordRefusal: state
// failed, a reason with preflightRefusalPrefix), as opposed to a capture
// that failed.
func isRefusal(d map[string]string) bool {
	return d["state"] == criuGroupStateFailed && strings.HasPrefix(d["reason"], preflightRefusalPrefix)
}

// refusedIn reports whether refusal record d refuses the namespace of UID
// nsUID under agent bundle bundle, an unknown bundle ("") included: it is
// a bundle like any other, so a refusal under it settles its namespace
// there. A record written before refusals were keyed by namespace UID
// refuses none.
func refusedIn(d map[string]string, nsUID, bundle string) bool {
	v := d[refusalKeyPrefix+nsUID]
	return nsUID != "" && v != "" && refusalBundle(v) == bundle
}

// refusalRetries reports whether refusal record d lets an agent of bundle
// preflight an instance of the namespace of UID nsUID again. A namespace
// it never refused is preflighted, whatever attempts are left: a refusal
// froze nothing, and what it found may be of one deployment only. One it
// refused under this bundle is not (refusedIn). One it refused under
// another bundle is, while attempts remain (criuGroupMaxCaptures): each
// refusal of a namespace already refused spends one (recordRefusal), so
// agents of two bundles during a rollout preflight it a bounded number of
// times, not on every pod for good.
func refusalRetries(d map[string]string, nsUID, bundle string) bool {
	if full, ok := d[refusalsFullKey]; ok && full == bundle {
		return false // full under this bundle: fails closed (refusalsFull)
	}
	if d[refusalKeyPrefix+nsUID] == "" {
		return true
	}
	if refusedIn(d, nsUID, bundle) {
		return false
	}
	n, _ := strconv.Atoi(d["captures"])
	return n < criuGroupMaxCaptures
}

// refusalBundle is the bundle of a refused.<UID> value: before its token.
func refusalBundle(v string) string {
	b, _, _ := strings.Cut(v, "/")
	return b
}

// namespaceUID uses the admission's namespace identity or a fresh read
// outside admission. A recreated namespace needs its own preflight.
func (a *Agent) namespaceUID(ctx context.Context, ns string) (string, error) {
	n, err := a.namespaceView(ctx, ns)
	if err != nil {
		return "", err
	}
	if n.UID == "" {
		return "", fmt.Errorf("namespace %s has no UID", ns)
	}
	return string(n.UID), nil
}

// criuFallbackFor is the webhook's view: why the configuration uri falls
// back in namespace ns's scope, and the complete cachedir capture of rank
// ordinal.
//
// processConfig is the pod's (webhook.ProcessConfig). A record whose slot
// for the pod's ordinal holds another process configuration, and that a
// capture may replace (replaceableRecord), is not this configuration's
// failure: the pod does not fall back, and its instance's capture replaces
// the record. The record is marked reconfigured (groupReconfiguredKey), so
// a rank whose own slot still matches, such as a leader when a redeploy
// changed only the workers, does not fall back either: a fallback leader
// would keep its instance from ever capturing again.
func (a *Agent) criuFallbackFor(ctx context.Context, ns, uri string, ordinal int, processConfig string) (webhook.CRIUFallback, bool) {
	scope, err := a.criuGroupScope(ctx, ns)
	if err != nil {
		// No scope means no trusted key for a seed or a refusal.
		// Falling back unseeded also keeps this pod out of CRIU.
		return webhook.CRIUFallback{Reason: webhook.FallbackScope}, true
	}
	key := criuGroupKeyDriver(uri, scope, a.keyDriver(ctx))
	// The cluster's drivers keep CRIU from serving (driver_gate.go): the
	// configuration falls back whatever its record says, or with none.
	reason := ""
	if webhook.DriverFallbackRequested(ctx) || a.driverGate(ctx) != "" {
		reason = webhook.FallbackDriver
	} else {
		data, err := a.groupRecordData(ctx, key)
		if err != nil {
			if !apierrors.IsNotFound(err) {
				a.log.WithError(err).WithField("criuGroup", key).Warn("CRIU fallback: cannot read the group record")
			}
			return webhook.CRIUFallback{}, false
		}
		nsUID := ""
		if isRefusal(data) {
			// Unread, the namespace is not taken for another: it falls
			// back, and the cachedir always serves.
			if nsUID, err = a.namespaceUID(ctx, ns); err != nil {
				a.log.WithError(err).WithField("criuGroup", key).Warn("CRIU fallback: cannot read the namespace's UID for the record's refusal")
			}
		}
		reason = criuFallbackReason(data, time.Now(), a.currentBundle(), nsUID)
		// Never name or reconfigure a previous owner's record. Preserve a
		// refusal that keeps gpushare off, even when no seed can be used.
		if !a.admissionOwnerCurrent(ctx, ns) {
			if reason == "" {
				reason = webhook.FallbackScope
			}
			return webhook.CRIUFallback{Reason: reason}, true
		}
		a.nameRecordLater(key, ns)
		if reason != "" && otherConfiguration(data, ordinal, processConfig, time.Now()) {
			a.log.WithFields(logrus.Fields{"criuGroup": key, "state": data["state"]}).
				Info("CRIU fallback: the record is of another process configuration; the pod's instance captures again")
			reason = ""
			if data[groupReconfiguredKey] == "" {
				a.markReconfigured(ctx, key, ordinal, processConfig)
			}
		} else if reason != "" && data[groupReconfiguredKey] != "" && replaceableRecord(data, time.Now()) {
			a.log.WithFields(logrus.Fields{"criuGroup": key, "state": data["state"], "reconfiguredAt": data[groupReconfiguredKey]}).
				Info("CRIU fallback: a pod of another process configuration was admitted for the record; the pod's instance captures again")
			reason = ""
		}
	}
	if reason == "" {
		return webhook.CRIUFallback{}, false
	}
	fb := webhook.CRIUFallback{Reason: reason}
	// Seeded only from the generation the record names now: the one gate
	// of the pod's seed. A rank being captured again, a record of no
	// generation, or a read that fails starts the pod cold.
	rec, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, cachedirRecordName(key), metav1.GetOptions{})
	if n := strconv.Itoa(ordinal); err == nil && rec.Data["rank."+n] == cachedirComplete && rec.Data["format."+n] == cachedirFormat && rec.Data["gen."+n] != "" {
		if !a.admissionOwnerCurrent(ctx, ns) {
			return fb, true
		}
		fb.Capture, fb.Generation = webhook.FallbackCaptureID(key, ordinal), rec.Data["gen."+n]
	} else if err != nil && !apierrors.IsNotFound(err) {
		a.log.WithError(err).WithField("criuGroup", key).Warn("CRIU fallback: cannot read the rank record; the pod starts without a capture")
	}
	return fb, true
}

// otherConfiguration reports whether a record's slot for rank ordinal holds
// another process configuration than processConfig, and the record may be
// replaced by a capture of this one.
func otherConfiguration(data map[string]string, ordinal int, processConfig string, now time.Time) bool {
	slot := data[fmt.Sprintf("processConfig.%d", ordinal)]
	if slot == "" || processConfig == "" || !replaceableRecord(data, now) {
		return false
	}
	return len(webhook.ProcessConfigChanges(slot, processConfig)) > 0
}

// markReconfigured marks the failed group record of key (its instance's
// through an alias) reconfigured, if its slot for rank ordinal still holds
// another process configuration than processConfig: a failure under the
// library may have rewritten the record to processConfig since the caller
// read it (markFailedConfiguration), and that configuration's pods must
// keep falling back. A failure to mark is logged: the pods that see the
// record unmarked fall back as before.
func (a *Agent) markReconfigured(ctx context.Context, key string, ordinal int, processConfig string) {
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
		cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
		if err == nil && cm.Data["state"] == criuGroupStateAlias {
			cm, err = cms.Get(ctx, criuGroupConfigMapName(cm.Data["alias"]), metav1.GetOptions{})
		}
		if err != nil {
			return err
		}
		switch cm.Data["state"] {
		case criuGroupStateFailed, criuGroupStateRestoreFailed, criuGroupStateGPUShareFailed:
		default:
			return nil // taken over meanwhile
		}
		if !otherConfiguration(cm.Data, ordinal, processConfig, time.Now()) {
			return nil // the record now holds this pod's configuration
		}
		if cm.Data[groupReconfiguredKey] != "" {
			return nil
		}
		cm.Data[groupReconfiguredKey] = time.Now().UTC().Format(time.RFC3339)
		_, err = cms.Update(ctx, cm, metav1.UpdateOptions{})
		return err
	})
	if err != nil {
		a.log.WithError(err).WithField("criuGroup", key).Warn("CRIU fallback: cannot mark the record reconfigured; its other ranks may still fall back")
	}
}

// markFailedConfiguration makes record data d, which a failure under the
// library of pod, rank ordinal, just marked, name the pod's process
// configuration as the one that failed: unless its slot already holds it,
// every slot is dropped (they may be of a configuration that no longer
// runs; an empty slot is not compared) and the pod's written, so the configuration's next pods fall back
// instead of failing under the library again. The reconfigured mark goes:
// the record is now of the configuration that runs.
func markFailedConfiguration(d map[string]string, pod *corev1.Pod, ordinal int) {
	delete(d, groupReconfiguredKey)
	if pod == nil || pod.Annotations[webhook.ProcessConfigAnnotation] == "" {
		return
	}
	slot := d[fmt.Sprintf("processConfig.%d", ordinal)]
	if slot != "" && len(webhook.ProcessConfigChanges(slot, pod.Annotations[webhook.ProcessConfigAnnotation])) == 0 {
		return
	}
	for k := range d {
		if strings.HasPrefix(k, "processConfig.") {
			delete(d, k)
		}
	}
	size, _ := strconv.Atoi(d["size"])
	recordProcessConfig(d, ordinal, pod, gpuContainer(pod), max(size, ordinal+1))
}

// groupRecordData returns the group record of key, through its alias when
// it is one: the instance's record a rank of several configurations
// belongs to.
func (a *Agent) groupRecordData(ctx context.Context, key string) (map[string]string, error) {
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if err != nil {
		return nil, err
	}
	if cm.Data["state"] != criuGroupStateAlias {
		return cm.Data, nil
	}
	if cm, err = cms.Get(ctx, criuGroupConfigMapName(cm.Data["alias"]), metav1.GetOptions{}); err != nil {
		return nil, err
	}
	return cm.Data, nil
}

// podFallbackKey returns the group record key of a pod's own configuration
// in its namespace's scope, and its rank, from the identity the webhook
// stamped. The scope is the agent's to read, so a pod names only a key of
// its own tenant.
func (a *Agent) podFallbackKey(ctx context.Context, pod *corev1.Pod) (key string, ordinal int, err error) {
	uri := criuURI(pod)
	if uri == "" {
		return "", 0, errors.New("the pod carries no configuration")
	}
	ordinal, err = strconv.Atoi(pod.Annotations[modelvolume.CacheOrdinalAnnotation])
	if err != nil || ordinal < 0 {
		return "", 0, fmt.Errorf("the pod carries no rank: %q", pod.Annotations[modelvolume.CacheOrdinalAnnotation])
	}
	scope, err := a.criuGroupScope(ctx, pod.Namespace)
	if err != nil {
		return "", 0, err
	}
	return criuGroupKeyDriver(uri, scope, a.keyDriver(ctx)), ordinal, nil
}

// considerFallback runs the fallback's part of the agent for a pod on this
// node.
func (c *criuAutoRestorer) considerFallback(ctx context.Context, pod *corev1.Pod) {
	if pod.DeletionTimestamp != nil {
		return
	}
	if rootfsonly.IsPodReady(pod) {
		c.seenReady.Store(pod.UID, struct{}{})
	}
	c.considerGPUShareFailure(ctx, pod)
	c.considerFallbackCapture(ctx, pod)
	c.considerFallbackFetch(ctx, pod)
}

// fallbackAttempts are the attempted-map prefixes of the fallback's work
// on a pod.
var fallbackAttempts = []string{"gpushare-start/", "gpushare-first/", "gpushare-first-tries/", "cachedir-capture/", "cachedir-fetch/"}

// forgetFallback drops what the fallback kept about a deleted pod.
func (c *criuAutoRestorer) forgetFallback(uid types.UID) {
	c.seenReady.Delete(uid)
	for _, p := range fallbackAttempts {
		c.attempted.Delete(p + string(uid))
	}
}

// failedStart returns the last failed termination of the pod's GPU
// container once it has failed gpushareFailedStarts times, and the pod is
// not Ready: "" otherwise.
func failedStart(pod *corev1.Pod) report.Safe {
	name, t, failures := lastFailure(pod)
	if t == nil || failures < gpushareFailedStarts {
		return report.Safe{}
	}
	s := report.Join(report.Msg("container"), report.Name(name), report.Msg("failed"), report.Int(failures), report.Msg("times; last:"),
		kubeReasonOf(t.Reason), report.Msg(", exit code"), report.Int(t.ExitCode), report.Msg(", signal"), report.Int(t.Signal))
	// The termination message is the workload's own text: only the
	// failures it shows are kept (tenant_text.go).
	if sigs := scanText(t.Message); len(sigs) > 0 {
		s = report.Join(s, report.Msg("; its termination message shows"), signaturesSafe(sigs))
	}
	return s
}

// terminationMessageMax bounds a container's termination message in a
// failure.
const terminationMessageMax = 512

// lastFailure is the pod's GPU container, its last failed termination and
// how many times it has failed; nil when it has not failed or the pod is
// Ready.
func lastFailure(pod *corev1.Pod) (name string, last *corev1.ContainerStateTerminated, failures int) {
	name = gpuContainer(pod)
	if name == "" || rootfsonly.IsPodReady(pod) {
		return name, nil, 0
	}
	for i := range pod.Status.ContainerStatuses {
		cs := &pod.Status.ContainerStatuses[i]
		if cs.Name != name {
			continue
		}
		t := cs.LastTerminationState.Terminated
		failures = int(cs.RestartCount)
		if cur := cs.State.Terminated; cur != nil && (cur.ExitCode != 0 || cur.Signal != 0) {
			t = cur
			failures++
		}
		if t == nil || (t.ExitCode == 0 && t.Signal == 0) {
			return name, nil, 0
		}
		return name, t, failures
	}
	return name, nil, 0
}

// killedFromOutside is whether a termination is a SIGKILL its process did
// not choose and the kernel's OOM killer did not send: the kubelet's, as
// a probe failed, or another's.
func killedFromOutside(t *corev1.ContainerStateTerminated) bool {
	return t != nil && (t.ExitCode == 137 || t.Signal == int32(syscall.SIGKILL)) && t.Reason != "OOMKilled"
}

// kubeletKillEventsTimeout bounds the read of a pod's events.
const kubeletKillEventsTimeout = 5 * time.Second

// killEventSlack is how long after a run's end its kill's event may be
// stamped: the kubelet records it as it stops the container.
const killEventSlack = 5 * time.Second

// kubeletKill is why the kubelet killed container of pod in its failed
// run t, from the pod's events: the "Killing" (e.g. "Container main failed
// liveness probe, will be restarted") and the probe failure before it (its
// signatures only: its message quotes the probe's output; eventShapeOf)
// that happened during t, from its start to
// its end (killEventSlack after it); "" when no event of t says so or the
// events cannot be read. Exit code 137 alone does not tell a probe's kill
// from any other SIGKILL, and an earlier run's kill is not t's.
func (a *Agent) kubeletKill(ctx context.Context, pod *corev1.Pod, container string, t *corev1.ContainerStateTerminated) report.Safe {
	if a.kubeClient == nil || t == nil || t.StartedAt.IsZero() || t.FinishedAt.IsZero() {
		return report.Safe{}
	}
	during := func(e *corev1.Event) bool {
		// A repeated event keeps its first and its last time: it belongs to
		// t when any of it falls in t's run.
		first, last := e.FirstTimestamp.Time, eventTime(e)
		if first.IsZero() {
			first = last
		}
		return !last.Before(t.StartedAt.Time) && !first.After(t.FinishedAt.Add(killEventSlack))
	}
	ctx, cancel := context.WithTimeout(ctx, kubeletKillEventsTimeout)
	defer cancel()
	evs, err := a.kubeClient.CoreV1().Events(pod.Namespace).List(ctx, metav1.ListOptions{FieldSelector: "involvedObject.uid=" + string(pod.UID)})
	if err != nil {
		a.log.WithError(err).WithField("pod", pod.Namespace+"/"+pod.Name).Debug("cannot read the pod's events for why it was killed")
		return report.Safe{}
	}
	fieldPath := "spec.containers{" + container + "}"
	var killing, unhealthy *corev1.Event
	for i := range evs.Items {
		e := &evs.Items[i]
		if e.InvolvedObject.UID != pod.UID || e.InvolvedObject.FieldPath != fieldPath || !during(e) {
			continue
		}
		switch e.Reason {
		case "Killing":
			if killing == nil || eventTime(e).After(eventTime(killing)) {
				killing = e
			}
		case "Unhealthy":
			if unhealthy == nil || eventTime(e).After(eventTime(unhealthy)) {
				unhealthy = e
			}
		}
	}
	if killing == nil {
		return report.Safe{}
	}
	// Their messages are kept only as tenant_text.go keeps an event's: as
	// signatures (a probe's Killing names the probe's kind; the probe
	// failure's message quotes the probe's output).
	why := report.Join(report.Msg("the kubelet:"), eventShapeOf(killing).Safe())
	if unhealthy != nil && !eventTime(unhealthy).After(eventTime(killing)) {
		why = report.Join(why, report.Msg(", after"), eventShapeOf(unhealthy).Safe())
	}
	return why.Cut(terminationMessageMax)
}

// eventTime is when an event last happened.
func eventTime(e *corev1.Event) time.Time {
	switch {
	case !e.LastTimestamp.IsZero():
		return e.LastTimestamp.Time
	case !e.EventTime.IsZero():
		return e.EventTime.Time
	default:
		return e.FirstTimestamp.Time
	}
}

// considerGPUShareFailure marks the configuration of a pod that does not
// start under the gpushare library, and deletes the pod so its replacement
// is admitted without it; and clears the mark when a pod admitted without
// the library fails the same way.
func (c *criuAutoRestorer) considerGPUShareFailure(ctx context.Context, pod *corev1.Pod) {
	if pod.Annotations[webhook.CRIURestoreAnnotation] != "" || pod.Annotations[webhook.CRIUGroupAnnotation] != "" {
		return // a placeholder: a failed restore is the restorer's
	}
	if _, seen := c.seenReady.Load(pod.UID); seen {
		return
	}
	c.logFirstFailedRun(ctx, pod)
	failure := failedStart(pod)
	if failure.IsZero() {
		return
	}
	withLib := c.a.gpushareEnabledFor(pod)
	without := pod.Annotations[webhook.FallbackReasonAnnotation] == webhook.FallbackGPUShareFailed && !withLib
	if !withLib && !without {
		return
	}
	attempt := "gpushare-start/" + string(pod.UID)
	if _, done := c.attempted.LoadOrStore(attempt, struct{}{}); done {
		return
	}
	// Once per pod: the events say why a SIGKILL came, which its exit code
	// does not.
	if name, t, _ := lastFailure(pod); killedFromOutside(t) {
		if why := c.a.kubeletKill(ctx, pod, name, t); !why.IsZero() {
			failure = report.Join(failure, report.Msg(";"), why)
		}
	}
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "failure": failure.String()})
	key, ordinal, err := c.a.podFallbackKey(ctx, pod)
	if err != nil {
		log.WithError(err).Info("gpushare: a pod failed to start; its configuration cannot be named, so it is not marked")
		return
	}
	// A failure to read or write the record is tried again on the pod's
	// next event.
	retryLater := func() { c.attempted.Delete(attempt) }
	// An unknown bundle ("": the legacy tree, or a current-bundle naming
	// no staged version) is a bundle like any other: its mark makes the
	// configuration fall back there, and a known bundle tries the library
	// again (criuGroupRecaptures).
	bundle := c.a.currentBundle()
	log = log.WithField("criuGroup", key)
	// A pod on a faulty GPU fails with the library or without it: its
	// failure says nothing about the library, either way.
	if onFaultyGPU(c.a.onPodGPUFault(ctx, pod, gpuContainer(pod), report.New(codeGPUShareFailed, failure), log)) != nil {
		log.Warn("gpushare: the pod failed on a faulty GPU; that says nothing about the library, so its configuration is left as it is")
		return
	}
	if without {
		cleared, err := c.clearGPUShareFailed(ctx, key, bundle, failure, c.a.gpushareFailureEvidence(ctx, pod, log))
		switch {
		case err != nil:
			retryLater()
			log.WithError(err).Warn("gpushare: cannot clear the configuration's mark")
		case cleared:
			log.Warn("gpushare: the pod fails without the library as it did with it; the library was not the cause, so the configuration gets it again")
		}
		return
	}
	// The evidence, and the agent's own scan of the log below, are read
	// within one failureEvidenceBudget: the pod is replaced only after.
	ectx, ecancel := context.WithTimeout(ctx, failureEvidenceBudget)
	defer ecancel()
	evidence := c.a.gpushareFailureEvidence(ectx, pod, log)
	marked, err := c.markGPUShareFailed(ctx, key, bundle, failure, evidence, pod, ordinal)
	if err != nil {
		retryLater()
		log.WithError(err).Warn("gpushare: cannot mark the configuration; the pod is left as it is")
		return
	}
	c.a.nameRecordLater(key, pod.Namespace)
	if !marked {
		return
	}
	c.observeGPUShareFailed(ctx, pod, log)
	if !podRecreatedOnDelete(pod) {
		// Deleted, it would just be gone. Left as it is, it goes on as it
		// would without nvsnap; its configuration's next pods start
		// without the library.
		log.Warn("gpushare: the pod never started under the library; its configuration falls back to the cachedir without it. Nothing would recreate the pod, so it is left as it is")
		return
	}
	log.Warn("gpushare: the pod never started under the library; its configuration falls back to the cachedir without it, and the pod is replaced")
	// Its logs go with it: where the failed run's was and what it showed,
	// into the agent's.
	// Read whole, or as much as gpushareFirstLogTries reads, a delay
	// apart, get within the same budget: the pod, and its log, are gone
	// next, and the pod informer's handler waits. None is tried once the
	// evidence spent it.
	var reads runLogReads
	for try := 1; ectx.Err() == nil && !c.a.logFailedRunSignatures(ectx, pod, gpuContainer(pod), log, "gpushare: the failed run's log, before the pod is replaced", &reads, try >= gpushareFirstLogTries); try++ {
		select {
		case <-ectx.Done():
		case <-time.After(gpushareFirstLogDelay):
		}
	}
	if err := c.a.deletePodRetrying(ctx, pod.Namespace, pod.Name, pod.UID); err != nil {
		log.WithError(err).Warn("gpushare: cannot delete the pod; its replacement will be admitted without the library")
	}
}

// markGPUShare records on group record data d that the configuration does
// not start under the library with bundle. A usable record (its pods
// restore and never start under the library), one being captured, or one
// whose mark was cleared under bundle, is left alone.
func markGPUShare(d map[string]string, bundle string, failure report.Safe, now time.Time) bool {
	if recordUsable(d) || d[groupGPUShareClearedKey] == clearedMark(bundle) {
		return false
	}
	switch d["state"] {
	case "", criuGroupStateFailed, criuGroupStateRestoreFailed:
		d[groupGPUSharePreviousKey] = d["state"]
	case criuGroupStateGPUShareFailed:
		if d[groupAgentBundleKey] == bundle {
			setFailure(d, groupGPUShareFailureKey, failure)
			return true
		}
	case criuGroupStateCapturing:
		started, err := time.Parse(time.RFC3339, d["startedAt"])
		if err == nil && now.Sub(started) <= criuGroupCaptureTimeout+10*time.Minute {
			return false
		}
		d[groupGPUSharePreviousKey] = criuGroupStateFailed
	default:
		return false
	}
	d["state"], d[groupAgentBundleKey] = criuGroupStateGPUShareFailed, bundle
	setFailure(d, groupGPUShareFailureKey, failure)
	return true
}

// unknownBundleMark is how a clear (groupGPUShareClearedKey) records the
// unknown bundle (""): no valid bundle id holds '(' (validBundleID), and
// an absent key, which reads as "", is then no bundle's. Were it "", a
// record never cleared would read as cleared under the unknown bundle,
// and a failed start under the library there would never be marked.
const unknownBundleMark = "(unknown)"

// clearedMark is the groupGPUShareClearedKey value of a clear under
// bundle.
func clearedMark(bundle string) string {
	if bundle == "" {
		return unknownBundleMark
	}
	return bundle
}

// clearGPUShare undoes the mark of bundle on d.
func clearGPUShare(d map[string]string, bundle string, failure report.Safe) bool {
	if d["state"] != criuGroupStateGPUShareFailed || d[groupAgentBundleKey] != bundle {
		return false
	}
	d["state"] = d[groupGPUSharePreviousKey]
	if d["state"] == "" {
		// The mark made the record: it records nothing else.
		d["state"] = criuGroupStateFailed
	}
	d[groupGPUShareClearedKey] = clearedMark(bundle)
	setFailure(d, groupGPUShareFailureKey, report.Join(codeGPUShareCleared.Safe(), report.Msg("without the library too:"), failure))
	delete(d, groupGPUSharePreviousKey)
	return true
}

// markGPUShareFailed marks the group record of key (its instance's
// through an alias), creating it when there is none, and keeps the failed
// pod's evidence (gpushare_evidence.go) and process configuration
// (markFailedConfiguration; pod is rank ordinal) with the mark.
func (c *criuAutoRestorer) markGPUShareFailed(ctx context.Context, key, bundle string, failure, evidence report.Safe, pod *corev1.Pod, ordinal int) (bool, error) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	target := key
	if cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{}); err == nil && cm.Data["state"] == criuGroupStateAlias {
		target = cm.Data["alias"]
	} else if apierrors.IsNotFound(err) {
		d := map[string]string{}
		markGPUShare(d, bundle, failure, time.Now())
		keepEvidence(d, evidence)
		markFailedConfiguration(d, pod, ordinal)
		_, err := cms.Create(ctx, &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}},
			Data:       d,
		}, metav1.CreateOptions{})
		if err == nil {
			return true, nil
		}
		if !apierrors.IsAlreadyExists(err) {
			return false, err
		}
	} else if err != nil {
		return false, err
	}
	marked := false
	err := c.updateGroupRecord(ctx, target, func(d map[string]string) bool {
		marked = markGPUShare(d, bundle, failure, time.Now())
		if marked {
			keepEvidence(d, evidence)
			markFailedConfiguration(d, pod, ordinal)
		}
		return marked
	})
	return marked, err
}

// clearGPUShareFailed clears the mark of bundle on the group record of key
// (its instance's through an alias), keeping the failed pod's evidence
// (gpushare_evidence.go) beside the one the mark kept.
func (c *criuAutoRestorer) clearGPUShareFailed(ctx context.Context, key, bundle string, failure, evidence report.Safe) (bool, error) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	target := key
	cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if cm.Data["state"] == criuGroupStateAlias {
		target = cm.Data["alias"]
	}
	cleared := false
	err = c.updateGroupRecord(ctx, target, func(d map[string]string) bool {
		cleared = clearGPUShare(d, bundle, failure)
		if cleared {
			putEvidence(d, groupFallbackEvidenceKey, evidence)
		}
		return cleared
	})
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	return cleared, err
}

// cachedirAllows reports whether rel (slash-separated, under the
// cachedir) is in a compile cache (webhook.CachedirCompileDirs, the only
// subtrees a capture holds) or, for a directory, on the way to one.
//
// A seed (nvsnap-helper seed) keeps its generations at the top of the
// cachedir (cachedirlayout.GenerationRoot), outside every compile cache:
// nothing of a seed is ever inside one, and a name in a compile cache is
// the engine's, whatever its prefix.
func cachedirAllows(rel string, dir bool) bool {
	for _, a := range webhook.CachedirCompileDirs {
		if rel == a || strings.HasPrefix(rel, a+"/") || (dir && (rel == "." || strings.HasPrefix(a, rel+"/"))) {
			return true
		}
	}
	return false
}

// cachedirManifest is what a cachedir capture holds, under its tree: the
// regular files with their sizes, the directories (empty ones included)
// and the symbolic links, which a fetch from another node does not carry.
//
// Root is where the capture's engine mounts the cachedir, and Resolved
// the place each link resolved to there when it was captured
// (cachedirlayout.ResolveLink), which the seed writes it as.
type cachedirManifest struct {
	Format   string            `json:"format,omitempty"`
	Files    []cachedirFile    `json:"files"`
	Dirs     []string          `json:"dirs,omitempty"`
	Links    map[string]string `json:"links,omitempty"`
	Root     string            `json:"root,omitempty"`
	Resolved map[string]string `json:"resolved,omitempty"`
	Bytes    int64             `json:"bytes"`
	Node     string            `json:"node,omitempty"`
	At       time.Time         `json:"capturedAt"`
	// Gen is the generation of the manifest this writer wrote (the
	// digest of the bytes it wrote, cachedirGeneration), carried from the
	// write: never read back from the directory, which an installer may
	// have replaced since. Not in the file.
	Gen string `json:"-"`
}

type cachedirFile struct {
	Path string `json:"path"`
	Size int64  `json:"size"`
}

// checkCachedirManifest is the helper's own check of a manifest
// (cachedirlayout.CheckManifest): the agent never records or serves as
// complete a capture that the seed would refuse, such as a compile cache
// that is a link to another cache.
func checkCachedirManifest(man cachedirManifest) error {
	m := cachedirlayout.Manifest{Format: man.Format, Dirs: man.Dirs, Links: man.Links, Root: man.Root, Resolved: man.Resolved}
	for _, f := range man.Files {
		m.Files = append(m.Files, cachedirlayout.ManifestFile{Path: f.Path, Size: f.Size})
	}
	if err := cachedirlayout.CheckManifest(m, cachedirlayout.Consumers()); err != nil {
		return fmt.Errorf("the seed would refuse this capture: %w", err)
	}
	return nil
}

// cachedirWrite is what a write of a cachedir rank record came to, once
// settled (writeCachedirRecord).
type cachedirWrite int

const (
	// cachedirLanded: the record holds what this writer wrote.
	cachedirLanded cachedirWrite = iota
	// cachedirOther: the record holds another writer's state (a takeover),
	// or nothing of this writer's to write; nothing of this write is there.
	cachedirOther
	// cachedirUnknown: whether the write landed is not known within the
	// bound (the write and every read-back failed). Never a "no".
	cachedirUnknown
)

func (w cachedirWrite) String() string {
	return [...]string{"landed", "other", "unknown"}[w]
}

// cachedirJudgement is a writer's reading of the record as it is now.
type cachedirJudgement int

const (
	judgeLanded cachedirJudgement = iota // what the writer wrote is there
	judgeWrite                           // the writer's to write: not there yet
	judgeOther                           // another writer's, or nothing to write
)

// cachedirWriteAttempts bounds the reads and writes of one record write,
// and cachedirWriteBackoff, doubled to cachedirWriteBackoffMax, is the wait
// after a failed one (0.5+1+2+4+8 s: about 15 s of API trouble before an
// outcome is unknown). cachedirSettleEvery is how often a capturer whose
// record write is unknown asks again. Not measured: chosen to outlast an
// API server restart or a dropped connection, not a long outage.
// A conflict is not an error: another rank's writer changed the record,
// which tens of ranks of one configuration share. Conflicts have their own
// budget, cachedirConflictAttempts, each after a jittered wait of up to
// cachedirConflictWait, as retry.DefaultRetry waited before (10 ms).
// Variables for tests.
var (
	cachedirWriteAttempts    = 6
	cachedirWriteBackoff     = 500 * time.Millisecond
	cachedirWriteBackoffMax  = 8 * time.Second
	cachedirSettleEvery      = time.Minute
	cachedirConflictAttempts = 64
	cachedirConflictWait     = 20 * time.Millisecond
)

// writeCachedirRecord writes key's cachedir rank record by compare-and-swap
// and settles every write whose outcome is not known by reading the record
// back: an error from a write is not a "no". The API server may have
// committed a write whose response was lost (a timeout, a dropped
// connection, a proxy's 5xx).
//
// judge reads the record as it is now (an absent record as empty), told
// whether a write of this writer may have landed since it was last read
// (wrote): judgeLanded ends with cachedirLanded, judgeOther with
// cachedirOther, and judgeWrite has change applied and the record written
// (created when absent). A conflict reads the record again at once; any
// other error reads it again after a backoff. After cachedirWriteAttempts
// reads or writes, the outcome is cachedirUnknown with the last error.
func (a *Agent) writeCachedirRecord(ctx context.Context, key string, judge func(d map[string]string, wrote bool) cachedirJudgement, change func(d map[string]string)) (cachedirWrite, error) {
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	name := cachedirRecordName(key)
	var last error
	wrote, conflicts, absentRead := false, 0, false
	wait := cachedirWriteBackoff
	for i := 0; i < cachedirWriteAttempts; i++ {
		if last != nil {
			select {
			case <-time.After(wait):
			case <-ctx.Done():
				return cachedirUnknown, errors.Join(last, ctx.Err())
			}
			wait = min(2*wait, cachedirWriteBackoffMax)
		}
		rec, err := cms.Get(ctx, name, metav1.GetOptions{})
		exists := err == nil
		if apierrors.IsNotFound(err) && wrote && !absentRead {
			// Absent after a write of this writer that may have landed:
			// read once more before it is believed.
			absentRead, last = true, err
			continue
		}
		if apierrors.IsNotFound(err) {
			rec = &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: name, Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}}}
		} else if err != nil {
			last = err
			continue
		}
		if rec.Data == nil {
			rec.Data = map[string]string{}
		}
		switch judge(rec.Data, wrote) {
		case judgeLanded:
			return cachedirLanded, nil
		case judgeOther:
			return cachedirOther, nil
		}
		change(rec.Data)
		if exists {
			_, err = cms.Update(ctx, rec, metav1.UpdateOptions{})
		} else {
			_, err = cms.Create(ctx, rec, metav1.CreateOptions{})
		}
		switch {
		case err == nil:
			return cachedirLanded, nil
		case apierrors.IsConflict(err) || apierrors.IsAlreadyExists(err):
			// Read again soon, on the conflicts' own budget. Not known to
			// be unwritten: a retried PUT meets its own commit (wrote).
			wrote, last = true, nil
			if conflicts++; conflicts >= cachedirConflictAttempts {
				// A conflict can be committed (a PUT retried by the client
				// meets its own first commit): one more read judges it
				// before the write is called contended.
				if out, ok := a.judgeCachedirRecordOnce(ctx, name, judge); ok {
					return out, nil
				}
				i = cachedirWriteAttempts // out of the loop: unknown
				continue
			}
			i--
			if cachedirConflictWait > 0 {
				time.Sleep(time.Duration(rand.Int64N(int64(cachedirConflictWait))))
			}
		default:
			wrote, last = true, err // may have landed: the next read settles it
		}
	}
	if last == nil {
		// Out of the conflict budget, and the last read did not hold this
		// write: a judge that knows its own write by what it carries (the
		// claim's token, the complete's generation) would have settled it.
		last = fmt.Errorf("%w (%d conflicts)", errCachedirContended, conflicts)
	}
	return cachedirUnknown, fmt.Errorf("the write of record %s is not settled after %d attempts: %w", name, cachedirWriteAttempts, last)
}

// judgeCachedirRecordOnce reads the record once and judges it as a
// write that may have landed: true with the outcome when the judge
// settles it (landed or another's), false when the write is still to do
// or the read failed.
func (a *Agent) judgeCachedirRecordOnce(ctx context.Context, name string, judge func(d map[string]string, wrote bool) cachedirJudgement) (cachedirWrite, bool) {
	rec, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, name, metav1.GetOptions{})
	d := map[string]string{}
	switch {
	case err == nil:
		if rec.Data != nil {
			d = rec.Data
		}
	case !apierrors.IsNotFound(err):
		return cachedirUnknown, false
	}
	switch judge(d, true) {
	case judgeLanded:
		return cachedirLanded, true
	case judgeOther:
		return cachedirOther, true
	}
	return cachedirUnknown, false
}

// errCachedirContended: a record write ran out of its conflict budget,
// its last read not holding it. A claim knows its own by its token, so a
// claim that ends so is not in the record and is asked again
// (cachedirClaimAgain).
var errCachedirContended = errors.New("the record changed at every write, none of these landed")

// cachedirClaimAgain: a claim that failed with err may succeed when the
// pod is asked again: one that ran out of its conflict budget, its token
// not in the record. A claim not settled otherwise is not, and goes
// stale if it landed.
func cachedirClaimAgain(err error) bool {
	return errors.Is(err, errCachedirContended)
}

// claimCachedirRank makes this node the capturer of rank ordinal of key's
// cachedir: it creates the record or takes the rank over when nobody
// captured it or its capture went stale. It returns the claim's token,
// which the end of this capture must name (endCachedirRank); "" when
// another node holds or completed it. A claim whose write is not settled
// (writeCachedirRecord) is an error: nothing is captured, and a claim
// that did land goes stale.
func (c *criuAutoRestorer) claimCachedirRank(ctx context.Context, key string, ordinal int, now time.Time) (string, error) {
	n := strconv.Itoa(ordinal)
	node, stamp := c.a.config.NodeName, now.UTC().Format(time.RFC3339)
	// This claim's own token: a claim in the record carrying it is this
	// claim's, whatever the API answered. A write can be committed and
	// still come back as a conflict (client-go retries a PUT answered
	// 5xx with Retry-After, and the retry meets the first one's commit),
	// so whether this claim wrote is never judged by the answers.
	nonce := strconv.FormatUint(rand.Uint64(), 16)
	out, err := c.a.writeCachedirRecord(ctx, key, func(d map[string]string, _ bool) cachedirJudgement {
		if d["rank."+n] == cachedirCapturing && d["claim."+n] == nonce {
			return judgeLanded
		}
		switch d["rank."+n] {
		case cachedirComplete:
			if d["format."+n] == cachedirFormat && d["gen."+n] != "" {
				return judgeOther
			} // else captured when the cachedir was HOME, or with no generation (never seeded): captured again
		case cachedirCapturing:
			started, err := time.Parse(time.RFC3339, d["startedAt."+n])
			if err == nil && now.Sub(started) < cachedirCaptureStale {
				return judgeOther
			}
		}
		return judgeWrite
	}, func(d map[string]string) {
		d["rank."+n], d["node."+n], d["startedAt."+n], d["claim."+n] = cachedirCapturing, node, stamp, nonce
		delete(d, "bytes."+n)
		delete(d, "format."+n)
		delete(d, "gen."+n)
	})
	if out == cachedirUnknown {
		return "", fmt.Errorf("claim rank %d: %w", ordinal, err)
	}
	if out != cachedirLanded {
		return "", nil
	}
	return nonce, nil
}

// cachedirClaimHeld is nil while the rank is still capturing under this
// writer's claim (token): a claim gone stale may have been taken over,
// and the other writer's capture finished, while this writer waited.
func (c *criuAutoRestorer) cachedirClaimHeld(ctx context.Context, key string, ordinal int, token string) error {
	rec, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, cachedirRecordName(key), metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("%w: read the rank record: %v", errCachedirRetry, err)
	}
	if n := strconv.Itoa(ordinal); token == "" || rec.Data["rank."+n] != cachedirCapturing || rec.Data["claim."+n] != token {
		return errCachedirNotOwner
	}
	return nil
}

// errCachedirNotOwner: the rank is no longer this writer's claim.
var errCachedirNotOwner = errors.New("the rank is no longer this writer's claim; nothing is written")

// endCachedirRank records the end of the capture of rank ordinal that
// claimed it with token (claimCachedirRank): complete with its bytes and
// generation (the digest of its manifest, cachedirGeneration), or
// released for another pod to capture. Only the claim holding token is
// ended: a later claim of the rank, of this node or another, is not this
// capture's, and a delayed end never writes through it. The write is
// settled by reading the record back (writeCachedirRecord):
//   - cachedirLanded: complete, the record holds this claim with gen; a
//     release, the rank no longer holds this claim;
//   - cachedirOther: the rank was taken over; nothing is recorded, and the
//     capture is not the rank's;
//   - cachedirUnknown (with err): not known. Asked again, it settles: a
//     record that already says what this end writes is cachedirLanded.
func (c *criuAutoRestorer) endCachedirRank(ctx context.Context, key string, ordinal int, token string, bytes int64, gen string, ok bool) (cachedirWrite, error) {
	n := strconv.Itoa(ordinal)
	return c.a.writeCachedirRecord(ctx, key, func(d map[string]string, wrote bool) cachedirJudgement {
		mine := token != "" && d["claim."+n] == token
		switch {
		case ok && mine && d["rank."+n] == cachedirComplete && d["format."+n] == cachedirFormat && d["gen."+n] == gen:
			return judgeLanded
		case mine && d["rank."+n] == cachedirCapturing:
			return judgeWrite
		case !ok && wrote && !mine:
			return judgeLanded
		}
		return judgeOther
	}, func(d map[string]string) {
		if ok {
			d["rank."+n], d["bytes."+n] = cachedirComplete, strconv.FormatInt(bytes, 10)
			d["format."+n] = cachedirFormat
			if gen != "" {
				d["gen."+n] = gen
			} else {
				delete(d, "gen."+n)
			}
			return
		}
		delete(d, "rank."+n)
		delete(d, "node."+n)
		delete(d, "startedAt."+n)
		delete(d, "claim."+n)
		delete(d, "gen."+n)
	})
}

// cachedirSource is the host path, in the agent's view, of a pod's
// cachedir emptyDir: its root, which a container of the pod mounts whole.
// Every subPath mount of the volume must be a view of a whole mount in its
// own container (the webhook's cachedir/<sub> mounts, cacheDirSubdirMounts):
// one that is not (an engine mounting a subtree of the volume as its
// cachedir, whatever a sidecar mounts) is not the tree the seed and the env
// follow, and the volume is not read. Nor is it read when a container
// mounts anything else under a whole mount of it (rootfsonly.Unshadowed,
// the rule of election, capture and seed): the container does not see
// the volume's tree there, and the capture would hold what it never read.
func cachedirSource(pod *corev1.Pod) (string, error) {
	for i := range pod.Spec.Volumes {
		v := &pod.Spec.Volumes[i]
		if v.Name != webhook.CacheDirVolumeName {
			continue
		}
		if v.EmptyDir == nil {
			return "", fmt.Errorf("volume %s is not an emptyDir", v.Name)
		}
		mounted, whole := false, false
		for _, c := range pod.Spec.Containers {
			var wholes []string
			for _, vm := range c.VolumeMounts {
				if vm.Name == v.Name && vm.SubPath == "" && vm.SubPathExpr == "" {
					wholes = append(wholes, path.Clean(vm.MountPath))
					if !rootfsonly.Unshadowed(c.VolumeMounts, v.Name, "", vm.MountPath) {
						return "", fmt.Errorf("volume %s is mounted at %s in %s with another mount under it", v.Name, vm.MountPath, c.Name)
					}
				}
			}
			for _, vm := range c.VolumeMounts {
				if vm.Name != v.Name {
					continue
				}
				mounted, whole = true, whole || vm.SubPath == "" && vm.SubPathExpr == ""
				if vm.SubPath == "" && vm.SubPathExpr == "" {
					continue
				}
				if vm.SubPathExpr != "" || !slices.ContainsFunc(wholes, func(w string) bool { return path.Join(w, vm.SubPath) == path.Clean(vm.MountPath) }) {
					return "", fmt.Errorf("volume %s is mounted at %s in %s as a subtree, not as a view of the whole volume", v.Name, vm.MountPath, c.Name)
				}
			}
		}
		if mounted && !whole {
			return "", fmt.Errorf("volume %s is mounted only at subPaths", v.Name)
		}
		return filepath.Join(cachedirPodsRoot, string(pod.UID), "volumes", "kubernetes.io~empty-dir", v.Name), nil
	}
	return "", fmt.Errorf("the pod has no %s volume", webhook.CacheDirVolumeName)
}

// cachedirMountRoot is where the engine sees the cachedir volume's root:
// the path of the GPU container's whole mount of it, or of the first
// container's that has one; "" when no container mounts it whole (none
// reads it through a link then). A link of the capture is resolved as the
// engine resolves it, from there (cachedirlayout.ResolveLink).
func cachedirMountRoot(pod *corev1.Pod) string {
	main := gpuContainer(pod)
	at := ""
	for _, c := range pod.Spec.Containers {
		for _, vm := range c.VolumeMounts {
			if vm.Name != webhook.CacheDirVolumeName || vm.SubPath != "" || vm.SubPathExpr != "" || !path.IsAbs(vm.MountPath) {
				continue
			}
			if c.Name == main {
				return path.Clean(vm.MountPath)
			}
			if at == "" {
				at = path.Clean(vm.MountPath)
			}
		}
	}
	return at
}

// considerFallbackCapture captures the cachedir of a fallback pod's rank
// once the pod has served for the warm-up and its tree has settled.
func (c *criuAutoRestorer) considerFallbackCapture(ctx context.Context, pod *corev1.Pod) {
	if pod.Annotations[webhook.FallbackReasonAnnotation] == "" || pod.Annotations[webhook.FallbackCaptureAnnotation] != "" ||
		!rootfsonly.IsPodReady(pod) {
		return
	}
	if _, busy := c.attempted.LoadOrStore("cachedir-capture/"+string(pod.UID), struct{}{}); busy {
		return
	}
	go func() {
		again, err := c.captureFallbackRank(ctx, pod)
		log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name})
		if err != nil {
			log.WithError(err).Warn("CRIU fallback: cachedir capture failed")
		}
		if again {
			c.attempted.Delete("cachedir-capture/" + string(pod.UID))
		}
	}()
}

// captureFallbackRank captures the pod's rank. again reports a capture
// that may succeed on a later event (the tree was still changing).
func (c *criuAutoRestorer) captureFallbackRank(ctx context.Context, pod *corev1.Pod) (again bool, err error) {
	if pod.Annotations[webhook.FallbackReasonAnnotation] == webhook.FallbackNSCold {
		return c.captureNSColdRank(ctx, pod) // nscold_cachedir.go
	}
	defer metrics.Active("checkpoint")()
	key, ordinal, err := c.a.podFallbackKey(ctx, pod)
	if err != nil {
		return false, err
	}
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "criuGroup": key, "rank": ordinal})
	rec, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, cachedirRecordName(key), metav1.GetOptions{})
	if n := strconv.Itoa(ordinal); err == nil && rec.Data["rank."+n] == cachedirComplete && rec.Data["format."+n] == cachedirFormat && rec.Data["gen."+n] != "" {
		// Another pod of the rank was captured (a rank complete with no
		// generation is never seeded, so it is captured again). Asked again on the pod's
		// next event: a capture found unusable on read is released
		// (invalidateCachedirCapture), and this pod may then capture it.
		return true, nil
	}
	src, err := cachedirSource(pod)
	if err != nil {
		return false, err
	}
	at := cachedirMountRoot(pod)
	select {
	case <-time.After(cachedirWarmup):
	case <-ctx.Done():
		return false, ctx.Err()
	}
	before, err := treeSignature(src)
	if err != nil {
		return true, err
	}
	select {
	case <-time.After(cachedirSettle):
	case <-ctx.Done():
		return false, ctx.Err()
	}
	if after, err := treeSignature(src); err != nil || after != before {
		log.Info("CRIU fallback: the cachedir is still changing; capturing on a later event")
		return true, err
	}
	checkedFiles, err := cachedirlayout.BeforeCheck(ctx, src)
	if err != nil {
		return !errors.Is(err, cachedirlayout.ErrCredentialAlias), err
	}
	if denied, derr := c.a.cachedirDenials(ctx, pod); derr != nil {
		return true, derr
	} else if len(denied) > 0 {
		log.WithField("env", denialNames(denied)).Warn("CRIU fallback: the pod points env into the cachedir where a credential may be kept; not capturing it")
		return false, nil
	}
	token, err := c.claimCachedirRank(ctx, key, ordinal, time.Now())
	if err != nil || token == "" {
		// A claim that lost every race on the shared record wrote
		// nothing: the pod is asked again on a later event.
		return cachedirClaimAgain(err), err
	}
	id := webhook.FallbackCaptureID(key, ordinal)
	afterCachedirClaim(key)
	start := time.Now()
	release := func(why string) {
		// Unknown: a release that did not land leaves the rank capturing
		// until it goes stale (cachedirCaptureStale) and is claimed again.
		if out, err := c.endCachedirRank(context.WithoutCancel(ctx), key, ordinal, token, 0, "", false); out == cachedirUnknown {
			log.WithError(err).Warn("CRIU fallback: cannot release the rank " + why)
		}
	}
	// Written, not marked: the generation is recorded first, and only a
	// generation the record names is ever marked ready (S3).
	man, err := c.a.writeCheckedCachedirCapture(src, at, id, checkedFiles, func() error {
		if err := c.cachedirClaimHeld(ctx, key, ordinal, token); err != nil {
			return err
		}
		if denied, derr := c.a.cachedirDenials(ctx, pod); derr != nil {
			return derr
		} else if len(denied) > 0 {
			return fmt.Errorf("a process of the pod now points %v into the cachedir; nothing is captured", denialNames(denied))
		}
		return nil
	})
	if err != nil {
		c.observeCachedirCapture(ctx, pod, 0, err, time.Since(start), log)
		release("")
		return errors.Is(err, errCachedirChanged) || errors.Is(err, errCachedirRetry), err
	}
	// The rank is recorded complete only with the generation this writer
	// wrote, carried from its write (man.Gen): the directory may hold
	// another by now (a fetch installed between the write and here), and
	// a release judged on another generation must never match it.
	gen := man.Gen
	if err := beforeCachedirRecord(id); err != nil || gen == "" {
		c.a.dropUnmarkedCachedir(id, gen)
		release("claim")
		return true, fmt.Errorf("the capture's generation is not known (%q): %w", gen, err)
	}
	// An error from the record write is not a "no" (writeCachedirRecord):
	// a write whose outcome stays unknown keeps the capture, unmarked, and
	// is asked again until it settles. Only a takeover drops it. Meanwhile
	// a pod of this node admitted with gen has it marked by the held path
	// (publishHeldCachedir), which marks only the generation the record
	// names.
	end, err := c.endCachedirRank(context.WithoutCancel(ctx), key, ordinal, token, man.Bytes, gen, true)
	for end == cachedirUnknown {
		log.WithError(err).WithField("capture", id).Warn("CRIU fallback: not known whether the rank is recorded complete; the capture is kept unmarked and the record asked again")
		cachedirRecordUnsettled(id, gen)
		select {
		case <-time.After(cachedirSettleEvery):
		case <-ctx.Done():
			return false, fmt.Errorf("record the rank complete: %w", errors.Join(err, ctx.Err()))
		}
		end, err = c.endCachedirRank(context.WithoutCancel(ctx), key, ordinal, token, man.Bytes, gen, true)
	}
	if end == cachedirOther {
		// Not the rank's: never marked, and gone from the node.
		c.a.dropUnmarkedCachedir(id, gen)
		log.WithField("capture", id).Info("CRIU fallback: the rank was taken over while it was captured; the capture is dropped")
		return false, nil
	}
	if err := c.a.publishCachedirOf(id, gen); err != nil {
		// Recorded but not markable here: released, for another pod (or
		// this one once it is forgotten) to capture. Not asked again: a
		// failure that lasts would rewrite the whole cachedir on every
		// event of the pod.
		c.a.invalidateCachedirCapture(id, gen, err)
		return false, fmt.Errorf("mark the capture ready: %w", err)
	}
	if c.a.config.CatalogURL != "" {
		rctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
		if _, err := c.a.registerCheckpointInCatalog(rctx, id, pod.Namespace, pod.Name, gpuContainer(pod), "", man.Bytes, time.Since(start).Seconds(), false, CatalogInfo{}); err != nil {
			log.WithError(err).Warn("CRIU fallback: cannot register the capture; other nodes cannot fetch it")
		} else if err := c.a.registerAsPeer(rctx, id); err != nil {
			log.WithError(err).Warn("CRIU fallback: cannot advertise this node as the capture's source")
		}
		cancel()
	}
	log.WithFields(logrus.Fields{"capture": id, "bytes": man.Bytes, "files": len(man.Files), "elapsed": time.Since(start).Round(time.Millisecond)}).
		Info("CRIU fallback: captured the rank's cachedir")
	c.observeCachedirCapture(ctx, pod, man.Bytes, nil, time.Since(start), log)
	return false, nil
}

// publishCachedirOf marks capture id ready on this node with generation
// gen, the one its writer wrote and its rank record names, under the
// capture's directory lock; a directory holding anything else is refused
// (publishCachedirLocked).
func (a *Agent) publishCachedirOf(id, gen string) error {
	defer lockCachedirDir(id)()
	return a.publishCachedirLocked(id, gen)
}

// dropUnmarkedCachedir removes what this node's writer put in capture id's
// directory, under its lock, if it is still generation gen, the one the
// writer wrote ("" for any: a write that left no manifest): a capture its
// rank never recorded.
func (a *Agent) dropUnmarkedCachedir(id, gen string) {
	defer lockCachedirDir(id)()
	dir := filepath.Join(a.config.CheckpointDir, id)
	if held, err := cachedirGeneration(dir); gen != "" && (err != nil || held != gen) {
		return
	}
	if err := a.withdrawCachedirReady(id); err != nil {
		return
	}
	dropCachedirContent(dir)
}

// beforeCachedirRecord runs between a capture's write and its record; a
// test makes it fail, takes the rank over, or installs a fetch there.
var beforeCachedirRecord = func(string) error { return nil }

// afterCachedirClaim is a test hook: the claim of key's rank has landed.
var afterCachedirClaim = func(string) {}

// cachedirRecordUnsettled runs each time a capturer's record write of
// generation gen of capture id is unknown, before it asks again; a test
// looks at the node then.
var cachedirRecordUnsettled = func(id, gen string) {}

// treeSignature summarizes a tree for the settle check: its entries,
// bytes and latest modification or status change.
func treeSignature(root string) (string, error) {
	var files, bytes, latest int64
	err := filepath.WalkDir(root, func(_ string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		files++
		if info.Mode().IsRegular() {
			bytes += info.Size()
		}
		if t := info.ModTime().UnixNano(); t > latest {
			latest = t
		}
		if st, ok := info.Sys().(*syscall.Stat_t); ok && st.Ctim.Nano() > latest {
			latest = st.Ctim.Nano()
		}
		return nil
	})
	return fmt.Sprintf("%d/%d/%d", files, bytes, latest), err
}

// writeCachedirCapture copies the cachedir at src into capture id under
// the checkpoint directory, in place (a pod on this node may mount the
// directory already), with owners and modes; the manifest last. The pod
// can write src while it is read, so it is read through an os.Root: no
// path resolves outside it. Its symbolic links are recorded in the
// manifest only, never made in the checkpoint directory, which the peers
// serve; the seed makes them in the pod's own cachedir. Each is recorded
// with the place the kernel resolves it to from where it is, the cachedir
// mounted at at (the engine's path of it, cachedirMountRoot).
//
// What it holds is decided by identity, not by name: no file with more
// than one link (it may be a credential anywhere in the volume). safe is
// asked again once the copy is done; an error from it, or a tree that
// changed while it was copied, keeps nothing; nil asks nothing more.
// It holds the capture's directory lock (cachedir_fetch.go) and marks
// nothing ready: captureCachedir does both.
func (a *Agent) writeCachedirCapture(src, at, id string, safe func() error) (cachedirManifest, error) {
	return a.writeCheckedCachedirCapture(src, at, id, nil, safe)
}

func (a *Agent) writeCheckedCachedirCapture(src, at, id string, files cachedirlayout.Files, safe func() error) (cachedirManifest, error) {
	defer lockCachedirDir(id)()
	return a.writeCachedirCaptureLocked(src, at, id, files, safe)
}

// writeCachedirCaptureLocked is writeCachedirCapture under the capture's
// directory lock, which the caller holds.
func (a *Agent) writeCachedirCaptureLocked(src, at, id string, files cachedirlayout.Files, safe func() error) (cachedirManifest, error) {
	// Judged under the lock before anything is withdrawn: a writer whose
	// claim was taken over while it waited (another writer's capture may
	// be in the directory by now) removes nothing.
	var refusal error
	if safe != nil {
		refusal = safe()
		if errors.Is(refusal, errCachedirNotOwner) || errors.Is(refusal, errCachedirRetry) {
			return cachedirManifest{}, refusal
		}
	}
	// The capture it replaces goes, its ready marker first: a marker that
	// stays keeps the capture it names, and nothing is captured.
	if err := a.withdrawCachedirReady(id); err != nil {
		return cachedirManifest{}, errors.Join(refusal, fmt.Errorf("withdraw the ready marker: %w", err))
	}
	if refusal != nil {
		// The owner still retires the old capture. Never start a new
		// copy: the process pointing to a credential may exit before
		// the final check, leaving the credential in the tree.
		dropCachedirContent(filepath.Join(a.config.CheckpointDir, id))
		return cachedirManifest{}, refusal
	}
	man, err := a.copyCachedirCapture(src, at, id, files, safe)
	if err != nil {
		// Nothing of a refused or failed capture stays on the node.
		dir := filepath.Join(a.config.CheckpointDir, id)
		_ = os.RemoveAll(filepath.Join(dir, webhook.FallbackCaptureTree))
		_ = os.Remove(filepath.Join(dir, "."+cachedirManifestFile+".tmp"))
	}
	return man, err
}

// copyCachedirCapture is writeCachedirCapture but for the withdrawal of
// the ready marker before it and the removal of what it copied when it
// fails.
func (a *Agent) copyCachedirCapture(src, at, id string, files cachedirlayout.Files, safe func() error) (cachedirManifest, error) {
	dir := filepath.Join(a.config.CheckpointDir, id)
	tree := filepath.Join(dir, webhook.FallbackCaptureTree)
	_ = os.Remove(filepath.Join(dir, cachedirManifestFile))
	if err := os.RemoveAll(tree); err != nil {
		return cachedirManifest{}, err
	}
	root, err := os.OpenRoot(src)
	if err != nil {
		return cachedirManifest{}, err
	}
	defer func() { _ = root.Close() }()
	// The tree must not change from here until the copy is done: what
	// was judged safe before it is what is copied.
	before, err := treeState(src)
	if err != nil {
		return cachedirManifest{}, vanishedIsChanged(err)
	}
	man := cachedirManifest{Format: cachedirFormat, Links: map[string]string{}, Root: at, Resolved: map[string]string{},
		Node: a.config.NodeName, At: time.Now().UTC()}
	beforeCachedirWalk()
	err = fs.WalkDir(root.FS(), ".", func(rel string, d fs.DirEntry, walkErr error) error {
		// A credential file a tool keeps is never captured, wherever it is
		// (cachedirlayout.CredentialFile): a login sets no env to judge.
		if dir := d != nil && d.IsDir(); !cachedirAllows(rel, dir) || rel != "." && cachedirlayout.CredentialFile(rel) {
			if dir {
				return fs.SkipDir
			}
			return nil
		}
		if walkErr != nil {
			return walkErr
		}
		info, err := root.Lstat(rel)
		if err != nil {
			return err
		}
		if !files.Unchanged(rel, info) {
			return nil
		}
		dst := filepath.Join(tree, filepath.FromSlash(rel))
		switch {
		case info.IsDir():
			if err := os.MkdirAll(dst, 0o755); err != nil {
				return err
			}
			if rel != "." {
				man.Dirs = append(man.Dirs, rel)
			}
		case info.Mode()&os.ModeSymlink != 0:
			target, err := root.Readlink(rel)
			if err != nil {
				return err
			}
			man.Links[rel] = target
			// What the kernel resolves it to in the engine's view, read
			// now on the live tree: the one meaning the seed gives it.
			if at == "" {
				return nil
			}
			if r, ok := cachedirlayout.ResolveLink(root, at, rel); ok {
				man.Resolved[rel] = r
			}
			return nil
		case info.Mode().IsRegular():
			n, err := copyConfinedFile(root, rel, dst, info)
			if err != nil {
				return err
			}
			if n < 0 {
				return nil // refused, or no longer a regular file
			}
			man.Files = append(man.Files, cachedirFile{Path: rel, Size: n})
			man.Bytes += n
		default:
			return nil // sockets, fifos: nothing an engine reads back
		}
		keepOwner(dst, info)
		return nil
	})
	if err != nil {
		return cachedirManifest{}, vanishedIsChanged(err)
	}
	if after, serr := treeState(src); serr != nil || !maps.Equal(after, before) {
		return cachedirManifest{}, errors.Join(errCachedirChanged, serr)
	}
	if safe != nil {
		if serr := safe(); serr != nil {
			return cachedirManifest{}, serr
		}
	}
	if err := checkCachedirManifest(man); err != nil {
		return cachedirManifest{}, err
	}
	b, err := json.Marshal(man)
	if err != nil {
		return cachedirManifest{}, err
	}
	tmp := filepath.Join(dir, "."+cachedirManifestFile+".tmp")
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return cachedirManifest{}, err
	}
	if err := os.Rename(tmp, filepath.Join(dir, cachedirManifestFile)); err != nil {
		return cachedirManifest{}, err
	}
	sum := sha256.Sum256(b)
	man.Gen = hex.EncodeToString(sum[:])
	return man, nil
}

// entryState is what treeState records of one entry: any change to it
// (replaced, retargeted, written, renamed over) changes the record.
type entryState struct {
	id           inode
	mode         fs.FileMode
	size         int64
	mtime, ctime int64
	target       string
}

// treeState records every entry of the tree at root by path, for the
// capture's check that the tree did not change while it was taken.
func treeState(root string) (map[string]entryState, error) {
	out := map[string]entryState{}
	err := filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		onCachedirStateEntry(p)
		info, err := d.Info()
		if err != nil {
			return err
		}
		e := entryState{id: inodeOf(info), mode: info.Mode(), size: info.Size(), mtime: info.ModTime().UnixNano()}
		if st, ok := info.Sys().(*syscall.Stat_t); ok {
			e.ctime = st.Ctim.Nano()
		}
		if info.Mode()&fs.ModeSymlink != 0 {
			rel, err := filepath.Rel(root, p)
			if err != nil {
				return err
			}
			if e.target, err = os.Readlink(p); err != nil {
				return err
			}
			if cachedirlayout.CredentialLink(filepath.ToSlash(rel), e.target) {
				return cachedirlayout.ErrCredentialAlias
			}
		}
		out[p] = e
		return nil
	})
	return out, err
}

// errCachedirChanged is a cachedir that changed while it was captured:
// nothing is captured, and a later event tries again.
var errCachedirChanged = report.Sentinel(report.NewCode("CACHEDIR_CHANGED"), report.Msg("the cachedir changed while it was captured"))

// vanishedIsChanged makes err, when an entry it names no longer exists (the
// engine deleted it while the tree was read), a tree that changed.
func vanishedIsChanged(err error) error {
	if errors.Is(err, fs.ErrNotExist) {
		return errors.Join(errCachedirChanged, err)
	}
	return err
}

// beforeCachedirWalk runs between the resolution of the denied paths and
// the walk; a test hook.
var beforeCachedirWalk = func() {}

// onCachedirStateEntry runs as treeState reaches each entry, before it
// reads the entry; a test hook.
var onCachedirStateEntry = func(string) {}

// cachedirProcRoot lists the node's processes; "" is the host's /proc
// (/host/proc when the agent mounts it there). A variable for tests.
var cachedirProcRoot = ""

func procRootForCachedir() string {
	if cachedirProcRoot != "" {
		return cachedirProcRoot
	}
	if _, err := os.Stat("/host/proc"); err == nil {
		return "/host/proc"
	}
	return "/proc"
}

type cachedirLauncher struct {
	cwd string
	env []corev1.EnvVar
}

func hasLaunchReferences(c *corev1.Container) bool {
	return len(c.EnvFrom) > 0 || slices.ContainsFunc(c.Env, func(e corev1.EnvVar) bool { return e.ValueFrom != nil })
}

// The runtime retains the environment used at creation, including envFrom
// keys, even after exec. Never infer their absence from surviving processes
// or from today's contents of the Secret. The values stay local to the
// path checks. A restarted container cannot vouch for its predecessor.
func (a *Agent) cachedirLauncherPaths(ctx context.Context, pod *corev1.Pod, c *corev1.Container) ([]webhook.CachedirDenial, cachedirLauncher) {
	if a.runtime != nil && hasLaunchReferences(c) {
		statuses := slices.Concat(pod.Status.InitContainerStatuses, pod.Status.ContainerStatuses)
		for i := range statuses {
			st := &statuses[i]
			if st.Name != c.Name || st.RestartCount != 0 || st.LastTerminationState.Terminated != nil {
				continue
			}
			_, id, ok := strings.Cut(st.ContainerID, "://")
			if !ok || id == "" {
				break
			}
			spec, err := a.runtime.ContainerSpec(ctx, id)
			if err != nil || spec == nil || spec.Process == nil || !filepath.IsAbs(spec.Process.Cwd) {
				break
			}
			if env, valid := cachedirLaunchEnv(spec.Process.Env); valid {
				cwd := spec.Process.Cwd
				return webhook.CachedirJudge(c.VolumeMounts, env, cwd), cachedirLauncher{cwd: cwd, env: env}
			}
			break
		}
	}
	// The spec-only check refuses unresolved login paths, including
	// unprefixed Secret imports when the runtime cannot attest the keys.
	m := webhook.Mutator{Kube: a.kubeClient}
	denied, env := m.CachedirLauncherPaths(ctx, pod.Namespace, c)
	return denied, cachedirLauncher{cwd: c.WorkingDir, env: env}
}

func cachedirLaunchEnv(entries []string) ([]corev1.EnvVar, bool) {
	env := make([]corev1.EnvVar, 0, len(entries))
	seen := make(map[string]bool, len(entries))
	for _, entry := range entries {
		key, value, ok := strings.Cut(entry, "=")
		if !ok || key == "" || seen[key] {
			return nil, false
		}
		seen[key] = true
		env = append(env, corev1.EnvVar{Name: key, Value: value})
	}
	return env, len(env) != 0
}

// cachedirDenials judges the pod's cachedir env (webhook.CachedirJudge):
// as the spec sets it, and as each process of the pod that has the
// cachedir mounted runs with it, already expanded (Secret, ConfigMap and
// pod-field values included) with its working directory, against the
// mounts the process really has (its mountinfo: each mount's subtree,
// subPath and subPathExpr resolved, and what lies over the cachedir).
// Container IDs are read from the API at each call, so a container
// restarted since the pod was read is placed by its new ID.
//
// What cannot be judged denies: the pod gone or replaced, the cachedir on
// a medium its mounts cannot be told apart on, a process the agent cannot
// read, a process of the pod in no container the API names that sees the
// cachedir (the sandbox does not), and a container mounting the cachedir
// with a value the spec does not hold (valueFrom, envFrom) and no process
// seen, an init container that has run included. A pod the API cannot be
// asked about now is errCachedirRetry: neither judged nor denied.
func (a *Agent) cachedirDenials(ctx context.Context, pod *corev1.Pod) ([]webhook.CachedirDenial, error) {
	return a.volumeDenials(ctx, pod, webhook.CacheDirVolumeName)
}

// The webhook judges paths relative to CacheDirVolumeName. The real
// emptyDir name must still match mountinfo when checking a process root.
func (a *Agent) volumeDenials(ctx context.Context, pod *corev1.Pod, volume string) ([]webhook.CachedirDenial, error) {
	out := webhook.CachedirEnvDenied(pod)
	launchers := map[string]cachedirLauncher{}
	mounted := map[string]*corev1.Container{}
	unseen := map[string]bool{}
	for _, cs := range [][]corev1.Container{pod.Spec.InitContainers, pod.Spec.Containers} {
		for i := range cs {
			c := &cs[i]
			if len(webhook.CachedirMounts(c)) > 0 {
				unseen[c.Name] = hasLaunchReferences(c)
				mounted[c.Name] = c
			}
		}
	}
	if len(unseen) == 0 {
		return out, nil
	}
	vol := slices.IndexFunc(pod.Spec.Volumes, func(v corev1.Volume) bool { return v.Name == volume })
	if vol < 0 || pod.Spec.Volumes[vol].EmptyDir == nil || pod.Spec.Volumes[vol].EmptyDir.Medium != corev1.StorageMediumDefault {
		return append(out, webhook.CachedirDenial{Name: "(the cachedir's mounts cannot be told apart)", Path: "."}), nil
	}
	live, err := a.kubeClient.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
	switch {
	case apierrors.IsNotFound(err) || err == nil && (live.UID != pod.UID || live.DeletionTimestamp != nil):
		return append(out, webhook.CachedirDenial{Name: "(the pod is gone or replaced)", Path: "."}), nil
	case err != nil:
		return nil, fmt.Errorf("%w: read the pod's containers: %w", errCachedirRetry, err)
	}
	for name, c := range mounted {
		denied, start := a.cachedirLauncherPaths(ctx, live, c)
		launchers[name] = start
		if unseen[name] {
			out = append(out, denied...)
		}
	}
	ids := map[string]string{} // container id: name
	sts := slices.Concat(live.Status.InitContainerStatuses, live.Status.ContainerStatuses)
	for i := range sts {
		if _, id, ok := strings.Cut(sts[i].ContainerID, "://"); ok && id != "" {
			ids[id] = sts[i].Name
		}
	}
	base := procRootForCachedir()
	ents, err := os.ReadDir(base)
	if err != nil {
		return append(out, webhook.CachedirDenial{Name: "(processes unreadable)", Path: "."}), nil
	}
	uid := string(pod.UID)
	marks := []string{"pod" + uid, "pod" + strings.ReplaceAll(uid, "-", "_")}
	for _, e := range ents {
		if _, err := strconv.Atoi(e.Name()); err != nil {
			continue
		}
		dir := filepath.Join(base, e.Name())
		cg, err := os.ReadFile(filepath.Join(dir, "cgroup")) //nolint:gosec // a /proc entry of the node
		if err != nil || !strings.Contains(string(cg), marks[0]) && !strings.Contains(string(cg), marks[1]) {
			continue // another pod's, or gone
		}
		name := ""
		for id, n := range ids {
			if strings.Contains(string(cg), id) {
				name = n
			}
		}
		mounts, cacheIDs, err := processMounts(dir, uid, volume)
		switch {
		case ended(err):
			continue
		case err != nil:
			out = append(out, webhook.CachedirDenial{Name: "(a process of the pod unreadable)", Path: "."})
			continue
		case len(cacheIDs) == 0:
			continue // the sandbox, or a container without the cachedir
		case name == "":
			out = append(out, webhook.CachedirDenial{Name: "(a process of a container the pod does not name)", Path: "."})
			continue
		}
		environ, eerr := os.ReadFile(filepath.Join(dir, "environ")) //nolint:gosec // a /proc entry of the node
		cwd, cerr := os.Readlink(filepath.Join(dir, "cwd"))
		if ended(eerr) || ended(cerr) {
			continue
		}
		if eerr != nil || cerr != nil {
			out = append(out, webhook.CachedirDenial{Name: "(a process of " + name + " unreadable)", Path: "."})
			continue
		}
		var env []corev1.EnvVar
		for _, kv := range strings.Split(string(environ), "\x00") {
			if k, v, ok := strings.Cut(kv, "="); ok {
				env = append(env, corev1.EnvVar{Name: k, Value: v})
			}
		}
		unseen[name] = false
		// An exec can clear the credential env and change directory.
		// Resolve only this container's original paths in its own root.
		start := launchers[name]
		if start.cwd == "" {
			start.cwd = cwd
		}
		if key := cachedirCredentialAlias(dir, start.cwd, mounts, cacheIDs, start.env); key != "" {
			out = append(out, webhook.CachedirDenial{Name: key, Path: "(launcher credential alias or unresolved path)"})
		}
		out = append(out, webhook.CachedirJudge(mounts, env, cwd)...)
		if key := cachedirCredentialAlias(dir, cwd, mounts, cacheIDs, env); key != "" {
			out = append(out, webhook.CachedirDenial{Name: key, Path: "(credential alias or unresolved path)"})
		}
	}
	for name, u := range unseen {
		if u {
			out = append(out, webhook.CachedirDenial{Name: "(" + name + ": env from references, no process seen)", Path: "."})
		}
	}
	return out, nil
}

// cachedirCapturePrecheck is the rootfs capture watcher's judgement of a
// pod's cachedir before its capture (rootfsonly.Watcher.Precheck), the
// fallback capture's own (cachedirDenials): a pod pointing env into the
// cachedir where a credential may be kept, as the spec sets it or as its
// processes run with it (a Secret, a ConfigMap through envFrom), is not
// captured, and not asked again; one that cannot be judged now is asked
// again on a later event. So is a cachedir the workload pre-wired as a
// volume of another name: the check judges the cachedir volume by name.
func (a *Agent) cachedirCapturePrecheck(ctx context.Context, pod *corev1.Pod) (again bool, err error) {
	if cls, ok := rootfsonly.CachedirVolume(&pod.Spec, 0, a.config.RootfsCapture.PodCacheDir); ok && cls.Name != webhook.CacheDirVolumeName {
		return false, fmt.Errorf("the cachedir is the pod's own volume %q, which the credential check does not judge; not capturing it", cls.Name)
	}
	denied, err := a.cachedirDenials(ctx, pod)
	if err != nil {
		return errors.Is(err, errCachedirRetry), err
	}
	if len(denied) > 0 {
		return false, fmt.Errorf("the pod points %v into the cachedir where a credential may be kept; not capturing it", denialNames(denied))
	}
	return false, nil
}

// errCachedirRetry is a judgment that could not be made now (the API did
// not answer): the capture is not kept, and is tried on a later event.
var errCachedirRetry = report.Sentinel(report.NewCode("CACHEDIR_RETRY"), report.Msg("cannot judge the cachedir now"))

// ended reports an error reading a /proc entry of a process that is gone.
func ended(err error) bool {
	return errors.Is(err, fs.ErrNotExist) || errors.Is(err, syscall.ESRCH)
}

// processMounts returns the mounts of the process at dir (a /proc entry),
// from its mountinfo, as the container sees them: a mount of the cachedir
// of the pod with uid (its source the volume's directory or one under it)
// as the cachedir volume at its subtree, and every other mount as another
// volume, so the deepest mount holding a path decides where it lands.
// cacheIDs contains every cachedir mount, including subpaths. A true
// value identifies the whole NSCold volume mounted at its expected root.
func processMounts(dir, uid, volume string) (mounts []corev1.VolumeMount, cacheIDs map[string]bool, err error) {
	b, err := os.ReadFile(filepath.Join(dir, "mountinfo")) //nolint:gosec // a /proc entry of the node
	if err != nil {
		return nil, nil, err
	}
	want := "/" + uid + "/volumes/kubernetes.io~empty-dir/" + volume
	for _, e := range parseMountinfo(string(b)) {
		vm := corev1.VolumeMount{Name: "(other)", MountPath: e.MountPoint}
		if _, sub, ok := strings.Cut(e.Root+"/", want+"/"); ok {
			vm.Name, vm.SubPath = webhook.CacheDirVolumeName, strings.TrimSuffix(sub, "/")
			if cacheIDs == nil {
				cacheIDs = make(map[string]bool)
			}
			cacheIDs[e.ID] = volume == webhook.NSColdVolumeName && vm.MountPath == webhook.NSColdRoot && vm.SubPath == ""
		}
		mounts = append(mounts, vm)
	}
	return mounts, cacheIDs, nil
}

// cachedirCredentialAlias supplements the lexical check. An external
// symlink can place an arbitrary credential filename inside the volume.
// Resolve in this process's root and compare mount IDs, not devices: a
// private mount over the cache can share its device. Never read the file
// or expose the value. Only processes with login paths need a root fd.
func cachedirCredentialAlias(dir, cwd string, mounts []corev1.VolumeMount, cacheIDs map[string]bool, env []corev1.EnvVar) string {
	root := -1
	defer func() {
		if root >= 0 {
			_ = unix.Close(root)
		}
	}()
	for i := range env {
		key := env[i].Name
		paths := webhook.CachedirLoginPaths(mounts, cwd, key, env[i].Value)
		if len(paths) == 0 {
			continue
		}
		if root < 0 {
			var err error
			root, err = unix.Open(filepath.Join(dir, "root"), unix.O_PATH|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
			if ended(err) {
				return "" // the process exited
			}
			if err != nil {
				return key
			}
		}
		for _, p := range paths {
			if p == "" {
				continue
			}
			if !filepath.IsAbs(p) {
				// Join would collapse link/.. before the kernel follows link.
				p = cwd + "/" + p
			}
			// A direct, excluded login file can coexist with the NSCold
			// compile cache. No component may redirect to a captured file.
			rel, under := strings.CutPrefix(p, webhook.NSColdRoot+"/")
			excluded := under && filepath.Clean(p) == p && cachedirlayout.CredentialFile(rel)
			resolve := uint64(unix.RESOLVE_IN_ROOT | unix.RESOLVE_NO_MAGICLINKS)
			if excluded {
				resolve |= unix.RESOLVE_NO_SYMLINKS
			}
			fd, err := unix.Openat2(root, p, &unix.OpenHow{
				Flags:   unix.O_PATH | unix.O_CLOEXEC,
				Resolve: resolve,
			})
			if errors.Is(err, unix.ENOENT) || errors.Is(err, unix.ENOTDIR) {
				continue // no credential file exists here
			}
			if err != nil {
				return key
			}
			var st unix.Statx_t
			err = unix.Statx(fd, "", unix.AT_EMPTY_PATH|unix.AT_STATX_DONT_SYNC, unix.STATX_MNT_ID, &st)
			_ = unix.Close(fd)
			if err != nil || st.Mask&unix.STATX_MNT_ID == 0 {
				return key
			}
			if fullCold, inCache := cacheIDs[strconv.FormatUint(st.Mnt_id, 10)]; inCache && (!fullCold || !excluded) {
				return key
			}
		}
	}
	return ""
}

// denialNames are the env names of denied, never their values.
func denialNames(denied []webhook.CachedirDenial) []string {
	names := make([]string, 0, len(denied))
	for _, d := range denied {
		names = append(names, d.Name)
	}
	return names
}

// inode is a file's identity on the node.
type inode struct{ dev, ino uint64 }

func inodeOf(fi os.FileInfo) inode {
	st, ok := fi.Sys().(*syscall.Stat_t)
	if !ok {
		return inode{}
	}
	return inode{uint64(st.Dev), st.Ino} //nolint:unconvert // Dev is not uint64 on every platform
}

// copyConfinedFile copies rel, opened through root without blocking on
// anything but a regular file, to dst; it returns the bytes copied, -1
// when what was opened is not a regular file of one link. The copy is
// written beside dst and renamed onto it: a reader of dst sees the file
// that was there or the whole copy, never a partial one.
func copyConfinedFile(root *os.Root, rel, dst string, info os.FileInfo) (int64, error) {
	in, err := root.OpenFile(rel, os.O_RDONLY|syscall.O_NONBLOCK|syscall.O_NOCTTY, 0)
	if err != nil {
		return 0, err
	}
	defer func() { _ = in.Close() }()
	st, err := in.Stat()
	if err != nil {
		return -1, err
	}
	if sys, ok := st.Sys().(*syscall.Stat_t); !st.Mode().IsRegular() || !ok || sys.Nlink != 1 {
		return -1, nil
	}
	// A short name of its own: dst's name may be as long as names go.
	out, err := os.CreateTemp(filepath.Dir(dst), ".nvsnap-*")
	if err != nil {
		return 0, err
	}
	n, err := io.Copy(out, in)
	midCachedirFileCopy(dst)
	if err == nil {
		err = out.Chmod(capturedPerm(info))
	}
	if cerr := out.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(out.Name(), dst)
	}
	if err != nil {
		_ = os.Remove(out.Name())
	}
	return n, err
}

// midCachedirFileCopy runs in copyConfinedFile once a file's bytes are
// written, before the copy takes dst's place; tests set it.
var midCachedirFileCopy = func(string) {}

// capturedPerm is the mode a capture gives a copy of info: its
// permissions, never writable by group or others (a pod's cache may have
// them; the capture on the node is not opened to every writer).
func capturedPerm(info os.FileInfo) os.FileMode {
	return info.Mode().Perm() &^ 0o022
}

// keepOwner gives dst the owner and mode src had, past capturedPerm; best
// effort, as the seed opens the copy to the engine's user anyway.
func keepOwner(dst string, info os.FileInfo) {
	if st, ok := info.Sys().(*syscall.Stat_t); ok {
		_ = os.Lchown(dst, int(st.Uid), int(st.Gid))
	}
	if info.Mode()&os.ModeSymlink == 0 {
		_ = os.Chmod(dst, capturedPerm(info))
	}
}

// readCachedirManifest returns the manifest of capture dir.
func readCachedirManifest(dir string) (cachedirManifest, error) {
	var man cachedirManifest
	b, err := readManifestFile(filepath.Join(dir, cachedirManifestFile))
	if err != nil {
		return man, err
	}
	err = json.Unmarshal(b, &man)
	return man, err
}

// validCachedirCapture is the one check of a cachedir capture, made by
// the node that serves it (cachedirServed) and the node that receives it
// (completeCachedirCapture): its manifest is of the compile caches only
// (cachedirFormat), names nothing outside them, and its tree holds
// exactly the regular files it lists, at their sizes, and directories.
func validCachedirCapture(dir string) (cachedirManifest, error) {
	man, err := readCachedirManifest(dir)
	if err != nil {
		return man, err
	}
	if man.Format != cachedirFormat {
		return man, errors.New("a capture from when the cachedir was HOME, which may hold credentials")
	}
	// Nor a credential file, which every seed refuses (a capture from
	// before they were left out): not valid, so it is recaptured.
	allows := func(p string, dir bool) bool { return cachedirAllows(p, dir) && !cachedirlayout.CredentialFile(p) }
	sizes := make(map[string]int64, len(man.Files))
	for _, f := range man.Files {
		if !allows(f.Path, false) {
			return man, fmt.Errorf("%s is outside the compile caches or a credential file", f.Path)
		}
		sizes[f.Path] = f.Size
	}
	for l := range man.Links {
		if !allows(l, false) {
			return man, fmt.Errorf("%s is outside the compile caches or a credential file", l)
		}
	}
	for _, d := range man.Dirs {
		if !allows(d, true) {
			return man, fmt.Errorf("%s is outside the compile caches or a credential file", d)
		}
	}
	if err := checkCachedirManifest(man); err != nil {
		return man, err
	}
	tree := filepath.Join(dir, webhook.FallbackCaptureTree)
	seen := 0
	err = filepath.WalkDir(tree, func(p string, d fs.DirEntry, err error) error { //nolint:gosec // dir is a capture in the agent's own checkpoint directory
		if errors.Is(err, fs.ErrNotExist) && p == tree {
			return nil // nothing fetched yet: the files are counted below
		}
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(tree, p)
		rel = filepath.ToSlash(rel)
		want, listed := sizes[rel]
		fi, err := d.Info()
		if err != nil {
			return err
		}
		if !listed || !fi.Mode().IsRegular() || fi.Size() != want {
			return fmt.Errorf("%s: %d bytes of mode %v, not as the manifest lists it", rel, fi.Size(), fi.Mode())
		}
		seen++
		return nil
	})
	if err == nil && seen != len(sizes) {
		err = fmt.Errorf("%d of the %d files the manifest lists are in the capture", seen, len(sizes))
	}
	return man, err
}

// completeCachedirCapture checks capture dir (validCachedirCapture), and
// makes the directories a fetch does not carry. Its links are the seed's
// to make.
func completeCachedirCapture(dir string) error {
	if _, _, gen, cold := webhook.ParseNSColdCaptureID(filepath.Base(dir)); cold {
		return verifyNSColdCapture(dir, gen)
	}
	man, err := validCachedirCapture(dir)
	if err != nil {
		return err
	}
	tree := filepath.Join(dir, webhook.FallbackCaptureTree)
	for _, d := range man.Dirs {
		p, err := joinWithinRoot(tree, d)
		if err != nil {
			return err
		}
		if err := os.MkdirAll(p, 0o755); err != nil {
			return err
		}
	}
	return nil
}

// cachedirReadyDir is the per-capture directory a seeding pod mounts.
func (a *Agent) cachedirReadyDir(id string) string {
	return filepath.Join(a.config.CheckpointDir, webhook.FallbackReadySubdir, id)
}

// withdrawCachedirReady removes capture id's ready marker on this node.
func (a *Agent) withdrawCachedirReady(id string) error {
	if err := os.Remove(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	return nil
}

// markCachedirReady tells the pods seeded from capture id on this node
// that the generation its directory holds is whole, once it is checked to
// be (publishCachedirLocked). Tests only: the agent marks the generation
// it wrote or installed, never one read back.
func (a *Agent) markCachedirReady(id string) error {
	defer lockCachedirDir(id)()
	gen, err := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id))
	if err != nil {
		return err
	}
	return a.publishCachedirLocked(id, gen)
}

// considerFallbackFetch brings the capture a pod is seeded from to this
// node and marks it ready. The pod may name only its own rank's capture.
func (c *criuAutoRestorer) considerFallbackFetch(ctx context.Context, pod *corev1.Pod) {
	if pod.Annotations[webhook.FallbackReasonAnnotation] == webhook.FallbackNSCold {
		c.considerNSColdFetch(ctx, pod) // nscold_cachedir.go
		return
	}
	id := pod.Annotations[webhook.FallbackCaptureAnnotation]
	if id == "" {
		return
	}
	if _, done := c.attempted.LoadOrStore("cachedir-fetch/"+string(pod.UID), struct{}{}); done {
		return
	}
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "capture": id})
	key, ordinal, err := c.a.podFallbackKey(ctx, pod)
	if err != nil || webhook.FallbackCaptureID(key, ordinal) != id {
		log.WithError(err).Warn("CRIU fallback: the pod names a capture that is not its own rank's; not fetching it")
		return
	}
	// Ready only when the marker names the generation (the helper seeds
	// nothing else): an empty legacy marker is repaired by the fetch.
	if marked, err := os.ReadFile(filepath.Join(c.a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err == nil { //nolint:gosec // the agent's own ready directory
		dir := filepath.Join(c.a.config.CheckpointDir, id)
		if _, err := validCachedirCapture(dir); err == nil {
			gen, gerr := cachedirGeneration(dir)
			if want, werr := c.a.recordedCachedirGeneration(ctx, id); gerr == nil && werr == nil && gen == want && string(marked) == gen {
				return
			}
		}
	}
	// A capture marked ready that is not whole (from when the cachedir was
	// HOME, say) loses its marker in the fetch (publishHeldCachedir), which
	// brings the capture the record names in its place.
	go func() {
		start := time.Now()
		if err := c.a.fetchCachedirCapture(ctx, id); err != nil {
			log.WithError(err).Warn("CRIU fallback: cannot bring the capture to this node; the pod starts without it")
			return
		}
		log.WithField("elapsed", time.Since(start).Round(time.Millisecond)).Info("CRIU fallback: the capture is on this node")
	}()
}

// fetchCachedirCapture brings capture id to this node, checked against
// its manifest, and marks it ready (ensureCachedirLocal).
func (a *Agent) fetchCachedirCapture(ctx context.Context, id string) error {
	return a.ensureCachedirLocal(ctx, id)
}

// cachedirCaptureComplete reports a cachedir capture that is whole and
// valid (validCachedirCapture): this node may serve it, and need not fetch
// it again.
func cachedirCaptureComplete(dir string) bool {
	if !strings.HasPrefix(filepath.Base(dir), webhook.FallbackCapturePrefix) {
		return false
	}
	_, err := validCachedirCapture(dir)
	return err == nil
}

// cachedirServeSets holds, by capture directory, what cachedirServed
// found in a valid capture, with the manifest it read: a peer fetches a
// capture one file a request, and the check reads the whole capture. A
// capture is rewritten with a new manifest (writeCachedirCapture).
var cachedirServeSets sync.Map

type cachedirServeSet struct {
	manifest    inode
	mtime       time.Time
	files, dirs map[string]bool
}

// servedCaptureFiles lists the files, relative to the capture tree, that
// a cachedir capture's manifest names, or an error for a capture the
// receiving side would refuse. A namespace cold capture (NSColdCapturePrefix)
// has its own manifest: every entry must lie in the compile caches
// (nsColdAllows); the receiver checks each file's sha256
// (verifyNSColdCapture). Any other is a v1 capture (validCachedirCapture).
func servedCaptureFiles(id, dir string) ([]string, error) {
	if !strings.HasPrefix(id, webhook.NSColdCapturePrefix) {
		man, err := validCachedirCapture(dir)
		if err != nil {
			return nil, err
		}
		files := make([]string, 0, len(man.Files))
		for _, f := range man.Files {
			files = append(files, f.Path)
		}
		return files, nil
	}
	b, err := os.ReadFile(filepath.Join(dir, cachedirManifestFile)) //nolint:gosec // a capture directory
	if err != nil {
		return nil, err
	}
	var man nsColdManifest
	if err := json.Unmarshal(b, &man); err != nil {
		return nil, err
	}
	if man.Version != nsColdManifestVersion {
		return nil, fmt.Errorf("namespace cold capture manifest version %d", man.Version)
	}
	var files []string
	for _, e := range man.Entries {
		if !nsColdAllows(e.Path, e.Type == fsaccess.TypeDir) {
			return nil, fmt.Errorf("%s is outside the compile caches", e.Path)
		}
		if e.Type == fsaccess.TypeFile {
			files = append(files, path.Clean(e.Path))
		}
	}
	return files, nil
}

// cachedirServed returns what of checkpoint id the peer API may serve,
// by slash-separated path under the checkpoint and whether it is a
// directory; nil for a cachedir capture the receiving side would refuse
// (validCachedirCapture), which is not served at all. Of a valid one, it
// is the manifest, the files it lists and the directories on the way to
// them. cachedir is false for a checkpoint that is not a cachedir capture.
// The set is kept by the manifest's identity; fresh judges the tree again
// (a listed file removed without a new manifest is seen only so).
func (a *Agent) cachedirServed(id string, fresh bool) (serves func(rel string, dir bool) bool, cachedir bool) {
	if !strings.HasPrefix(id, webhook.FallbackCapturePrefix) {
		return nil, false
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	fi, err := os.Stat(filepath.Join(dir, cachedirManifestFile))
	if err != nil {
		return nil, true
	}
	set, ok := cachedirServeSets.Load(dir)
	if s, _ := set.(cachedirServeSet); fresh || !ok || s.manifest != inodeOf(fi) || !s.mtime.Equal(fi.ModTime()) {
		judged, gerr := cachedirGeneration(dir)
		listed, err := servedCaptureFiles(id, dir)
		if err != nil {
			cachedirServeSets.Delete(dir)
			// Released only when the generation is the one judged, before
			// and after the check: never one installed meanwhile.
			if now, nerr := cachedirGeneration(dir); gerr == nil && nerr == nil && now == judged {
				a.invalidateCachedirCapture(id, judged, err)
			}
			return nil, true
		}
		s = cachedirServeSet{manifest: inodeOf(fi), mtime: fi.ModTime(), files: map[string]bool{cachedirManifestFile: true}, dirs: map[string]bool{".": true}}
		for _, f := range listed {
			p := path.Join(webhook.FallbackCaptureTree, f)
			s.files[p] = true
			for d := path.Dir(p); !s.dirs[d]; d = path.Dir(d) {
				s.dirs[d] = true
			}
		}
		cachedirServeSets.Store(dir, s)
		set = s
	}
	files, dirs := set.(cachedirServeSet).files, set.(cachedirServeSet).dirs
	return func(rel string, dir bool) bool {
		rel = path.Clean(rel)
		if dir {
			return dirs[rel]
		}
		return files[rel]
	}, true
}

// gpushareFirstLogTries is how many times logFirstFailedRun reads a
// first failed run's log that it cannot read whole (a reset stream, an
// empty or unreadable log) before it logs what it has.
const gpushareFirstLogTries = 3

// gpushareFirstLogDelay is the wait between reads of a failed run's log
// before its pod is replaced: an empty or reset read is often the
// kubelet's lag.
var gpushareFirstLogDelay = time.Second

// logFirstFailedRun logs, once per pod, where the log of the first run of
// its GPU container that failed under the library is, and the failures it
// shows (logFailedRunSignatures). It is done only once that log is read
// whole and is the run's, or after gpushareFirstLogTries reads, when the
// best part read is logged. By the time
// gpushareFailedStarts runs have failed and the pod is replaced, the
// kubelet keeps only the last run's log; in a gang that run often fails
// only because a peer restarted, and the first one says why.
//
// A read not done stays pending with the pod as that run left it
// (firstRunRead): when the container fails again before the next
// notification, the pod no longer shows a first failure, and that run is
// read from the pod as it was, as the previous run (scanFailedRun). Once
// the run's log is gone (a later restart), it is given up, and the best
// part read is logged.
func (c *criuAutoRestorer) logFirstFailedRun(ctx context.Context, pod *corev1.Pod) {
	if !c.a.gpushareEnabledFor(pod) {
		return
	}
	pending := "gpushare-first-tries/" + string(pod.UID)
	r, ok := c.attempted.Load(pending)
	if !ok {
		name, t, first := firstFailedRun(pod)
		if !first {
			return
		}
		r = &firstRunRead{pod: pod.DeepCopy(), container: name, term: t.DeepCopy()}
	}
	key := "gpushare-first/" + string(pod.UID)
	if _, done := c.attempted.LoadOrStore(key, struct{}{}); done {
		return
	}
	r, _ = c.attempted.LoadOrStore(pending, r)
	run := r.(*firstRunRead)
	t := run.term
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name,
		"failure": fmt.Sprintf("%s, exit code %d, signal %d", t.Reason, t.ExitCode, t.Signal)})
	const msg = "gpushare: the first failed run's log under the library"
	if run.gone(ctx, c.a) {
		log.WithField("container", run.container).Info("gpushare: the first failed run's log is gone (the container restarted again); it is not read again")
		run.reads.logBest(log, run.container, msg)
		c.attempted.Delete(pending)
		return
	}
	last := run.tries.Add(1) >= gpushareFirstLogTries
	if !c.a.logFailedRunSignatures(ctx, run.pod, run.container, log, msg, &run.reads, last) {
		c.attempted.Delete(key) // not read whole: the pod's next event reads it again
		return
	}
	c.attempted.Delete(pending)
}

// firstRunRead is a first failed run whose log is still to be read: the
// pod as that run left it, its GPU container and its termination, and the
// reads so far and the best part they read.
type firstRunRead struct {
	pod       *corev1.Pod
	container string
	term      *corev1.ContainerStateTerminated
	tries     atomic.Int32
	reads     runLogReads
}

// gone is whether the run's log can no longer be read: the kubelet keeps
// the current run's and the previous run's, so the run is gone once the
// container restarted past the previous run (once since, for a previous
// run; twice, for a current one). An unknown live count is not gone. The
// read is bounded by the evidence budget, so a stalled API server cannot
// hold the pod informer's handler.
func (r *firstRunRead) gone(ctx context.Context, a *Agent) bool {
	ctx, cancel := context.WithTimeout(ctx, failureEvidenceBudget)
	defer cancel()
	was, _ := containerRestartCount(r.pod, r.container)
	now, ok := a.liveRestartCount(ctx, r.pod, r.container)
	if !ok {
		return false
	}
	if failedRunLog(r.pod, r.container) == runCurrent {
		return now > was+1
	}
	return now > was
}

// firstFailedRun reports whether the failed run lastFailure chose is the
// GPU container's first failed run. lastFailure counts every restart as a
// failure, which is right for failedStart's threshold but not here: a
// current run that failed after exactly one earlier run that exited zero
// is still the first failure, and its log is still readable.
func firstFailedRun(pod *corev1.Pod) (name string, t *corev1.ContainerStateTerminated, ok bool) {
	name, t, failures := lastFailure(pod)
	if t == nil {
		return name, nil, false
	}
	if failures == 1 {
		return name, t, true
	}
	if failures != 2 {
		return name, t, false
	}
	for i := range pod.Status.ContainerStatuses {
		cs := &pod.Status.ContainerStatuses[i]
		if cs.Name != name {
			continue
		}
		// Two failures from one restart: the current run failed, and the
		// one before it is the only earlier run.
		prev := cs.LastTerminationState.Terminated
		return name, t, cs.RestartCount == 1 && prev != nil && prev.ExitCode == 0 && prev.Signal == 0
	}
	return name, t, false
}

// cachedirInvalidated holds the captures (id@generation) this agent has
// released as unusable, so a capture is released once, not per request.
var cachedirInvalidated sync.Map

// invalidateCachedirCapture releases the rank of capture id when its
// capture of generation gen (the digest of its manifest, read by the
// caller with the check) fails the check on read (validCachedirCapture): a
// rank recorded complete whose capture nobody can use is captured again,
// never kept complete-but-unusable. Only that generation is released (the
// record's gen must be gen): a recapture recorded since, or a rank
// recorded with no generation, is kept. A release that does not happen (an error, or a rank not
// recorded complete yet) is tried again on the next read.
func (a *Agent) invalidateCachedirCapture(id, gen string, why error) {
	// Namespace cold captures have their own record and reaper.
	if gen == "" || a.kubeClient == nil || strings.HasPrefix(id, webhook.NSColdCapturePrefix) {
		return
	}
	k := id + "@" + gen
	if _, done := cachedirInvalidated.LoadOrStore(k, struct{}{}); done {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	released, err := a.releaseCachedirRank(ctx, id, gen)
	log := a.log.WithFields(logrus.Fields{"capture": id, "generation": gen})
	switch {
	case err != nil:
		cachedirInvalidated.Delete(k) // asked again on the next read
		log.WithError(err).Warn("cachedir: cannot release the rank of a capture that is not usable")
	case released:
		log.WithError(why).Warn("cachedir: the capture is not usable; its rank is released for a recapture")
	default:
		cachedirInvalidated.Delete(k) // not recorded complete of gen yet; asked again on the next read
	}
}

// releaseCachedirRank clears the complete state of the rank capture id
// names, if it is recorded complete of generation gen (a rank recorded
// with no generation is never matched); whether it did.
func (a *Agent) releaseCachedirRank(ctx context.Context, id, gen string) (bool, error) {
	key, ordinal, ok := parseFallbackCaptureID(id)
	if !ok {
		return false, fmt.Errorf("%s is not a cachedir capture id", id)
	}
	n := strconv.Itoa(ordinal)
	// Settled by reading back (writeCachedirRecord): a release whose
	// response was lost but landed is released, not tried again.
	out, err := a.writeCachedirRecord(ctx, key, func(d map[string]string, wrote bool) cachedirJudgement {
		switch {
		case d["rank."+n] == cachedirComplete && gen != "" && d["gen."+n] == gen:
			return judgeWrite
		case wrote && d["rank."+n] == "":
			return judgeLanded
		}
		return judgeOther
	}, func(d map[string]string) {
		for _, f := range []string{"rank.", "node.", "startedAt.", "claim.", "bytes.", "format.", "gen."} {
			delete(d, f+n)
		}
	})
	if out == cachedirUnknown {
		return false, err
	}
	return out == cachedirLanded, nil
}

// parseFallbackCaptureID is the group record key and rank of a capture id
// (webhook.FallbackCaptureID).
func parseFallbackCaptureID(id string) (key string, ordinal int, ok bool) {
	rest, found := strings.CutPrefix(id, webhook.FallbackCapturePrefix)
	i := strings.LastIndexByte(rest, '-')
	if !found || i <= 0 {
		return "", 0, false
	}
	ordinal, err := strconv.Atoi(rest[i+1:])
	if err != nil || ordinal < 0 || webhook.FallbackCaptureID(rest[:i], ordinal) != id {
		return "", 0, false
	}
	return rest[:i], ordinal, true
}
