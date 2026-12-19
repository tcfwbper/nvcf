// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A capture being verified is verified only by a restore of it, in its
// own namespace, whose pods serve (restored_verify.go). When that
// namespace ends first (the function undeployed or scaled to zero before
// a restore of it served), nothing can verify it any more: the
// verification has ended, with neither outcome. Its namespace ends when
// it is deleted, being deleted, or created again under the same name
// after the capture started (another instance, which the capture was not
// taken from).
//
// Such a capture is abandoned (state criuGroupStateAbandoned): a final
// state, so admission holds the configuration's next instance for a
// capture, the capture is not refused, and the record retires once idle
// (record_retire.go). An abandoned capture is neither a failure nor a
// success, so it does not spend the configuration's capture attempts
// (criuGroupMaxCaptures, which bound the captures that failed); its own
// bound, criuGroupMaxAbandoned, keeps a configuration whose namespaces
// keep vanishing mid-verify from being captured without end. A verify
// restore that ended cold while its namespace existed is a failure
// (resolveColdVerify), counted as one, whenever the namespace goes.
//
// A v2 capture being verified whose namespace lives but that nothing can
// verify (a failed write, or an agent stopped between two writes) is
// ended restore-failed by the same sweep (resolveOrphanedVerify).
//
// The node reaper (reapNode) ends every such record in one sweep; a claim
// of the record (claimGroupRecord) ends it first too, and admission and
// the capture's checks (groupRecaptures) read it as ended before either
// has run. The outcome (metrics.CaptureAbandoned) and its summary line are
// recorded once, by the agent that first marks the record.

import (
	"context"
	"strconv"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/fnstatus"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

const (
	// criuGroupStateAbandoned is a capture whose verification ended with
	// its namespace, before any outcome.
	criuGroupStateAbandoned = fnstatus.StateAbandoned
	// groupAbandonedKey is when a capture was first found abandoned
	// (fnstatus.AbandonedKey).
	groupAbandonedKey = fnstatus.AbandonedKey
	// groupAbandonedCapturesKey counts a record's captures that were
	// abandoned; they are not among its spent attempts.
	groupAbandonedCapturesKey = "abandonedCaptures"
	// criuGroupMaxAbandoned bounds the abandoned captures of one
	// configuration. Each capture freezes a serving instance; one whose
	// namespaces keep going before a restore serves (an undeploy right
	// after each scale-up) pays that for nothing. Three matches
	// criuGroupMaxCaptures: with both, one configuration is captured at
	// most criuGroupMaxCaptures+criuGroupMaxAbandoned-1 times (five) until
	// its record retires.
	criuGroupMaxAbandoned = 3
)

// captureBudgetLeft reports whether group record d may be captured again
// as far as its attempts go: fewer than criuGroupMaxCaptures not
// abandoned (spent: failed, or under way), and fewer than
// criuGroupMaxAbandoned abandoned. olderRule allows one capture past the
// spent bound (criuGroupRecaptures).
func captureBudgetLeft(d map[string]string, olderRule bool) bool {
	n, _ := strconv.Atoi(d["captures"])
	abandoned, _ := strconv.Atoi(d[groupAbandonedCapturesKey])
	spent := n - abandoned
	if olderRule {
		return spent <= criuGroupMaxCaptures && abandoned < criuGroupMaxAbandoned
	}
	return spent < criuGroupMaxCaptures && abandoned < criuGroupMaxAbandoned
}

// verifyEnded reports a capture being verified whose namespace has ended
// (namespaceEnded). Unknown reads as not ended: a record is only given
// up on what is known.
func (c *criuAutoRestorer) verifyEnded(ctx context.Context, d map[string]string) bool {
	ns := d["sourceNamespace"]
	if d["state"] != criuGroupStateVerifying || ns == "" {
		return false
	}
	started, _ := time.Parse(time.RFC3339, d["startedAt"])
	return c.namespaceEnded(ctx, ns, started)
}

// verifyEndedForAdmission is verifyEnded for admission, which must not
// restore from a capture being verified unless its namespace is known to
// be the capture's own: err is the namespace read's failure, and the
// caller starts the pod cold. A same-named replacement namespace would
// otherwise restore its predecessor's unverified capture.
func (c *criuAutoRestorer) verifyEndedForAdmission(ctx context.Context, d map[string]string) (bool, error) {
	ns := d["sourceNamespace"]
	if d["state"] != criuGroupStateVerifying || ns == "" {
		return false, nil
	}
	started, _ := time.Parse(time.RFC3339, d["startedAt"])
	return c.namespaceEndedErr(ctx, ns, started)
}

// namespaceEnded reports a namespace that is gone or being deleted
// (goneOrDeleting), or was created after since: another namespace of the
// same name. A zero since checks only that it is gone. A failed read is
// not ended.
func (c *criuAutoRestorer) namespaceEnded(ctx context.Context, name string, since time.Time) bool {
	ended, _ := c.namespaceEndedErr(ctx, name, since)
	return ended
}

// namespaceEndedErr is namespaceEnded with the read's error, other than
// NotFound, which is ended.
func (c *criuAutoRestorer) namespaceEndedErr(ctx context.Context, name string, since time.Time) (bool, error) {
	ns, err := c.a.kubeClient.CoreV1().Namespaces().Get(ctx, name, metav1.GetOptions{})
	if goneOrDeleting(ns, err) {
		return true, nil
	}
	if err != nil {
		return false, err
	}
	return !since.IsZero() && ns.CreationTimestamp.After(since), nil
}

// abandoned is record data d as it reads once its ended verification is
// abandoned (abandonVerify), for a decision taken before the record is
// written.
func abandoned(d map[string]string) map[string]string {
	v := make(map[string]string, len(d)+3)
	for k, x := range d {
		v[k] = x
	}
	abandonData(v, d["sourceNamespace"], time.Now(), nil)
	return v
}

// abandonData makes record data d, a capture being verified in namespace
// ns, abandoned at now, with reason (nil: abandonReason, its namespace
// ended), told d as abandoned. It reports whether this is the capture's
// first abandonment: an earlier agent may have stamped groupAbandonedKey
// and kept the state, and its outcome is counted already.
func abandonData(d map[string]string, ns string, now time.Time, reason func(d map[string]string) report.Safe) bool {
	first := d[groupAbandonedKey] == ""
	if first {
		d[groupAbandonedKey] = now.UTC().Format(time.RFC3339)
	}
	n, _ := strconv.Atoi(d[groupAbandonedCapturesKey])
	d[groupAbandonedCapturesKey] = strconv.Itoa(n + 1)
	d["state"] = criuGroupStateAbandoned
	if reason == nil {
		setFailure(d, "reason", abandonReason(ns, d))
	} else {
		setFailure(d, "reason", reason(d))
	}
	return first
}

// resolveAbandonedVerifies abandons every capture being verified whose
// namespace has ended, unless its verify restore ended cold first.
func (c *criuAutoRestorer) resolveAbandonedVerifies(ctx context.Context, now time.Time) {
	records, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).List(ctx,
		metav1.ListOptions{LabelSelector: "app.kubernetes.io/managed-by=nvsnap"})
	if err != nil {
		c.a.log.WithError(err).Warn("CRIU capture: cannot list the group records to find abandoned verifications; trying on the next sweep")
		return
	}
	c.retryRefusals(ctx)
	n := c.a.namespaceCapture()
	for i := range records.Items {
		r := &records.Items[i]
		key, ok := strings.CutPrefix(r.Name, criuGroupConfigMapPrefix)
		if !ok {
			continue
		}
		if pendingCaptureCleanup(r.Data) || r.Data["state"] == criuGroupStateCapturing {
			// One write budget per claim. A long outage must not hold
			// unrelated verifications behind every member's delete retries.
			rctx, cancel := context.WithTimeout(ctx, groupRecordWriteTimeout)
			c.recoverCapture(rctx, r, c.watchStart)
			cancel()
			continue
		}
		if !c.verifyEnded(ctx, r.Data) {
			// Its namespace lives: ended only when nothing can verify it
			// any more (resolveOrphanedVerify).
			if _, v2 := r.Data[nscapture.SchemaVersionKey]; v2 && n != nil && r.Data["state"] == criuGroupStateVerifying {
				n.resolveOrphanedVerify(ctx, key, r.Data, now, logrus.NewEntry(c.a.log))
			}
			continue
		}
		ns := r.Data["sourceNamespace"]
		if _, v2 := r.Data[nscapture.SchemaVersionKey]; v2 {
			// A verify restore that ended cold failed, wherever its
			// namespace is now. Not decided (a read or write failed): the
			// next sweep decides, rather than abandoning a capture that
			// may have failed, which would give its attempt back.
			if n != nil {
				if failed, err := n.resolveColdVerifyErr(ctx, key, ns, logrus.NewEntry(c.a.log)); failed || err != nil {
					continue
				}
			}
		}
		c.abandonVerify(ctx, key, ns, r.Data["startedAt"], now)
	}
	if n != nil {
		// Last, after each record's own handling: a restore session no
		// placeholder drives any more ends past its bound here
		// (nscapture.Sessions.ExpireStranded).
		if ended, err := n.sessions.ExpireStranded(ctx); err != nil {
			c.a.log.WithError(err).Warn("namespace restore: cannot end every stranded restore session; trying on the next sweep")
		} else if ended > 0 {
			c.a.log.WithField("sessions", ended).Info("namespace restore: ended restore sessions no driver ended, past their bound")
		}
	}
}

// abandonVerify abandons the capture of record key started at started,
// being verified in namespace ns, and records the outcome when this agent
// is the first to mark it. A record that has moved on since it was read
// (another capture, even of a namespace of the same name) is left alone.
func (c *criuAutoRestorer) abandonVerify(ctx context.Context, key, ns, started string, now time.Time) {
	var (
		first bool
		data  map[string]string
	)
	if err := c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		first, data = false, nil
		if d["state"] != criuGroupStateVerifying || d["sourceNamespace"] != ns || d["startedAt"] != started {
			return false // verified, failed, captured again, or ended by another agent
		}
		first = abandonData(d, ns, now, nil)
		data = make(map[string]string, len(d))
		for k, v := range d {
			data[k] = v
		}
		return true
	}); err != nil {
		c.a.log.WithError(err).WithField("criuGroup", key).Warn("CRIU capture: cannot mark an abandoned verification; trying on the next sweep")
		return
	}
	if first {
		c.observeAbandoned(ctx, key, ns, data, now)
	}
}

// abandonReason is the reason recorded for the abandoned capture d of
// namespace ns, including the effect on the next deployment.
func abandonReason(ns string, d map[string]string) report.Safe {
	return report.Join(codeRecordAbandoned.Safe(), report.Msg("abandoned: namespace"), report.Name(ns), report.Msg("ended before a restore of this capture served;"), abandonNext(d))
}

func abandonNext(d map[string]string) report.Safe {
	if !captureBudgetLeft(d, false) {
		return report.Join(report.Msg("the configuration is out of capture attempts ("), report.Int(criuGroupMaxCaptures), report.Msg("failed or"), report.Int(criuGroupMaxAbandoned), report.Msg("abandoned) and starts cold until this record is retired,"), report.Int(int(idleRecordAge/(24*time.Hour))), report.Msg("days after its last use"))
	}
	return report.Msg("the configuration's next deployment captures it again")
}

// observeAbandoned records a capture abandoned before its verification:
// the outcome, and one summary line with what its record says of it.
func (c *criuAutoRestorer) observeAbandoned(ctx context.Context, key, ns string, d map[string]string, now time.Time) {
	gpu := c.a.nodeGPU(ctx, d["node.0"])
	ranks := recordRanks(d)
	metrics.ObserveCapture(metrics.MethodCRIU, metrics.CaptureAbandoned, "", gpu, ranks)
	fields := logrus.Fields{"criuGroup": key, "method": metrics.MethodCRIU, "outcome": metrics.CaptureAbandoned,
		"namespace": ns, "ranks": ranks, "gpu": gpu, "restores": len(strings.Fields(d["restores"])), "bundle": c.a.currentBundle(),
		"captures": d["captures"], "abandonedCaptures": d[groupAbandonedCapturesKey]}
	if t, err := time.Parse(time.RFC3339, d["startedAt"]); err == nil {
		fields["seconds"] = int(now.Sub(t).Seconds())
	}
	c.a.log.WithFields(fields).Info(captureSummary)
}
