// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A group restore attempt's claim on the pods it restores into, kept on
// the pods themselves (PR body, pass-19/20 design): whether a pod is free
// to restore into is never told from the absence of a restored mark
// alone, which a pod mid-restore or restored but not yet marked also
// lacks.
//
//   - claimed <token>: the attempt chose the pod (after it recorded its
//     ranks on its attempt entry). Never written over the claim of
//     another live attempt.
//   - restoring <token>: a restore has started in the pod, and nothing
//     else: written only once every check before the restore passed,
//     just before restoreInstance. Every exit before that releases the
//     claims. From then on the pod may hold the attempt's engine: it is
//     never a restore target (criuRestoreTarget), and once the attempt is
//     not live it is deleted by its UID (endGroup, considerRestoringClaim).
//   - a group restore's ranks keep their restoring claim through their
//     restored marks (markRankRestored) until the group commit lands
//     (commitGroupRestore); only then is it released. The claim is the
//     sweep's handle on a rank the attempt restored into: one an undo
//     could not end (its reads failing) is deleted once the attempt is
//     not live, marked or not, unless its attempt committed, when only
//     its claim is released: settled on the attempt's record first
//     (settleAttempt), so its commit cannot land after. A rank's mark
//     alone is never a restore that stands: the group's commit is.
//
// Liveness is a lease, not an inference: the running attempt renews
// lease.<hash of its token> on its group record every claimLeaseRenew
// (restoreGroup), and drops it when it ends or finds itself superseded.
// Each renewal writes a new value. A reader never compares the value
// with its own clock (no clock skew): as client-go's leader election
// does, it times how long it has seen the same value, on its own
// monotonic clock (leaseLive). An attempt is live while this agent runs
// it, or while its lease value changed less than claimLeaseTTL ago as
// this agent saw it; no lease is not live. No record is not live for a
// pod only claimed; for a restoring pod it is live while the attempt's
// driver pod is (claimLive). The running attempt stops itself once its
// last successful renewal is older than claimLeaseTTL less
// claimLeaseMargin (attemptStillCurrent): it stops before any reader can
// see its lease expire. The token is the attempt entry's head
// (beginAttempt), fresh on every attempt.

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/retry"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	// restoreClaimAnnotation is a group restore attempt's claim on a pod it
	// chose ("claimed") or restores into ("restoring"), with its token.
	restoreClaimAnnotation = "nvsnap.io/criu-restore-claim"
	claimChosen            = "claimed"
	claimRestoring         = "restoring"
	// claimSweepEvery bounds how often one pod's claim is checked on its
	// events (considerRestoringClaim).
	claimSweepEvery = 30 * time.Second
	// claimLeasePrefix names an attempt's lease on its group record.
	claimLeasePrefix = "lease."
	// endedTokenTag marks a token no attempt runs under: its claim is
	// never live, so the sweep ends the pod (endClaims).
	endedTokenTag = "@ended#"
)

// claimLeaseRenew and claimLeaseTTL time an attempt's lease: renewed every
// claimLeaseRenew while the attempt runs, it is live while a reader has
// seen its value change within claimLeaseTTL. The TTL is six renewals, so
// a few failed record writes do not end a restore; a restore may take
// longer than the TTL, as the renewals run beside it.
var claimLeaseRenew, claimLeaseTTL = 10 * time.Second, 60 * time.Second

// claimLeaseMargin: the running attempt stops once its last successful
// renewal is older than claimLeaseTTL - claimLeaseMargin. A reader first
// sees a value no earlier than it was written, so the writer stops at
// least claimLeaseMargin before any reader takes its lease as expired.
func claimLeaseMargin() time.Duration { return claimLeaseTTL / 4 }

// errLeaseLapsed: the running attempt's lease was not renewed in time;
// readers may soon take the attempt as not live, so it publishes nothing
// more and ends.
var errLeaseLapsed = errors.New("the attempt's lease was not renewed in time")

// leaseSighting is a lease value and when this agent first read it.
type leaseSighting struct {
	v  string
	at time.Time
}

// leaseRenewal is the token of the attempt a leader drives here and when
// its lease was last written.
type leaseRenewal struct {
	token string
	at    time.Time
}

// leaseKey is the group record key of the lease of the attempt whose token
// is token.
func leaseKey(token string) string {
	sum := sha256.Sum256([]byte(token))
	return claimLeasePrefix + hex.EncodeToString(sum[:8])
}

// leaseValue is a new lease value: unique per write, so a reader sees
// every renewal as a change. The time in it is for people only.
func leaseValue() string {
	var b [4]byte
	_, _ = rand.Read(b[:])
	return time.Now().UTC().Format(time.RFC3339Nano) + "#" + hex.EncodeToString(b[:])
}

// leaseLive reports whether lease lk on record rec (the ConfigMap that
// holds it: a group record or an attempt record), read as v, is live as
// this agent sees it: v is not empty and this agent first read v
// less than claimLeaseTTL ago (a value read for the first time is live).
// Only this agent's monotonic clock is used.
func (c *criuAutoRestorer) leaseLive(rec, lk, v string) bool {
	id := rec + "\x00" + lk
	if v == "" {
		c.leaseSeen.Delete(id)
		return false
	}
	now := time.Now()
	if o, ok := c.leaseSeen.Load(id); ok && o.(leaseSighting).v == v {
		return now.Sub(o.(leaseSighting).at) < claimLeaseTTL
	}
	c.leaseSeen.Store(id, leaseSighting{v: v, at: now})
	// A sighting goes only once its lease is seen gone (above), pruned or
	// dropped from its record (pruneLeases, dropLease), or its record is
	// (forgetLeases): one dropped while its value is still current would
	// make a dead lease live again for a TTL.
	return true
}

// forgetLeases drops this agent's sightings of the leases of record rec:
// the record is gone.
func (c *criuAutoRestorer) forgetLeases(rec string) {
	c.leaseSeen.Range(func(k, _ any) bool {
		if strings.HasPrefix(k.(string), rec+"\x00") {
			c.leaseSeen.Delete(k)
		}
		return true
	})
}

// renewed records that leader's attempt token wrote its lease, at being
// when the write was sent (before it: a reader sees the value no earlier
// than that). A lapse is final: a token whose previous write is older
// than the lapse bound at at is not renewed again, as a reader may have
// ended its pods already.
func (c *criuAutoRestorer) renewed(leader types.UID, token string, at time.Time) {
	if o, ok := c.leaseRenewed.Load(leader); ok {
		if r := o.(leaseRenewal); r.token == token && at.Sub(r.at) > claimLeaseTTL-claimLeaseMargin() {
			return
		}
	}
	c.leaseRenewed.Store(leader, leaseRenewal{token: token, at: at})
}

// forgetRenewal drops the renewal record of leader's attempt token, and
// only that attempt's: a next attempt of the same leader that began
// meanwhile keeps its own.
func (c *criuAutoRestorer) forgetRenewal(leader types.UID, token string) {
	if o, ok := c.leaseRenewed.Load(leader); ok && o.(leaseRenewal).token == token {
		c.leaseRenewed.CompareAndDelete(leader, o)
	}
}

// leaseLapsed reports whether the attempt leader drives here last wrote
// its lease longer than claimLeaseTTL - claimLeaseMargin() ago. Every
// attempt writes one when it begins (beginAttemptToken).
func (c *criuAutoRestorer) leaseLapsed(leader types.UID) bool {
	o, ok := c.leaseRenewed.Load(leader)
	return ok && time.Since(o.(leaseRenewal).at) > claimLeaseTTL-claimLeaseMargin()
}

// endedToken is a token of driver ns/leader that no attempt runs under.
func endedToken(ns string, leader types.UID) string {
	var b [4]byte
	_, _ = rand.Read(b[:])
	return ns + "/" + string(leader) + endedTokenTag + hex.EncodeToString(b[:])
}

// podClaim splits pod's restore claim into its phase and token, "" when
// it has none.
func podClaim(p *corev1.Pod) (phase, token string) {
	phase, token, _ = strings.Cut(p.Annotations[restoreClaimAnnotation], " ")
	return phase, token
}

// attemptToken is the token of attempt entry v: its head, without the
// ranks.
func attemptToken(v string) string {
	head, _, _ := strings.Cut(v, ";")
	return head
}

// claimDriver is the UID of the driver pod (the leader) of the attempt
// whose token is token: <ns>/<uid>@<start>#<nonce>.
func claimDriver(token string) types.UID {
	who, _, _ := strings.Cut(token, "@")
	_, uid, _ := strings.Cut(who, "/")
	return types.UID(uid)
}

// newAttemptHead is a fresh attempt entry head for leader:
// <ns>/<uid>@<start>#<nonce>.
func newAttemptHead(leader *corev1.Pod) string {
	var b [6]byte
	_, _ = rand.Read(b[:])
	return leader.Namespace + "/" + string(leader.UID) + "@" + time.Now().UTC().Format(time.RFC3339) + "#" + hex.EncodeToString(b[:])
}

// patchClaim sets pod p's claim to value (nil: removes it), bound to p's
// UID and, when known, its resourceVersion: a pod changed since p was read
// is a conflict. It returns the pod as written.
func (a *Agent) patchClaim(ctx context.Context, p *corev1.Pod, value *string) (*corev1.Pod, error) {
	md := map[string]any{"uid": string(p.UID), "annotations": map[string]any{restoreClaimAnnotation: value}}
	if p.ResourceVersion != "" {
		md["resourceVersion"] = p.ResourceVersion
	}
	b, err := json.Marshal(map[string]any{"metadata": md})
	if err != nil {
		return nil, err
	}
	return a.kubeClient.CoreV1().Pods(p.Namespace).Patch(ctx, p.Name, types.MergePatchType, b, metav1.PatchOptions{})
}

// claimRanks writes phase under token on every rank, in place: each rank
// becomes the pod as written. Each write is bound to the pod as the
// attempt last read or wrote it (UID and resourceVersion), and the pod is
// read again only on a conflict (the kubelet writes the pod's status). A rank that was replaced, or whose
// claim forbids it, fails the claim: claimChosen never takes over another
// attempt's restoring claim; claimRestoring needs the rank still chosen
// under token. The ranks claimed before a failure keep their claim, which
// the attempt's end handles.
func (c *criuAutoRestorer) claimRanks(ctx context.Context, ranks []*corev1.Pod, phase, token string) error {
	v := phase + " " + token
	for i, p := range ranks {
		cur := p
		err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
			if cur == nil {
				var err error
				if cur, err = c.a.kubeClient.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{}); err != nil {
					return err
				}
			}
			if cur.UID != p.UID {
				return fmt.Errorf("replaced since it was chosen")
			}
			was, by := podClaim(cur)
			switch {
			case phase == claimChosen && was == claimRestoring && by != token:
				return fmt.Errorf("another attempt restores into it")
			case phase == claimChosen && was == claimChosen && by != token:
				// Another attempt's choice is taken over only once that
				// attempt is not live (a stale attempt never takes a live
				// one's).
				live, err := c.claimLive(ctx, cur, by)
				if err != nil {
					return fmt.Errorf("cannot tell whether the attempt that chose it is live: %w", err)
				}
				if live {
					return fmt.Errorf("chosen by another live attempt")
				}
			case phase == claimRestoring && (was != claimChosen || by != token):
				return fmt.Errorf("no longer chosen by this attempt (claim %q)", cur.Annotations[restoreClaimAnnotation])
			}
			np, err := c.a.patchClaim(ctx, cur, &v)
			if err != nil {
				cur = nil // read it again
				return err
			}
			ranks[i] = np
			return nil
		})
		if err != nil {
			return fmt.Errorf("claim pod %s/%s %s: %w", p.Namespace, p.Name, phase, err)
		}
	}
	return nil
}

// unclaim removes pod p's claim if it is still claimChosen under token: a
// pod another attempt claimed since, or one that is restoring, keeps its
// claim.
func (c *criuAutoRestorer) unclaim(ctx context.Context, p *corev1.Pod, token string) error {
	return c.releaseClaim(ctx, p, func(phase, t string) bool { return phase == claimChosen && t == token })
}

// releaseClaims removes, from each pod, any claim of token's attempt,
// chosen or restoring: for an attempt that ends before its restore
// started, in which no restore ran.
func (c *criuAutoRestorer) releaseClaims(ctx context.Context, pods []*corev1.Pod, token string, log *logrus.Entry) {
	for _, p := range pods {
		if p == nil {
			continue
		}
		if err := c.releaseClaim(ctx, p, func(_, t string) bool { return t == token }); err != nil {
			log.WithError(err).WithField("placeholder", p.Name).Warn("CRIU group restore: could not release a pod's claim; the claim ends with the attempt's lease")
		}
	}
}

// releaseClaim removes pod p's claim if mine says it is still the one to
// remove, read again (and again on a conflict) and bound to that read: a
// replaced pod, or one claimed anew, keeps its claim.
func (c *criuAutoRestorer) releaseClaim(ctx context.Context, p *corev1.Pod, mine func(phase, token string) bool) error {
	return retry.RetryOnConflict(retry.DefaultRetry, func() error {
		cur, err := c.a.kubeClient.CoreV1().Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			return nil
		}
		if err != nil {
			return err
		}
		if cur.UID != p.UID {
			return nil
		}
		if phase, t := podClaim(cur); t == "" || !mine(phase, t) {
			return nil
		}
		_, err = c.a.patchClaim(ctx, cur, nil)
		if apierrors.IsNotFound(err) {
			return nil
		}
		return err
	})
}

// claimLive reports whether token's attempt is live, for pod p of its
// instance: this agent runs it now, or its lease is live as this agent
// sees it (leaseLive), on the group record of p's key or, with none, on
// the key's attempt record (attemptRecordName). No group key, an ended
// token, no record or no lease: not live. Every attempt has a lease while
// it runs, so there is no other rule. An error when a record cannot be
// read: the caller decides nothing.
func (c *criuAutoRestorer) claimLive(ctx context.Context, p *corev1.Pod, token string) (bool, error) {
	if _, running := c.runningTokens.Load(token); running {
		return true, nil
	}
	key := p.Annotations[webhook.CRIUGroupAnnotation]
	if key == "" || strings.Contains(token, endedTokenTag) {
		return false, nil
	}
	rec, d, err := c.leaseRecordOf(ctx, key, token)
	if apierrors.IsNotFound(err) {
		c.forgetLeases(criuGroupConfigMapName(key))
		c.forgetLeases(attemptRecordName(key))
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return c.leaseLive(rec, leaseKey(token), d[leaseKey(token)]), nil
}

// committedPrefix starts a record entry naming a group restore that
// committed: committed.<hash of its attempt token> = "<when, RFC 3339>
// <token>", written by its commit (commitGroupRestore), in the same
// compare-and-swap. It is what tells a marked rank whose attempt
// committed, whose claim the attempt could not release, from one of an
// attempt that did not (considerRestoringClaim). Kept committedKeep:
// longer than the sweep takes to see every rank (claimSweepEvery, on the
// pods' events and resyncs), and past that for as long as a pod still
// holds the attempt's claim (heldCommits): a rank whose agent was down
// longer is released, not deleted, when it is back.
const committedPrefix = "committed."

var committedKeep = time.Hour

// committedKey is the commit entry of attempt token (committedPrefix).
func committedKey(token string) string {
	sum := sha256.Sum256([]byte(token))
	return committedPrefix + hex.EncodeToString(sum[:8])
}

// commitEntry is the commit entry of attempt token, written at now.
func commitEntry(now time.Time, token string) string {
	return now.UTC().Format(time.RFC3339) + " " + token
}

// commitAt splits commit entry v into when it was written and its token.
func commitAt(v string) (time.Time, string, error) {
	at, token, _ := strings.Cut(v, " ")
	t, err := time.Parse(time.RFC3339, at)
	return t, token, err
}

// pruneCommitted drops the commit entries of d older than committedKeep,
// or unreadable, but those in held (heldCommits).
func pruneCommitted(d map[string]string, now time.Time, held map[string]bool) {
	for k, v := range d {
		if strings.HasPrefix(k, committedPrefix) && !held[k] {
			if at, _, err := commitAt(v); err != nil || now.Sub(at) > committedKeep {
				delete(d, k)
			}
		}
	}
}

// holdsRecentCommit reports whether d holds a commit entry younger than
// committedKeep. No record that holds one, or one a pod still claims
// under (keepsCommit), is retired, by any path (retireAttemptRecord,
// retireAttemptRecords, retireRecord): the sweep reads it to release the
// claims of that commit's ranks.
func holdsRecentCommit(d map[string]string, now time.Time) bool {
	for k, v := range d {
		if strings.HasPrefix(k, committedPrefix) {
			if at, _, err := commitAt(v); err == nil && now.Sub(at) <= committedKeep {
				return true
			}
		}
	}
	return false
}

// heldCommits is the set of d's commit entries past committedKeep whose
// attempt a pod still holds the claim of (a rank whose claim the attempt
// could not release, its agent down since), or which cannot be told
// (the pods not listed): those are kept, or the sweep would end a
// committed rank as one of an attempt that never committed.
func (a *Agent) heldCommits(ctx context.Context, d map[string]string, now time.Time) map[string]bool {
	held := map[string]bool{}
	pods := map[string]map[string]bool{} // namespace -> claim tokens; nil: not listed
	for k, v := range d {
		if !strings.HasPrefix(k, committedPrefix) {
			continue
		}
		at, token, err := commitAt(v)
		if err != nil || token == "" || now.Sub(at) <= committedKeep {
			continue
		}
		ns, _, _ := parseAttempt(token)
		claims, seen := pods[ns]
		if !seen {
			if l, err := a.kubeClient.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{}); err == nil {
				claims = map[string]bool{}
				for i := range l.Items {
					if _, t := podClaim(&l.Items[i]); t != "" {
						claims[t] = true
					}
				}
			}
			pods[ns] = claims
		}
		if claims == nil || claims[token] {
			held[k] = true
		}
	}
	return held
}

// keepsCommit reports whether record data d may not be retired: it holds
// a recent commit entry, or one a pod still claims under.
func (a *Agent) keepsCommit(ctx context.Context, d map[string]string) bool {
	now := time.Now()
	return holdsRecentCommit(d, now) || len(a.heldCommits(ctx, d, now)) > 0
}

// attemptCommitted reports whether token's group restore of key
// committed: its commit entry (committedKey) is on the group record of
// key or on the key's attempt record, its two homes (attemptHome). No
// key, no record, or no entry: not committed. An error when a record
// cannot be read: the caller decides nothing.
func (c *criuAutoRestorer) attemptCommitted(ctx context.Context, key, token string) (bool, error) {
	if key == "" {
		return false, nil
	}
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	for _, name := range []string{criuGroupConfigMapName(key), attemptRecordName(key)} {
		cm, err := cms.Get(ctx, name, metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			continue
		}
		if err != nil {
			return false, err
		}
		if _, ok := cm.Data[committedKey(token)]; ok {
			return true, nil
		}
	}
	return false, nil
}

// settleAttempt decides, for good, whether attempt token's group restore
// of key committed. Its commit entry on either of its homes
// (attemptCommitted): committed. Otherwise the attempt's entry (one whose
// head is token) is removed from each record, in a compare-and-swap that
// finds no commit entry there first: the commit, which needs that entry
// on its home record (commitGroupRestore), can never land after, and the
// attempt did not commit. The commit's settling of an outcome it does not
// know and the sweep's end of a marked rank (considerRestoringClaim) both
// decide so, on the same record: a commit and the delete of a rank it
// marked exclude each other. An error when a record cannot be read or
// written: nothing is decided.
func (c *criuAutoRestorer) settleAttempt(ctx context.Context, key, token string) (bool, error) {
	if key == "" {
		return false, nil
	}
	if committed, err := c.attemptCommitted(ctx, key, token); err != nil || committed {
		return committed, err
	}
	committed := false
	for _, name := range []string{criuGroupConfigMapName(key), attemptRecordName(key)} {
		err := c.updateRecord(ctx, name, func(d map[string]string) bool {
			if _, ok := d[committedKey(token)]; ok {
				committed = true
				return false
			}
			changed := false
			for k, v := range d {
				if strings.HasPrefix(k, groupAttemptPrefix) && attemptToken(v) == token {
					delete(d, k)
					changed = true
				}
			}
			return changed
		})
		if apierrors.IsNotFound(err) {
			continue
		}
		if err != nil {
			return false, err
		}
		if committed {
			return true, nil
		}
	}
	return false, nil
}

// attemptRecordName is the ConfigMap of key's attempt record: the attempt
// entry and lease of a restore whose instance has no group record of key
// (beginAttemptToken), so that every attempt has a lease. It is not a
// group record: no capture, verification or retirement of records reads
// it (attemptRecordLabel, not the records' label).
func attemptRecordName(key string) string { return attemptRecordPrefix + key }

const (
	// attemptRecordPrefix starts the name of every attempt record.
	attemptRecordPrefix = "nvsnap-criu-attempt-"
	// attemptRecordLabel marks an attempt record: the attempt entry and
	// lease of a restore whose instance has no group record it may act
	// under.
	attemptRecordLabel = "nvsnap.io/attempt-record"
)

// leaseRecordOf is the record that holds token's attempt of key, and its
// data: the group record when it holds the attempt's entry or lease
// (holdsAttempt), else the attempt record when that does, else whichever
// of them is there (group first), which then holds neither: its reader
// sees no lease and no entry. NotFound when there is neither. Every
// reader and writer of an attempt's entry and lease finds it here, the
// record it was written to (beginAttemptToken) included.
func (c *criuAutoRestorer) leaseRecordOf(ctx context.Context, key, token string) (string, map[string]string, error) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	var first map[string]string
	firstName := ""
	var nf error
	for _, name := range []string{criuGroupConfigMapName(key), attemptRecordName(key)} {
		cm, err := cms.Get(ctx, name, metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			nf = err
			continue
		}
		if err != nil {
			return "", nil, err
		}
		if holdsAttempt(cm.Data, token) {
			return name, cm.Data, nil
		}
		if firstName == "" {
			firstName, first = name, cm.Data
		}
	}
	if firstName == "" {
		return "", nil, nf
	}
	return firstName, first, nil
}

// holdsAttempt reports whether record data d holds token's attempt: its
// lease, or an attempt entry whose head is token.
func holdsAttempt(d map[string]string, token string) bool {
	if d[leaseKey(token)] != "" {
		return true
	}
	for k, v := range d {
		if strings.HasPrefix(k, groupAttemptPrefix) && attemptToken(v) == token {
			return true
		}
	}
	return false
}

// updateLeaseRecord is updateGroupRecord on the record that holds token's
// attempt of key (leaseRecordOf); change gets the record's name with its
// data. NotFound when there is no record.
func (c *criuAutoRestorer) updateLeaseRecord(ctx context.Context, key, token string, change func(d map[string]string, rec string) bool) error {
	rec, _, err := c.leaseRecordOf(ctx, key, token)
	if err != nil {
		return err
	}
	return c.updateRecord(ctx, rec, func(d map[string]string) bool { return change(d, rec) })
}

// createAttemptRecord creates key's attempt record with the data change
// writes into an empty map; an attempt record already there is updated
// with change instead (updateRecord).
func (c *criuAutoRestorer) createAttemptRecord(ctx context.Context, key string, change func(map[string]string) bool) error {
	err := c.updateRecord(ctx, attemptRecordName(key), change)
	if !apierrors.IsNotFound(err) {
		return err
	}
	d := map[string]string{}
	if !change(d) {
		return nil
	}
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{
		Name: attemptRecordName(key), Namespace: c.a.criuFailedNamespace(),
		Labels: map[string]string{attemptRecordLabel: "true"},
	}, Data: d}
	_, err = c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Create(ctx, cm, metav1.CreateOptions{})
	if apierrors.IsAlreadyExists(err) {
		return c.updateRecord(ctx, attemptRecordName(key), change)
	}
	return err
}

// retireAttemptRecord deletes key's attempt record once an attempt that
// used it has ended (its lease dropped), unless another attempt's lease
// in it is live or it holds a recent commit (holdsRecentCommit, the rule
// of every retirement of a record); bound to the record as read.
func (c *criuAutoRestorer) retireAttemptRecord(ctx context.Context, key string, log *logrus.Entry) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	cm, err := cms.Get(ctx, attemptRecordName(key), metav1.GetOptions{})
	if err != nil {
		return // none, or read later by retireAttemptRecords
	}
	for k, v := range cm.Data {
		if strings.HasPrefix(k, claimLeasePrefix) && c.leaseLive(cm.Name, k, v) {
			return // another attempt's lease
		}
	}
	if c.a.keepsCommit(ctx, cm.Data) {
		return // retired by retireAttemptRecords once it expires
	}
	rv := cm.ResourceVersion
	err = cms.Delete(ctx, cm.Name, metav1.DeleteOptions{Preconditions: &metav1.Preconditions{ResourceVersion: &rv}})
	if err != nil && !apierrors.IsNotFound(err) && !apierrors.IsConflict(err) {
		log.WithError(err).Info("CRIU group restore: cannot retire the attempt record yet; the record sweep does")
	}
}

// retireAttemptRecords deletes the attempt records none of whose leases is
// live as this agent sees it: their attempts ended (each record read on
// two sweeps a TTL apart at least, as a lease is first seen live). A
// record holding a commit entry younger than committedKeep, or one a pod
// still claims under (keepsCommit), is kept: the
// sweep reads it to release the claims of that commit's ranks
// (settleAttempt).
func (c *criuAutoRestorer) retireAttemptRecords(ctx context.Context) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	l, err := cms.List(ctx, metav1.ListOptions{LabelSelector: attemptRecordLabel + "=true"})
	if err != nil {
		c.a.log.WithError(err).Warn("record retirement: cannot list the attempt records; retiring none this sweep")
		return
	}
	for i := range l.Items {
		cm := &l.Items[i]
		live := false
		for k, v := range cm.Data {
			if strings.HasPrefix(k, claimLeasePrefix) && c.leaseLive(cm.Name, k, v) {
				live = true
			}
		}
		if live || c.a.keepsCommit(ctx, cm.Data) {
			continue
		}
		rv := cm.ResourceVersion
		if err := cms.Delete(ctx, cm.Name, metav1.DeleteOptions{Preconditions: &metav1.Preconditions{ResourceVersion: &rv}}); err == nil {
			c.forgetLeases(cm.Name) // only this record's: sightings are per record
		}
	}
}

// renewLease keeps the lease of leader's attempt token on group record key
// fresh until ctx ends: every claimLeaseRenew, fenced on the attempt entry
// still having that head. Superseded, it drops the lease and stops, so
// the attempt's claims stop being live at once. Expired leases of other
// attempts go with each renewal.
func (c *criuAutoRestorer) renewLease(ctx context.Context, key string, leader *corev1.Pod, token string, log *logrus.Entry) {
	k, lk := groupAttemptKey(leader), leaseKey(token)
	t := time.NewTicker(claimLeaseRenew)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		stop, lapsed := false, false
		var at time.Time
		var gone []string // sightings to forget once the write lands
		// Each write within the margin: one that lands later could renew
		// a lease a reader has taken as expired.
		wctx, cancel := context.WithTimeout(ctx, claimLeaseMargin())
		err := c.updateLeaseRecord(wctx, key, token, func(d map[string]string, rec string) bool {
			at, gone = time.Now(), nil // before the write is sent
			stop = attemptToken(d[k]) != token
			if stop {
				_, had := d[lk]
				delete(d, lk)
				gone = []string{rec + "\x00" + lk}
				return had
			}
			if lapsed = c.leaseLapsed(leader.UID); lapsed {
				// Final: a reader may have ended the attempt's pods; a new
				// value would make them live again to the rest. The
				// attempt stops at its next check (attemptStillCurrent).
				return false
			}
			gone = c.pruneLeases(rec, d)
			d[lk] = leaseValue()
			return true
		})
		cancel()
		if err != nil {
			log.WithError(err).Warn("CRIU group restore: cannot renew the attempt's lease; trying again")
			continue
		}
		c.forgetSightings(gone)
		if lapsed {
			log.Warn("CRIU group restore: the attempt's lease lapsed; not renewing it")
		}
		if stop || lapsed {
			return
		}
		c.renewed(leader.UID, token, at)
	}
}

// pruneLeases drops, from data d of record rec, every lease this agent
// has seen unchanged for claimLeaseTTL (leaseLive): its attempt is not
// live. A sighting of a lease d does not hold as read goes now: no write
// is needed for the record not to hold it. It returns the sightings of
// the leases it dropped from d, which its caller forgets once the write
// that removes them has landed (forgetSightings): until then the lease
// is still there, and a sighting dropped early would make it live again
// for a TTL. A caller that drops a lease itself does so after this call
// (dropLeaseFrom).
func (c *criuAutoRestorer) pruneLeases(rec string, d map[string]string) []string {
	c.leaseSeen.Range(func(id, _ any) bool {
		if lk, ok := strings.CutPrefix(id.(string), rec+"\x00"); ok {
			if _, held := d[lk]; !held {
				c.leaseSeen.Delete(id)
			}
		}
		return true
	})
	var gone []string
	for k, v := range d {
		if strings.HasPrefix(k, claimLeasePrefix) && !c.leaseLive(rec, k, v) {
			delete(d, k)
			gone = append(gone, rec+"\x00"+k)
		}
	}
	return gone
}

// dropLeaseFrom drops lease lk from data d of record rec, and adds its
// sighting to gone, to be forgotten once the write lands.
func dropLeaseFrom(rec string, d map[string]string, lk string, gone []string) []string {
	if _, ok := d[lk]; ok {
		delete(d, lk)
		gone = append(gone, rec+"\x00"+lk)
	}
	return gone
}

// forgetSightings drops sightings ids: their leases' removal landed.
func (c *criuAutoRestorer) forgetSightings(ids []string) {
	for _, id := range ids {
		c.leaseSeen.Delete(id)
	}
}

// dropLease removes the lease of token's attempt from the record that
// holds it (leaseRecordOf), with this agent's sighting of it:
// the attempt has ended, and its claims are not live from now on.
func (c *criuAutoRestorer) dropLease(ctx context.Context, key, token string, log *logrus.Entry) {
	lk := leaseKey(token)
	var gone []string
	err := c.updateLeaseRecord(ctx, key, token, func(d map[string]string, rec string) bool {
		_, had := d[lk]
		delete(d, lk)
		gone = []string{rec + "\x00" + lk}
		return had
	})
	if err == nil {
		c.forgetSightings(gone)
	}
	if err != nil && !apierrors.IsNotFound(err) {
		log.WithError(err).Warn("CRIU group restore: cannot drop the attempt's lease; it expires")
	}
}

// deletePodAt deletes pod p by its UID and resourceVersion, retrying
// within deleteRetryBounds: a pod changed since p was read (a conflict) or
// gone is not deleted, and reported so (deleted false, no error).
func (a *Agent) deletePodAt(ctx context.Context, p *corev1.Pod) (bool, error) {
	uid, rv := p.UID, p.ResourceVersion
	opts := metav1.DeleteOptions{Preconditions: &metav1.Preconditions{UID: &uid}}
	if rv != "" {
		opts.Preconditions.ResourceVersion = &rv
	}
	deleted := false
	b := deleteRetryBounds()
	err := retryUntil(ctx, b.first, b.max, b.total, func() (bool, error) {
		err := a.kubeClient.CoreV1().Pods(p.Namespace).Delete(ctx, p.Name, opts)
		switch {
		case err == nil:
			deleted = true
			return true, nil
		case apierrors.IsNotFound(err) || apierrors.IsConflict(err):
			return true, nil
		}
		return false, err
	})
	return deleted, err
}

// considerRestoringClaim ends a claim when its attempt is no longer
// live. Release the claim of a chosen pod or a committed rank. For an
// uncommitted restoring pod, withdraw its routes before deleting it
// by UID and resourceVersion.
// It acts on the pod as read now, never on the event's object, and never
// deletes a pod started cold (its claim is released). It runs on the
// pod's events, the informer's start and resync included, at most once
// per claimSweepEvery for one pod, so an attempt that ended without
// cleaning up (an agent restart, a failed List) still has an exit.
func (c *criuAutoRestorer) considerRestoringClaim(ctx context.Context, pod *corev1.Pod) {
	if phase, _ := podClaim(pod); phase == "" || pod.DeletionTimestamp != nil {
		return
	}
	if last, ok := c.claimSweptAt.Load(pod.UID); ok && time.Since(last.(time.Time)) < claimSweepEvery {
		return
	}
	c.claimSweptAt.Store(pod.UID, time.Now())
	cur, err := c.a.kubeClient.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
	if err != nil || cur.UID != pod.UID || cur.DeletionTimestamp != nil {
		return
	}
	phase, token := podClaim(cur)
	if phase == "" {
		return
	}
	log := c.a.log.WithFields(logrus.Fields{"pod": cur.Namespace + "/" + cur.Name, "claim": cur.Annotations[restoreClaimAnnotation]})
	if coldStarted(cur) {
		if err := c.releaseClaim(ctx, cur, func(_, t string) bool { return t == token }); err != nil {
			log.WithError(err).Info("CRIU group restore: cannot release the claim on a pod started cold; asking again on a later event")
		}
		return
	}
	live, err := c.claimLive(ctx, cur, token)
	if err != nil {
		log.WithError(err).Info("CRIU group restore: cannot tell whether a claimed pod's attempt is live; asking again on a later event")
		return
	}
	if live {
		return
	}
	if phase != claimRestoring {
		log.Info("CRIU group restore: releasing a pod chosen by an attempt that is no longer live")
		if err := c.unclaim(ctx, cur, token); err != nil {
			log.WithError(err).Info("CRIU group restore: cannot release the pod yet; asking again on a later event")
		}
		return
	}
	routed := kubeDiscoveryRank(cur)
	if routed || cur.Annotations[webhook.CRIURestoredAnnotation] != "" {
		// Routes precede marks. Settle even an unmarked rank before
		// withdrawing its routes so a concurrent commit cannot land
		// after we remove them.
		committed, err := c.settleAttempt(ctx, cur.Annotations[webhook.CRIUGroupAnnotation], token)
		if err != nil {
			log.WithError(err).Info("CRIU group restore: cannot settle whether the pod's attempt committed; asking again on a later event")
			return
		}
		if committed {
			if err := c.recoverGroupVerification(ctx, cur, token); err != nil {
				log.WithError(err).Info("CRIU group restore: cannot name the committed ranks for verification; keeping the claim to retry")
				return
			}
			log.Info("CRIU group restore: releasing the claim of a pod its committed attempt restored")
			if err := c.releaseClaim(ctx, cur, func(_, t string) bool { return t == token }); err != nil {
				log.WithError(err).Info("CRIU group restore: cannot release the claim yet; asking again on a later event")
			}
			return
		}
	}
	// Keep the pod and claim until its registration is gone. A lost
	// pod delete reply can leave no pod for the next event to retry.
	if routed {
		if err = c.a.deleteOwnedRegistrations(ctx, []*corev1.Pod{cur}, true); err != nil {
			log.WithError(err).Warn("CRIU group restore: cannot withdraw an uncommitted rank's routes, will retry on a later event")
			return
		}
	}
	log.Warn("CRIU group restore: a pod restored into by an attempt that is no longer live and did not commit; deleting it, its replacement restores again")
	_, err = c.a.deletePodAt(ctx, cur)
	if err != nil {
		log.WithError(err).Error("CRIU group restore: could not delete a restoring pod of an attempt that is no longer live; asking again on a later event")
	}
}

// recoverGroupVerification runs only after the sweep finds the commit,
// on either home. A lost commit reply can have left the verifying record
// without the ranks it needs. Only the first rank verifies, using the
// ordered list written to its own watch before publication. Never name
// pods for another capture or overwrite a later restore's list.
func (c *criuAutoRestorer) recoverGroupVerification(ctx context.Context, p *corev1.Pod, token string) error {
	key := p.Annotations[webhook.CRIUGroupAnnotation]
	w, ok, err := c.restoredWatchOf(ctx, p.UID)
	if err != nil || !ok || w.record != key || w.attempt != token || w.namespace != p.Namespace ||
		w.checkpoint == "" || w.checkpoint != p.Annotations[webhook.CRIURestoreAnnotation] {
		return err
	}
	if uids := restoredPodUIDs(w.instance); len(uids) == 0 || uids[0] != p.UID {
		return nil
	}
	if why, checkErr := c.groupRecordRefusal(ctx, p, key); checkErr != nil || why != "" {
		return checkErr
	}
	err = c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		if verifyNamespace(d) != p.Namespace || d[groupRestoredPodsKey] != "" {
			return false
		}
		if v := d[groupAttemptKey(p)]; v != "" && attemptToken(v) != token {
			return false
		}
		return recordRestoredPods(d, w.checkpoint, w.instance)
	})
	if apierrors.IsNotFound(err) {
		return nil
	}
	return err
}
