// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Retiring group records. The checkpoint reaper (checkpoint_reaper.go)
// removes a checkpoint, its L2 copy and its catalog row once no usable
// record names it, but nothing removed a record: a complete capture of a
// configuration nobody runs any more held its checkpoints (a TB and more
// per node for a large model) for good, and a failed or abandoned record
// that had used its capture attempts kept its configuration cold for
// good. Two rules now retire records; the reaper then reclaims what they
// named, on every node.
//
//   - Idle: a record in a final state (complete, failed, restore or
//     gpushare failed, or a verification abandoned with its namespace)
//     with no capture, verification or restore for idleRecordAge is
//     deleted. A configuration that comes back starts cold once and is
//     captured again, with its attempts counted afresh.
//   - Disk: when a capture's preflight finds this node's checkpoint
//     filesystem too small for it, the node notes the free space the
//     capture needs (noteCaptureShortfall: the kept-free reserve plus the
//     capture's whole estimate). Each sweep wants that much free, less
//     what is free now and what the reaper is about to remove (so records
//     the idle pass or an earlier sweep retired count), and retires the
//     complete records with checkpoints on this node least recently used
//     first until their checkpoints here cover the rest. A record used
//     within pressureRecordMinIdle, or one a pod on this node restores
//     from, is kept. The capture the preflight refused is not
//     tried again (its instance serves cold); the next one has the room.
//     A low filesystem alone retires nothing: what fills it may not be
//     checkpoints (images, say), and retiring captures for it would free
//     nothing a capture needs while no capture of the node restored.
//
// A configuration's identity pool is one unit (recordUnits): idle only
// when every slot is, retired whole.
//
// A configuration a namespace restore session reads now, or is about to
// (liveRestoreRecords: pending, restoring, or restored and not yet
// serving, within its bound), is kept by both rules: its restore's own
// record writes (the restored pods, the end of a verification) would find
// the record gone, a failed write, and end the restore cold. The session's
// bound ends it, completed or cold, within RestoreTimeout+RestoreWait, and
// the next sweep may retire the configuration.
//
// A delete names the record's resourceVersion, so a record a restore or a
// capture updated since it was read is kept.

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	// idleRecordAge is how long a record in a final state is kept with no
	// capture, verification or restore: past a week a configuration is
	// taken as gone, and one that comes back costs one cold start.
	idleRecordAge = 7 * 24 * time.Hour
	// pressureRecordMinIdle is how recently used a record must not be to
	// be retired for disk: a configuration scaling now keeps its capture.
	pressureRecordMinIdle = time.Hour
	// diskWantedFile, in the checkpoint directory, holds the free space a
	// capture refused on this node needed ("<bytes> <unix seconds>"). A dot
	// file, which the reaper's scan skips.
	diskWantedFile = ".disk-wanted"
	// diskWantedTTL is how long a noted need is acted on.
	diskWantedTTL = time.Hour
)

// Reasons a record is retired, for nvsnap_records_retired_total.
const (
	retireIdle = "idle"
	retireDisk = "disk"
)

// recordFinal reports a group record no capture or verification is under
// way for, that only a new capture changes.
func recordFinal(d map[string]string) bool {
	switch d["state"] {
	case criuGroupStateComplete, criuGroupStateFailed, criuGroupStateRestoreFailed, criuGroupStateGPUShareFailed, criuGroupStateAbandoned:
		return true
	}
	return false
}

// recordLastUse is when record r was last captured, verified, restored or
// given up on, or a restore attempt started on it or renewed its lease
// (restore_claim.go): a record a restore runs under is in use, never idle
// while its lease is renewed. Its creation when it names no time. Zero
// when nothing tells: such a record is never taken as idle.
func recordLastUse(r *corev1.ConfigMap) time.Time {
	last := r.CreationTimestamp.Time
	later := func(s string) {
		if t, err := time.Parse(time.RFC3339Nano, s); err == nil && t.After(last) {
			last = t
		}
	}
	for _, k := range []string{"startedAt", "verifiedAt", groupAbandonedKey} {
		later(r.Data[k])
	}
	for k, v := range r.Data {
		switch {
		case strings.HasPrefix(k, claimLeasePrefix):
			// <time>#<nonce>, written by the renewing agent: recency only,
			// at the scale of idleRecordAge, never liveness.
			at, _, _ := strings.Cut(v, "#")
			later(at)
		case strings.HasPrefix(k, groupAttemptPrefix):
			// <ns>/<uid>@<start>#<nonce>[;ranks]
			_, rest, _ := strings.Cut(attemptToken(v), "@")
			at, _, _ := strings.Cut(rest, "#")
			later(at)
		}
	}
	for _, e := range strings.Fields(r.Data[groupRestoresKey]) {
		at, _, _ := strings.Cut(e, "=")
		later(at)
	}
	return last
}

// retireRecord deletes record r unless it changed since it was read, or
// holds a commit entry it must keep (keepsCommit).
func (a *Agent) retireRecord(ctx context.Context, r *corev1.ConfigMap, reason string, fields map[string]any) bool {
	if a.keepsCommit(ctx, r.Data) {
		return false // retired once the commit expires
	}
	rv := r.ResourceVersion
	err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Delete(ctx, r.Name,
		metav1.DeleteOptions{Preconditions: &metav1.Preconditions{ResourceVersion: &rv}})
	if apierrors.IsNotFound(err) || apierrors.IsConflict(err) {
		return false // another agent retired it, or it was used since
	}
	log := a.log.WithField("record", r.Name).WithField("reason", reason).WithField("state", r.Data["state"]).
		WithField("lastUse", recordLastUse(r).UTC().Format(time.RFC3339))
	for k, v := range fields {
		log = log.WithField(k, v)
	}
	if err != nil {
		log.WithError(err).Warn("record retirement: cannot delete the record; trying on the next sweep")
		return false
	}
	metrics.CountRecordRetired(reason)
	log.Info("record retirement: retired the record; the reaper reclaims the checkpoints it named")
	return true
}

// recordUnit is the records retired together: a configuration's record,
// with its identity pool's slots (identity_pool.go) when it has them,
// highest slot first and the configuration's own record last. A pool's
// lookups stop at its first missing slot, so a pool is retired whole and
// from the top: one that is only partly retired never has a gap below a
// slot it keeps.
type recordUnit []*corev1.ConfigMap

// recordUnits groups the group records in records by configuration.
func recordUnits(records []corev1.ConfigMap) []recordUnit {
	type member struct {
		r    *corev1.ConfigMap
		slot int
	}
	byBase := map[string][]member{}
	for i := range records {
		r := &records[i]
		key, ok := strings.CutPrefix(r.Name, criuGroupConfigMapPrefix)
		if !ok {
			continue
		}
		base, slot := key, 0
		if i := strings.LastIndex(key, "-s"); i > 0 {
			if k, ok := poolSlotOf(key[:i], key); ok {
				base, slot = key[:i], k
			}
		}
		byBase[base] = append(byBase[base], member{r, slot})
	}
	bases := make([]string, 0, len(byBase))
	for b := range byBase {
		bases = append(bases, b)
	}
	sort.Strings(bases)
	out := make([]recordUnit, 0, len(bases))
	for _, b := range bases {
		ms := byBase[b]
		sort.Slice(ms, func(i, j int) bool { return ms[i].slot > ms[j].slot })
		u := make(recordUnit, len(ms))
		for i, m := range ms {
			u[i] = m.r
		}
		out = append(out, u)
	}
	return out
}

// lastUse is the latest use of any record of u; zero when one's is unknown.
func (u recordUnit) lastUse() time.Time {
	var last time.Time
	for _, r := range u {
		t := recordLastUse(r)
		if t.IsZero() {
			return time.Time{}
		}
		if t.After(last) {
			last = t
		}
	}
	return last
}

// retire deletes u's records in order, stopping at the first it cannot:
// what is left has no gap. It reports how many it retired.
func (a *Agent) retireUnit(ctx context.Context, u recordUnit, reason string, fields map[string]any) int {
	n := 0
	for _, r := range u {
		if !a.retireRecord(ctx, r, reason, fields) {
			break
		}
		n++
	}
	return n
}

// liveRestoreRecords are the keys of the records a namespace restore
// session among records reads now, or is about to
// (nscapture.Sessions.LiveRecords): records holds the sessions too, which
// carry the same managed-by label.
func (a *Agent) liveRestoreRecords(records []corev1.ConfigMap, now time.Time) map[string]bool {
	s := &nscapture.Sessions{Config: nscapture.DefaultConfig()}
	if n := a.namespaceCapture(); n != nil {
		s = n.sessions
	}
	return s.LiveRecords(records, now)
}

// restoring reports whether a restore session reads any record of u
// (live: liveRestoreRecords).
func (u recordUnit) restoring(live map[string]bool) bool {
	for _, r := range u {
		if live[strings.TrimPrefix(r.Name, criuGroupConfigMapPrefix)] {
			return true
		}
	}
	return false
}

// retireIdleRecords deletes the configurations whose records are all in a
// final state and unused for idleRecordAge, but none a restore session
// reads.
func (a *Agent) retireIdleRecords(ctx context.Context, records []corev1.ConfigMap, now time.Time) {
	live := a.liveRestoreRecords(records, now)
	for _, u := range recordUnits(records) {
		if u.restoring(live) {
			continue
		}
		final := true
		for _, r := range u {
			final = final && recordFinal(r.Data)
		}
		last := u.lastUse()
		if !final || last.IsZero() || now.Sub(last) < idleRecordAge {
			continue
		}
		a.retireUnit(ctx, u, retireIdle, nil)
	}
}

// noteCaptureShortfall notes, from a capture's own preflight findings on
// this node, the free space its refused member needed: the kept-free
// reserve plus the member's whole estimate. A larger need noted within
// diskWantedTTL is kept.
func (a *Agent) noteCaptureShortfall(findings []PreflightFinding, now time.Time) {
	keep := a.config.CaptureDiskKeepPercent
	if keep <= 0 || keep >= 100 {
		return
	}
	var need int64
	for _, f := range findings {
		if f.Check == diskCheck && f.Severity == preflightBlock && f.Node == a.config.NodeName && f.DiskBytes > f.DiskRoom {
			need = max(need, f.DiskBytes)
		}
	}
	if need == 0 {
		return
	}
	_, total, err := diskSpace(a.config.CheckpointDir)
	if err != nil {
		a.log.WithError(err).Warn("record retirement: cannot read the checkpoint filesystem; the capture's shortfall is not noted")
		return
	}
	a.noteDiskWanted(int64(total/100*uint64(keep))+need, now) //nolint:gosec // keep checked to be 1..99
}

// noteDiskWanted keeps the free space want for the next sweeps
// (retireForDisk), unless a larger want is still noted.
func (a *Agent) noteDiskWanted(want int64, now time.Time) {
	if want <= 0 || a.config.CheckpointDir == "" {
		return
	}
	a.diskNoteMu.Lock()
	defer a.diskNoteMu.Unlock()
	if a.diskWanted(now) >= want {
		return
	}
	diskNoteBetween()
	// Written whole, then renamed: a sweep never reads a partial note.
	p := filepath.Join(a.config.CheckpointDir, diskWantedFile)
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, []byte(fmt.Sprintf("%d %d\n", want, now.Unix())), 0o644); err != nil { //nolint:gosec // node-local note, no secret
		a.log.WithError(err).Warn("record retirement: cannot note the free space a capture needs")
		return
	}
	if err := os.Rename(tmp, p); err != nil {
		_ = os.Remove(tmp)
		a.log.WithError(err).Warn("record retirement: cannot note the free space a capture needs")
	}
}

// diskNoteBetween runs between a note's read and its write; a hook for
// tests.
var diskNoteBetween = func() {}

// clearDiskWanted removes note, the one a sweep read and found met, unless
// another has replaced it since: a later capture's need stays.
func (a *Agent) clearDiskWanted(note diskNote) {
	a.diskNoteMu.Lock()
	defer a.diskNoteMu.Unlock()
	if cur, ok := a.readDiskNote(); !ok || cur != note {
		return
	}
	_ = os.Remove(filepath.Join(a.config.CheckpointDir, diskWantedFile))
}

// diskNote is a noted need: the free space wanted and when (unix seconds).
type diskNote struct{ want, at int64 }

// readDiskNote returns the note as written, however old.
func (a *Agent) readDiskNote() (diskNote, bool) {
	b, err := os.ReadFile(filepath.Join(a.config.CheckpointDir, diskWantedFile))
	if err != nil {
		return diskNote{}, false
	}
	f := strings.Fields(string(b))
	if len(f) != 2 {
		return diskNote{}, false
	}
	n, err1 := strconv.ParseInt(f[0], 10, 64)
	at, err2 := strconv.ParseInt(f[1], 10, 64)
	if err1 != nil || err2 != nil {
		return diskNote{}, false
	}
	return diskNote{n, at}, true
}

// currentDiskNote returns the note noted within diskWantedTTL.
func (a *Agent) currentDiskNote(now time.Time) (diskNote, bool) {
	n, ok := a.readDiskNote()
	if !ok || now.Sub(time.Unix(n.at, 0)) > diskWantedTTL {
		return diskNote{}, false
	}
	return n, true
}

// diskWanted returns the free space noted within diskWantedTTL; 0 when none.
func (a *Agent) diskWanted(now time.Time) int64 {
	n, _ := a.currentDiskNote(now)
	return n.want
}

// dirBytes is the space the files under dir take on disk.
func dirBytes(dir string) int64 {
	var n int64
	_ = filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil //nolint:nilerr // a file gone or unreadable counts as nothing
		}
		if fi, err := d.Info(); err == nil {
			if st, ok := fi.Sys().(*syscall.Stat_t); ok {
				n += st.Blocks * 512
			} else {
				n += fi.Size()
			}
		}
		return nil
	})
	return n
}

// retireForDisk retires the configurations with complete captures on this
// node, least recently used first, until the free space a capture noted
// (diskWanted) is covered by what is free, what the reaper is about to
// remove, and what their checkpoints hold here. It reports whether
// anything is to be freed, so the reaper reclaims at once.
func (a *Agent) retireForDisk(ctx context.Context, records []corev1.ConfigMap, pods []corev1.Pod, now time.Time) bool {
	note, ok := a.currentDiskNote(now)
	want := note.want
	if !ok || want <= 0 {
		return false
	}
	avail, _, err := diskSpace(a.config.CheckpointDir)
	if err != nil {
		a.log.WithError(err).Warn("record retirement: cannot read the checkpoint filesystem; retiring nothing for disk")
		return false
	}
	// What the reaper removes this sweep at the pressure age: records
	// retired by the idle pass or an earlier sweep, not yet reclaimed.
	var pending int64
	if dead, err := a.retirableCheckpoints(ctx, pods, now, pressureRetireAge); err == nil {
		for id := range dead {
			pending += dirBytes(filepath.Join(a.config.CheckpointDir, id))
		}
	}
	need := want - int64(avail) - pending //nolint:gosec // bounded by the filesystem size
	if need <= 0 {
		if int64(avail) >= want { //nolint:gosec // bounded by the filesystem size
			a.clearDiskWanted(note)
		}
		return pending > 0
	}
	inUse := map[string]bool{}
	for i := range pods {
		if id := pods[i].Annotations[webhook.CRIURestoreAnnotation]; id != "" && pods[i].DeletionTimestamp == nil {
			inUse[id] = true
		}
	}
	type candidate struct {
		u     recordUnit
		last  time.Time
		bytes int64
		// each is what u's records, in retirement order, hold here.
		each []int64
	}
	var cands []candidate
	live := a.liveRestoreRecords(records, now)
	for _, u := range recordUnits(records) {
		last := u.lastUse()
		if last.IsZero() || now.Sub(last) < pressureRecordMinIdle || u.restoring(live) {
			continue
		}
		var bytes int64
		each := make([]int64, len(u))
		eligible := true
		for i, r := range u {
			if !recordFinal(r.Data) {
				eligible = false // a capture or a verification of it is under way
				break
			}
			if r.Data["state"] != criuGroupStateComplete {
				continue // names nothing the reaper keeps
			}
			for k, id := range r.Data {
				if !strings.HasPrefix(k, "checkpoint.") || id == "" {
					continue
				}
				if inUse[id] {
					eligible = false
					break
				}
				dir := filepath.Join(a.config.CheckpointDir, id)
				if _, err := os.Stat(dir); err == nil {
					each[i] += dirBytes(dir)
				}
			}
			if !eligible {
				break
			}
			bytes += each[i]
		}
		if eligible && bytes > 0 {
			cands = append(cands, candidate{u, last, bytes, each})
		}
	}
	sort.Slice(cands, func(i, j int) bool { return cands[i].last.Before(cands[j].last) })
	var freed int64
	retired := false
	for _, c := range cands {
		if freed >= need {
			break
		}
		fields := map[string]any{"node": a.config.NodeName, "bytes": c.bytes, "needed": need}
		// A pool retired only in part frees what its retired slots held.
		n := a.retireUnit(ctx, c.u, retireDisk, fields)
		for _, b := range c.each[:n] {
			freed += b
		}
		retired = retired || n > 0
	}
	if freed < need {
		a.log.WithField("needed", need).WithField("freed", freed).WithField("node", a.config.NodeName).
			Warn("record retirement: the checkpoint disk is still short; no other capture on this node may be retired (in use, or used within the last hour)")
	}
	// The note stays until the space is free: the next sweep counts what
	// this one retired (pending) before it takes more.
	return retired || pending > 0
}
