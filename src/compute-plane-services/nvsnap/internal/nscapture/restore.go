// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
)

// RestoreEngine is what the restore driver needs from the agent.
type RestoreEngine interface {
	// Running reports a placeholder ready to be restored into.
	Running(p *corev1.Pod) bool
	// Restore restores every placeholder from its slot's checkpoint, as
	// one group; an error leaves none of them serving. A
	// *ReplacePlaceholders error says the restore did not start because
	// of where some placeholders are: they are replaced, and the restore
	// tried again in their replacements. An error that may pass
	// (TransientAPIError) says nothing was restored: the session goes
	// back to pending and the restore is tried again within its wait. An
	// error from the restore itself, or after it, is never one.
	Restore(ctx context.Context, rec Record, placeholders []*corev1.Pod) error
	// Complete makes the placeholders a restore restored into serve (the
	// agent writes their registrations, then marks them restored), once
	// the session is restored and not completed (Sessions.EndRestore).
	// owns (RestoredUncompleted) is checked right before each write. Any
	// driver may call it for such a session, more than once: the writes
	// are the same. It never undoes what it wrote: a failure returns an
	// error, and undoing is the driver's rollback (the session ends cold
	// first, then the pods, which own the registrations, are deleted). An
	// error that may pass (TransientAPIError, a deadline) leaves the
	// session restored for the next driver; any other makes the driver
	// roll back.
	//
	// restoredAt is when the session became restored (its DecidedAt):
	// the restored marks' time when this engine did not run the restore
	// itself, so a container restart since is seen as one after it.
	Complete(ctx context.Context, rec Record, placeholders []*corev1.Pod, restoredAt time.Time, owns func(context.Context) (bool, error)) error
	// Unregister removes the registrations Complete wrote for the pods ph
	// (their DynamoWorkerMetadata), when owns, checked right before, says
	// the session is still the rollback's, cold: called by a rollback
	// after its session ended cold, so traffic stops at once rather than
	// when the pods are deleted and garbage collection removes what they
	// own. Never for a completed session: EndRestored refuses one.
	Unregister(ctx context.Context, ph []*corev1.Pod, owns func(context.Context) (bool, error)) error
	// Delete deletes a placeholder that will not be restored, bound to
	// its UID; its controller replaces it, and the replacement is
	// admitted cold by the session.
	Delete(ctx context.Context, p *corev1.Pod) error
	// RecordRestored records on the capture's record the placeholders a
	// restore restored into (verification watches them), after Complete
	// and before the session is completed (Sessions.MarkCompleted), so a
	// completed session's pods are always on the record. Any driver may
	// call it, more than once: the writes are the same. Every write checks
	// owns (RestoredUncompleted) right before it, on each compare-and-swap
	// try of the record; once owns says no, nothing is written and it
	// returns nil (the completion that follows is refused too). An error is
	// a write that failed: the session stays restored for the next driver,
	// or its bound ends it cold.
	RecordRestored(ctx context.Context, rec Record, placeholders []*corev1.Pod, owns func(context.Context) (bool, error)) error
	// RecordServed adds the restore, which took took, to the record's
	// history once the session is completed (owns: RestoredCompleted),
	// so a restore that never served is never in it. Once per restore,
	// whichever driver calls it. A driver that stops before it leaves the
	// restore out of the history: the record's last use (idle retirement)
	// is then an earlier one, and the restore still serves.
	RecordServed(ctx context.Context, rec Record, placeholders []*corev1.Pod, took time.Duration, owns func(context.Context) (bool, error)) error
}

// ReplacePlaceholders is a restore that did not start because some of its
// placeholders cannot be restored into where they are (a placeholder got
// the address another member had at capture); nothing was restored. Pods
// (namespace/name) are the placeholders to replace: their controllers'
// replacements get other places, and the restore is tried again in them.
type ReplacePlaceholders struct {
	Pods  []string
	Cause error
}

func (e *ReplacePlaceholders) Error() string {
	if e.Cause != nil {
		return e.Cause.Error()
	}
	return "placeholders " + strings.Join(e.Pods, ", ") + " must be replaced"
}

func (e *ReplacePlaceholders) Unwrap() error { return e.Cause }

// MaxReplacements bounds how many times a namespace's restore replaces
// placeholders (ReplacePlaceholders); past it, the namespace starts cold.
// The same bound as a v1 group restore's replacements.
const MaxReplacements = 3

// Restore outcomes.
const (
	OutcomeRestored = "restored"
	OutcomeCold     = "cold"
	// OutcomeElsewhere: another driver decided, or the session is gone.
	OutcomeElsewhere = "elsewhere"
)

// RestoreDriver restores a namespace from its capture once every slot's
// placeholder runs, or ends its session cold.
type RestoreDriver struct {
	Sessions *Sessions
	Pods     func(ctx context.Context, ns string) ([]corev1.Pod, error)
	Engine   RestoreEngine
	// Poll is the first wait between looks while placeholders come up
	// (default 5 s); it doubles while nothing advances, up to MaxPoll
	// (default 6 Poll), which is also the wait between looks while
	// another driver restores. Each look lists the namespace's pods and
	// reads its session from the API: on every placeholder's node.
	Poll    time.Duration
	MaxPoll time.Duration
	// Sleep waits d, or until ctx ends; nil is a timer.
	Sleep func(ctx context.Context, d time.Duration) error
	// Report, when set, is told what the restore waits on whenever a
	// placeholder advances, and every ReportEvery (default a minute)
	// otherwise.
	Report      func(waiting string, advanced bool)
	ReportEvery time.Duration
	// Replaced, when set, is told that the restore replaced pods, the
	// placeholders it could not start in (ReplacePlaceholders), for the
	// n-th time in the session.
	Replaced func(ns string, pods []string, n int, why error)
	// Warn, when set, is told of a step that failed and is tried again
	// (deleting a placeholder being replaced).
	Warn func(what string, err error)
	// Unfilled, when set, is told once per session, by the driver that
	// ended it cold, that not every slot got a running placeholder within
	// the session's wait (ExpiredWhy): a placeholder that never came,
	// whatever kept it away (a controller that never creates it, a pod
	// that never schedules).
	// owns says, right before each write it makes, whether the session
	// is still the one that driver ended (Sessions.Owns).
	Unfilled func(ctx context.Context, ns string, rec Record, why string, owns func(context.Context) (bool, error))
	// Session, when set, is the namespace's session as read before rec
	// was. The driver restores only within the session it started under
	// (this one, or the first it reads): a session opened since, for a
	// newer capture of the same record (Reset), restores that capture's
	// checkpoints, which rec does not hold.
	Session *Session
}

// Drive runs namespace ns's restore from rec. It is run by the agent of
// every placeholder's node, whichever slots are there: the first to move
// the session to restoring restores; the others wait for the outcome. A
// session found restoring (by another driver, or by one that stopped: an
// agent restart) is waited on until it is decided, or ended cold once it
// is past its bound (ExpiredWhy), so its placeholders never sit idle.
func (d *RestoreDriver) Drive(ctx context.Context, ns string, rec Record) (outcome, detail string, err error) {
	poll := d.Poll
	if poll == 0 {
		poll = 5 * time.Second
	}
	maxPoll := d.MaxPoll
	if maxPoll == 0 {
		maxPoll = 6 * poll
	}
	wait := poll
	every := d.ReportEvery
	if every == 0 {
		every = time.Minute
	}
	prog := newProgress()
	var reported, worked time.Time
	lastOn := "\x00"
	bound := d.Session
	for first := true; ; first = false {
		sess, err := d.Sessions.Get(ctx, ns)
		if err != nil {
			return "", "", err
		}
		if sess == nil || sess.Record != rec.Key {
			return OutcomeElsewhere, "no session for this record", nil
		}
		if bound == nil {
			bound = sess
		}
		if !sameSession(sess, bound) {
			// Its state, progress and replacements change within a
			// session; another session is another capture's.
			return OutcomeElsewhere, "the session was opened again since this driver read the record; the next driver reads it again", nil
		}
		switch sess.State {
		case SessionCold:
			d.deletePlaceholders(ctx, ns, rec, sess)
			return OutcomeCold, sess.Reason, nil
		case SessionPending:
		case SessionRestoring:
			// Another driver's restore (or one whose driver stopped):
			// waited on until decided, or ended cold past its bound.
			if why := d.Sessions.ExpiredWhy(sess); why != "" {
				if out, detail, done, err := d.coldSeen(ctx, ns, rec, sess, why, true); done {
					return out, detail, err
				}
				continue
			}
			if err := d.sleep(ctx, maxPoll); err != nil {
				return "", "", err
			}
			continue
		case SessionRestored:
			// Restored: done once its pods serve (CompletedAt). Until
			// then any driver completes it (Engine.Complete is fenced on
			// the session and bound to the pods' UIDs, so it is the
			// session's, not the attempt's), within RestoreWait of the
			// decision; past it the session ends cold, and its pods,
			// restored ones too, are deleted.
			if !sess.CompletedAt.IsZero() {
				return OutcomeElsewhere, "session restored", nil
			}
			if why := d.Sessions.ExpiredWhy(sess); why != "" {
				if out, detail, done, err := d.coldSeen(ctx, ns, rec, sess, why, true); done {
					return out, detail, err
				}
				continue
			}
			pods, err := d.sessionPods(ctx, ns, rec, bound)
			if err != nil {
				return "", "", err
			}
			var live []*corev1.Pod
			for i := range pods {
				if p := &pods[i]; p.Annotations[SessionAnnotation] == rec.Key && p.DeletionTimestamp == nil && !Terminal(p) {
					live = append(live, p)
				}
			}
			// Exactly the cohort restored, by UID: one missing or
			// replaced (or none recorded) is no restore of the capture.
			ph, missing := cohort(live, sess.Restored)
			if missing != "" {
				return d.rollback(ctx, ns, sess, live, "the restored session cannot be completed: "+missing)
			}
			return d.complete(ctx, ns, rec, sess, ph, 0)
		default:
			return OutcomeElsewhere, "session " + sess.State, nil
		}
		pods, err := d.sessionPods(ctx, ns, rec, bound)
		if err != nil {
			return "", "", err
		}
		// What the restore waits on, and whether any placeholder advanced
		// since the last look. The first look counts as a step: a driver
		// that starts late (its placeholder scheduled last) or again (an agent
		// restart) did not see what came before; RestoreLimit bounds it.
		on := strings.Join(Waiting(pods, rec, d.Engine.Running), "; ")
		advanced := prog.advance(pods, rec, d.Engine.Running) || first
		now := d.Sessions.now()
		// An init that runs without restarting (a long model download) is
		// work under way: it keeps the wait open, recorded once per
		// ReportEvery.
		working := !advanced && prog.busy(pods, rec) && now.Sub(worked) >= every
		// Past RestoreLimit, progress no longer holds the wait: the
		// session ends on this look, below.
		if d.Sessions.PastLimitWhy(sess) != "" {
			advanced, working = false, false
		}
		if advanced || working {
			worked, wait = now, poll
		}
		if advanced || working || now.Sub(reported) >= every {
			reported = now
			if d.Report != nil {
				d.Report(on, advanced || working)
			}
			if advanced || working || on != lastOn {
				lastOn = on
				if err := d.Sessions.Progress(ctx, ns, sess, on, advanced || working); err != nil {
					return "", "", err
				}
			}
			if advanced || working {
				continue // read the session again, with its progress
			}
		}
		if why := d.Sessions.ExpiredWhy(sess); why != "" {
			why = "not every slot had a running placeholder: " + withWaiting(why, on)
			if sess.Replacements > 0 {
				why += fmt.Sprintf("; the restore had replaced placeholders %d times, last: %s", sess.Replacements, sess.ReplacedWhy)
			}
			if out, detail, done, err := d.coldSeen(ctx, ns, rec, sess, why, true); done {
				if err == nil && out == OutcomeCold && d.Unfilled != nil {
					decided := *sess
					decided.State = SessionCold
					d.Unfilled(context.WithoutCancel(ctx), ns, rec, detail, func(ctx context.Context) (bool, error) {
						return d.Sessions.Owns(ctx, ns, &decided, SessionCold)
					})
				}
				return out, detail, err
			}
			continue
		}
		// Placeholders being replaced that are still live (their driver
		// stopped before it deleted them, or a delete failed): deleted
		// again, and nothing restores until they are gone.
		if live := liveReplacing(pods, sess.Replacing); len(live) > 0 {
			d.deleteOwned(context.WithoutCancel(ctx), ns, sess, live)
			if err := d.sleep(ctx, wait); err != nil {
				return "", "", err
			}
			wait = min(2*wait, maxPoll)
			continue
		}
		ph, waiting, perr := Placeholders(pods, rec, d.Engine.Running)
		if perr != nil {
			if out, detail, done, err := d.coldSeen(ctx, ns, rec, sess, perr.Error(), false); done {
				return out, detail, err
			}
			continue
		}
		if waiting != "" {
			if err := d.sleep(ctx, wait); err != nil {
				return "", "", err
			}
			wait = min(2*wait, maxPoll)
			continue
		}
		// A placeholder without its member's admission identity would
		// restore into a pod whose cold-started containers read another
		// one: cold, never restored (nor, in the verify restore, verified).
		if why := IdentityDrift(rec, ns, d.Sessions.Config.IdentityValues, ph); why != "" {
			if out, detail, done, err := d.coldSeen(ctx, ns, rec, sess, "admission identity drift: "+why, false); done {
				return out, detail, err
			}
			continue
		}
		// The controllers as they are now, not as admission read them: one
		// scaled since no longer has the capture's shape. A read that
		// failed (throttled, a timeout) is tried again, within the
		// session's wait (ExpiredWhy), never taken for a change.
		why, serr := d.Sessions.scaleChanged(ctx, rec, ph)
		if serr != nil {
			d.warn("cannot read a controller's /scale before the restore; trying again", serr)
			if err := d.sleep(ctx, wait); err != nil {
				return "", "", err
			}
			wait = min(2*wait, maxPoll)
			continue
		}
		if why != "" {
			if out, detail, done, err := d.coldSeen(ctx, ns, rec, sess, why, false); done {
				return out, detail, err
			}
			continue
		}
		restorer := newRestorer()
		moved, err := d.Sessions.BeginRestore(ctx, ns, sess, restorer)
		if err != nil {
			return "", "", err
		}
		if !moved {
			continue // decided meanwhile: read it again
		}
		// This attempt: every write and delete after the restore is fenced
		// on it (Sessions.EndRestore, Sessions.Owns), so a restore that
		// outlived its session touches no newer attempt.
		mine := *sess
		mine.State, mine.Restorer = SessionRestoring, restorer
		t0 := time.Now()
		if rerr := d.Engine.Restore(ctx, rec, ph); rerr != nil {
			var rp *ReplacePlaceholders
			if errors.As(rerr, &rp) {
				if out, detail, done, err := d.replace(ctx, ns, rec, &mine, ph, rp); done {
					return out, detail, err
				}
				wait = poll
				continue
			}
			if TransientAPIError(rerr) {
				// Nothing was restored (RestoreEngine.Restore): back to
				// pending, only while the session is still this
				// attempt's, and tried again within the session's wait,
				// as a /scale read that failed is.
				d.warn("the restore's checks failed before it ran; trying again", rerr)
				if _, err := d.Sessions.EndRestore(context.WithoutCancel(ctx), ns, &mine, SessionPending, ""); err != nil {
					return "", "", err
				}
				if err := d.sleep(ctx, wait); err != nil {
					return "", "", err
				}
				wait = min(2*wait, maxPoll)
				continue
			}
			if out, detail, done, err := d.coldMine(ctx, ns, rec, &mine, ph, "the restore failed: "+rerr.Error()); done {
				return out, detail, err
			}
			continue
		}
		return d.finish(ctx, ns, rec, &mine, ph, time.Since(t0))
	}
}

// finish ends attempt mine, whose restore into ph ran without error. The
// session moves to restored only while it is still mine's
// (Sessions.EndRestore, endRestored); then, as the session is read again
// (a write whose reply was lost may have landed):
//
//   - mine's, restored: completed (complete).
//   - mine's, ended cold meanwhile (past its bound, by another driver):
//     nothing more; every driver that reads the session cold deletes its
//     pods, each by UID, restored ones too.
//   - a newer attempt's: nothing is written or deleted.
//   - unreadable: an error. A restored session is completed by the next
//     driver, or ended cold past its bound; a restoring one ends cold
//     past its bound; a cold session's pods are deleted by every driver.
func (d *RestoreDriver) finish(ctx context.Context, ns string, rec Record, mine *Session, ph []*corev1.Pod, took time.Duration) (outcome, detail string, err error) {
	mine.Restored = mine.Restored[:0]
	for _, p := range ph {
		mine.Restored = append(mine.Restored, string(p.UID))
	}
	cur, err := d.endRestored(ctx, ns, mine)
	if err != nil {
		return "", "", fmt.Errorf("the restore ran, and its session could not be marked or read; the next driver completes it, or its bound ends it: %w", err)
	}
	done, cold := *mine, *mine
	done.State, cold.State = SessionRestored, SessionCold
	switch {
	case owned(cur, &done, RestoredUncompleted):
		return d.complete(ctx, ns, rec, cur, ph, took)
	case owned(cur, &cold, SessionCold):
		// Its pods, restored ones too, are deleted by every driver, and
		// every placeholder's agent, that reads the session cold.
		return OutcomeCold, "the restore ran after its session ended cold: " + cur.Reason, nil
	default:
		return OutcomeElsewhere, "restored; the session had moved on to a newer attempt, left as it is", nil
	}
}

// complete makes the pods ph of done, a restored session, serve
// (Engine.Complete, bounded by RestoreWait/2), records the pods on the
// capture's record (Engine.RecordRestored), and only then records on the
// session that they serve (markCompleted): a completed session's pods are
// on the record, whichever driver completed it and wherever one stopped.
// Every write is fenced on done (owns, retried while the session cannot
// be read for a reason that may pass), so any driver may complete a
// restored session, whichever attempt restored it, and completing it
// twice writes the same marks. A Complete that fails for a reason that
// may pass (or runs out of time) leaves the session restored: the next
// driver completes it, or its bound ends it cold. One that fails
// otherwise deletes the pods, restored ones too, then ends the session
// cold (Sessions.EndRestored).
func (d *RestoreDriver) complete(ctx context.Context, ns string, rec Record, done *Session, ph []*corev1.Pod, took time.Duration) (outcome, detail string, err error) {
	bg := context.WithoutCancel(ctx)
	// Restored and not completed: once any driver completed the session,
	// none of this one's writes lands on it.
	owns := d.ownsRetrying(ns, done, RestoredUncompleted)
	// Within the session's bound (ExpiredWhy): a completion past it is
	// refused (MarkCompleted), and the session ends cold.
	limit := min(d.Sessions.Config.RestoreWait/2, done.DecidedAt.Add(d.Sessions.Config.RestoreWait).Sub(d.Sessions.now()))
	if limit <= 0 {
		return "", "", errors.New("restored, and past its bound before it could be completed; the next driver ends it cold")
	}
	cctx, cancel := context.WithTimeout(bg, limit)
	cerr := d.Engine.Complete(cctx, rec, ph, done.DecidedAt, owns)
	if cerr == nil {
		// The pods go on the record before the session is completed: a
		// completed session is never driven again, so a driver that
		// stops after its completion has already recorded them.
		if err := d.Engine.RecordRestored(cctx, rec, ph, owns); err != nil {
			cancel()
			return "", "", fmt.Errorf("restored, and its pods could not be recorded; the next driver completes it, or its bound ends it cold: %w", err)
		}
	}
	cancel()
	if cerr == nil {
		completed, err := d.markCompleted(ctx, ns, done)
		if err != nil {
			return "", "", fmt.Errorf("restored, and its completion could not be recorded; the next driver completes it, or its bound ends it cold: %w", err)
		}
		if !completed {
			return OutcomeElsewhere, "restored; the session moved on before its completion was recorded", nil
		}
		// The history only: bounded (SessionCallTimeout), and a failure
		// leaves the restore serving.
		var herr error
		withCallDeadline(bg, func(hctx context.Context) {
			herr = d.Engine.RecordServed(hctx, rec, ph, took, d.ownsRetrying(ns, done, RestoredCompleted))
		})
		if herr != nil {
			d.warn("restored and serving; the restore is not in the record's history", herr)
		}
		return OutcomeRestored, "", nil
	}
	if TransientAPIError(cerr) || errors.Is(cerr, context.DeadlineExceeded) {
		return "", "", fmt.Errorf("restored, and its pods could not be made to serve yet; the next driver completes it, or its bound ends it cold: %w", cerr)
	}
	return d.rollback(ctx, ns, done, ph, "the restore ran, but its pods cannot serve: "+cerr.Error())
}

// rollback ends done, a restored session not completed, cold with why
// (Sessions.EndRestored: compare-and-swap, never a completed session),
// and only then removes its pods' registrations (Engine.Unregister) and
// deletes its pods ph, restored ones too, each by UID, each while the
// session is still done's, cold (deleteOwned). A registration left by a
// failed removal goes with its pod (owner reference). Completion and
// rollback are one compare-and-swap on the session each: whichever lands
// first wins, and the other changes nothing. A delete that fails is tried
// again by every driver, and every placeholder's agent, that reads the
// session cold.
func (d *RestoreDriver) rollback(ctx context.Context, ns string, done *Session, ph []*corev1.Pod, why string) (outcome, detail string, err error) {
	bg := context.WithoutCancel(ctx)
	moved, err := d.Sessions.EndRestored(bg, ns, done, why)
	if err != nil {
		return "", "", fmt.Errorf("%s; the session could not be ended cold, its bound ends it: %w", why, err)
	}
	if !moved {
		return OutcomeElsewhere, "restored; the session was completed or moved on before it could end cold, left as it is", nil
	}
	cold := *done
	cold.State = SessionCold
	d.unregisterCold(bg, ns, &cold, ph)
	d.deleteOwned(bg, ns, &cold, ph)
	return OutcomeCold, why, nil
}

// unregisterCold removes the registrations of pods ph of cold, a session
// that ended cold, while it is still cold's (Engine.Unregister), before
// they are deleted: a delete that fails leaves the pod, and its
// registration must not keep routing traffic to it. Every path that
// deletes a cold session's pods calls it first; the next driver that
// reads the session cold calls it again with the deletes it retries.
func (d *RestoreDriver) unregisterCold(ctx context.Context, ns string, cold *Session, ph []*corev1.Pod) {
	if len(ph) == 0 {
		return
	}
	ownsCold := func(ctx context.Context) (bool, error) { return d.Sessions.Owns(ctx, ns, cold, SessionCold) }
	if err := d.Engine.Unregister(ctx, ph, ownsCold); err != nil {
		d.warn("cannot remove the registrations of the pods of a cold session; the next driver that reads it cold removes them again", err)
	}
}

// cohort returns the pods of live whose UIDs are uids, by slot: the pod
// of uids[i] must hold slot i (SlotAnnotation) and be the only live pod
// of that slot. Otherwise it says what does not match (none recorded, one
// missing or replaced, out of its slot, a slot held twice).
func cohort(live []*corev1.Pod, uids []string) ([]*corev1.Pod, string) {
	if len(uids) == 0 {
		return nil, "no restored pods were recorded on it"
	}
	byUID := map[string]*corev1.Pod{}
	bySlot := map[string]int{}
	for _, p := range live {
		byUID[string(p.UID)] = p
		bySlot[p.Annotations[SlotAnnotation]]++
	}
	out := make([]*corev1.Pod, 0, len(uids))
	for i, u := range uids {
		p := byUID[u]
		if u == "" || p == nil {
			return nil, fmt.Sprintf("the pod restored into slot %d (uid %s) is gone or was replaced", i, u)
		}
		slot := strconv.Itoa(i)
		if p.Annotations[SlotAnnotation] != slot {
			return nil, fmt.Sprintf("pod %s, recorded for slot %d, holds slot %q", p.Name, i, p.Annotations[SlotAnnotation])
		}
		if bySlot[slot] != 1 {
			return nil, fmt.Sprintf("slot %d has %d live pods", i, bySlot[slot])
		}
		out = append(out, p)
	}
	return out, ""
}

// SessionCallTimeout bounds each session read or write of the completion
// path, so its retries stay bounded in time.
const SessionCallTimeout = 15 * time.Second

// withCallDeadline runs call with ctx bounded by SessionCallTimeout.
func withCallDeadline(ctx context.Context, call func(context.Context)) {
	cctx, cancel := context.WithTimeout(ctx, SessionCallTimeout)
	defer cancel()
	call(cctx)
}

// ownsRetrying is Sessions.Owns of s in state, each read bounded by
// SessionCallTimeout. A read that fails for a reason that may pass
// (TransientAPIError, its own deadline) is made again, up to 4 reads; the
// fourth's error is returned. A read that fails for any other reason is
// returned at once. Only a read that answers, yes or no, is an ownership
// result; on an error Complete stops and the session stays restored for
// the next driver.
func (d *RestoreDriver) ownsRetrying(ns string, s *Session, state string) func(context.Context) (bool, error) {
	return func(ctx context.Context) (bool, error) {
		wait := d.Poll
		if wait == 0 {
			wait = time.Second
		}
		for attempt := 1; ; attempt++ {
			var ok bool
			var err error
			withCallDeadline(ctx, func(cctx context.Context) { ok, err = d.Sessions.Owns(cctx, ns, s, state) })
			if errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil {
				err = fmt.Errorf("%w: %w", ErrTransient, err) // this read's own deadline
			}
			if err == nil || !TransientAPIError(err) || attempt == 4 {
				return ok, err
			}
			d.warn("cannot read the session; reading it again", err)
			if d.sleep(ctx, wait) != nil {
				return ok, err
			}
			wait *= 2
		}
	}
}

// markCompleted records that the pods of done serve
// (Sessions.MarkCompleted). A write that failed may have landed (its reply
// lost): the session is read again, and the write is tried again while the
// session is still done's and not completed, a few times. completed is
// whether the session is done's, completed (by this driver or another).
func (d *RestoreDriver) markCompleted(ctx context.Context, ns string, done *Session) (completed bool, err error) {
	bg := context.WithoutCancel(ctx)
	wait := d.Poll
	if wait == 0 {
		wait = 5 * time.Second
	}
	for attempt := 1; ; attempt++ {
		var moved bool
		var err, gerr error
		var cur *Session
		withCallDeadline(bg, func(ctx context.Context) { moved, err = d.Sessions.MarkCompleted(ctx, ns, done) })
		if moved {
			return true, nil
		}
		withCallDeadline(bg, func(ctx context.Context) { cur, gerr = d.Sessions.Get(ctx, ns) })
		if gerr == nil && owned(cur, done, SessionRestored) && !cur.CompletedAt.IsZero() {
			return true, nil
		}
		if gerr == nil && err == nil {
			return false, nil // the session moved on
		}
		if err == nil {
			err = gerr
		}
		if attempt == 5 {
			return false, err
		}
		d.warn("cannot record the completion; trying again", err)
		if serr := d.sleep(ctx, wait); serr != nil {
			return false, err
		}
		wait *= 2
	}
}

// endRestored moves attempt mine's session to restored
// (Sessions.EndRestore) and returns the session as it is then. A write
// that failed may have landed (its reply lost): the session is read again,
// and the write is tried again while it is still mine's, restoring, a few
// times.
func (d *RestoreDriver) endRestored(ctx context.Context, ns string, mine *Session) (*Session, error) {
	bg := context.WithoutCancel(ctx)
	wait := d.Poll
	if wait == 0 {
		wait = 5 * time.Second
	}
	for attempt := 1; ; attempt++ {
		var eerr, err error
		var cur *Session
		withCallDeadline(bg, func(ctx context.Context) {
			_, eerr = d.Sessions.EndRestore(ctx, ns, mine, SessionRestored, "")
		})
		withCallDeadline(bg, func(ctx context.Context) { cur, err = d.Sessions.Get(ctx, ns) })
		if err == nil && !owned(cur, mine, SessionRestoring) {
			return cur, nil
		}
		if err == nil {
			err = eerr
		}
		if err == nil {
			err = errors.New("the session is still restoring")
		}
		if attempt == 5 {
			return nil, err
		}
		d.warn("cannot mark the session restored; trying again", err)
		if serr := d.sleep(ctx, wait); serr != nil {
			return nil, err
		}
		wait *= 2
	}
}

func (d *RestoreDriver) sleep(ctx context.Context, t time.Duration) error {
	if d.Sleep != nil {
		return d.Sleep(ctx, t)
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(t):
		return nil
	}
}

// coldMine ends the restore attempt mine cold with why, only while the
// session is still restoring for it (Sessions.EndRestore), and then
// deletes its placeholders ph, each bound to its UID (Engine.Delete): never
// a newer attempt's. done is false when the session had moved on: nothing
// is deleted, and the session is read again.
func (d *RestoreDriver) coldMine(ctx context.Context, ns string, rec Record, mine *Session, ph []*corev1.Pod, why string) (outcome, detail string, done bool, err error) {
	bg := context.WithoutCancel(ctx)
	moved, err := d.Sessions.EndRestore(bg, ns, mine, SessionCold, why)
	if err != nil {
		return "", "", true, err
	}
	if !moved {
		return "", "", false, nil
	}
	decided := *mine
	decided.State = SessionCold
	d.unregisterCold(bg, ns, &decided, ph)
	d.deleteOwned(bg, ns, &decided, ph)
	return OutcomeCold, why, true, nil
}

// coldSeen is cold for a decision taken on seen, the session as the
// driver read it: only while the session is still seen's, in its state
// (Sessions.FlipColdSeen), and, with expired, still past its wait as
// written (admission's claims and the driver's progress since keep it).
func (d *RestoreDriver) coldSeen(ctx context.Context, ns string, rec Record, seen *Session, why string, expired bool) (outcome, detail string, done bool, err error) {
	flipped, err := d.Sessions.FlipColdSeen(context.WithoutCancel(ctx), ns, seen, why, expired)
	if err != nil {
		return "", "", true, err
	}
	if !flipped {
		return "", "", false, nil
	}
	decided := *seen
	decided.State = SessionCold
	d.deletePlaceholders(ctx, ns, rec, &decided)
	return OutcomeCold, why, true, nil
}

// replace handles a restore of placeholders ph that did not start (rp):
// it moves the session back to pending (Sessions.Replace) and deletes the
// placeholders rp names, bound to their UIDs, so their controllers'
// replacements are admitted as placeholders of the same slots; nothing has
// been restored. The session is pending before the deletes: a replacement
// admitted while it is restoring would start cold. Past MaxReplacements,
// or when rp names a pod that is not one of ph, the session ends cold.
// done is false when the session is read again (replaced, or moved on).
func (d *RestoreDriver) replace(ctx context.Context, ns string, rec Record, mine *Session, ph []*corev1.Pod, rp *ReplacePlaceholders) (outcome, detail string, done bool, err error) {
	named := make(map[string]bool, len(rp.Pods))
	for _, n := range rp.Pods {
		named[n] = true
	}
	var victims []*corev1.Pod
	var slots []int
	var uids []string
	for i, p := range ph {
		if named[p.Namespace+"/"+p.Name] {
			victims, slots, uids = append(victims, p), append(slots, i), append(uids, string(p.UID))
		}
	}
	if len(victims) == 0 || len(victims) != len(named) {
		return d.coldMine(ctx, ns, rec, mine, ph, fmt.Sprintf("the restore failed: %s; it names pods to replace that are not all its placeholders (%s)", rp.Error(), strings.Join(rp.Pods, ", ")))
	}
	bg := context.WithoutCancel(ctx)
	n, moved, err := d.Sessions.Replace(bg, ns, rec.Key, mine.Restorer, slots, uids, rp.Error(), MaxReplacements)
	if err != nil {
		return "", "", true, err
	}
	if !moved {
		if n > MaxReplacements {
			return d.coldMine(ctx, ns, rec, mine, ph, fmt.Sprintf("the restore failed: %s; replaced placeholders %d times, the limit", rp.Error(), n-1))
		}
		return "", "", false, nil // the session moved on: read it again
	}
	if d.Replaced != nil {
		d.Replaced(ns, rp.Pods, n, rp)
	}
	// The session as Replace left it: pending, no restorer. One that fails
	// to delete is deleted again before the next restore
	// (Session.Replacing).
	replaced := *mine
	replaced.State, replaced.Restorer = SessionPending, ""
	d.deleteOwned(bg, ns, &replaced, victims)
	return "", "", false, nil
}

func (d *RestoreDriver) warn(what string, err error) {
	if d.Warn != nil {
		d.Warn(what, err)
	}
}

// liveReplacing are the pods among pods whose UID is one of uids and that
// are not being deleted or ended.
func liveReplacing(pods []corev1.Pod, uids []string) []*corev1.Pod {
	if len(uids) == 0 {
		return nil
	}
	var out []*corev1.Pod
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp == nil && !Terminal(p) && p.UID != "" && slices.Contains(uids, string(p.UID)) {
			out = append(out, p)
		}
	}
	return out
}

// newRestorer names one driver's attempt to restore (Sessions.BeginRestore).
func newRestorer() string {
	b := make([]byte, 8)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// sessionPods are namespace ns's pods, less those admitted for record rec
// under another session than bound (OfSession): a placeholder an earlier
// session of the record admitted holds no slot of this one, and is
// neither waited for, restored into nor counted as restored.
func (d *RestoreDriver) sessionPods(ctx context.Context, ns string, rec Record, bound *Session) ([]corev1.Pod, error) {
	pods, err := d.Pods(ctx, ns)
	if err != nil {
		return nil, err
	}
	id := SessionID(bound)
	out := pods[:0:0]
	for _, p := range pods {
		if p.Annotations[SessionAnnotation] == rec.Key && !OfSession(&p, rec.Key, id) {
			continue
		}
		out = append(out, p)
	}
	return out, nil
}

// deletePlaceholders removes the registrations of the live placeholders
// of decided, a cold session (unregisterCold), then deletes them, never
// one that was restored (deleteOwned).
func (d *RestoreDriver) deletePlaceholders(ctx context.Context, ns string, rec Record, decided *Session) {
	pods, err := d.Pods(context.WithoutCancel(ctx), ns)
	if err != nil {
		return
	}
	var ph []*corev1.Pod
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || Terminal(p) || !OfSession(p, rec.Key, SessionID(decided)) {
			continue
		}
		ph = append(ph, p)
	}
	d.unregisterCold(context.WithoutCancel(ctx), ns, decided, ph)
	d.deleteOwned(context.WithoutCancel(ctx), ns, decided, ph)
}

// deleteOwned deletes pods ph of the attempt mine, restored ones too: a
// pod is restored only once its session is restored and completed
// (Engine.Complete), so one in a session that is not (a cold session's,
// a replaced placeholder) must not keep running. A delete that fails is
// tried again by the next driver that reads the session cold. Each delete
// is bound to the pod's UID (Engine.Delete) and made only while the
// session is still mine's, read right before it
// (Sessions.Owns): once a newer attempt has the namespace, nothing more
// is deleted. Before the first delete the session records it
// (Sessions.MembersDeletedOwned: what replaces them is created after).
func (d *RestoreDriver) deleteOwned(ctx context.Context, ns string, mine *Session, ph []*corev1.Pod) {
	marked := false
	for _, p := range ph {
		if p == nil {
			continue
		}
		if ok, err := d.Sessions.Owns(ctx, ns, mine, mine.State); err != nil || !ok {
			if err != nil {
				d.warn("cannot read the session before deleting placeholder "+p.Name+"; not deleting it", err)
			}
			return
		}
		if !marked {
			_ = d.Sessions.MembersDeletedOwned(ctx, ns, mine, mine.State)
			marked = true
		}
		if err := d.Engine.Delete(ctx, p); err != nil {
			d.warn("cannot delete placeholder "+p.Name+"; the next driver to read the session cold tries again", err)
		}
	}
}

// progress is how far each placeholder (by slot and pod UID) has come
// (placeholderProgress), the furthest seen, and the restart count each
// of their inits was first seen with.
type progress struct {
	best     map[string]int
	restarts map[string]int32
}

func newProgress() progress {
	return progress{best: map[string]int{}, restarts: map[string]int32{}}
}

// busy reports whether a placeholder of the session has an init running
// that has not restarted since the driver first saw it: setup under way,
// not a crash loop. A native sidecar is not setup.
func (pr progress) busy(pods []corev1.Pod, rec Record) bool {
	busy := false
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || Terminal(p) || p.Annotations[SessionAnnotation] != rec.Key {
			continue
		}
		sidecar := map[string]bool{}
		for _, c := range p.Spec.InitContainers {
			sidecar[c.Name] = c.RestartPolicy != nil && *c.RestartPolicy == corev1.ContainerRestartPolicyAlways
		}
		for _, st := range p.Status.InitContainerStatuses {
			if sidecar[st.Name] {
				continue
			}
			k := p.Annotations[SlotAnnotation] + "/" + string(p.UID) + "/" + st.Name
			first, seen := pr.restarts[k]
			if !seen {
				pr.restarts[k], first = st.RestartCount, st.RestartCount
			}
			busy = busy || (st.State.Running != nil && st.RestartCount == first)
		}
	}
	return busy
}

// advance records how far the session's placeholders among pods have
// come, and reports whether any came further than before: a new
// placeholder, or one scheduled, starting or finishing an init, or getting
// its restore container running. An init that fails and restarts comes no
// further.
func (pr progress) advance(pods []corev1.Pod, rec Record, running func(*corev1.Pod) bool) bool {
	advanced := false
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || Terminal(p) || p.Annotations[SessionAnnotation] != rec.Key {
			continue
		}
		k := p.Annotations[SlotAnnotation] + "/" + string(p.UID)
		n := placeholderProgress(p, running(p))
		if best, seen := pr.best[k]; !seen || n > best {
			pr.best[k] = n
			advanced = true
		}
	}
	return advanced
}

// placeholderProgress ranks how far placeholder p has come: scheduled,
// then two for each init finished and one for an init running, then its
// restore container running.
func placeholderProgress(p *corev1.Pod, running bool) int {
	n := 0
	if p.Spec.NodeName != "" {
		n = 1
	}
	for _, st := range p.Status.InitContainerStatuses {
		switch {
		case st.State.Terminated != nil && st.State.Terminated.ExitCode == 0:
			n += 2
		case st.State.Running != nil:
			n++
		}
	}
	if running {
		n += 1 << 16
	}
	return n
}

// Waiting describes, slot by slot, what the restore of rec still waits on
// among pods: a slot with no placeholder, or a placeholder not scheduled,
// in an init, or whose restore container does not run yet. The least
// advanced come first, so a truncated reason keeps them.
func Waiting(pods []corev1.Pod, rec Record, running func(*corev1.Pod) bool) []string {
	bySlot := make([]*corev1.Pod, len(rec.Slots))
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || Terminal(p) || p.Annotations[SessionAnnotation] != rec.Key {
			continue
		}
		if n, err := strconv.Atoi(p.Annotations[SlotAnnotation]); err == nil && n >= 0 && n < len(bySlot) && bySlot[n] == nil {
			bySlot[n] = p
		}
	}
	type entry struct {
		rank int
		what string
	}
	var es []entry
	for i, p := range bySlot {
		switch {
		case p == nil:
			es = append(es, entry{-1, fmt.Sprintf("slot %d: no placeholder", i)})
		case !running(p):
			es = append(es, entry{placeholderProgress(p, false), fmt.Sprintf("slot %d pod %s: %s", i, p.Name, placeholderPhase(p))})
		}
	}
	sort.SliceStable(es, func(a, b int) bool { return es[a].rank < es[b].rank })
	out := make([]string, len(es))
	for i, e := range es {
		out[i] = e.what
	}
	return out
}

// placeholderPhase says where placeholder p, not running yet, is.
func placeholderPhase(p *corev1.Pod) string {
	if p.Spec.NodeName == "" {
		for _, c := range p.Status.Conditions {
			if c.Type == corev1.PodScheduled && c.Status == corev1.ConditionFalse && c.Reason != "" {
				return "not scheduled (" + c.Reason + ")"
			}
		}
		return "not scheduled"
	}
	status := map[string]corev1.ContainerStatus{}
	for _, st := range p.Status.InitContainerStatuses {
		status[st.Name] = st
	}
	inits := p.Spec.InitContainers
	for i, c := range inits {
		st, ok := status[c.Name]
		if ok && st.State.Terminated != nil && st.State.Terminated.ExitCode == 0 {
			continue
		}
		if c.RestartPolicy != nil && *c.RestartPolicy == corev1.ContainerRestartPolicyAlways && ok && st.State.Running != nil {
			continue // a native sidecar, started
		}
		return fmt.Sprintf("init %s (%d of %d) %s", c.Name, i+1, len(inits), containerPhase(st, ok))
	}
	for _, st := range p.Status.ContainerStatuses {
		if st.State.Running == nil {
			return fmt.Sprintf("container %s %s", st.Name, containerPhase(st, true))
		}
	}
	return "restore container not running yet"
}

func containerPhase(st corev1.ContainerStatus, known bool) string {
	switch {
	case !known:
		return "not started"
	case st.State.Running != nil && st.State.Running.StartedAt.IsZero():
		return "running"
	case st.State.Running != nil:
		return "running since " + st.State.Running.StartedAt.UTC().Format(time.RFC3339)
	case st.State.Terminated != nil:
		return fmt.Sprintf("exited %d (%s), restarts %d", st.State.Terminated.ExitCode, st.State.Terminated.Reason, st.RestartCount)
	case st.State.Waiting != nil:
		return "waiting (" + st.State.Waiting.Reason + ")"
	}
	return "pending"
}
