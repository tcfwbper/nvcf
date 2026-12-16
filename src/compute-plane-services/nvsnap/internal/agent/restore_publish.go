// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Publishing a restore, all or nothing.
//
// Once a restore ran (its fence: the group's restoreInstance or the lone
// rank's restoreForRequest returned), what makes it reachable is written
// in turn: the restored pods' watch entries, their routes (Kubernetes
// discovery registrations), their restored marks, and last its commit.
// The restore is restored only when its commit write returns nil:
//
//   - a group restore's commit is the compare-and-swap on its attempt's home
//     record (beginAttemptToken), refused when the attempt no longer owns
//     it (attemptOwns);
//   - a lone restore's commit is its pod's restored mark, bound to the pod's
//     UID (markRestoredConfirmed): refused when the pod was replaced or is
//     gone.
//
// Every other outcome undoes everything the restore published: an error,
// NotFound, a takeover seen, a cancelled context, or a return before the
// commit; except a commit whose outcome cannot be settled
// (errCommitUnsettled), which is neither declared nor undone and is left
// to the group claim sweep or the lone pod's next event.
// The undo is the one failure path (undoUnlessCommitted): each step
// adds what undoes it before it writes, and the restore's own end (given
// to beginPublish) runs last. Writes after the commit are bookkeeping: a
// failure there is logged and never changes the routing or the restored
// state. restore_publish_guard_test.go checks that neither restore path
// ends or declares a restore any other way once it began publishing.

import (
	"context"
	"errors"
	"time"

	corev1 "k8s.io/api/core/v1"

	"github.com/sirupsen/logrus"
)

// publishEnd is how a restore that began publishing ends.
type publishEnd struct {
	// check, when set, is read before each step and the commit: a fence
	// the restore must still hold (attemptStillCurrent). Its error fails
	// the publication.
	check func() error
	// failed ends the restore when it is not committed: observes it, and
	// deletes or disposes of what it restored into. It runs after every
	// step's own undo.
	failed func(cause error)
	// restored observes the restore restored, once committed.
	restored func()
}

// restorePublish is one restore's publication (beginPublish).
type restorePublish struct {
	ctx       context.Context
	a         *Agent
	end       publishEnd
	log       *logrus.Entry
	undo      []func()
	cause     error
	committed bool
}

// errNotCommitted is the cause of a publication that returned without
// committing and without an error of its own.
var errNotCommitted = errors.New("the restore was not committed")

// errCommitUnsettled is a commit whose outcome could not be settled
// by reading the group record or the lone pod. Its publication is
// neither declared nor undone. Group claims let the sweep settle the
// commit. An unmarked lone pod can be revisited on its next event.
var errCommitUnsettled = errors.New("cannot tell whether the commit landed")

// beginPublish starts a restore's publication. The caller defers
// undoUnlessCommitted at once.
// Its writes run under ctx without its cancellation: the restore ran,
// and its publication or its undo must finish.
func (c *criuAutoRestorer) beginPublish(ctx context.Context, end publishEnd, log *logrus.Entry) *restorePublish {
	return &restorePublish{ctx: context.WithoutCancel(ctx), a: c.a, end: end, log: log}
}

// fail records the cause of the publication's failure (the first) and
// returns it.
func (p *restorePublish) fail(err error) error {
	if p.cause == nil {
		p.cause = err
	}
	return err
}

// step runs write after the fence check; undo, when set, is registered
// before the write, so a write that partly landed is undone too.
func (p *restorePublish) step(write func() error, undo func()) error {
	if p.committed {
		return p.fail(errors.New("a publication step after the commit"))
	}
	if p.end.check != nil {
		if err := p.end.check(); err != nil {
			return p.fail(err)
		}
	}
	if undo != nil {
		p.undo = append(p.undo, undo)
	}
	if err := write(); err != nil {
		return p.fail(err)
	}
	return nil
}

// watches writes the restored pods' watch entries under record key
// (recordRestoredWatches): every restored instance with a route is
// watched.
func (p *restorePublish) watches(c *criuAutoRestorer, key string, pods []*corev1.Pod) error {
	return p.step(func() error { return c.recordRestoredWatches(p.ctx, key, pods) }, nil)
}

// claims hands the publication the instance claims taken for regs before
// the restore (writeRegistrations): its undo, registered first, runs after
// the publication's other undos and before the restore's own end
// (undoUnlessCommitted), and releases those claims this attempt still
// holds (releaseClaimsOf). It writes nothing, so no fence is checked: a
// publication that fails at its first step still releases them.
func (p *restorePublish) claims(regs []pendingRegistration) {
	if len(regs) > 0 {
		p.undo = append(p.undo, func() { p.a.releaseClaimsOf(p.ctx, regs) })
	}
}

// routes writes the restored pods' registrations (regs); its undo removes
// every registration those pods own.
func (p *restorePublish) routes(regs []pendingRegistration) error {
	if len(regs) == 0 {
		return nil
	}
	var pods []*corev1.Pod
	seen := map[*corev1.Pod]bool{}
	for _, r := range regs {
		if !seen[r.pod] {
			seen[r.pod] = true
			pods = append(pods, r.pod)
		}
	}
	return p.step(func() error {
		return p.a.writeRestoredRegistrationsWhile(p.ctx, regs, p.end.check)
	}, func() {
		if err := p.a.deleteRegistrationsOf(p.ctx, pods); err != nil {
			p.log.WithError(err).Warn("CRIU restore: cannot withdraw the registrations of a restore that was not committed; they go with their pods")
		}
	})
}

// mark marks pod restored (markRestoredConfirmed), bound to its UID.
func (p *restorePublish) mark(pod *corev1.Pod, at time.Time) error {
	return p.step(func() error {
		return p.a.markRankRestored(p.ctx, pod.Namespace, pod.Name, pod.UID, at, p.log)
	}, nil)
}

// commit runs the commit write, after the fence check. Only its nil
// return commits the restore; then end.restored and each of after
// (bookkeeping, whose failures change nothing) run, in order.
func (p *restorePublish) commit(write func() error, after ...func()) error {
	if err := p.step(write, nil); err != nil {
		return err
	}
	p.committed = true
	if p.end.restored != nil {
		p.end.restored()
	}
	for _, f := range after {
		f()
	}
	return nil
}

// undoUnlessCommitted is the publication's only failure path: unless the
// commit landed, every step's undo runs, last added first, then the
// restore's end. Each undo runs under its own recover (runUndo): one that
// panics does not keep the others or the end from running.
func (p *restorePublish) undoUnlessCommitted() {
	if p.committed {
		return
	}
	cause := p.cause
	if cause == nil {
		cause = errNotCommitted
	}
	if errors.Is(cause, errCommitUnsettled) {
		p.log.WithError(cause).Error("CRIU restore: cannot tell whether the commit landed, keeping the restore for recovery")
		return
	}
	for i := len(p.undo) - 1; i >= 0; i-- {
		p.runUndo(p.undo[i])
	}
	if p.end.failed != nil {
		p.end.failed(cause)
	}
}

// runUndo runs undo; a panic in it is logged and goes no further.
func (p *restorePublish) runUndo(undo func()) {
	defer func() {
		if v := recover(); v != nil {
			p.log.WithField("panic", v).Error("CRIU restore: an undo of a restore that was not committed panicked; the other undos still run")
		}
	}()
	undo()
}
