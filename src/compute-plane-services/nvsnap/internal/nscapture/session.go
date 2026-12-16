// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

// The restore session. A namespace's pods are admitted one at a time, by
// any agent's webhook, often before they have a name, and a controller
// that waits creates its pods later still: no single admission sees the
// whole set. So the decision to restore is the namespace's, made once and
// stored: the first member admitted in a namespace whose function version
// has a usable capture creates the namespace's session by compare-and-swap
// (pending); each member then claims a matching slot of the capture and is
// admitted as that slot's placeholder; anything that does not fit (a pod
// with no free matching slot, a controller whose /scale differs from the
// capture's count, the wait running out, a failed restore) flips the
// session to cold, once. The wait runs out only when no placeholder has
// advanced (been scheduled, started or finished an init, got its restore
// container running) for RestoreWait, or past RestoreLimit in all: a
// placeholder's own cold setup is not time lost. A cold session admits every later pod cold, and
// the agents delete the placeholders it had admitted, whose replacements
// start cold. Nothing loops: a session goes back from restoring to pending
// only when its restore could not start in some placeholders and replaces
// them (Replace), at most MaxReplacements times; it is never pending again
// once decided.

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/kubernetes"
)

// Session states.
const (
	SessionPending   = "pending"
	SessionRestoring = "restoring"
	SessionRestored  = "restored"
	SessionCold      = "cold"
)

// Placeholder annotations: the record a pod restores from and the slot
// (by index in the record) it holds.
const (
	// SessionAnnotation names the namespace capture record a placeholder
	// was admitted to restore from, through its namespace's restore session.
	SessionAnnotation = "nvsnap.io/ns-session"
	// SlotAnnotation is the slot, by index in the record, a placeholder
	// holds in its namespace's restore session.
	SlotAnnotation = "nvsnap.io/ns-slot"
	// SessionIDAnnotation is the session, by SessionID, a placeholder was
	// admitted under: what a restore that failed after it ran ends is that
	// session's pods, never those of a session opened since for a newer
	// capture of the same record.
	SessionIDAnnotation = "nvsnap.io/ns-session-id"
)

// SessionID names session s among every session of its namespace: its
// record, its claim and when it was opened (sameSession).
func SessionID(s *Session) string {
	if s == nil {
		return ""
	}
	return sessionID(s.Record, s.Claim, s.CreatedAt)
}

// OfSession reports whether pod p was admitted for record key under the
// session whose SessionID is id.
func OfSession(p *corev1.Pod, key, id string) bool {
	return p.Annotations[SessionAnnotation] == key && p.Annotations[SessionIDAnnotation] == id
}

func sessionID(record, claim string, createdAt time.Time) string {
	return record + "/" + claim + "@" + createdAt.UTC().Format(time.RFC3339Nano)
}

// sessionIDOf is SessionID of the session whose data is d; "" when d does
// not say when it was opened.
func sessionIDOf(d map[string]string) string {
	at, err := time.Parse(time.RFC3339Nano, d["createdAt"])
	if err != nil {
		return ""
	}
	return sessionID(d["record"], d[claimKey], at)
}

// SessionConfigMapPrefix names a namespace's session ConfigMap, kept in
// nvsnap's own namespace (a tenant cannot write it).
const SessionConfigMapPrefix = "nvsnap-ns-session-"

// SessionName is the ConfigMap name of namespace ns's session.
func SessionName(ns string) string { return SessionConfigMapPrefix + ns }

// ClaimTTL is how long a slot claim holds its slot before the admitted pod
// exists: longer than the API server takes to persist an admitted pod.
const ClaimTTL = 2 * time.Minute

// Session is a namespace's restore decision.
type Session struct {
	Namespace string
	Record    string
	State     string
	Reason    string
	// Claim identifies the claim of Record the session was opened for (the
	// record's claim ID; Reset, CreateCold): a session of an older claim
	// of the same record is never a newer claim's, however close in time
	// the two are. "" for a session opened for no claim (admission's
	// Begin, MembersDeleted), which is no claim's own.
	Claim     string
	CreatedAt time.Time
	// DecidedAt is when the session last changed state (Mark, FlipCold);
	// zero for never.
	DecidedAt time.Time
	// Claims are the slots claimed at admission, by index, with when.
	Claims map[int]time.Time
	// ProgressAt is when the restore driver last saw a placeholder
	// advance (Progress); zero for never.
	ProgressAt time.Time
	// Waiting is what the restore was last seen waiting on.
	Waiting string
	// MembersDeletedAt is when nvsnap first deleted members of the
	// namespace since the session was reset (MembersDeleted); zero for
	// never.
	MembersDeletedAt time.Time
	// CompletedAt is when a restored session's pods were made to serve
	// (MarkCompleted); zero for not yet. A restored session without it
	// past RestoreWait ends cold (ExpiredWhy).
	CompletedAt time.Time
	// Restored are the UIDs of the pods the restore restored into, by
	// slot, recorded as the session moved to restored (EndRestore): a
	// driver that completes the session completes exactly these.
	Restored []string
	// Restorer names the driver that moved the session to restoring
	// (BeginRestore); only it may move the session back (Replace).
	Restorer string
	// Replacements counts the times the session's restore replaced
	// placeholders it could not start in (Replace).
	Replacements int
	// Replacing are the UIDs of the placeholders the last Replace
	// replaces: no restore starts while one of them is a live pod
	// (BeginRestore clears them).
	Replacing []string
	// ReplacedWhy is why the last Replace replaced placeholders.
	ReplacedWhy string
}

func sessionFrom(cm *corev1.ConfigMap) (*Session, error) {
	d := cm.Data
	at, err := time.Parse(time.RFC3339Nano, d["createdAt"])
	if err != nil {
		return nil, fmt.Errorf("session %s: createdAt %q", cm.Name, d["createdAt"])
	}
	s := &Session{Namespace: d["namespace"], Record: d["record"], Claim: d[claimKey], State: d["state"], Reason: d["reason"], CreatedAt: at, Claims: map[int]time.Time{},
		Waiting: d["waiting"], Restorer: d[restorerKey]}
	s.Replacements, _ = strconv.Atoi(d[replacementsKey])
	if v := d[replacingKey]; v != "" {
		s.Replacing = strings.Split(v, ",")
	}
	s.ReplacedWhy = d[replacedWhyKey]
	if t, err := time.Parse(time.RFC3339Nano, d["progressAt"]); err == nil {
		s.ProgressAt = t
	}
	if t, err := time.Parse(time.RFC3339Nano, d["decidedAt"]); err == nil {
		s.DecidedAt = t
	}
	if t, err := time.Parse(time.RFC3339Nano, d[membersDeletedKey]); err == nil {
		s.MembersDeletedAt = t
	}
	if t, err := time.Parse(time.RFC3339Nano, d[completedKey]); err == nil {
		s.CompletedAt = t
	}
	if v := d[restoredPodsKey]; v != "" {
		s.Restored = strings.Split(v, ",")
	}
	for k, v := range d {
		if !strings.HasPrefix(k, "claim.") {
			continue
		}
		i, err := strconv.Atoi(strings.TrimPrefix(k, "claim."))
		t, terr := time.Parse(time.RFC3339Nano, v)
		if err == nil && terr == nil {
			s.Claims[i] = t
		}
	}
	return s, nil
}

// ScaleReader reads a controller's desired pods from its /scale
// subresource. A controller that does not exist returns an error
// apierrors.IsNotFound recognises.
type ScaleReader interface {
	Replicas(ctx context.Context, namespace, apiVersion, resource, name string) (int32, error)
}

// Sessions keeps the restore sessions.
type Sessions struct {
	Client kubernetes.Interface
	// Namespace is where session ConfigMaps live (nvsnap's own).
	Namespace string
	Config    Config
	Scale     ScaleReader
	Now       func() time.Time
}

func (s *Sessions) now() time.Time {
	if s.Now != nil {
		return s.Now()
	}
	return time.Now()
}

// Get returns namespace ns's session, nil when it has none.
func (s *Sessions) Get(ctx context.Context, ns string) (*Session, error) {
	cm, err := s.Client.CoreV1().ConfigMaps(s.Namespace).Get(ctx, SessionName(ns), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return sessionFrom(cm)
}

// Begin returns namespace ns's session for record, creating it pending
// when there is none. Two admissions that race create one: the loser
// reads the winner's.
func (s *Sessions) Begin(ctx context.Context, ns, record string) (*Session, error) {
	cm := s.newSessionCM(ns, record, "")
	_, err := s.Client.CoreV1().ConfigMaps(s.Namespace).Create(ctx, cm, metav1.CreateOptions{})
	if err != nil && !apierrors.IsAlreadyExists(err) {
		return nil, err
	}
	return s.Get(ctx, ns)
}

// Reset starts namespace ns's session afresh, pending for record's claim
// claim: the captured namespace, whose members are deleted next, restores
// from its own capture to verify it, whatever an earlier session there
// decided.
func (s *Sessions) Reset(ctx context.Context, ns, record, claim string) error {
	cms := s.Client.CoreV1().ConfigMaps(s.Namespace)
	cm := s.newSessionCM(ns, record, claim)
	_, err := cms.Create(ctx, cm, metav1.CreateOptions{})
	if !apierrors.IsAlreadyExists(err) {
		return err
	}
	cur, err := cms.Get(ctx, cm.Name, metav1.GetOptions{})
	if err != nil {
		return err
	}
	cur.Data = cm.Data
	_, err = cms.Update(ctx, cur, metav1.UpdateOptions{})
	return err
}

// completedKey is the session key MarkCompleted writes.
const completedKey = "completedAt"

// restoredPodsKey is the session key EndRestore writes the restored
// cohort's pod UIDs to (Session.Restored).
const restoredPodsKey = "restoredPods"

// MarkCompleted records on attempt done's restored session that its pods
// serve, only while the session is still done's (owned). It reports
// whether this call wrote it.
func (s *Sessions) MarkCompleted(ctx context.Context, ns string, done *Session) (bool, error) {
	moved := false
	err := s.update(ctx, ns, func(d map[string]string) (bool, error) {
		moved = false
		cur, err := sessionFrom(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: SessionName(ns)}, Data: d})
		// Past its bound the session is no longer completed (ExpiredWhy):
		// it ends cold, as a driver that finds it so ends it.
		if err != nil || !owned(cur, done, RestoredUncompleted) || s.ExpiredWhy(cur) != "" {
			return false, nil
		}
		d[completedKey] = s.now().UTC().Format(time.RFC3339Nano)
		moved = true
		return true, nil
	})
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	return moved && err == nil, err
}

// membersDeletedKey is the session key MembersDeleted writes.
const membersDeletedKey = "membersDeletedAt"

// Deletion is nvsnap deleting members of a namespace (a capture's
// members, a cold restore's placeholders).
type Deletion struct {
	// Record is the capture the members belong to.
	Record string
	// Session, when set, is the session (SessionID) the members were
	// admitted under: the deletion is recorded on the namespace's session
	// only while it is that one, never on one opened since.
	Session string
	// Why, for a namespace with no session, says why none is open: the
	// reason of the cold session MembersDeleted then creates.
	Why string
}

// MembersDeleted records on namespace ns's session that nvsnap is about to
// delete members of it: called before the delete, so every replacement is
// created after the time it writes. It keeps the earliest such time since
// the session was last reset (a capture's Reset starts it afresh), for
// whoever reads why a namespace's pods were replaced.
//
// A namespace with no session gets one, cold for d.Record, with d.Why: a
// deletion with no restore session open has replacements that start cold.
// Such a session is consulted only for a pod admitted to restore from
// d.Record into this namespace, whose other members run (one member
// restored alone is no restore; pending, it would hold that pod for
// RestoreWait before starting it cold); the namespace's next capture
// resets it.

func (s *Sessions) MembersDeleted(ctx context.Context, ns string, d Deletion) error {
	at := s.now().UTC().Format(time.RFC3339Nano)
	mark := func(m map[string]string) bool {
		changed := false
		if d.Session != "" && sessionIDOf(m) != d.Session {
			return false
		}
		if m[membersDeletedKey] == "" {
			m[membersDeletedKey], changed = at, true
		}
		return changed
	}
	for attempt := 0; ; attempt++ {
		err := s.update(ctx, ns, func(m map[string]string) (bool, error) { return mark(m), nil })
		if !apierrors.IsNotFound(err) {
			return err
		}
		why := d.Why
		if why == "" {
			why = "nvsnap deleted the namespace's members with no restore session for them"
		}
		cm := s.newSessionCM(ns, d.Record, "")
		cm.Data["state"], cm.Data["reason"], cm.Data["decidedAt"] = SessionCold, truncate(why, SessionReasonMax), at
		cm.Data[membersDeletedKey] = at
		_, err = s.Client.CoreV1().ConfigMaps(s.Namespace).Create(ctx, cm, metav1.CreateOptions{})
		if !apierrors.IsAlreadyExists(err) || attempt >= 3 {
			return err
		}
	}
}

// MembersDeletedOwned is MembersDeleted for the attempt mine, in state:
// written by compare-and-swap only while the session is still mine's
// (owned), never on a newer attempt's session, and never creating one.
func (s *Sessions) MembersDeletedOwned(ctx context.Context, ns string, mine *Session, state string) error {
	at := s.now().UTC().Format(time.RFC3339Nano)
	err := s.update(ctx, ns, func(m map[string]string) (bool, error) {
		cur, err := sessionFrom(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: SessionName(ns)}, Data: m})
		if err != nil || !owned(cur, mine, state) || m[membersDeletedKey] != "" {
			return false, nil
		}
		m[membersDeletedKey] = at
		return true, nil
	})
	if apierrors.IsNotFound(err) {
		return nil
	}
	return err
}

// claimKey is the session key naming the record claim it was opened for.
const claimKey = "claim"

// claimPodKey is the session key naming the pod that reserved slot i at
// admission, when it had a name (a StatefulSet's pods do).
func claimPodKey(i int) string { return "claimPod." + strconv.Itoa(i) }

func (s *Sessions) newSessionCM(ns, record, claim string) *corev1.ConfigMap {
	d := map[string]string{"namespace": ns, "record": record, "state": SessionPending,
		"createdAt": s.now().UTC().Format(time.RFC3339Nano)}
	if claim != "" {
		d[claimKey] = claim
	}
	return &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: SessionName(ns), Namespace: s.Namespace,
			Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap", "nvsnap.io/ns-session": "true"}},
		Data: d,
	}
}

// update applies change to namespace ns's session by compare-and-swap,
// retrying on a conflict with the session read again. change returns
// false to leave it as it is.
func (s *Sessions) update(ctx context.Context, ns string, change func(d map[string]string) (bool, error)) error {
	cms := s.Client.CoreV1().ConfigMaps(s.Namespace)
	for attempt := 0; ; attempt++ {
		cm, err := cms.Get(ctx, SessionName(ns), metav1.GetOptions{})
		if err != nil {
			return err
		}
		if cm.Data == nil {
			cm.Data = map[string]string{}
		}
		ok, err := change(cm.Data)
		if err != nil || !ok {
			return err
		}
		_, err = cms.Update(ctx, cm, metav1.UpdateOptions{})
		if !apierrors.IsConflict(err) || attempt >= 20 {
			return err
		}
	}
}

// SessionReasonMax bounds a cold session's reason, which a failed verify
// restore carries into its record's reason (and on into previousReason).
// A group restore's failure names every member's error, each already
// bounded (agent memberFailure); a bound of the whole string as small as
// one member's kept only the first members' errors.
const SessionReasonMax = 16 << 10

// FlipCold ends namespace ns's pending (or restoring) session as cold,
// with why (bounded by SessionReasonMax). A session already decided is left as it is: the decision is
// made once. It reports whether this call made it.
func (s *Sessions) FlipCold(ctx context.Context, ns, why string) (bool, error) {
	return s.FlipColdFrom(ctx, ns, "", why)
}

// FlipColdFrom is FlipCold only from state from (pending or restoring;
// "" for either): a decision made on a view of the session in from does
// not end it once it has moved on (a pending wait that expired must not
// end a restore another driver started meanwhile).
func (s *Sessions) FlipColdFrom(ctx context.Context, ns, from, why string) (bool, error) {
	flipped := false
	err := s.update(ctx, ns, func(d map[string]string) (bool, error) {
		flipped = false
		if d["state"] != SessionPending && d["state"] != SessionRestoring {
			return false, nil
		}
		if from != "" && d["state"] != from {
			return false, nil
		}
		d["state"], d["reason"], d["decidedAt"] = SessionCold, truncate(why, SessionReasonMax), s.now().UTC().Format(time.RFC3339Nano)
		flipped = true
		return true, nil
	})
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	return flipped && err == nil, err
}

// FlipColdSeen ends namespace ns's session as cold with why, only while,
// as it is at the write, it is still the session seen was read from (the
// same record, claim and creation: not reset since) in seen's state,
// pending or restoring, or, with expired, restored and never completed
// (CompletedAt): a decision taken on seen does not end a session
// reset for another record or claim, or moved on, since. With expired,
// the session must also still be past its wait (ExpiredWhy) as written:
// progress its driver recorded since keeps it, while RestoreLimit, counted
// from its creation, still ends it. It reports whether this call flipped
// it.
func (s *Sessions) FlipColdSeen(ctx context.Context, ns string, seen *Session, why string, expired bool) (bool, error) {
	if seen == nil || (seen.State != SessionPending && seen.State != SessionRestoring && (seen.State != SessionRestored || !expired)) {
		return false, nil
	}
	flipped := false
	err := s.update(ctx, ns, func(d map[string]string) (bool, error) {
		flipped = false
		cur, err := sessionFrom(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: SessionName(ns)}, Data: d})
		if err != nil || cur.State != seen.State || !sameSession(cur, seen) {
			return false, nil
		}
		if expired && s.ExpiredWhy(cur) == "" {
			return false, nil
		}
		d["state"], d["reason"], d["decidedAt"] = SessionCold, truncate(why, SessionReasonMax), s.now().UTC().Format(time.RFC3339Nano)
		flipped = true
		return true, nil
	})
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	return flipped && err == nil, err
}

// ExpireStranded ends cold every session past its bound (ExpiredWhy),
// each by FlipColdSeen on the session as listed, still expired at the
// write. A driver runs from a placeholder; a session left with none (a
// restored one whose pods are gone, a pending one no placeholder reached)
// is ended here, by the agents' periodic sweep, so every state has a
// bounded exit. A completed session never expires. It returns how many
// it ended.
func (s *Sessions) ExpireStranded(ctx context.Context) (int, error) {
	l, err := s.Client.CoreV1().ConfigMaps(s.Namespace).List(ctx, metav1.ListOptions{LabelSelector: "nvsnap.io/ns-session=true"})
	if err != nil {
		return 0, err
	}
	ended := 0
	var errs []error
	for i := range l.Items {
		sess, err := sessionFrom(&l.Items[i])
		if err != nil {
			continue
		}
		why := s.ExpiredWhy(sess)
		if why == "" {
			continue
		}
		flipped, err := s.FlipColdSeen(ctx, sess.Namespace, sess, "no driver ended it: "+why, true)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		if flipped {
			ended++
		}
	}
	return ended, errors.Join(errs...)
}

// LiveRecords returns the keys of the records the sessions among cms
// (any ConfigMaps; the sessions' are picked out by name and label) restore
// from now, or are about to: a session pending, restoring, or restored and
// not completed, within its bound (ExpiredWhy) at now. A completed or cold
// session reads its record no more; one that cannot be parsed is driven
// by no one (Get fails on it), and counts for none.
func (s *Sessions) LiveRecords(cms []corev1.ConfigMap, now time.Time) map[string]bool {
	at := *s
	at.Now = func() time.Time { return now }
	live := map[string]bool{}
	for i := range cms {
		cm := &cms[i]
		if !strings.HasPrefix(cm.Name, SessionConfigMapPrefix) || cm.Labels["nvsnap.io/ns-session"] != "true" {
			continue
		}
		sess, err := sessionFrom(cm)
		if err != nil || sess.Record == "" {
			continue
		}
		switch {
		case sess.State == SessionPending, sess.State == SessionRestoring,
			sess.State == SessionRestored && sess.CompletedAt.IsZero():
		default:
			continue
		}
		if at.ExpiredWhy(sess) == "" {
			live[sess.Record] = true
		}
	}
	return live
}

// sameSession reports whether cur is the session seen was read from: the
// same record, claim and creation (not reset since).
func sameSession(cur, seen *Session) bool {
	return cur.Record == seen.Record && cur.Claim == seen.Claim && cur.CreatedAt.Equal(seen.CreatedAt)
}

// owned reports whether cur is still the attempt mine: the same session
// (sameSession), in state, with mine's restorer (BeginRestore; "" for a
// session no restore began in). A session reset, or ended and opened
// again, for a newer attempt is never an older attempt's.
func owned(cur, mine *Session, state string) bool {
	if state == RestoredUncompleted {
		return owned(cur, mine, SessionRestored) && cur.CompletedAt.IsZero()
	}
	if state == RestoredCompleted {
		return owned(cur, mine, SessionRestored) && !cur.CompletedAt.IsZero()
	}
	return cur != nil && mine != nil && cur.State == state && sameSession(cur, mine) && cur.Restorer == mine.Restorer
}

// RestoredUncompleted is, for Owns and owned, a restored session not yet
// completed (CompletedAt zero): the state every write that makes a
// restore serve, or undoes it, is fenced on. A completed session serves,
// and no such write touches it.
const RestoredUncompleted = "restored, not completed"

// RestoredCompleted is, for Owns and owned, a restored session that is
// completed: it serves. A write that says the restore served (the
// record's history) is fenced on it.
const RestoredCompleted = "restored, completed"

// Owns reports whether namespace ns's session, as it is now, is still the
// attempt mine, in state (owned). What an attempt writes or deletes
// outside the session (a placeholder, the record) is checked with it right
// before the write.
func (s *Sessions) Owns(ctx context.Context, ns string, mine *Session, state string) (bool, error) {
	cur, err := s.Get(ctx, ns)
	if err != nil {
		return false, err
	}
	return owned(cur, mine, state), nil
}

// CreateCold opens namespace ns's session for record's claim claim
// already cold, with why, when it has none: a decision taken on a lookup
// that found no session is fenced on the session's creation (one opened
// since, by admission or the capture's Reset, keeps it). The session
// counts only for that claim (Session.Claim), so one whose creation
// outlives the claim (the record claimed again before the create landed,
// or its reply lost) decides nothing for a later claim. It reports whether
// this call created it.
func (s *Sessions) CreateCold(ctx context.Context, ns, record, claim, why string) (bool, error) {
	cm := s.newSessionCM(ns, record, claim)
	cm.Data["state"], cm.Data["reason"], cm.Data["decidedAt"] = SessionCold, truncate(why, SessionReasonMax), cm.Data["createdAt"]
	_, err := s.Client.CoreV1().ConfigMaps(s.Namespace).Create(ctx, cm, metav1.CreateOptions{})
	if apierrors.IsAlreadyExists(err) {
		return false, nil
	}
	return err == nil, err
}

// FlipColdIfExpired ends namespace ns's session as cold when, as it is at
// the write, it is of record's claim claim, pending or
// restoring, and past its wait (ExpiredWhy). It returns why it flipped it,
// "" when it did not: a decision taken on an earlier read is fenced on the
// session as it is now (a driver that renewed it, or began its restore,
// keeps it).
func (s *Sessions) FlipColdIfExpired(ctx context.Context, ns, record, claim string) (string, error) {
	why := ""
	err := s.update(ctx, ns, func(d map[string]string) (bool, error) {
		why = ""
		sess, err := sessionFrom(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: SessionName(ns)}, Data: d})
		if err != nil || sess.Record != record || claim == "" || sess.Claim != claim {
			return false, nil
		}
		if why = s.ExpiredWhy(sess); why == "" {
			return false, nil
		}
		d["state"], d["reason"], d["decidedAt"] = SessionCold, truncate("the restore session expired: "+why, SessionReasonMax), s.now().UTC().Format(time.RFC3339Nano)
		return true, nil
	})
	if apierrors.IsNotFound(err) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	return why, nil
}

// EndRestore decides the restore attempt mine: it moves namespace ns's
// session from restoring to to (restored, or cold with why) only while,
// as it is at the write, it is still mine's (the same record, claim and
// creation, sameSession) and restoring for mine's restorer
// (BeginRestore). A restore that outlived its session (expired and ended
// meanwhile, a newer attempt begun under the same record) decides
// nothing of the newer one. Moving to restored records mine.Restored, the
// restored cohort (Session.Restored). It reports whether this call moved
// it.
func (s *Sessions) EndRestore(ctx context.Context, ns string, mine *Session, to, why string) (bool, error) {
	if mine == nil || mine.State != SessionRestoring {
		return false, nil
	}
	moved := false
	err := s.update(ctx, ns, func(d map[string]string) (bool, error) {
		moved = false
		cur, err := sessionFrom(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: SessionName(ns)}, Data: d})
		if err != nil || cur.State != SessionRestoring || !sameSession(cur, mine) || cur.Restorer != mine.Restorer {
			return false, nil
		}
		d["state"], d["decidedAt"] = to, s.now().UTC().Format(time.RFC3339Nano)
		switch to {
		case SessionCold:
			d["reason"] = truncate(why, SessionReasonMax)
		case SessionPending:
			// Its restore never ran: no attempt holds it.
			delete(d, restorerKey)
		case SessionRestored:
			d[restoredPodsKey] = strings.Join(mine.Restored, ",")
		}
		moved = true
		return true, nil
	})
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	return moved && err == nil, err
}

// EndRestored ends attempt done's restored session cold with why, only
// while it is still done's (owned) and not completed: its restore ran,
// and its pods cannot serve. A completed session is never rolled back. It
// reports whether this call moved it.
func (s *Sessions) EndRestored(ctx context.Context, ns string, done *Session, why string) (bool, error) {
	moved := false
	err := s.update(ctx, ns, func(d map[string]string) (bool, error) {
		moved = false
		cur, err := sessionFrom(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: SessionName(ns)}, Data: d})
		// A completed session serves: it is never rolled back.
		if err != nil || !owned(cur, done, RestoredUncompleted) {
			return false, nil
		}
		d["state"], d["reason"], d["decidedAt"] = SessionCold, truncate(why, SessionReasonMax), s.now().UTC().Format(time.RFC3339Nano)
		moved = true
		return true, nil
	})
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	return moved && err == nil, err
}

// FlipColdIn ends namespace ns's pending session cold with why, only while
// it is the session whose SessionID is id: a slot claimed in a session
// that was reset since decides nothing of the newer one.
func (s *Sessions) FlipColdIn(ctx context.Context, ns, id, why string) (bool, error) {
	flipped := false
	err := s.update(ctx, ns, func(d map[string]string) (bool, error) {
		flipped = false
		if id == "" || d["state"] != SessionPending || sessionIDOf(d) != id {
			return false, nil
		}
		d["state"], d["reason"], d["decidedAt"] = SessionCold, truncate(why, SessionReasonMax), s.now().UTC().Format(time.RFC3339Nano)
		flipped = true
		return true, nil
	})
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	return flipped && err == nil, err
}

// Mark moves namespace ns's session from one state to another; false when
// it was not in from (another agent decided first).
func (s *Sessions) Mark(ctx context.Context, ns, from, to string) (bool, error) {
	return s.mark(ctx, ns, from, to, nil)
}

func (s *Sessions) mark(ctx context.Context, ns, from, to string, also func(d map[string]string)) (bool, error) {
	moved := false
	err := s.update(ctx, ns, func(d map[string]string) (bool, error) {
		moved = false
		if d["state"] != from {
			return false, nil
		}
		d["state"], d["decidedAt"] = to, s.now().UTC().Format(time.RFC3339Nano)
		if also != nil {
			also(d)
		}
		moved = true
		return true, nil
	})
	return moved && err == nil, err
}

// Session keys of a restore's driver and its replacements.
const (
	restorerKey     = "restorer"
	replacementsKey = "replacements"
	replacingKey    = "replacing"
	replacedWhyKey  = "replacedWhy"
)

// BeginRestore moves namespace ns's pending session to restoring for the
// driver named restorer, unique to this attempt; false when it was not
// pending (another driver started first, or the session was decided), or
// when the placeholders being replaced are not replacing, the ones the
// caller saw on the session (Session.Replacing) and found gone: a driver
// that read the session before a Replace does not start a restore into
// the pods it replaces. It clears them. seen is the session as the
// driver read it: a session reset since (another record, claim or
// creation, sameSession) is not this driver's to start.
func (s *Sessions) BeginRestore(ctx context.Context, ns string, seen *Session, restorer string) (bool, error) {
	if seen == nil {
		return false, nil
	}
	moved := false
	err := s.update(ctx, ns, func(d map[string]string) (bool, error) {
		moved = false
		cur, err := sessionFrom(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: SessionName(ns)}, Data: d})
		if err != nil || cur.State != SessionPending || !sameSession(cur, seen) || d[replacingKey] != strings.Join(seen.Replacing, ",") {
			return false, nil
		}
		d["state"], d["decidedAt"], d[restorerKey] = SessionRestoring, s.now().UTC().Format(time.RFC3339Nano), restorer
		delete(d, replacingKey)
		moved = true
		return true, nil
	})
	return moved && err == nil, err
}

// Replace moves namespace ns's restoring session for record back to
// pending, so that the placeholders of slots (pod UIDs uids), which its
// restore could not start in (why) and which the caller deletes next, are
// awaited again; no restore starts while one of them is a live pod
// (Session.Replacing, BeginRestore). Only for
// restorer, the driver that moved it to restoring (BeginRestore), and
// only while the session has replaced placeholders fewer than max times.
// The slots' claims are cleared (each replacement claims its slot again
// at admission, within ClaimTTL of the claim it replaces), and the pending
// wait starts afresh (progress now); RestoreLimit still bounds the session
// from its creation. n counts the replacements with this one; moved is
// false when the session is not restoring for restorer, and when n is
// past max, where the session is left as it is for the caller to end cold.
func (s *Sessions) Replace(ctx context.Context, ns, record, restorer string, slots []int, uids []string, why string, max int) (n int, moved bool, err error) {
	err = s.update(ctx, ns, func(d map[string]string) (bool, error) {
		n, moved = 0, false
		if d["state"] != SessionRestoring || d["record"] != record || restorer == "" || d[restorerKey] != restorer {
			return false, nil
		}
		n, _ = strconv.Atoi(d[replacementsKey])
		n++
		if n > max {
			return false, nil
		}
		at := s.now().UTC().Format(time.RFC3339Nano)
		d["state"], d["decidedAt"], d["progressAt"], d[replacementsKey] = SessionPending, at, at, strconv.Itoa(n)
		delete(d, restorerKey)
		d[replacingKey], d[replacedWhyKey] = strings.Join(uids, ","), truncate(why, 2048)
		for _, i := range slots {
			delete(d, "claim."+strconv.Itoa(i))
			delete(d, claimPodKey(i))
		}
		moved = true
		return true, nil
	})
	if apierrors.IsNotFound(err) {
		return 0, false, nil
	}
	return n, moved, err
}

// truncate bounds s to n bytes, cut at a rune boundary.
func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n]
}

// OlderRuleMismatch names, in a cold session's reason, a pod that matched
// no slot because the capture's slots carry fingerprints of an older rule
// (Admit): a cold restore that says nothing of the capture itself.
const OlderRuleMismatch = "the capture was recorded under an older slot fingerprint rule"

// Admission is the session's answer for one pod.
type Admission struct {
	// Restore: the pod is admitted as the placeholder of Slot (an index
	// into the record's slots).
	Restore bool
	Slot    int
	// Session is the session (SessionID) the slot was claimed in.
	Session string
	// Reason is why the pod starts cold.
	Reason string
}

func cold(format string, args ...any) Admission {
	return Admission{Reason: fmt.Sprintf(format, args...)}
}

// Admit decides pod, a member of namespace ns being admitted (its spec as
// submitted), against rec, the namespace's usable capture. live are the
// namespace's pods. A pod that cannot restore flips the whole session
// cold: one member restored without the others is no restore.
func (s *Sessions) Admit(ctx context.Context, pod *corev1.Pod, rec Record, live []corev1.Pod) (Admission, error) {
	ns := pod.Namespace
	// A pod of a controller the capture left out starts fresh, as it
	// would have anyway; the session is neither opened nor ended for it.
	if slot, err := s.Config.SlotOfSubmitted(pod); err == nil {
		if why, ok := rec.LeftOutController(slot.ControllerKey()); ok {
			return cold("pod %s: its controller %s was left out of the capture (%s)", podName(pod), slot.ControllerKey(), why), nil
		}
	}
	sess, err := s.Begin(ctx, ns, rec.Key)
	if err != nil {
		return cold("cannot read or create the namespace's restore session: %v", err), err
	}
	if sess.Record != rec.Key {
		return cold("the namespace's restore session is for record %s, not %s", sess.Record, rec.Key), nil
	}
	if sess.State != SessionPending {
		return cold("the namespace's restore session is %s (%s)", sess.State, sess.Reason), nil
	}
	// flip ends the session admission read (sess) cold: not one reset
	// or decided since (FlipColdSeen).
	flip := func(why string) (Admission, error) {
		if _, err := s.FlipColdSeen(ctx, ns, sess, why, false); err != nil {
			return cold("%s; the session could not be marked cold: %v", why, err), err
		}
		return cold("%s", why), nil
	}
	if why := s.ExpiredWhy(sess); why != "" {
		why = withWaiting(why, sess.Waiting)
		flipped, err := s.FlipColdSeen(ctx, ns, sess, why, true)
		if err != nil {
			return cold("%s; the session could not be marked cold: %v", why, err), err
		}
		if flipped {
			return cold("%s", why), nil
		}
		// The session changed since admission read it: its driver saw a
		// placeholder advance, or it was decided or reset. Admitted
		// against it as it is now, if it still waits for this record.
		if sess, err = s.Get(ctx, ns); err != nil || sess == nil {
			return cold("cannot read the namespace's restore session again: %v", err), err
		}
		if sess.Record != rec.Key || sess.State != SessionPending || s.ExpiredWhy(sess) != "" {
			return cold("the namespace's restore session changed while it was read: %s for record %s (%s)", sess.State, sess.Record, sess.Reason), nil
		}
	}
	slot, err := s.Config.SlotOfSubmitted(pod)
	if err != nil {
		return flip(fmt.Sprintf("pod %s: %v", podName(pod), err))
	}
	expected := rec.Controllers[slot.ControllerKey()]
	if expected == 0 {
		return flip(fmt.Sprintf("pod %s: its controller %s is not one of the capture's", podName(pod), slot.ControllerKey()))
	}
	if why, err := s.scaleMismatch(ctx, pod, slot, expected); err != nil {
		return flip(fmt.Sprintf("pod %s: cannot read its controller's /scale: %v", podName(pod), err))
	} else if why != "" {
		return flip(why)
	}
	var candidates []int
	for i, rs := range rec.Slots {
		if rs.Matches(slot) {
			candidates = append(candidates, i)
		}
	}
	if len(candidates) == 0 {
		why := fmt.Sprintf("pod %s: no slot of the capture matches %s", podName(pod), slot)
		if rec.HasOlderRuleSlot() {
			// Admission reads such a capture as none while it may be
			// captured again (the agent's record lookup): one served here
			// had its one recapture for this rule, or is out of abandoned
			// captures, or is being verified.
			next := "it is not captured again under this rule (one recapture per rule, within the abandoned-capture limit) until the record is retired"
			if rec.State == StateVerifying {
				next = "its verification ends here, without counting against the capture, which is captured again while attempts remain"
			}
			why += fmt.Sprintf(": %s (now %s), which no pod admitted now matches; %s", OlderRuleMismatch, FingerprintRule, next)
		}
		return flip(why)
	}
	held := heldSlots(live, rec.Key, SessionID(sess))
	claimed, claimedIn := -1, ""
	err = s.update(ctx, ns, func(d map[string]string) (bool, error) {
		claimed = -1
		// Only in the session the slots held were read for.
		if d["state"] != SessionPending || d["record"] != rec.Key || sessionIDOf(d) != SessionID(sess) {
			return false, nil
		}
		claimedIn = sessionIDOf(d)
		now := s.now()
		for _, i := range candidates {
			if held[i] {
				continue
			}
			// A reservation younger than ClaimTTL holds its slot until its
			// pod exists, except against a pod of the same name: a name is
			// free for a new pod only once the reserving one is gone (a
			// StatefulSet replacement of a placeholder deleted before it
			// ran).
			reservedBy := d[claimPodKey(i)]
			if at, err := time.Parse(time.RFC3339Nano, d["claim."+strconv.Itoa(i)]); err == nil && now.Sub(at) < ClaimTTL &&
				(pod.Name == "" || reservedBy != pod.Name) {
				continue
			}
			d["claim."+strconv.Itoa(i)] = now.UTC().Format(time.RFC3339Nano)
			if pod.Name != "" {
				d[claimPodKey(i)] = pod.Name
			} else {
				delete(d, claimPodKey(i))
			}
			claimed = i
			return true, nil
		}
		return false, nil
	})
	if err != nil {
		return cold("cannot claim a slot: %v", err), err
	}
	if claimed < 0 {
		cur, gerr := s.Get(ctx, ns)
		if gerr == nil && cur != nil && cur.State != SessionPending {
			return cold("the namespace's restore session is %s (%s)", cur.State, cur.Reason), nil
		}
		return flip(fmt.Sprintf("pod %s: every slot of %s is held; the namespace runs more pods than the capture", podName(pod), slot))
	}
	return Admission{Restore: true, Slot: claimed, Session: claimedIn}, nil
}

// scaleMismatch compares the pod's controller's /scale with the capture's
// count of its members. A controller that does not exist yet is pending,
// not a mismatch.
func (s *Sessions) scaleMismatch(ctx context.Context, pod *corev1.Pod, slot Slot, expected int) (string, error) {
	why, err := s.scaleMismatchStrict(ctx, pod, slot, expected)
	if apierrors.IsNotFound(err) {
		return "", nil
	}
	return why, err
}

// errNoScale: a pod whose controller's /scale cannot be read at all (no
// controller, no /scale reader or none configured for its kind): no read
// later changes that.
var errNoScale = errors.New("no /scale to read")

// scaleMismatchStrict is scaleMismatch with a controller that does not
// exist an error (apierrors.IsNotFound): at the restore, placeholders
// whose controller is gone have no count to match.
func (s *Sessions) scaleMismatchStrict(ctx context.Context, pod *corev1.Pod, slot Slot, expected int) (string, error) {
	ref := metav1.GetControllerOf(pod)
	if ref == nil || s.Scale == nil {
		return "", fmt.Errorf("%w: no controller or no /scale reader", errNoScale)
	}
	res, ok := s.Config.ScaleResources[slot.Group+"/"+slot.Kind]
	if !ok {
		return "", fmt.Errorf("%w: none configured for %s/%s", errNoScale, slot.Group, slot.Kind)
	}
	n, err := s.Scale.Replicas(ctx, pod.Namespace, ref.APIVersion, res, ref.Name)
	if err != nil {
		return "", err
	}
	if int(n) != expected {
		return fmt.Sprintf("%s %s wants %d pods, the capture has %d", slot.Kind, ref.Name, n, expected), nil
	}
	return "", nil
}

// scaleChanged says why placeholders ph (by slot of rec) no longer match
// the capture's controllers: a controller's /scale now differs from
// rec.Controllers, the controller is gone, or it has no /scale to read
// (errNoScale). "" when every one matches. Each placeholder's own
// controller is read, once: revisions that share a controller key
// (StableName: a Deployment's ReplicaSets) are separate controllers, each
// compared with the capture's count, as admission compares each pod's.
// Any other failed read (throttled, a timeout, the API server
// unavailable) decides nothing: it is err, and the caller reads again.
func (s *Sessions) scaleChanged(ctx context.Context, rec Record, ph []*corev1.Pod) (string, error) {
	seen := map[string]bool{}
	for i, p := range ph {
		if i >= len(rec.Slots) || p == nil {
			continue
		}
		slot := rec.Slots[i]
		k := slot.ControllerKey()
		owner := k
		if ref := metav1.GetControllerOf(p); ref != nil {
			owner += "|" + ref.APIVersion + "/" + ref.Kind + "/" + ref.Name
		}
		if seen[owner] {
			continue
		}
		seen[owner] = true
		why, err := s.scaleMismatchStrict(ctx, p, slot, rec.Controllers[k])
		if apierrors.IsNotFound(err) || errors.Is(err, errNoScale) {
			return fmt.Sprintf("pod %s: cannot read its controller's /scale before the restore: %v", p.Name, err), nil
		}
		if err != nil {
			return "", fmt.Errorf("pod %s: read its controller's /scale: %w", p.Name, err)
		}
		if why != "" {
			return "before the restore: " + why, nil
		}
	}
	return "", nil
}

// heldSlots are the slots of record key that a live placeholder admitted
// under the session whose SessionID is id holds.
func heldSlots(pods []corev1.Pod, key, id string) map[int]bool {
	out := map[int]bool{}
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || Terminal(p) || !OfSession(p, key, id) {
			continue
		}
		if n, err := strconv.Atoi(p.Annotations[SlotAnnotation]); err == nil {
			out[n] = true
		}
	}
	return out
}

func podName(p *corev1.Pod) string {
	if p.Name != "" {
		return p.Name
	}
	return p.GenerateName + "*"
}

// Placeholders returns the placeholder of each slot of rec among pods,
// in slot order, once every slot has exactly one live placeholder that
// running reports ready to restore into. waiting says what is missing
// otherwise. A slot held by two placeholders is an error: no restore can
// use both.
func Placeholders(pods []corev1.Pod, rec Record, running func(*corev1.Pod) bool) (out []*corev1.Pod, waiting string, err error) {
	bySlot := make([]*corev1.Pod, len(rec.Slots))
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || Terminal(p) || p.Annotations[SessionAnnotation] != rec.Key {
			continue
		}
		n, perr := strconv.Atoi(p.Annotations[SlotAnnotation])
		if perr != nil || n < 0 || n >= len(rec.Slots) {
			return nil, "", fmt.Errorf("pod %s holds slot %q, which the capture does not have", p.Name, p.Annotations[SlotAnnotation])
		}
		if bySlot[n] != nil {
			return nil, "", fmt.Errorf("pods %s and %s both hold slot %d", bySlot[n].Name, p.Name, n)
		}
		bySlot[n] = p
	}
	for i, p := range bySlot {
		if p == nil {
			return nil, fmt.Sprintf("slot %d (%s) has no placeholder yet", i, rec.Slots[i]), nil
		}
		if !running(p) {
			return nil, fmt.Sprintf("placeholder %s of slot %d is not running yet", p.Name, i), nil
		}
	}
	return bySlot, "", nil
}

// Expired reports a session past its wait (ExpiredWhy).
func (s *Sessions) Expired(sess *Session) bool {
	return s.ExpiredWhy(sess) != ""
}

// ExpiredWhy says why a pending or restoring session is past its wait, ""
// when it is not. Pending: no placeholder has advanced for RestoreWait
// since the session was created, a slot was last claimed, or the driver
// last saw progress; or the session is older than RestoreLimit, however
// it advances. Restoring: the restore started more than RestoreTimeout
// and RestoreWait ago, so its driver stopped (an agent restart): no
// restore runs that long.
// Restored, not completed: decided more than RestoreWait ago, and no
// driver made its pods serve.
func (s *Sessions) ExpiredWhy(sess *Session) string {
	now := s.now()
	if sess.State == SessionRestored {
		if !sess.CompletedAt.IsZero() || sess.DecidedAt.IsZero() {
			return ""
		}
		if since := now.Sub(sess.DecidedAt); since > s.Config.RestoreWait {
			return fmt.Sprintf("restored %s ago, and its pods were never made to serve (past %s): no driver completed it", since.Round(time.Second), s.Config.RestoreWait)
		}
		return ""
	}
	if sess.State == SessionRestoring {
		bound := s.Config.RestoreTimeout + s.Config.RestoreWait
		started := sess.DecidedAt
		if started.IsZero() {
			started = sess.CreatedAt // no decision time recorded: the session's own
		}
		if since := now.Sub(started); since > bound {
			return fmt.Sprintf("the restore started %s ago, past its bound %s: its driver stopped", since.Round(time.Second), bound)
		}
		return ""
	}
	if sess.State != SessionPending {
		return ""
	}
	if why := s.PastLimitWhy(sess); why != "" {
		return why
	}
	last := sess.CreatedAt
	for _, t := range sess.Claims {
		if t.After(last) {
			last = t
		}
	}
	if sess.ProgressAt.After(last) {
		last = sess.ProgressAt
	}
	if idle := now.Sub(last); idle > s.Config.RestoreWait {
		return fmt.Sprintf("no placeholder advanced for %s (limit %s)", idle.Round(time.Second), s.Config.RestoreWait)
	}
	return ""
}

// PastLimitWhy is why pending session sess is past RestoreLimit, its
// absolute bound however its placeholders advance, or "" when it is not.
func (s *Sessions) PastLimitWhy(sess *Session) string {
	if sess.State != SessionPending {
		return ""
	}
	if limit := s.Config.RestoreLimit(); s.now().Sub(sess.CreatedAt) > limit {
		return fmt.Sprintf("the restore session has waited %s for every member, its limit", limit)
	}
	return ""
}

// withWaiting is why, with what the restore was waiting on, if known.
func withWaiting(why, waiting string) string {
	if waiting == "" {
		return why
	}
	return why + "; waiting on: " + waiting
}

// Progress records on namespace ns's pending session, while it is still
// the one seen was read from (sameSession: a session reset since is
// another attempt's), what its restore waits on, and, when advanced, that
// a placeholder advanced now.
func (s *Sessions) Progress(ctx context.Context, ns string, seen *Session, waiting string, advanced bool) error {
	return s.update(ctx, ns, func(d map[string]string) (bool, error) {
		cur, err := sessionFrom(&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: SessionName(ns)}, Data: d})
		if err != nil || cur.State != SessionPending || seen == nil || !sameSession(cur, seen) {
			return false, nil
		}
		d["waiting"] = truncate(waiting, 2048)
		if advanced {
			d["progressAt"] = s.now().UTC().Format(time.RFC3339Nano)
		}
		return true, nil
	})
}

// ScaleResourceGVR is the resource a /scale read goes to.
func ScaleResourceGVR(apiVersion, resource string) (schema.GroupVersionResource, error) {
	gv, err := schema.ParseGroupVersion(apiVersion)
	if err != nil {
		return schema.GroupVersionResource{}, err
	}
	return gv.WithResource(resource), nil
}
