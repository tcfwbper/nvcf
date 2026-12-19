// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Group restore: move a multi-node instance's checkpoints into new pods,
// keeping the TCP connections between its pods (NCCL bootstrap, Gloo, ZMQ,
// TCPStore). Every new pod has a new IP, so CRIU restores each pod with one
// address map for the whole instance (--inet-addr-map) and leaves its
// connections locked (--keep-network-lock): a pod restored early must not
// send to a peer whose kernel would answer with a reset. Once every pod is
// restored, the driver unlocks them all (criu net-unlock in each pod's
// network namespace), and only then do the GPU resumes run, with the
// gpushare handle exchange.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/sirupsen/logrus"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// groupRestorePodWait bounds the wait for every target pod's IP.
const groupRestorePodWait = 10 * time.Minute

// GroupRestoreMember pairs one checkpoint of the instance with its new pod.
type GroupRestoreMember struct {
	CheckpointID         string `json:"checkpointId"`
	PlaceholderNamespace string `json:"placeholderNamespace"`
	PlaceholderPodName   string `json:"placeholderPodName"`
	// PlaceholderUID, when set, is the placeholder the restore was set up
	// for (its identity's lease registered at its address): a pod
	// recreated under the name since is not restored into.
	PlaceholderUID string `json:"placeholderUid,omitempty"`
	// PlaceholderContainerName and ReservePIDs as in RestoreRequest.
	PlaceholderContainerName string `json:"placeholderContainerName,omitempty"`
	ReservePIDs              bool   `json:"reservePids,omitempty"`
}

// GroupRestoreRequest restores every checkpoint of one instance.
type GroupRestoreRequest struct {
	Members []GroupRestoreMember `json:"members"`
	// KeepFailedPods leaves the target pods in place when the restore
	// fails. By default they are deleted: a failed member's peers hold
	// their network lock until their pod (and its network namespace) is
	// gone.
	KeepFailedPods bool `json:"keepFailedPods,omitempty"`
	// ServiceAddrs are the cluster addresses of the instance's Services
	// that led to one of its pods at capture ("CLUSTERIP=OLDPODIP,...");
	// connections through them are restored to that pod's new address.
	ServiceAddrs string `json:"serviceAddrs,omitempty"`
	// minMembers is the fewest members the restore takes; 0 is 2.
	// Namespace capture sets 1 (a namespace of one pod). Not part of the
	// HTTP request.
	minMembers int
	// group is the group checkpoint the members are part of, when some of
	// its members are not restored (zero: all are). Namespace capture sets
	// it for a restore into another namespace. Not part of the HTTP
	// request.
	group groupPart
	// refusedIsFailure fails the restore when every member refused it as
	// already running a GPU process. Both group restores (restoreGroup,
	// namespace capture) set it: a GPU process in the placeholder's pid
	// namespace (a CUDA sidecar) is no proof the restored engine runs.
	// Not part of the HTTP request.
	refusedIsFailure bool
	// serviceMoves and serviceNames (headless Services' names only)
	// map the captured namespace's Services to the new namespace's
	// (restore_services.go): namespace
	// capture sets them for a restore into another namespace. Not part
	// of the HTTP request.
	serviceMoves string
	serviceNames []serviceName
}

// GroupRestoreMemberResult is one member's outcome.
type GroupRestoreMemberResult struct {
	CheckpointID string         `json:"checkpointId"`
	Pod          string         `json:"pod"`
	OldIP        string         `json:"oldIp,omitempty"`
	NewIP        string         `json:"newIp,omitempty"`
	Result       *RestoreResult `json:"result,omitempty"`
	// Failure is the member's failure: its Code and tool logs.
	Failure report.Failure `json:"failure,omitzero"`
	// GPUFaults are the faulty GPUs the member's restore failed on.
	GPUFaults []gpuFault `json:"gpuFaults,omitempty"`
}

// GroupRestoreResult reports a group restore.
type GroupRestoreResult struct {
	Session     string                     `json:"session"`
	InetAddrMap string                     `json:"inetAddrMap"`
	Members     []GroupRestoreMemberResult `json:"members"`
	Fabric      fabricOutcome              `json:"fabric"`
	DeletedPods []string                   `json:"deletedPods,omitempty"`
}

// groupRestoreEntry is what planGroupRestore checks for one member.
type groupRestoreEntry struct {
	Name         string
	OldIP, NewIP string
	Group        *GPUShareGroupInfo
	// HostNames are the member's DNS names at capture.
	HostNames []string
}

// groupPart is the group checkpoint a restore of part of it is from: its
// size and how many of its members hold GPU state. The zero value restores
// every member.
type groupPart struct {
	Size, Ranks int
}

// planGroupRestore checks that the checkpoints form one complete instance
// and that each maps to exactly one new pod, and returns the address map
// every pod restores with ("OLD=NEW,...", in the instance's index order).
func planGroupRestore(entries []groupRestoreEntry) (string, error) {
	return planGroupRestoreMin(entries, 2, groupPart{})
}

// planGroupRestoreMin is planGroupRestore for a group of at least min
// members, of group checkpoint part (zero: every member is restored). A
// namespace restore into another namespace leaves out the members that
// start cold there (nscapture.Record.For): they hold no GPU state, and the
// rest restore with their own indices. Only such members may be missing:
// part of a group restores every one of its part.Ranks GPU ranks.
func planGroupRestoreMin(entries []groupRestoreEntry, min int, part groupPart) (string, error) {
	if len(entries) < max(min, 1) {
		return "", fmt.Errorf("a group restore needs at least %d members", max(min, 1))
	}
	session := ""
	size := part.Size
	if size == 0 {
		size = len(entries)
	}
	if size < len(entries) {
		return "", fmt.Errorf("the request restores %d pods of a group of %d", len(entries), size)
	}
	partial := size > len(entries)
	if partial && part.Ranks < 1 {
		return "", fmt.Errorf("the request restores %d pods of a group of %d without its GPU rank count", len(entries), size)
	}
	ranks := 0
	seenIndex := make(map[int]string, len(entries))
	seenOld := make(map[string]string, len(entries))
	seenNew := make(map[string]string, len(entries))
	for _, e := range entries {
		if e.Group == nil {
			return "", fmt.Errorf("%s: the checkpoint was not taken by a group checkpoint (no gpushareGroup in its metadata)", e.Name)
		}
		if session == "" {
			session = e.Group.Session
		}
		if e.Group.Session != session {
			return "", fmt.Errorf("%s: from group checkpoint %s, the others from %s", e.Name, e.Group.Session, session)
		}
		if e.Group.Size != size {
			return "", fmt.Errorf("%s: the instance had %d pods, the request restores %d of %d", e.Name, e.Group.Size, len(entries), size)
		}
		if e.Group.Index < 0 || e.Group.Index >= e.Group.Size {
			return "", fmt.Errorf("%s: index %d out of range", e.Name, e.Group.Index)
		}
		if other, dup := seenIndex[e.Group.Index]; dup {
			return "", fmt.Errorf("%s and %s are the same pod (index %d) of the instance", other, e.Name, e.Group.Index)
		}
		seenIndex[e.Group.Index] = e.Name
		if !e.Group.Companion {
			ranks++
		}
		oldIP, newIP := net.ParseIP(e.OldIP), net.ParseIP(e.NewIP)
		if oldIP == nil {
			return "", fmt.Errorf("%s: no valid source pod IP in the checkpoint (%q)", e.Name, e.OldIP)
		}
		if newIP == nil {
			return "", fmt.Errorf("%s: target pod has no valid IP (%q)", e.Name, e.NewIP)
		}
		if (oldIP.To4() == nil) != (newIP.To4() == nil) {
			return "", fmt.Errorf("%s: %s and %s are not the same address family", e.Name, e.OldIP, e.NewIP)
		}
		if other, dup := seenOld[oldIP.String()]; dup {
			return "", fmt.Errorf("%s and %s had the same source IP %s", other, e.Name, oldIP)
		}
		if other, dup := seenNew[newIP.String()]; dup {
			return "", fmt.Errorf("%s and %s have the same target IP %s", other, e.Name, newIP)
		}
		seenOld[oldIP.String()], seenNew[newIP.String()] = e.Name, e.Name
	}
	if partial && ranks != part.Ranks {
		return "", fmt.Errorf("the request restores %d of the group's %d GPU ranks: only members without GPU state may be left out", ranks, part.Ranks)
	}
	var collide []string
	for _, e := range entries {
		if other, ok := seenOld[net.ParseIP(e.NewIP).String()]; ok && other != e.Name {
			collide = append(collide, e.Name)
		}
	}
	if len(collide) > 0 {
		sort.Strings(collide)
		return "", &addressCollision{Pods: collide}
	}
	sorted := append([]groupRestoreEntry(nil), entries...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Group.Index < sorted[j].Group.Index })
	pairs := make([]string, len(sorted))
	for i, e := range sorted {
		pairs[i] = net.ParseIP(e.OldIP).String() + "=" + net.ParseIP(e.NewIP).String()
	}
	return strings.Join(pairs, ","), nil
}

// fetchFailure is the failure of a group restore's pre-restore fetches
// errs (nil when none failed). A fetch cancelled because another failed
// (cancelFetches) says nothing of its own, so while ctx, the caller's,
// lives, those cancellations are left out and the failures that caused
// them decide. Of those, any that cannot pass (nscapture.TransientAPIError
// false) decides: only those are wrapped, the rest named in the message,
// so a throttled fetch beside a missing checkpoint is not tried again.
// Once ctx is done, every error is kept, and the cancellation is never
// one that may pass.
func fetchFailure(ctx context.Context, errs []error) error {
	if ctx.Err() != nil {
		return errors.Join(errs...)
	}
	var lasting, passing []error
	for _, e := range errs {
		switch {
		case e == nil || errors.Is(e, context.Canceled):
		case nscapture.TransientAPIError(e):
			passing = append(passing, e)
		default:
			lasting = append(lasting, e)
		}
	}
	switch {
	case len(lasting) > 0 && len(passing) > 0:
		return fmt.Errorf("%w (also, may pass: %v)", errors.Join(lasting...), errors.Join(passing...))
	case len(lasting) > 0:
		return errors.Join(lasting...)
	case len(passing) > 0:
		return errors.Join(passing...)
	}
	return errors.Join(errs...)
}

// groupRestore drives a group restore. See the file comment.
func (a *Agent) groupRestore(ctx context.Context, req GroupRestoreRequest, log *logrus.Entry) (_ *GroupRestoreResult, err error) {
	// Until the members' restores start, nothing is restored: an error
	// then says so (errBeforeRestore), and one that may pass can be tried
	// again.
	started := false
	defer func() {
		if err != nil && !started {
			err = &errBeforeRestore{err: err}
		}
	}()
	minMembers := req.minMembers
	if minMembers == 0 {
		minMembers = 2
	}
	if len(req.Members) < minMembers {
		return nil, fmt.Errorf("a group restore needs at least %d members", minMembers)
	}
	if a.kubeClient == nil {
		return nil, errors.New("a group restore needs the kube client to find each target pod")
	}
	for i, m := range req.Members {
		if err := validPathSegment("checkpointId", m.CheckpointID); err != nil {
			return nil, fmt.Errorf("member %d: %w", i, err)
		}
		if m.PlaceholderNamespace == "" || m.PlaceholderPodName == "" {
			return nil, fmt.Errorf("member %d: placeholderNamespace and placeholderPodName required", i)
		}
	}

	// a. Every target pod must have its IP before any restore starts.
	newIPs, nodes, err := a.awaitTargetPods(ctx, req.Members, groupRestorePodWait)
	if err != nil {
		return nil, err
	}

	// b. The checkpoints' source IPs and places, read on the target nodes
	// (which fetch the checkpoints there first).
	res := &GroupRestoreResult{Members: make([]GroupRestoreMemberResult, len(req.Members))}
	entries := make([]groupRestoreEntry, len(req.Members))
	// clockIn[i] is what GPU rank i's node knows of its restore's clock
	// budget, for the group's one budget (groupClockBudget).
	clockIn := make([]rankClockInput, len(req.Members))
	// metas[i] is rank i's checkpoint metadata, for the learned span when
	// a rank has no span of its own (learnedGroupSpan).
	metas := make([]*CheckpointMetadata, len(req.Members))
	bases := make([]string, len(req.Members))
	// Every node fetches its rank's checkpoint at once: each is the size of
	// its rank's GPU memory.
	fetchErrs := make([]error, len(req.Members))
	var fetches sync.WaitGroup
	fctx, cancelFetches := context.WithCancel(ctx)
	defer cancelFetches()
	for i, m := range req.Members {
		fetches.Add(1)
		go func(i int, m GroupRestoreMember) {
			defer fetches.Done()
			ctx := fctx
			defer func() {
				if fetchErrs[i] != nil {
					cancelFetches() // the instance cannot restore without this rank
				}
			}()
			name := m.PlaceholderNamespace + "/" + m.PlaceholderPodName
			base, err := a.peerAgentURL(ctx, nodes[i])
			if err != nil {
				fetchErrs[i] = fmt.Errorf("%s: %w", name, err)
				return
			}
			bases[i] = base
			md, err := fetchCheckpointMetadata(ctx, fabricHTTPClient, base, m.CheckpointID)
			if err != nil {
				fetchErrs[i] = fmt.Errorf("%s: checkpoint %s: %w", name, m.CheckpointID, err)
				return
			}
			if md.GPUShareGroup != nil && !md.GPUShareGroup.Companion {
				in, err := fetchRestoreClockInput(ctx, fabricHTTPClient, base, m.CheckpointID)
				if err != nil {
					// Without a rank's budget the group's cannot be
					// known: a budget too short for it would resume the
					// others ahead of it.
					fetchErrs[i] = fmt.Errorf("%s: checkpoint %s: the clock budget of its restore: %w", name, m.CheckpointID, err)
					return
				}
				clockIn[i] = in
				metas[i] = md
			}
			entries[i] = groupRestoreEntry{Name: name, OldIP: md.SourcePodIP, NewIP: newIPs[i], Group: md.GPUShareGroup, HostNames: md.SourceHostNames}
			res.Members[i] = GroupRestoreMemberResult{CheckpointID: m.CheckpointID, Pod: name, OldIP: md.SourcePodIP, NewIP: newIPs[i]}
		}(i, m)
	}
	fetches.Wait()
	if err := fetchFailure(ctx, fetchErrs); err != nil {
		return nil, err
	}
	addrMap, err := planGroupRestoreMin(entries, minMembers, req.group)
	if err != nil {
		return nil, err
	}
	// Into another namespace a captured Service address moves to the
	// same-named Service there (restore_services.go) before the
	// single-backend alias is applied, which skips an address already
	// moved: the address follows that Service, not one restored pod.
	addrMap = moveAddrs(addrMap, req.serviceMoves)
	addrMap = aliasAddrMap(addrMap, req.ServiceAddrs)
	svcAddrs := serviceAddresses(req.serviceMoves, req.ServiceAddrs)
	names := make([][]string, len(entries))
	for i, e := range entries {
		names[i] = e.HostNames
	}
	aliases, err := groupHostAliases(names, newIPs)
	if err != nil {
		return nil, fmt.Errorf("group restore: %w", err)
	}
	aliases = append(aliases, serviceHostAliases(req.serviceNames, restoreClusterDomain(names))...)
	res.InetAddrMap = addrMap
	res.Session = newFabricSession()
	log = log.WithFields(logrus.Fields{"fabricSession": res.Session, "inetAddrMap": addrMap})
	budget, err := a.groupRestoreClockBudget(ctx, entries, clockIn, metas, log)
	if err != nil {
		return nil, fmt.Errorf("group restore: %w", err)
	}
	started = true

	// c-e. Restore every pod and unlock them together. The GPU ranks go
	// first: each reloads its GPU memory (exchanging handle lists with the
	// others) before it reports restored, its network still locked. The
	// members without GPU state are restored once every rank has, so their
	// clocks start after the reload: an etcd among them would otherwise
	// count a reload of minutes against the ranks' leases, which the ranks
	// cannot renew while gpushare holds them frozen.
	members := make([]fabricMember, len(req.Members))
	var ranks, companions []int
	for i, m := range req.Members {
		members[i] = &httpFabricMember{client: fabricHTTPClient, base: bases[i], session: res.Session, ns: m.PlaceholderNamespace, pod: m.PlaceholderPodName}
		if entries[i].Group.Companion {
			companions = append(companions, i)
		} else {
			ranks = append(ranks, i)
		}
	}
	var mu sync.Mutex
	finished := make([]bool, len(req.Members))
	var wg sync.WaitGroup
	launch := func(i int) {
		m := req.Members[i]
		go func() {
			defer wg.Done()
			r, err := postRestore(ctx, fabricHTTPClient, bases[i], RestoreRequest{
				CheckpointID:             m.CheckpointID,
				PlaceholderNamespace:     m.PlaceholderNamespace,
				PlaceholderPodName:       m.PlaceholderPodName,
				PlaceholderContainerName: m.PlaceholderContainerName,
				// Bound to the pod the restore was set up for: one
				// replaced under the same name since awaitTargetPods
				// saw it is refused before anything is restored.
				PlaceholderPodUID:         m.PlaceholderUID,
				VerifyPlaceholder:         req.refusedIsFailure,
				ReservePIDs:               m.ReservePIDs,
				GPUShareFabricSession:     res.Session,
				InetAddrMap:               addrMap,
				ServiceAddresses:          svcAddrs,
				HostAliases:               aliases,
				GroupRestoreClockBudgetMS: rankClockBudgetMS(entries[i].Group, budget),
			})
			mu.Lock()
			defer mu.Unlock()
			res.Members[i].Result = r
			if err != nil {
				res.Members[i].Failure = report.FailureOf(err, codeRestoreFailed)
				if f := onFaultyGPU(err); f != nil {
					res.Members[i].GPUFaults = f.Faults
				}
			}
			finished[i] = true
		}()
	}
	done := func(i int) bool {
		mu.Lock()
		defer mu.Unlock()
		return finished[i]
	}
	wg.Add(len(req.Members))
	for _, i := range ranks {
		launch(i)
	}
	go func() {
		if len(companions) == 0 {
			return
		}
		if !awaitRestored(ctx, members, ranks, done) {
			mu.Lock()
			for _, i := range companions {
				res.Members[i].Failure = companionNotRestored
				finished[i] = true
			}
			mu.Unlock()
			wg.Add(-len(companions))
			return
		}
		log.WithField("companions", len(companions)).Info("group restore: every GPU rank restored; restoring the members without GPU state")
		for _, i := range companions {
			launch(i)
		}
	}()
	rankMembers := make([]fabricMember, len(ranks))
	for k, i := range ranks {
		rankMembers[k] = members[i]
	}
	exchanged := make(chan fabricOutcome, 1)
	go func() {
		exchanged <- driveFabric(ctx, rankMembers, func(k int) bool { return done(ranks[k]) }, fabricDriveOpts{}, log)
	}()
	res.Fabric = driveFabric(ctx, members, done, fabricDriveOpts{Unlock: true, NoExchange: true}, log)
	wg.Wait()
	ex := <-exchanged
	res.Fabric.Exchanged, res.Fabric.Handles = ex.Exchanged, ex.Handles

	return a.groupRestoreOutcome(ctx, req, res, log)
}

// groupRestoreOutcome is the outcome of a group restore whose members
// ended as res says: nil when every member restored, or when every member
// refused as already running its engine and req lets that count as
// restored (refusalCountsAsRestored); otherwise the failure, with the
// failed members' pods deleted unless req keeps them.
func (a *Agent) groupRestoreOutcome(ctx context.Context, req GroupRestoreRequest, res *GroupRestoreResult, log *logrus.Entry) (*GroupRestoreResult, error) {
	var failed []memberFailed
	for _, m := range res.Members {
		if !m.Failure.IsZero() {
			ns, name, _ := strings.Cut(m.Pod, "/")
			failed = append(failed, memberFailed{report.NamespacedName(ns, name), m.Failure})
		}
	}
	if len(failed) == 0 {
		return res, nil
	}
	if refusalCountsAsRestored(req, res.Members) {
		// Every member already runs its restored engine: an agent that
		// restarted after the restore, before it marked the pods.
		log.Warn("group restore: every member already runs a restored engine; nothing to do")
		return res, nil
	}
	// f. One member failed: the instance cannot run. Its peers hold their
	// lock until their network namespace goes away with the pod.
	if !req.KeepFailedPods {
		for _, m := range req.Members {
			name := m.PlaceholderNamespace + "/" + m.PlaceholderPodName
			if derr := a.kubeClient.CoreV1().Pods(m.PlaceholderNamespace).Delete(context.WithoutCancel(ctx), m.PlaceholderPodName, metav1.DeleteOptions{}); derr != nil {
				log.WithError(derr).WithField("pod", name).Warn("group restore: delete target pod after the failure")
				continue
			}
			res.DeletedPods = append(res.DeletedPods, name)
		}
	}
	if nixlResumeUnavailable(res.Members) {
		// A member's node cannot bring its paused NIXL KV connector back:
		// it refused before CRIU ran, and the others failed with it. The
		// checkpoint is not at fault. The members' errors are strings, so
		// the sentinel is wrapped here, for recordFailure to count a node
		// refusal rather than a stall.
		return res, fmt.Errorf("%w: %w: %w", errCheckpointUnavailable, errNIXLResumeUnavailable, membersFailed(report.Msg("group restore"), res.Session, len(res.Members), failed))
	}
	failure := &groupRestoreFailure{err: membersFailed(report.Msg("group restore"), res.Session, len(res.Members), failed)}
	var faults []gpuFault
	for _, m := range res.Members {
		faults = append(faults, m.GPUFaults...)
	}
	if len(faults) > 0 {
		// One rank on a faulty GPU fails the others with it: the whole
		// failure is the GPU's.
		failure.fault = &gpuFaultError{Faults: faults, cause: failure.err}
	}
	return res, failure
}

// addressCollision is a placement the instance cannot restore into: a
// target pod got the address another pod of the instance had at capture.
// The restored instance reaches its pods under the addresses it captured
// (DNAT to the new ones), so inside it that address would name two pods: a
// connection to the remembered pod and one to the new pod found afresh
// (DNS, a registry) cannot both go where they mean. Pods (namespace/name)
// are the target pods to replace; nothing has been restored yet.
type addressCollision struct{ Pods []string }

func (e *addressCollision) Error() string { return e.Safe().String() }

// Safe names the pods.
func (e *addressCollision) Safe() report.Safe {
	pods := make([]report.Safe, len(e.Pods))
	for i, p := range e.Pods {
		ns, name, _ := strings.Cut(p, "/")
		pods[i] = report.NamespacedName(ns, name)
	}
	return report.Join(report.Msg("target pods"), report.List(pods...), report.Msg("got addresses other pods of the instance had at capture"))
}

// groupRestoreFailure is a group restore that ran and failed: the
// checkpoints themselves are suspect, unless it ran on a faulty GPU
// (fault). Any other error of groupRestore (a pod without an IP, a fetch
// that did not finish) says nothing about them.
type groupRestoreFailure struct {
	err   error
	fault *gpuFaultError
}

func (e *groupRestoreFailure) Error() string { return e.err.Error() }

// Safe is the failure's.
func (e *groupRestoreFailure) Safe() report.Safe { return report.SafeOf(e.err, codeRestoreFailed) }

func (e *groupRestoreFailure) Unwrap() []error {
	if e.fault != nil {
		return []error{e.err, e.fault}
	}
	return []error{e.err}
}

// nixlResumeUnavailable reports whether the group's restore did not run,
// as far as its capture goes: a member refused it before CRIU because its
// node cannot resume the NIXL KV connector (errNIXLResumeUnavailable, as
// text from its agent), and every other member that failed was aborted
// for it (openHeldGPUOnUnlock, or no unlock in time). Another member that
// failed on its own makes the failure that member's.
func nixlResumeUnavailable(members []GroupRestoreMemberResult) bool {
	refused := false
	for _, m := range members {
		switch {
		case m.Failure.IsZero():
		case errors.Is(m.Failure.Err(), errNIXLResumeUnavailable):
			refused = true
		case !abortedByAPeer(m.Failure):
			return false
		}
	}
	return refused
}

// companionNotRestored is the failure of a companion (a member without
// GPU state) not restored because a GPU rank of its instance did not.
var companionNotRestored = report.Fail(codeCompanionNotRestore, report.Msg("not restored: a GPU rank of the instance did not restore"))

// abortedByAPeer reports whether a member's restore failure (by its Code,
// from its agent) says it failed because another member did; a companion
// that was never launched for a rank's failure counts.
func abortedByAPeer(f report.Failure) bool {
	return f.Code == codeGroupAborted || f.Code == codeCompanionNotRestore
}

// refusalCountsAsRestored reports whether a restore whose members all
// refused counts as done (allRefusedAsRestored), unless the request says a
// refusal is a failure.
func refusalCountsAsRestored(req GroupRestoreRequest, members []GroupRestoreMemberResult) bool {
	return !req.refusedIsFailure && allRefusedAsRestored(members)
}

// allRefusedAsRestored reports whether every member refused the restore
// because its pod already runs a GPU workload.
func allRefusedAsRestored(members []GroupRestoreMemberResult) bool {
	for _, m := range members {
		if !errors.Is(m.Failure.Err(), errNotPlaceholder) {
			return false
		}
	}
	return len(members) > 0
}

// awaitTargetPods waits until every member's pod is scheduled and has an
// IP, and returns the IPs and nodes in member order.
func (a *Agent) awaitTargetPods(ctx context.Context, members []GroupRestoreMember, limit time.Duration) ([]string, []string, error) {
	ips, nodes := make([]string, len(members)), make([]string, len(members))
	deadline := time.Now().Add(limit)
	for {
		missing := ""
		for i, m := range members {
			if ips[i] != "" {
				continue
			}
			pod, err := a.kubeClient.CoreV1().Pods(m.PlaceholderNamespace).Get(ctx, m.PlaceholderPodName, metav1.GetOptions{})
			if err != nil {
				return nil, nil, fmt.Errorf("target pod %s/%s: %w", m.PlaceholderNamespace, m.PlaceholderPodName, err)
			}
			if m.PlaceholderUID != "" && string(pod.UID) != m.PlaceholderUID {
				return nil, nil, fmt.Errorf("target pod %s/%s was replaced since the restore was set up for it (uid %s, not %s)",
					m.PlaceholderNamespace, m.PlaceholderPodName, pod.UID, m.PlaceholderUID)
			}
			// A pod being deleted (replaced) is restored into by no one.
			if pod.DeletionTimestamp != nil {
				return nil, nil, fmt.Errorf("target pod %s/%s is being deleted", m.PlaceholderNamespace, m.PlaceholderPodName)
			}
			if pod.Status.PodIP == "" || pod.Spec.NodeName == "" {
				missing = m.PlaceholderNamespace + "/" + m.PlaceholderPodName
				continue
			}
			ips[i], nodes[i] = pod.Status.PodIP, pod.Spec.NodeName
		}
		if missing == "" {
			return ips, nodes, nil
		}
		if time.Now().After(deadline) {
			return nil, nil, fmt.Errorf("target pod %s has no IP after %s", missing, limit)
		}
		select {
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		case <-time.After(2 * time.Second):
		}
	}
}

// ensureLocalOn asks the agent at base to make checkpoint id local on its
// node, and waits for it.
func ensureLocalOn(ctx context.Context, client *http.Client, base, id string) error {
	ereq, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/checkpoints/"+url.PathEscape(id)+"/ensure-local", http.NoBody)
	if err != nil {
		return err
	}
	eresp, err := client.Do(ereq)
	if err != nil {
		return fmt.Errorf("ensure-local: %w", err)
	}
	b, _ := io.ReadAll(io.LimitReader(eresp.Body, 512))
	_ = eresp.Body.Close()
	if eresp.StatusCode != http.StatusNoContent && eresp.StatusCode != http.StatusOK {
		return fmt.Errorf("ensure-local: %w", peerBodyFailure(ctx, "ensure-local", eresp.StatusCode, b))
	}
	return nil
}

// fetchCheckpointMetadata makes a checkpoint local on the agent at base and
// reads its metadata there.
func fetchCheckpointMetadata(ctx context.Context, client *http.Client, base, id string) (*CheckpointMetadata, error) {
	if err := ensureLocalOn(ctx, client, base, id); err != nil {
		return nil, err
	}
	mreq, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/v1/checkpoints/"+url.PathEscape(id)+"/file?path=metadata.json", http.NoBody)
	if err != nil {
		return nil, err
	}
	mresp, err := client.Do(mreq)
	if err != nil {
		return nil, fmt.Errorf("read metadata: %w", err)
	}
	defer mresp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(mresp.Body, 16<<20))
	if err != nil {
		return nil, err
	}
	if mresp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("read metadata: %s: %s", mresp.Status, strings.TrimSpace(string(body[:min(len(body), 512)])))
	}
	var md CheckpointMetadata
	if err := json.Unmarshal(body, &md); err != nil {
		return nil, fmt.Errorf("decode metadata: %w", err)
	}
	return &md, nil
}

// fetchRestoreClockInput reads, from the agent at base, what its node knows
// of the clock budget of a restore of checkpoint id (rankClockInput).
func fetchRestoreClockInput(ctx context.Context, client *http.Client, base, id string) (rankClockInput, error) {
	ctx, cancel := context.WithTimeout(ctx, restoreClockFetchTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/v1/checkpoints/"+url.PathEscape(id)+"/restore-clock", http.NoBody)
	if err != nil {
		return rankClockInput{}, err
	}
	resp, err := client.Do(req)
	if err != nil {
		return rankClockInput{}, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 4096))
	if err != nil {
		return rankClockInput{}, err
	}
	if resp.StatusCode != http.StatusOK {
		return rankClockInput{}, fmt.Errorf("%s: %s", resp.Status, strings.TrimSpace(string(b[:min(len(b), 512)])))
	}
	var in rankClockInput
	if err := json.Unmarshal(b, &in); err != nil {
		return rankClockInput{}, fmt.Errorf("decode: %w", err)
	}
	if !in.valid() {
		return rankClockInput{}, fmt.Errorf("invalid clock input %s", strings.TrimSpace(string(b)))
	}
	return in, nil
}

// groupRestoreClockBudget is the one clock budget of a group restore's GPU
// ranks (groupClockBudget), from each rank's input (clockIn[i] for the
// members that are not companions) and, when a rank has no span of its own
// on its node, the cluster's learned span for the ranks' shape. 0 without
// a GPU rank.
// errBeforeRestore is a group restore's error from before any member's
// restore started: nothing was restored.
type errBeforeRestore struct{ err error }

func (e *errBeforeRestore) Error() string { return e.err.Error() }
func (e *errBeforeRestore) Unwrap() error { return e.err }

func (a *Agent) groupRestoreClockBudget(ctx context.Context, entries []groupRestoreEntry, clockIn []rankClockInput, metas []*CheckpointMetadata, log *logrus.Entry) (time.Duration, error) {
	var ranks []rankClockInput
	var rankMetas []*CheckpointMetadata
	allKnown := true
	for i, e := range entries {
		if e.Group == nil || e.Group.Companion {
			continue
		}
		ranks, rankMetas = append(ranks, clockIn[i]), append(rankMetas, metas[i])
		allKnown = allKnown && clockIn[i].SpanKnown
	}
	if len(ranks) == 0 {
		return 0, nil
	}
	learned := noLearnedSpan
	if !allKnown {
		if ms := a.learnedGroupSpan(ctx, rankMetas, log); ms > 0 {
			learned = ms
		}
	}
	budget, err := groupClockBudget(ranks, learned)
	if err != nil {
		return 0, err
	}
	own := make([]string, len(ranks))
	for k, in := range ranks {
		own[k] = in.budget(learned).Round(time.Second).String()
	}
	log.WithFields(logrus.Fields{"rankBudgets": strings.Join(own, ","), "learnedSpanMs": learned, "groupBudget": budget.Round(time.Second).String()}).
		Info("group restore: every GPU rank budgets its clocks with the group's one budget, the largest of the ranks' own")
	return budget, nil
}

// restoreClockFetchTimeout bounds the driver's read of one rank's clock
// input: the shared fabric client has no timeout of its own, and the
// group's restore waits on every rank's answer.
var restoreClockFetchTimeout = 30 * time.Second

// rankClockBudgetMS is the clock budget a member's restore is handed: the
// group's for a GPU rank, none (its own budget) for a companion.
func rankClockBudgetMS(g *GPUShareGroupInfo, budget time.Duration) int64 {
	if g == nil || g.Companion {
		return 0
	}
	return budget.Milliseconds()
}

// postRestore runs one member's restore on its node's agent.
func postRestore(ctx context.Context, client *http.Client, base string, req RestoreRequest) (*RestoreResult, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/restore", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	hreq.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(hreq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, peerBodyLimit(resp)))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, gpuFaultFromHeader(resp.Header.Get(gpuFaultHeader), peerBodyFailure(ctx, "group-restore", resp.StatusCode, b))
	}
	var r RestoreResult
	if err := json.Unmarshal(b, &r); err != nil {
		return nil, fmt.Errorf("decode restore result: %w", err)
	}
	return &r, nil
}

func (a *Agent) groupRestoreHandler(w http.ResponseWriter, r *http.Request) {
	var req GroupRestoreRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		failErr(w, http.StatusBadRequest, err, codeRequestInvalid)
		return
	}
	res, err := a.groupRestore(r.Context(), req, logrus.WithField("op", "group-restore"))
	w.Header().Set("Content-Type", "application/json")
	if err != nil && res == nil {
		failErr(w, http.StatusBadRequest, err, codeRequestInvalid)
		return
	}
	status := http.StatusOK
	if err != nil {
		status = http.StatusBadGateway
	}
	writeResult(w, status, res)
}

// awaitRestored reports whether every member in idx reports its restore
// done; false as soon as one of them ends first (it failed) or ctx ends.
func awaitRestored(ctx context.Context, members []fabricMember, idx []int, done func(int) bool) bool {
	tick := time.NewTicker(fabricPollInterval)
	defer tick.Stop()
	for {
		all := true
		for _, i := range idx {
			if done(i) {
				return false
			}
			if st, ok, err := members[i].State(ctx); err != nil || !ok || !st.Restored {
				all = false
			}
		}
		if all {
			return true
		}
		select {
		case <-ctx.Done():
			return false
		case <-tick.C:
		}
	}
}

// serviceAddresses are the Service cluster addresses of a group restore's
// inet address map: the old ones of the Service moves ("OLD=NEW,...") and
// of the single-backend aliases ("CLUSTERIP=OLDPODIP,..."), sorted.
func serviceAddresses(moves, aliases string) []string {
	seen := map[string]bool{}
	var out []string
	for _, m := range []string{moves, aliases} {
		for _, pair := range strings.Split(m, ",") {
			o, _, ok := strings.Cut(pair, "=")
			a := net.ParseIP(strings.TrimSpace(o))
			if !ok || a == nil || seen[a.String()] {
				continue
			}
			seen[a.String()] = true
			out = append(out, a.String())
		}
	}
	sort.Strings(out)
	return out
}
