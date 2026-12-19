// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Dynamo components that register through Kubernetes.
//
// With DYN_DISCOVERY_BACKEND=kubernetes a Dynamo worker has no etcd to
// capture with it. It writes its registration once, at startup, into a
// DynamoWorkerMetadata object in its namespace: named after its pod (and
// container), owned by its pod, listing its endpoints with the addresses
// it serves them at. A frontend routes to a worker when the worker's
// container is ready and an object of that name, owned by that pod,
// exists.
//
// A restored worker never registers again, and its replacement pod has
// another name, UID and IP. So a capture keeps each rank's registration
// objects and the rank's address (registrationsOf); the restore writes
// them again for the placeholder pod it restores into, named after it,
// owned by it, each leaf moved by its kind in registrationSchema
// (moveRegistration, registration_schema.go): an addr leaf (an endpoint's
// transport, a model card file's path) has its host, one of the captured
// pod's addresses or names, replaced by the placeholder's; every other
// leaf is the restored process's own and keeps the captured value. The
// worker's instance IDs in the objects stay those it was captured with:
// the restored process answers to them.
//
// They are written only once the restore succeeded, whatever holds the
// rank's readiness: a placeholder can look ready before its engine is
// restored (a sidecar may answer its GPU container's probe on the shared
// pod network), and nothing may route to it meanwhile. A frontend joins
// an object that appears after its container is ready, so a late write
// only delays the route. The restored process does not need its object
// meanwhile: Dynamo writes it when it registers, which a restored process
// has done already.
//
// Both ends fail closed. A rank whose registration cannot be read, or
// has an addr leaf that is not its pod's own, is not captured; one with
// a leaf the schema does not list is captured and recorded as not
// restorable (rankRegistrations.Unrestorable). A restore that the schema
// refuses, or whose registrations cannot be written, does not run: its
// pods start cold, rather than run ready with no route to them.

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/sirupsen/logrus"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// dynamoWorkerMetadata is the resource a Dynamo component registers
// itself as under Kubernetes discovery.
var dynamoWorkerMetadata = schema.GroupVersionResource{Group: "nvidia.com", Version: "v1alpha1", Resource: "dynamoworkermetadatas"}

// kubeRegistrationKey in a group record holds rank i's registrations
// (rankRegistrations, JSON).
const kubeRegistrationKey = "kubeRegistrations.%d"

// kubeRegistrationAfterRestoreKey is read as kubeRegistrationKey: earlier
// captures kept some ranks' registrations under it. No capture writes it.
const kubeRegistrationAfterRestoreKey = "kubeRegistrationsAfterRestore.%d"

// isKubeRegistrationKey reports whether k is a rank's registrations in a
// group record, under either key.
func isKubeRegistrationKey(k string) bool {
	return strings.HasPrefix(k, "kubeRegistrations.") || strings.HasPrefix(k, "kubeRegistrationsAfterRestore.")
}

// registrationRetry bounds the write of a restored rank's registrations:
// the restore ran, and giving up deletes its pods. A few API round trips;
// unmeasured, chosen to ride out an API server's brief unavailability.
var registrationRetry = struct{ first, most, total time.Duration }{time.Second, 4 * time.Second, 30 * time.Second}

// registrationAttemptTimeout bounds one attempt of that write, a create
// and, for an object written already, a get and an update: three API
// round trips of a few KiB, each normally milliseconds. It bounds, too, a
// rank's checks before the restore (registrationsFree). Its callers'
// contexts carry no deadline (the restore ran; the write must not end with
// it) and the clients set no request timeout, so without it one call to an
// API server that does not answer holds the restore, and the pod's mark or
// disposal, forever. 10s abandons such a call with room for a second
// attempt inside registrationRetry.total. Unmeasured.
var registrationAttemptTimeout = 10 * time.Second

// registrationCleanupTimeout bounds deleteRegistrations: one list of the
// namespace's DynamoWorkerMetadata and a delete for each object a pod owns
// (a rank owns a few). Its callers run it on the way to disposing of a
// pod, with contexts that carry no deadline; a removal that does not
// finish in time is left to the garbage collector, which removes the
// objects with their pod. 30s, as registrationRetry.total. Unmeasured.
var registrationCleanupTimeout = 30 * time.Second

// kubeRegistrationBudget bounds the registrations one capture keeps in
// its group record, which shares a ConfigMap's 1 MiB with the rest of
// the record. A Dynamo worker's object is a few KiB (its model card).
const kubeRegistrationBudget = 256 << 10

// kubeDiscoveryRank reports a Dynamo component that registers as
// Kubernetes objects in its namespace.
func kubeDiscoveryRank(pod *corev1.Pod) bool {
	return webhook.DynamoComponent(pod) && webhook.DynamoDiscovery(pod) == "kubernetes"
}

// workerRegistration is one DynamoWorkerMetadata object of a rank.
type workerRegistration struct {
	// Suffix is the object's name after its pod's name: "" for the pod's
	// main container, "-<container>" for another.
	Suffix string `json:"suffix"`
	// Controller is whether the pod is the object's controlling owner.
	Controller bool            `json:"controller"`
	Spec       json.RawMessage `json:"spec"`
}

// rankRegistrations is what a capture keeps of a rank's registration.
type rankRegistrations struct {
	// Only this captured pod was stopped by the dump. A different pod
	// can still be serving during its termination grace period.
	SourceUID types.UID `json:"sourceUID,omitempty"`
	PodIP     string    `json:"podIP"`
	// PodIPs are every address of the pod, one per family (dual stack),
	// that the registration may advertise.
	PodIPs []string `json:"podIPs,omitempty"`
	// The pod's names (podIdentity): a registration that names the pod
	// by one of them names the restored pod by its own. Empty in a
	// record from before they were kept: names are then neither moved
	// nor judged by them.
	// Name is the pod's own name (metadata.name), which a custom
	// hostname (spec.hostname) does not change.
	Name      string               `json:"name,omitempty"`
	Hostname  string               `json:"hostname,omitempty"`
	Subdomain string               `json:"subdomain,omitempty"`
	Namespace string               `json:"namespace,omitempty"`
	Node      string               `json:"node,omitempty"`
	Objects   []workerRegistration `json:"objects"`
	// Unrestorable is why no restore may publish these registrations,
	// "" when one may: the leaf registrationSchema does not list, which
	// the restore refuses with errRegistrationSchemaUnknown. The capture is kept; its
	// restore refuses before it runs, and the pod starts cold.
	Unrestorable string `json:"unrestorable,omitempty"`
	// Group is every member of the group captured with the pod, in rank
	// order, registered or not (groupOf): the restore's map of the group
	// (writeRegistrations), so a registration naming any member, one with
	// no registration of its own included, names its restored pod. Kept
	// once per capture, in its first registered rank's record, so the
	// record grows with the group, not with its square.
	Group []capturedMember `json:"group,omitempty"`
	// NamespaceIPs are the pod addresses of every pod of the captured
	// namespace at capture (namespacePodIPs), kept with Group: a
	// registration naming one that the group's map does not move refuses
	// its restore (errRegistrationCapturedPod).
	NamespaceIPs []string `json:"namespaceIPs,omitempty"`
}

// capturedMember is a captured member's podIdentity, without its group.
type capturedMember struct {
	PodIPs    []string `json:"podIPs,omitempty"`
	Name      string   `json:"name,omitempty"`
	Hostname  string   `json:"hostname,omitempty"`
	Subdomain string   `json:"subdomain,omitempty"`
	Namespace string   `json:"namespace,omitempty"`
	Node      string   `json:"node,omitempty"`
}

// groupOf is pods' groupMembers, in order.
func groupOf(pods []*corev1.Pod) []capturedMember {
	out := make([]capturedMember, len(pods))
	for i, p := range pods {
		id := podIdentityOf(p)
		out[i] = capturedMember{PodIPs: id.IPs, Name: id.Name, Hostname: id.Hostname, Subdomain: id.Subdomain, Namespace: id.Namespace, Node: id.Node}
	}
	return out
}

// identity is m's podIdentity.
func (m capturedMember) identity() podIdentity {
	return podIdentity{IPs: m.PodIPs, Name: m.Name, Hostname: m.Hostname, Subdomain: m.Subdomain, Namespace: m.Namespace, Node: m.Node}
}

// identity is the captured pod's podIdentity.
func (r rankRegistrations) identity() podIdentity {
	return podIdentity{IPs: append([]string{r.PodIP}, r.PodIPs...), Name: r.Name, Hostname: r.Hostname, Subdomain: r.Subdomain, Namespace: r.Namespace, Node: r.Node}
}

// registrationsOf reads the DynamoWorkerMetadata objects pod owns, to
// keep with its capture.
func (a *Agent) registrationsOf(ctx context.Context, pod *corev1.Pod, group []*corev1.Pod) (rankRegistrations, error) {
	var out rankRegistrations
	if a.dynClient == nil {
		return out, fmt.Errorf("no client for custom resources")
	}
	ip := pod.Status.PodIP
	if net.ParseIP(ip).To4() == nil {
		return out, fmt.Errorf("pod %s has no IPv4 address (%q)", pod.Name, ip)
	}
	list, err := a.dynClient.Resource(dynamoWorkerMetadata).Namespace(pod.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return out, fmt.Errorf("list DynamoWorkerMetadata in %s: %w", pod.Namespace, err)
	}
	out, err = registrationsInGroup(pod, list.Items, group)
	if err == nil && out.Group != nil {
		out.NamespaceIPs, err = a.namespacePodIPs(ctx, pod.Namespace)
	}
	return out, err
}

// namespacePodIPs are the addresses of every pod of namespace ns now
// (rankRegistrations.NamespaceIPs). Not listed, the capture fails: its
// restore could not tell a captured pod's address from another.
func (a *Agent) namespacePodIPs(ctx context.Context, ns string) ([]string, error) {
	if a.kubeClient == nil {
		return nil, fmt.Errorf("no Kubernetes client to list the pods of %s", ns)
	}
	l, err := a.kubeClient.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, fmt.Errorf("list the pods of %s: %w", ns, err)
	}
	var out []string
	for i := range l.Items {
		for _, ip := range podIPsOf(&l.Items[i]) {
			if !slices.Contains(out, ip) {
				out = append(out, ip)
			}
		}
	}
	return out, nil
}

// registrationsIn is registrationsInGroup of pod alone.
func registrationsIn(pod *corev1.Pod, items []unstructured.Unstructured) (rankRegistrations, error) {
	return registrationsInGroup(pod, items, nil)
}

// registrationsInGroup is registrationsOf over the DynamoWorkerMetadata
// objects items of pod's namespace, as listed. group is the pods captured
// with pod whose registrations are kept (pod among them, or nil for pod
// alone): its registration may name any of their addresses, which a
// restore moves to theirs (groupMoves); an address of no member refuses.
func registrationsInGroup(pod *corev1.Pod, items []unstructured.Unstructured, group []*corev1.Pod) (rankRegistrations, error) {
	var out rankRegistrations
	ip := pod.Status.PodIP
	if net.ParseIP(ip).To4() == nil {
		return out, fmt.Errorf("pod %s has no IPv4 address (%q)", pod.Name, ip)
	}
	out.PodIP, out.PodIPs = ip, podIPsOf(pod)
	out.SourceUID = pod.UID
	id := podIdentityOf(pod)
	out.Name, out.Hostname, out.Subdomain, out.Namespace, out.Node = id.Name, id.Hostname, id.Subdomain, id.Namespace, id.Node
	// Checked as a restore in place would move it: each member to itself.
	// Pod alone is a group of one, whose map its record keeps (Group);
	// a group's is kept by its caller, once.
	check := id
	if group == nil {
		out.Group = groupOf([]*corev1.Pod{pod})
	}
	if len(group) > 0 {
		ids := make([]podIdentity, len(group))
		for i, g := range group {
			ids[i] = podIdentityOf(g)
		}
		check.Members = groupMoves(ids, ids)[0].Members
	}
	for i := range items {
		o := &items[i]
		owner, controller := false, false
		for _, r := range o.GetOwnerReferences() {
			if r.UID == pod.UID {
				owner, controller = true, r.Controller != nil && *r.Controller
			}
		}
		if !owner {
			continue
		}
		if !strings.HasPrefix(o.GetName(), pod.Name) {
			return out, fmt.Errorf("DynamoWorkerMetadata %s is owned by pod %s but not named after it", o.GetName(), pod.Name)
		}
		spec, found, err := unstructured.NestedFieldNoCopy(o.Object, "spec")
		if err != nil || !found {
			return out, fmt.Errorf("DynamoWorkerMetadata %s has no spec", o.GetName())
		}
		raw, err := json.Marshal(spec)
		if err != nil {
			return out, fmt.Errorf("DynamoWorkerMetadata %s: %w", o.GetName(), err)
		}
		if leaf := unknownLeaf(raw); leaf != "" {
			// Kept, and no restore publishes it (writeRegistrations).
			if out.Unrestorable == "" {
				out.Unrestorable = fmt.Sprintf("DynamoWorkerMetadata %s: %s is not a registration field the restore knows", o.GetName(), leaf)
			}
		} else if _, err := moveRegistration(raw, check, id); err != nil {
			// What no restore could move: an addr that is not the
			// pod's own, a Dynamo namespace that names its namespace.
			return out, fmt.Errorf("DynamoWorkerMetadata %s: %w", o.GetName(), err)
		}
		out.Objects = append(out.Objects, workerRegistration{Suffix: strings.TrimPrefix(o.GetName(), pod.Name), Controller: controller, Spec: raw})
	}
	if len(out.Objects) == 0 {
		return out, fmt.Errorf("pod %s owns no DynamoWorkerMetadata: it has not registered", pod.Name)
	}
	return out, nil
}

// recordRegistrations reads every Kubernetes-discovery rank's
// registrations into data, a group record's capture outcome. They must
// fit kubeRegistrationBudget.
func (a *Agent) recordRegistrations(ctx context.Context, ranks []*corev1.Pod) (map[string]string, error) {
	data := map[string]string{}
	total := 0
	// Every rank is a member of the group, registered or not: a
	// registration may name any of them (#4187 review D3).
	first := true
	for i, r := range ranks {
		if !kubeDiscoveryRank(r) {
			continue
		}
		regs, err := a.registrationsOf(ctx, r, ranks)
		if err != nil {
			return nil, err
		}
		if first {
			regs.Group, first = groupOf(ranks), false
			if regs.NamespaceIPs, err = a.namespacePodIPs(ctx, r.Namespace); err != nil {
				return nil, err
			}
		}
		if regs.Unrestorable != "" && a.log != nil {
			a.log.WithField("pod", r.Namespace+"/"+r.Name).WithField("reason", regs.Unrestorable).Warn("Kubernetes discovery: the registration has a field the restore does not know; its restore will start cold")
		}
		b, err := json.Marshal(regs)
		if err != nil {
			return nil, err
		}
		if total += len(b); total > kubeRegistrationBudget {
			return nil, fmt.Errorf("the ranks' registrations take more than %d bytes", kubeRegistrationBudget)
		}
		data[fmt.Sprintf(kubeRegistrationKey, i)] = string(b)
	}
	return data, nil
}

// pendingRegistration is one registration object a restore writes after
// its restore succeeded.
type pendingRegistration struct {
	pod        *corev1.Pod
	name       string
	controller bool
	spec       map[string]any
	// headless lists the pods this registration connects to under
	// a headless Service. A rank can connect to another member.
	headless []*corev1.Pod
	// Namespace registrations embed the Service addresses observed
	// during preparation. Every write must still target these addresses.
	services   []string
	serviceIPs map[string]string
	// claims are the instance IDs the restore claimed for pod
	// (claimRank), released if the restore is not published
	// (releaseClaimsOf).
	claims []string
	// attempt is the restore attempt that holds claims: a claim is
	// released only while it is still that attempt's (releaseInstanceID).
	attempt string
}

// writeRegistrations prepares, for every rank of a group restore, the
// registrations its capture kept (record, the group record's data), as
// the placeholder pod's: it checks them, moves them to the placeholder's
// addresses and claims their instance IDs, and returns them for
// writeRestoredRegistrations once the restore succeeded. None is written
// before: a placeholder can look ready while its engine is not restored.
// The claims are attempt's (claimInstanceID): another attempt on the same
// pods takes them over, and this one's undo then leaves them.
func (a *Agent) writeRegistrations(ctx context.Context, attempt string, record map[string]string, ranks []*corev1.Pod) ([]pendingRegistration, error) {
	return a.writeRegistrationsMoving(ctx, attempt, record, ranks, nil)
}

// writeRegistrationsMoving is writeRegistrations, a captured Service's
// cluster address in a registration named as its counterpart's
// (serviceIPs, podIdentity.ServiceIPs): a namespace restore into another
// namespace (writeNamespaceRegistrations).
func (a *Agent) writeRegistrationsMoving(ctx context.Context, attempt string, record map[string]string, ranks []*corev1.Pod, serviceIPs map[string]string) ([]pendingRegistration, error) {
	kept := make([]*rankRegistrations, len(ranks))
	tos := make([]podIdentity, len(ranks))
	var group []capturedMember
	var captured []string // the captured namespace's pod addresses, with group
	var at []int
	for i, p := range ranks {
		v := record[fmt.Sprintf(kubeRegistrationKey, i)]
		if w := record[fmt.Sprintf(kubeRegistrationAfterRestoreKey, i)]; w != "" {
			if v != "" {
				return nil, fmt.Errorf("rank %d: the capture kept its registration twice", i)
			}
			v = w
		}
		if v == "" {
			if kubeDiscoveryRank(p) {
				return nil, fmt.Errorf("rank %d (%s) registers through Kubernetes, and its capture kept no registration", i, p.Name)
			}
			continue
		}
		if a.dynClient == nil {
			return nil, fmt.Errorf("no client for custom resources")
		}
		var regs rankRegistrations
		if err := json.Unmarshal([]byte(v), &regs); err != nil {
			return nil, fmt.Errorf("rank %d: registrations: %w", i, err)
		}
		if regs.Unrestorable != "" {
			return nil, fmt.Errorf("rank %d: %w: %s", i, errRegistrationSchemaUnknown, regs.Unrestorable)
		}
		if regs.Namespace == "" {
			// The Dynamo namespace rule needs the captured namespace.
			return nil, fmt.Errorf("rank %d: the capture kept no namespace of its pod", i)
		}
		ip := p.Status.PodIP
		if net.ParseIP(ip).To4() == nil {
			return nil, fmt.Errorf("placeholder %s has no IPv4 address (%q)", p.Name, ip)
		}
		kept[i] = &regs
		if group == nil {
			group, captured = regs.Group, regs.NamespaceIPs
		}
		at = append(at, i)
	}
	if len(at) == 0 {
		return nil, nil
	}
	// One map of the group, captured to restored, for every rank's move,
	// built from every rank, registered or not: a rank's registration may
	// name another rank (an SGLang non-leader names its leader's address,
	// a ZMQ endpoint a member's FQDN).
	if len(group) != len(ranks) {
		return nil, fmt.Errorf("the capture kept a group of %d members for %d ranks", len(group), len(ranks))
	}
	froms := make([]podIdentity, len(ranks))
	needsHeadless := make([]bool, len(ranks))
	for i, p := range ranks {
		froms[i], tos[i] = group[i].identity(), podIdentityOf(p)
		tos[i].Placement = podLabelsOf(p)
		tos[i].needsHeadless = &needsHeadless[i]
		if kept[i] != nil && !sameMember(froms[i], kept[i].identity()) {
			return nil, fmt.Errorf("rank %d: the capture's group names %v, its registration %v", i, froms[i].IPs, kept[i].identity().IPs)
		}
	}
	olds := groupMoves(froms, tos)
	for i := range olds {
		olds[i].CapturedIPs, olds[i].ServiceIPs = captured, serviceIPs
	}
	// Every rank's checks before any claim: a rank that refuses leaves
	// no other rank's claim behind (#4187 review D2). First the moves,
	// then the checks against the cluster, then the claims, all or none.
	ranksRegs := make([][]pendingRegistration, len(at))
	for j, i := range at {
		p, regs := ranks[i], kept[i]
		for _, o := range regs.Objects {
			spec, err := moveRegistration(o.Spec, olds[i], tos[i])
			if err != nil {
				return nil, fmt.Errorf("rank %d: %w", i, err)
			}
			r := pendingRegistration{pod: p, name: p.Name + o.Suffix, controller: o.Controller, spec: spec, attempt: attempt}
			for k, used := range needsHeadless {
				if used {
					r.headless = append(r.headless, ranks[k])
					needsHeadless[k] = false
				}
			}
			ranksRegs[j] = append(ranksRegs[j], r)
		}
	}
	for j, i := range at {
		if err := a.registrationsFree(ctx, ranks[i], *kept[i], ranksRegs[j]); err != nil {
			return nil, fmt.Errorf("rank %d: %w", i, err)
		}
	}
	var later []pendingRegistration
	for j, i := range at {
		ids, err := a.claimRank(ctx, attempt, ranks[i], *kept[i])
		for k := range ranksRegs[j] {
			ranksRegs[j][k].claims = ids
		}
		later = append(later, ranksRegs[j]...)
		if err != nil {
			// Each claim's undo: every claim taken so far goes.
			a.releaseClaimsOf(context.WithoutCancel(ctx), later)
			return nil, fmt.Errorf("rank %d: %w", i, err)
		}
	}
	return later, nil
}

// registrationsFree checks, without changing anything, that no other
// live pod holds a rank's instance IDs (by its claim or its own
// registration) and that the names its registrations take are free,
// within registrationAttemptTimeout: the caller's context has no
// deadline, and a call to an API server that does not answer must fail
// the restore before it runs, not hold it.
func (a *Agent) registrationsFree(ctx context.Context, p *corev1.Pod, regs rankRegistrations, rank []pendingRegistration) error {
	ctx, cancel := context.WithTimeout(ctx, registrationAttemptTimeout)
	defer cancel()
	ids, err := rankInstanceIDs(regs)
	if err != nil {
		return err
	}
	for _, id := range ids {
		if err := a.instanceIDUnclaimed(ctx, p, id); err != nil {
			return err
		}
	}
	if err := a.instanceIDsUnregistered(ctx, p, ids, regs.SourceUID); err != nil {
		return err
	}
	for _, r := range rank {
		if err := a.checkHeadlessPods(ctx, r.headless); err != nil {
			return err
		}
		if err := a.registrationNameFree(ctx, p, r.name); err != nil {
			return err
		}
	}
	return nil
}

// checkHeadlessPods checks only network names that use a pod's
// subdomain. Check before taking claims and again at publication:
// Services and pod labels can change while the engine restores.
func (a *Agent) checkHeadlessPods(ctx context.Context, pods []*corev1.Pod) error {
	if len(pods) == 0 {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, registrationAttemptTimeout)
	defer cancel()
	for _, p := range pods {
		if a.kubeClient == nil {
			return fmt.Errorf("no client to check the headless Service for pod %s/%s", p.Namespace, p.Name)
		}
		api := a.kubeClient.CoreV1()
		svc, err := api.Services(p.Namespace).Get(ctx, p.Spec.Subdomain, metav1.GetOptions{})
		if err != nil {
			return fmt.Errorf("headless Service for pod %s/%s: %w", p.Namespace, p.Name, err)
		}
		cur, err := api.Pods(p.Namespace).Get(ctx, p.Name, metav1.GetOptions{})
		if err != nil {
			return fmt.Errorf("check pod %s/%s for its headless Service: %w", p.Namespace, p.Name, err)
		}
		if cur.UID != p.UID || cur.DeletionTimestamp != nil || svc.DeletionTimestamp != nil ||
			svc.Spec.ClusterIP != corev1.ClusterIPNone || len(svc.Spec.Selector) == 0 ||
			!labels.SelectorFromSet(svc.Spec.Selector).Matches(labels.Set(cur.Labels)) {
			return fmt.Errorf("no live headless Service %s/%s selects restored pod %s", p.Namespace, svc.Name, p.Name)
		}
	}
	return nil
}

// claimRank claims a rank's instance IDs (instanceIDsFree), within
// registrationAttemptTimeout, and returns the IDs it claimed, those
// before a failure included, for the caller to release
// (releaseClaimsOf).
func (a *Agent) claimRank(ctx context.Context, attempt string, p *corev1.Pod, regs rankRegistrations) ([]string, error) {
	ctx, cancel := context.WithTimeout(ctx, registrationAttemptTimeout)
	defer cancel()
	return a.instanceIDsFree(ctx, attempt, p, regs)
}

// releaseClaimsOf takes back the instance claims of regs (claimRank),
// each only while its attempt still holds it: the undo of a restore that
// is not published. A claim that cannot be removed is logged; it goes
// with its pod.
func (a *Agent) releaseClaimsOf(ctx context.Context, regs []pendingRegistration) {
	done := map[string]bool{}
	for _, r := range regs {
		for _, id := range r.claims {
			if k := string(r.pod.UID) + "/" + id; !done[k] {
				done[k] = true
				if err := a.releaseInstanceID(ctx, r.attempt, r.pod, id); err != nil && a.log != nil {
					a.log.WithError(err).WithField("pod", r.pod.Namespace+"/"+r.pod.Name).Warn("Kubernetes discovery: cannot release an instance claim of a restore that was not published; it goes with its pod")
				}
			}
		}
	}
}

// releaseInstanceID removes attempt's claim of instance id for p, if
// that attempt still holds it: a claim is the attempt's, not the pod's,
// so one another attempt on the same pod took over (claimInstanceID) is
// kept, as is one another pod took. It is deleted with the UID and
// version read, so a takeover between the read and the delete keeps it.
func (a *Agent) releaseInstanceID(ctx context.Context, attempt string, p *corev1.Pod, id string) error {
	ctx, cancel := context.WithTimeout(ctx, registrationAttemptTimeout)
	defer cancel()
	api := a.kubeClient.CoreV1().ConfigMaps(p.Namespace)
	cur, err := api.Get(ctx, instanceClaimPrefix+id, metav1.GetOptions{})
	// A lost claim reply can be followed by a failed read, even
	// NotFound. Confirm it once within the original timeout.
	if err != nil && ctx.Err() == nil {
		cur, err = api.Get(ctx, instanceClaimPrefix+id, metav1.GetOptions{})
	}
	if apierrors.IsNotFound(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("release instance %s: %w", id, err)
	}
	if !claimHeldBy(cur, p, attempt) {
		return nil
	}
	if claimReleaseReadHook != nil {
		claimReleaseReadHook()
	}
	uid, rv := cur.UID, cur.ResourceVersion
	err = api.Delete(ctx, cur.Name, metav1.DeleteOptions{Preconditions: &metav1.Preconditions{UID: &uid, ResourceVersion: &rv}})
	if err != nil && !apierrors.IsNotFound(err) && !apierrors.IsConflict(err) {
		return fmt.Errorf("release instance %s: %w", id, err)
	}
	return nil
}

// writeRestoredRegistrations writes the registrations writeRegistrations
// left for after the restore, which has succeeded. A write that keeps
// failing is an error: the restored ranks run with no route to them, and
// the caller ends them. What it wrote is removed first, so no frontend
// routes to some of them meanwhile. The writes share one budget,
// registrationRetry.total, every attempt included; the removal has its own
// (deleteRegistrationsOf).
func (a *Agent) writeRestoredRegistrations(ctx context.Context, regs []pendingRegistration) error {
	return a.writeRestoredRegistrationsWhile(ctx, regs, nil)
}

// writeRestoredRegistrationsWhile is writeRestoredRegistrations with
// still, when set, checked right before each attempt of each
// registration's write, retries included: once it fails, nothing more is
// written or retried; its error is returned, and nothing is removed (as
// below). With still
// set, a failure never removes registrations: they may be another
// driver's, of a completed, serving restore (a namespace restore's
// Complete). Undoing them is the namespace restore's rollback: its
// session ends cold first, then its pods, which own them, are deleted.
func (a *Agent) writeRestoredRegistrationsWhile(ctx context.Context, regs []pendingRegistration, still func() error) error {
	if len(regs) == 0 {
		return nil
	}
	octx, ocancel := context.WithTimeout(ctx, registrationRetry.total)
	defer ocancel()
	var last error
	for _, r := range regs {
		var lost error
		err := retryUntil(octx, registrationRetry.first, registrationRetry.most, registrationRetry.total, func() (bool, error) {
			if err := a.checkHeadlessPods(octx, r.headless); err != nil {
				return false, err
			}
			if r.serviceIPs != nil {
				current, readErr := a.registrationServiceMoves(octx, r.pod.Namespace, r.services)
				if readErr != nil {
					return false, readErr
				}
				if !maps.Equal(current, r.serviceIPs) {
					lost = fmt.Errorf("service addresses changed before publishing registration %s", r.name)
					return true, nil // never retry with the stale spec
				}
			}
			if still != nil {
				if lost = still(); lost != nil {
					return true, nil // no attempt, and no retry
				}
			}
			actx, cancel := context.WithTimeout(octx, registrationAttemptTimeout)
			defer cancel()
			err := a.applyRegistration(actx, r.pod, r.name, r.controller, r.spec)
			return err == nil, err
		})
		if lost != nil {
			return lost
		}
		if err != nil {
			last = err
			break
		}
	}
	if last == nil {
		return nil
	}
	if still != nil {
		return fmt.Errorf("write the restored ranks' registrations: %w", last)
	}
	pods := make([]*corev1.Pod, 0, len(regs))
	for _, r := range regs {
		pods = append(pods, r.pod)
	}
	if derr := a.deleteRegistrationsOf(ctx, pods); derr != nil {
		a.log.WithError(derr).Warn("CRIU restore: cannot remove the restored ranks' registrations; they go with their pods")
	}
	return fmt.Errorf("write the restored ranks' registrations: %w", last)
}

// applyRegistration creates DynamoWorkerMetadata name in pod's namespace,
// owned by pod, with spec; an object of that name pod already owns is
// overwritten (a restore driven again), any other is an error.
func (a *Agent) applyRegistration(ctx context.Context, pod *corev1.Pod, name string, controller bool, spec map[string]any) error {
	no := false
	obj := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": dynamoWorkerMetadata.GroupVersion().String(),
		"kind":       "DynamoWorkerMetadata",
		"metadata":   map[string]any{"name": name, "namespace": pod.Namespace},
		"spec":       spec,
	}}
	obj.SetOwnerReferences([]metav1.OwnerReference{{
		APIVersion: "v1", Kind: "Pod", Name: pod.Name, UID: pod.UID,
		Controller: &controller, BlockOwnerDeletion: &no,
	}})
	api := a.dynClient.Resource(dynamoWorkerMetadata).Namespace(pod.Namespace)
	_, err := api.Create(ctx, obj, metav1.CreateOptions{})
	if !apierrors.IsAlreadyExists(err) {
		if err != nil {
			return fmt.Errorf("create DynamoWorkerMetadata %s/%s: %w", pod.Namespace, name, err)
		}
		return nil
	}
	cur, err := api.Get(ctx, name, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("get DynamoWorkerMetadata %s/%s: %w", pod.Namespace, name, err)
	}
	mine := false
	for _, r := range cur.GetOwnerReferences() {
		mine = mine || r.UID == pod.UID
	}
	if !mine {
		return fmt.Errorf("DynamoWorkerMetadata %s/%s exists and is not the placeholder's", pod.Namespace, name)
	}
	obj.SetResourceVersion(cur.GetResourceVersion())
	if _, err := api.Update(ctx, obj, metav1.UpdateOptions{}); err != nil {
		return fmt.Errorf("update DynamoWorkerMetadata %s/%s: %w", pod.Namespace, name, err)
	}
	return nil
}

// registrationNameFree fails when another pod's DynamoWorkerMetadata has
// the name a restored rank's registration takes, so the restore does not
// run only to find, once it succeeded, that it cannot be routed to.
func (a *Agent) registrationNameFree(ctx context.Context, pod *corev1.Pod, name string) error {
	cur, err := a.dynClient.Resource(dynamoWorkerMetadata).Namespace(pod.Namespace).Get(ctx, name, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("get DynamoWorkerMetadata %s/%s: %w", pod.Namespace, name, err)
	}
	for _, r := range cur.GetOwnerReferences() {
		if r.UID == pod.UID {
			return nil
		}
	}
	return fmt.Errorf("DynamoWorkerMetadata %s/%s exists and is not the placeholder's", pod.Namespace, name)
}

// podIPsOf returns the pod's addresses: status.podIPs, and status.podIP
// when it is not among them.
func podIPsOf(pod *corev1.Pod) []string {
	var out []string
	for _, a := range pod.Status.PodIPs {
		if a.IP != "" && !slices.Contains(out, a.IP) {
			out = append(out, a.IP)
		}
	}
	if ip := pod.Status.PodIP; ip != "" && !slices.Contains(out, ip) {
		out = append([]string{ip}, out...)
	}
	return out
}

// writeGroupRegistrations is writeRegistrations for group record key.
func (c *criuAutoRestorer) writeGroupRegistrations(ctx context.Context, attempt, key string, ranks []*corev1.Pod) ([]pendingRegistration, error) {
	needed := false
	for _, p := range ranks {
		needed = needed || kubeDiscoveryRank(p)
	}
	cm, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if err != nil {
		if !needed && apierrors.IsNotFound(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("group record: %w", err)
	}
	return c.a.writeRegistrations(ctx, attempt, cm.Data, ranks)
}

// instanceIDsFree fails when another live pod of p's namespace answers
// to an instance ID that regs does. The restored process answers to the
// IDs it was captured with: two replicas restored from one capture would
// both claim them, and a frontend routes an ID to one of them. The first
// restore keeps them; a later one starts cold.
//
// Two restores at once must not both pass: each ID is claimed first with
// an object only one pod can create (claimInstanceID). Then the
// registrations of the namespace are checked, for a pod that registered
// the ID itself (the captured pod, before its capture stopped it). A pod
// gone holds nothing. The dump stopped the original source before
// deletion, and its objects can outlive it until the garbage
// collector removes them. Return every attempted ID for undo. A
// failed create or takeover may have landed before its reply was lost.
// releaseInstanceID checks both the owning pod and the attempt.
func (a *Agent) instanceIDsFree(ctx context.Context, attempt string, p *corev1.Pod, regs rankRegistrations) ([]string, error) {
	ids, err := rankInstanceIDs(regs)
	if err != nil {
		return nil, err
	}
	var claimed []string
	for _, id := range ids {
		claimed = append(claimed, id)
		if err := a.claimInstanceID(ctx, attempt, p, id); err != nil {
			return claimed, err
		}
	}
	return claimed, a.instanceIDsUnregistered(ctx, p, ids, regs.SourceUID)
}

// rankInstanceIDs is the instance IDs regs answers to, sorted, each once.
func rankInstanceIDs(regs rankRegistrations) ([]string, error) {
	mine := map[string]bool{}
	var ids []string
	for _, o := range regs.Objects {
		for _, id := range instanceIDs(o.Spec) {
			if !mine[id] {
				mine[id] = true
				ids = append(ids, id)
			}
		}
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("the captured registration names no instance ID")
	}
	sort.Strings(ids)
	return ids, nil
}

// instanceIDUnclaimed fails when another live pod holds the claim of
// instance id in p's namespace (claimInstanceID); it changes nothing.
func (a *Agent) instanceIDUnclaimed(ctx context.Context, p *corev1.Pod, id string) error {
	if a.kubeClient == nil {
		return fmt.Errorf("no Kubernetes client")
	}
	cur, err := a.kubeClient.CoreV1().ConfigMaps(p.Namespace).Get(ctx, instanceClaimPrefix+id, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("read the claim of instance %s: %w", id, err)
	}
	live, err := a.ownerLive(ctx, p, p.Namespace, cur.OwnerReferences)
	if err != nil {
		return err
	}
	if live {
		return fmt.Errorf("instance %s of the capture is held by pod %s (another replica restored from the same capture)", id, cur.Data["pod"])
	}
	return nil
}

// instanceIDsUnregistered fails when a registration of a live pod other
// than p answers to one of ids.
func (a *Agent) instanceIDsUnregistered(ctx context.Context, p *corev1.Pod, ids []string, source types.UID) error {
	mine := map[string]bool{}
	for _, id := range ids {
		mine[id] = true
	}
	list, err := a.dynClient.Resource(dynamoWorkerMetadata).Namespace(p.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return fmt.Errorf("list DynamoWorkerMetadata in %s: %w", p.Namespace, err)
	}
	for i := range list.Items {
		o := &list.Items[i]
		raw, err := json.Marshal(o.Object["spec"])
		if err != nil {
			continue
		}
		shared := ""
		for _, id := range instanceIDs(raw) {
			if mine[id] {
				shared = id
				break
			}
		}
		if shared == "" {
			continue
		}
		live, err := a.ownerLiveExceptSource(ctx, p, o.GetNamespace(), o.GetOwnerReferences(), source)
		if err != nil {
			return err
		}
		if live {
			return fmt.Errorf("instance %s of the capture is registered by DynamoWorkerMetadata %s of a running pod (another replica restored from the same capture)", shared, o.GetName())
		}
	}
	return nil
}

// instanceClaimPrefix names the ConfigMap that claims a Dynamo instance ID
// in a namespace for the pod that owns it.
const instanceClaimPrefix = "nvsnap-dynamo-instance-"

// instanceClaimAttempt is the claim's data key naming the restore attempt
// that holds it (claimInstanceID).
const instanceClaimAttempt = "attempt"

// claimReleaseReadHook, when set (tests), runs in releaseInstanceID between the
// read of a claim and its delete.
var claimReleaseReadHook func()

// claimHeldBy reports whether cm is p's claim for attempt: owned by p and
// naming attempt.
func claimHeldBy(cm *corev1.ConfigMap, p *corev1.Pod, attempt string) bool {
	return cm.Data[instanceClaimAttempt] == attempt &&
		slices.ContainsFunc(cm.OwnerReferences, func(r metav1.OwnerReference) bool { return r.UID == p.UID })
}

// claimInstanceID makes attempt, restoring p, the holder of instance ID
// id in p's namespace: a ConfigMap of that name, owned by p, so it goes
// when p goes, naming attempt. Creating it is atomic. A claim is the
// attempt's, not the pod's: one an earlier attempt on p holds is taken
// over, so that attempt's undo (releaseInstanceID) leaves it; one this
// attempt holds is kept. One a pod gone or stopped holds is taken
// over too. A takeover is a compare-and-swap update: one that loses a
// race fails. Held by another live pod, it fails.
func (a *Agent) claimInstanceID(ctx context.Context, attempt string, p *corev1.Pod, id string) error {
	if a.kubeClient == nil {
		return fmt.Errorf("no Kubernetes client")
	}
	no := false
	name := instanceClaimPrefix + id
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{
		Name: name, Namespace: p.Namespace,
		Labels:          map[string]string{"app.kubernetes.io/managed-by": "nvsnap"},
		OwnerReferences: []metav1.OwnerReference{{APIVersion: "v1", Kind: "Pod", Name: p.Name, UID: p.UID, BlockOwnerDeletion: &no}},
	}, Data: map[string]string{"pod": p.Name, instanceClaimAttempt: attempt}}
	api := a.kubeClient.CoreV1().ConfigMaps(p.Namespace)
	_, err := api.Create(ctx, cm, metav1.CreateOptions{})
	if err == nil {
		return nil
	}
	if !apierrors.IsAlreadyExists(err) {
		return fmt.Errorf("claim instance %s: %w", id, err)
	}
	cur, err := api.Get(ctx, name, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("claim instance %s: %w", id, err)
	}
	if claimHeldBy(cur, p, attempt) {
		return nil // this attempt's already
	}
	from := "from a pod that is gone"
	if slices.ContainsFunc(cur.OwnerReferences, func(r metav1.OwnerReference) bool { return r.UID == p.UID }) {
		from = "from an earlier attempt on its pod"
	} else {
		live, err := a.ownerLive(ctx, p, p.Namespace, cur.OwnerReferences)
		if err != nil {
			return err
		}
		if live {
			return fmt.Errorf("instance %s of the capture is held by pod %s (another replica restored from the same capture)", id, cur.Data["pod"])
		}
	}
	cm.ResourceVersion = cur.ResourceVersion
	if _, err := api.Update(ctx, cm, metav1.UpdateOptions{}); err != nil {
		return fmt.Errorf("claim instance %s %s: %w", id, from, err)
	}
	return nil
}

// ownerLive reports whether a pod among refs, other than p, exists in ns
// with that UID and can still be serving.
func (a *Agent) ownerLive(ctx context.Context, p *corev1.Pod, ns string, refs []metav1.OwnerReference) (bool, error) {
	return a.ownerLiveExceptSource(ctx, p, ns, refs, "")
}

// Registration objects from the dumped source may outlive it. Neither
// a restore claim nor another pod's deletion timestamp proves it stopped.
func (a *Agent) ownerLiveExceptSource(ctx context.Context, p *corev1.Pod, ns string, refs []metav1.OwnerReference, source types.UID) (bool, error) {
	for _, r := range refs {
		if r.Kind != "Pod" || r.UID == p.UID {
			continue
		}
		if a.kubeClient == nil {
			return true, nil // cannot tell: held
		}
		o, err := a.kubeClient.CoreV1().Pods(ns).Get(ctx, r.Name, metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			continue
		}
		if err != nil {
			return false, fmt.Errorf("get pod %s/%s: %w", ns, r.Name, err)
		}
		if o.UID != r.UID || o.Status.Phase == corev1.PodSucceeded || o.Status.Phase == corev1.PodFailed {
			continue
		}
		if source != "" && o.UID == source && o.DeletionTimestamp != nil {
			continue
		}
		return true, nil
	}
	return false, nil
}

// deleteRegistrations removes the DynamoWorkerMetadata objects pod uid
// owns in ns: a placeholder that starts cold in place registers anew, and
// the restored registration (the capture's instance IDs at its address)
// must not route to it meanwhile.
func (a *Agent) deleteRegistrations(ctx context.Context, ns string, uid types.UID) error {
	return a.deleteRegistrationsOf(ctx, []*corev1.Pod{{ObjectMeta: metav1.ObjectMeta{Namespace: ns, UID: uid}}})
}

// deleteRegistrationsOf removes the DynamoWorkerMetadata objects pods own,
// with one list of each of their namespaces, those of earlier pods first.
//
// Bounded by registrationCleanupTimeout for all of them, apart from ctx's
// cancellation: a removal on the way to disposing of pods runs though the
// work that called it was cancelled, and does not hold the disposal for
// longer however many pods it is for.
func (a *Agent) deleteRegistrationsOf(ctx context.Context, pods []*corev1.Pod) error {
	return a.deleteOwnedRegistrations(ctx, pods, false)
}

// A claim sweep has to remove routes before deleting the rank. Its
// claim can change or the pod can start cold while the list is being
// fetched. Check the claim after the list and bind the deletion to
// the listed version so a new route is never withdrawn in its place.
func (a *Agent) deleteOwnedRegistrations(ctx context.Context, pods []*corev1.Pod, checkClaims bool) error {
	if a.dynClient == nil || len(pods) == 0 {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), registrationCleanupTimeout)
	defer cancel()
	var namespaces []string
	order := map[string]map[types.UID]int{} // namespace: owner UID: its place in pods
	for i, p := range pods {
		if order[p.Namespace] == nil {
			order[p.Namespace] = map[types.UID]int{}
			namespaces = append(namespaces, p.Namespace)
		}
		if _, ok := order[p.Namespace][p.UID]; !ok {
			order[p.Namespace][p.UID] = i
		}
	}
	var first error
	for _, ns := range namespaces {
		api := a.dynClient.Resource(dynamoWorkerMetadata).Namespace(ns)
		list, err := api.List(ctx, metav1.ListOptions{})
		if checkClaims && apierrors.IsNotFound(err) {
			// The registration API can disappear after the claim.
			// Confirm absence before proceeding without a route.
			list, err = api.List(ctx, metav1.ListOptions{})
			if apierrors.IsNotFound(err) {
				continue
			}
		}
		if err != nil {
			first = cmp.Or(first, err)
			continue
		}
		type owned struct {
			obj   *unstructured.Unstructured
			place int
		}
		var del []owned
		for i := range list.Items {
			for _, r := range list.Items[i].GetOwnerReferences() {
				if place, ok := order[ns][r.UID]; ok {
					del = append(del, owned{&list.Items[i], place})
					break
				}
			}
		}
		slices.SortStableFunc(del, func(x, y owned) int { return x.place - y.place })
		for _, o := range del {
			// Bound to the object listed: one of the same name a later
			// restore wrote is not removed (Conflict).
			oid := o.obj.GetUID()
			pre := &metav1.Preconditions{UID: &oid}
			if checkClaims {
				p := pods[o.place]
				live, err := a.kubeClient.CoreV1().Pods(ns).Get(ctx, p.Name, metav1.GetOptions{})
				if err != nil {
					return err
				}
				if live.UID != p.UID || coldStarted(live) || live.Annotations[restoreClaimAnnotation] != p.Annotations[restoreClaimAnnotation] {
					return fmt.Errorf("pod %s/%s no longer holds the restoring claim", ns, p.Name)
				}
				if rv := o.obj.GetResourceVersion(); rv != "" {
					pre.ResourceVersion = &rv
				}
			}
			err := api.Delete(ctx, o.obj.GetName(), metav1.DeleteOptions{Preconditions: pre})
			if err != nil && !apierrors.IsNotFound(err) && (checkClaims || !apierrors.IsConflict(err)) {
				first = cmp.Or(first, err)
				if ctx.Err() != nil {
					return first
				}
			}
		}
	}
	return first
}

// unregisterRestored removes, best effort, the registration of a restored
// pod whose engine died, ahead of the pod's deletion: a frontend may take
// its container as ready with no engine in it, and the objects outlive
// their pod until the garbage collector removes them.
func (a *Agent) unregisterRestored(ctx context.Context, pod *corev1.Pod) {
	a.unregisterRestoredPods(ctx, []*corev1.Pod{pod})
}

// unregisterRestoredPods is unregisterRestored for several pods, with one
// cleanup (deleteRegistrationsOf): the registrations of earlier pods go
// first.
func (a *Agent) unregisterRestoredPods(ctx context.Context, pods []*corev1.Pod) {
	var ranks []*corev1.Pod
	for _, p := range pods {
		if kubeDiscoveryRank(p) {
			ranks = append(ranks, p)
		}
	}
	if err := a.deleteRegistrationsOf(ctx, ranks); err != nil {
		names := make([]string, len(ranks))
		for i, p := range ranks {
			names[i] = p.Namespace + "/" + p.Name
		}
		a.log.WithError(err).WithField("pods", names).Warn("CRIU restore: cannot remove the registrations of restored pods whose engine died; they go with the pods")
	}
}

// instanceIDs returns the values of every "instance_id" key in spec.
func instanceIDs(spec json.RawMessage) []string {
	d := json.NewDecoder(bytes.NewReader(spec))
	d.UseNumber()
	var v any
	if d.Decode(&v) != nil {
		return nil
	}
	var out []string
	var walk func(any)
	walk = func(v any) {
		switch t := v.(type) {
		case map[string]any:
			for k, e := range t {
				if k == "instance_id" {
					out = append(out, fmt.Sprint(e))
					continue
				}
				walk(e)
			}
		case []any:
			for _, e := range t {
				walk(e)
			}
		}
	}
	walk(v)
	return out
}

// coldInPlaceAllowed reports whether a placeholder refused for its node may
// start cold in place. One that registers through Kubernetes registers anew
// as it starts, and the restored registration must not route to it
// meanwhile: it is removed first, and when it cannot be, the pod is deleted
// instead (the registration is the pod's, so it goes with it).
func (a *Agent) coldInPlaceAllowed(ctx context.Context, ns string, uid types.UID, kube bool, log *logrus.Entry) bool {
	if !kube {
		return true
	}
	if err := a.deleteRegistrations(ctx, ns, uid); err != nil {
		log.WithError(err).Warn("CRIU auto-restore: cannot remove the restored registration; deleting the pod instead of starting it cold in place")
		return false
	}
	return true
}

// sameMember reports whether a and b are one captured pod: the same
// addresses and names.
func sameMember(a, b podIdentity) bool {
	set := func(ips []string) []string { return slices.Compact(slices.Sorted(slices.Values(ips))) }
	return slices.Equal(set(a.IPs), set(b.IPs)) && a.Name == b.Name && a.Hostname == b.Hostname && a.Subdomain == b.Subdomain && a.Namespace == b.Namespace
}
