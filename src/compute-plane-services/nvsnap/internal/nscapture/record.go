// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"slices"
	"sort"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
)

// SchemaVersion is the record schema namespace capture writes and reads.
// It reads no record without it (a v1 group record), and a v1 agent
// refuses a record that carries one it does not know.
const (
	SchemaVersion    = "2"
	SchemaVersionKey = "schemaVersion"
)

// Record states, the same strings the v1 group records use, so the
// agent's verification, retirement and history code reads them alike.
const (
	StateCapturing     = "capturing"
	StateVerifying     = "verifying"
	StateComplete      = "complete"
	StateFailed        = "failed"
	StateRestoreFailed = "restore-failed"
)

// RecordKeyPrefix starts every v2 record key: a v1 key (a hex hash) never
// does.
const RecordKeyPrefix = "ns2-"

// RecordKey is the record of a function version's namespace, under one
// driver major (0: none known). One function version deploys one pod set,
// so a namespace's scope names its capture; a namespace whose pods do not
// match its slots restores cold.
func RecordKey(scope string, driver int) string {
	sum := sha256.Sum256([]byte(scope + "\x00" + strconv.Itoa(driver)))
	return RecordKeyPrefix + hex.EncodeToString(sum[:8])
}

// Record is a namespace capture as its record ConfigMap holds it.
type Record struct {
	Key   string
	State string
	Scope string
	// Slots, Checkpoints, Nodes, Containers, GPU and Bundles are by
	// member, in slot order (Plan.Members).
	Slots       []Slot
	Checkpoints []string
	Nodes       []string
	Containers  []string
	GPU         []bool
	Bundles     []string
	// Controllers is each controller's member count, which its /scale
	// must match at restore.
	Controllers map[string]int
	// Edge is "held" when the edge Services were found, else
	// "edge-unknown".
	Edge string
	// HoldMode is how the capture kept invocations away: HoldModeWorker
	// (every worker held) or HoldModeEdge (the edge hold fallback).
	HoldMode string
	// SourceNamespace is set while the record is being verified: only the
	// captured namespace restores from it then.
	SourceNamespace string
	// ServiceAddrs are the capture's single-backend Service addresses
	// (old cluster IP = old pod IP), kept so connections through them
	// restore to the member's new pod (criu_companion.go serviceAliases).
	ServiceAddrs string
	// Services are the captured namespace's Services, each as
	// "name=IP[/IP]" (every cluster address, a dual-stack Service's both)
	// "name=None" (headless) or "name=ExternalName", sorted
	// (RecordedServices), and
	// ServicesRecorded that the capture recorded them (none is "none").
	// A restore into another namespace points each one's names and
	// address at the same-named Service there: a process that built
	// <service>.<namespace>.svc from its namespace (the service-account
	// namespace file every pod mounts, say) reaches the new namespace's,
	// never the captured instance's. A record without them restores only
	// into its own namespace (Restorable).
	Services         []string
	ServicesRecorded bool
	GPUShare         bool
	// Namespace is the namespace captured. A record without one was
	// written under an older rule and restores nowhere (Restorable); its
	// configuration is captured again (RecordedUnderOlderRule).
	Namespace string
	// DependsOn is, by member, how its restored container depends on
	// Namespace (NamespaceDependence's Why), "" when it does not.
	DependsOn []string
	// Registrations is, by member, the Kubernetes discovery registration
	// a restore writes again for its placeholder (the agent's
	// kube_discovery.go), for a GPU member whose restored container reads
	// its namespace from the downward API: what it registered in at
	// startup. "" for every other member.
	Registrations []string
	// ColdElsewhere are the controllers whose members depend on Namespace
	// and start cold in a restore into another namespace (For), as left-out
	// members do: none holds GPU state and no other member held a
	// connection to one. Pod is the first such member, Why its dependence.
	ColdElsewhere []LeftOutMember
	// BoundNamespace is set when a member depends on its namespace in a
	// way a restore elsewhere cannot follow (a GPU member that names it,
	// or reads it with no registration rewrite to cover it; a member that
	// would start cold elsewhere but holds GPU state or is connected to):
	// only that namespace restores from the capture. BoundBy says which
	// member and why ("<pod>/<container>: <ENV>...").
	BoundNamespace string
	BoundBy        string
	// Identity is, by member, the admission-identity annotations its pod
	// carried at capture (Config.IdentityAnnotations): what its
	// placeholder must carry (IdentityDrift).
	Identity []map[string]string
	// LeftOut are the members the capture left out (Config.LeaveOut):
	// not captured; a pod of their controllers starts fresh at restore.
	LeftOut []LeftOutMember
	// GroupSize is the number of members the capture dumped, when For
	// left some of them out of a restore into another namespace (0: the
	// record's slots are all of them). Not stored.
	GroupSize int
	// GroupRanks is, with GroupSize, how many of the members the capture
	// dumped hold GPU state: the restore of part of the group checks that
	// it restores every one of them. Not stored.
	GroupRanks int
	// HeldForRule is set, with no usable record (ok false), when
	// admission holds the namespace because its record is due its rule
	// recapture (RuleRecaptureDue): the RecordRule the held pods are
	// stamped with (HeldForRuleAnnotation). Not stored.
	HeldForRule string
	// Refused is set, with ok true, when the record is a structural
	// refusal that still holds for this agent (its sticky key matches):
	// why. Admission neither holds the namespace for a capture nor
	// restores into it; its pods start cold (Restorable). Not stored.
	Refused string
}

// LeftOutMember is a member a capture left out: its pod, its controller
// (Slot.ControllerKey) and why.
type LeftOutMember struct {
	Pod, Controller, Why string
}

// Encode writes the record's fields into d, a record ConfigMap's data.
func (r Record) Encode(d map[string]string) {
	d[SchemaVersionKey] = SchemaVersion
	d["state"] = r.State
	d["scope"] = r.Scope
	d["size"] = strconv.Itoa(len(r.Slots))
	for i, s := range r.Slots {
		d["slot."+strconv.Itoa(i)] = s.String()
		put(d, "checkpoint."+strconv.Itoa(i), at(r.Checkpoints, i))
		put(d, "node."+strconv.Itoa(i), at(r.Nodes, i))
		put(d, "container."+strconv.Itoa(i), at(r.Containers, i))
		put(d, "bundle."+strconv.Itoa(i), at(r.Bundles, i))
		if i < len(r.Identity) && len(r.Identity[i]) > 0 {
			b, _ := json.Marshal(r.Identity[i])
			d["identity."+strconv.Itoa(i)] = string(b)
		}
		if i < len(r.GPU) && !r.GPU[i] {
			d["companion."+strconv.Itoa(i)] = "true"
		}
		put(d, "dependsOn."+strconv.Itoa(i), at(r.DependsOn, i))
		put(d, RegistrationsKey+strconv.Itoa(i), at(r.Registrations, i))
	}
	ctrl := make([]string, 0, len(r.Controllers))
	for k, n := range r.Controllers {
		ctrl = append(ctrl, k+"="+strconv.Itoa(n))
	}
	sort.Strings(ctrl)
	put(d, "controllers", strings.Join(ctrl, ","))
	put(d, "edge", r.Edge)
	put(d, "holdMode", r.HoldMode)
	put(d, "sourceNamespace", r.SourceNamespace)
	put(d, "serviceAddrs", r.ServiceAddrs)
	if r.ServicesRecorded {
		d[ServicesKey] = "none"
		if len(r.Services) > 0 {
			d[ServicesKey] = strings.Join(r.Services, ",")
		}
	}
	put(d, "namespace", r.Namespace)
	put(d, "boundNamespace", r.BoundNamespace)
	put(d, "boundBy", r.BoundBy)
	if r.GPUShare {
		d["gpushare"] = "true"
	}
	for i, l := range r.LeftOut {
		n := strconv.Itoa(i)
		d["leftOut."+n+".pod"], d["leftOut."+n+".controller"], d["leftOut."+n+".why"] = l.Pod, l.Controller, l.Why
	}
	for i, l := range r.ColdElsewhere {
		n := strconv.Itoa(i)
		d["coldElsewhere."+n+".pod"], d["coldElsewhere."+n+".controller"], d["coldElsewhere."+n+".why"] = l.Pod, l.Controller, l.Why
	}
}

// RegistrationsKey starts the record data key of a member's Kubernetes
// discovery registration (Record.Registrations), followed by its slot:
// the key a v1 group record keeps a rank's under (the agent's
// kubeRegistrationKey), so the agent's registration writer reads either.
const RegistrationsKey = "kubeRegistrations."

// RecordedUnderOlderRule reports v2 record data d of a complete capture
// written under an older rule, whose configuration is captured again while
// it has attempts left: before captures recorded their members' namespace
// dependence (no "namespace"; it restores nowhere, Restorable), before
// they recorded every Service of their namespace, headless, dual-stack
// and ExternalName ones included (no ServicesKey; it restores only into
// its own namespace), or with a
// slot fingerprint of an older rule (FingerprintRule), which no pod
// admitted now matches.
func RecordedUnderOlderRule(d map[string]string) bool {
	if d[SchemaVersionKey] != SchemaVersion || d["state"] != StateComplete {
		return false
	}
	return d["namespace"] == "" || d[ServicesKey] == "" || OlderRuleSlots(d)
}

// ServicesKey is the record data key of Record.Services. Records of the
// earlier rules lack it: cluster-address Services only (under "services"),
// with their headless and dual-stack Services unknown, or every Service
// but an ExternalName one (under "serviceRoutes"), whose name a process
// holds would still resolve through the captured namespace. Change it with
// what the capture records of a namespace's Services.
const ServicesKey = "namespaceServices"

// RecordRule names the rules that can make a complete record one of an
// older rule (RecordedUnderOlderRule): the members' namespace dependence
// ("namespace"), the namespace's Services (ServicesKey) and the slot
// fingerprint rule. Change it with any of them.
const RecordRule = "namespace+" + ServicesKey + "+" + FingerprintRule

// RuleRecaptureKey records, on a record a capture claimed because it was of
// an older rule, the RecordRule that capture was for: one recapture per
// rule (RuleRecaptureDue).
const RuleRecaptureKey = "ruleRecapture"

// RuleRecaptureRefusalsKey records, as "<RecordRule>=<ns>,<ns>...", the
// namespaces admission held for a due rule recapture that were refused
// before the claim (SpendRuleRecapture): each counted once, at most
// MaxRuleRecaptureRefusals of them.
const RuleRecaptureRefusalsKey = "ruleRecaptureRefusals"

// RuleRecaptureRefusedKey is the namespace and why the rule recapture was
// last refused, of those counted.
const RuleRecaptureRefusedKey = "ruleRecaptureRefused"

// MaxRuleRecaptureRefusals bounds the held namespaces whose transient
// refusals spend a rule recapture: each was a scale-up made to wait at
// admission that captured nothing.
const MaxRuleRecaptureRefusals = 3

// ruleRecaptureUncounted are the transient refusals that never count
// toward spending a rule recapture: agents-unsettled is an agent rollout
// or restart, already bounded per namespace by Config.TransientWait, and
// says nothing of the capture; record-busy is another capture holding the
// record, which is the recapture itself (its claim ends the recapture's
// being due) or ends.
var ruleRecaptureUncounted = map[string]bool{ReasonAgentsUnsettled: true, ReasonRecordBusy: true}

// SpendRuleRecapture records on v2 record data d, due its rule recapture
// (RuleRecaptureDue), refusal r before the claim of namespace a. Only a
// namespace admission held for this recapture counts: a live pod stamped
// HeldForRuleAnnotation with the current RecordRule (a.HeldForRule),
// which admission writes only with a hold it makes because the record
// is due its rule recapture. A namespace serving without a hold, held for
// the capture the record is of (no record then, so no stamp), held for
// any other reason, or stamped for an older rule never counts, whatever
// it is refused for and however often. Of the counted, a structural
// refusal spends the recapture at once (the next attempt would be refused
// the same way); a transient one counts its namespace once, however often
// it is refused (member restarts, an agent restart forgetting a
// decision), and the MaxRuleRecaptureRefusals-th namespace spends it;
// ruleRecaptureUncounted never count. Spent, the record is served to
// admission (and restores nowhere, saying so), and no namespace is held
// for it again under this rule. It reports whether d changed.
func SpendRuleRecapture(d map[string]string, a NamespaceAdmission, r *Refusal) bool {
	if !RuleRecaptureDue(d) || a.HeldForRule != RecordRule || ruleRecaptureUncounted[r.Reason] {
		return false
	}
	var held []string
	if rule, v, ok := strings.Cut(d[RuleRecaptureRefusalsKey], "="); ok && rule == RecordRule && v != "" {
		held = strings.Split(v, ",")
	}
	if !slices.Contains(held, a.Namespace) {
		held = append(held, a.Namespace)
	}
	changed := false
	set := func(k, v string) {
		if d[k] != v {
			d[k], changed = v, true
		}
	}
	set(RuleRecaptureRefusalsKey, RecordRule+"="+strings.Join(held, ","))
	set(RuleRecaptureRefusedKey, truncate(a.Namespace+": "+r.Error(), 2048))
	if r.Class() == Structural || len(held) >= MaxRuleRecaptureRefusals {
		set(RuleRecaptureKey, RecordRule)
	}
	return changed
}

// RuleRecaptureDue reports v2 record data d of an older rule
// (RecordedUnderOlderRule) not yet captured again for the current rule
// (RuleRecaptureKey). A rule change says nothing bad about the capture, so
// its recapture does not depend on the capture's attempts; once per rule,
// and rules change only with builds, so it cannot loop.
func RuleRecaptureDue(d map[string]string) bool {
	return RecordedUnderOlderRule(d) && d[RuleRecaptureKey] != RecordRule
}

// OlderRuleSlots reports v2 record data d with a slot whose fingerprint is
// of an older rule (FingerprintRule): no pod admitted now matches it, so
// nothing restores into that slot, whatever the record's state.
func OlderRuleSlots(d map[string]string) bool {
	if d[SchemaVersionKey] != SchemaVersion {
		return false
	}
	n, _ := strconv.Atoi(d["size"])
	for i := range n {
		if s, err := ParseSlot(d["slot."+strconv.Itoa(i)]); err == nil && !CurrentFingerprint(s.Fingerprint) {
			return true
		}
	}
	return false
}

// HasOlderRuleSlot reports a record with a slot fingerprint of an older
// rule (OlderRuleSlots).
func (r Record) HasOlderRuleSlot() bool {
	for _, s := range r.Slots {
		if !CurrentFingerprint(s.Fingerprint) {
			return true
		}
	}
	return false
}

// LeftOutController reports whether controller (Slot.ControllerKey) is
// one the capture left out (LeftOut), and why.
func (r Record) LeftOutController(controller string) (why string, ok bool) {
	for _, l := range r.LeftOut {
		if l.Controller == controller {
			return l.Why, true
		}
	}
	return "", false
}

func put(d map[string]string, k, v string) {
	if v != "" {
		d[k] = v
	}
}

func at(s []string, i int) string {
	if i < len(s) {
		return s[i]
	}
	return ""
}

// DecodeRecord reads a v2 record. ok is false for any other record (a v1
// group record, or one of a schema this agent does not know).
func DecodeRecord(key string, d map[string]string) (Record, bool, error) {
	if d[SchemaVersionKey] != SchemaVersion {
		return Record{}, false, nil
	}
	n, err := strconv.Atoi(d["size"])
	if err != nil || n < 1 {
		return Record{}, true, fmt.Errorf("record %s: size %q", key, d["size"])
	}
	r := Record{Key: key, State: d["state"], Scope: d["scope"],
		Edge: d["edge"], SourceNamespace: d["sourceNamespace"], ServiceAddrs: d["serviceAddrs"], GPUShare: d["gpushare"] == "true",
		Namespace: d["namespace"], BoundNamespace: d["boundNamespace"], BoundBy: d["boundBy"], HoldMode: d["holdMode"],
		Controllers: map[string]int{}}
	if v := d[ServicesKey]; v != "" {
		r.ServicesRecorded = true
		if v != "none" {
			r.Services = strings.Split(v, ",")
		}
	}
	for i := 0; i < n; i++ {
		s, err := ParseSlot(d["slot."+strconv.Itoa(i)])
		if err != nil {
			return Record{}, true, fmt.Errorf("record %s: %w", key, err)
		}
		r.Slots = append(r.Slots, s)
		r.Checkpoints = append(r.Checkpoints, d["checkpoint."+strconv.Itoa(i)])
		r.Nodes = append(r.Nodes, d["node."+strconv.Itoa(i)])
		r.Containers = append(r.Containers, d["container."+strconv.Itoa(i)])
		r.Bundles = append(r.Bundles, d["bundle."+strconv.Itoa(i)])
		r.GPU = append(r.GPU, d["companion."+strconv.Itoa(i)] != "true")
		r.DependsOn = append(r.DependsOn, d["dependsOn."+strconv.Itoa(i)])
		r.Registrations = append(r.Registrations, d[RegistrationsKey+strconv.Itoa(i)])
		var id map[string]string
		if v := d["identity."+strconv.Itoa(i)]; v != "" {
			if err := json.Unmarshal([]byte(v), &id); err != nil {
				return Record{}, true, fmt.Errorf("record %s: identity.%d: %w", key, i, err)
			}
		}
		r.Identity = append(r.Identity, id)
	}
	for i := 0; ; i++ {
		n := strconv.Itoa(i)
		k := d["leftOut."+n+".controller"]
		if k == "" {
			break
		}
		r.LeftOut = append(r.LeftOut, LeftOutMember{Pod: d["leftOut."+n+".pod"], Controller: k, Why: d["leftOut."+n+".why"]})
	}
	for i := 0; ; i++ {
		n := strconv.Itoa(i)
		k := d["coldElsewhere."+n+".controller"]
		if k == "" {
			break
		}
		r.ColdElsewhere = append(r.ColdElsewhere, LeftOutMember{Pod: d["coldElsewhere."+n+".pod"], Controller: k, Why: d["coldElsewhere."+n+".why"]})
	}
	for _, f := range SplitList(d["controllers"]) {
		k, v, ok := strings.Cut(f, "=")
		c, err := strconv.Atoi(v)
		if !ok || err != nil {
			return Record{}, true, fmt.Errorf("record %s: controllers %q", key, d["controllers"])
		}
		r.Controllers[k] = c
	}
	return r, true, nil
}

// Restorable reports whether a pod of namespace ns may restore from r:
// the capture is complete, or being verified by its own namespace, and
// every member has a checkpoint.
func (r Record) Restorable(ns string) (bool, string) {
	switch {
	case r.Refused != "":
		return false, "the configuration is refused for capture: " + r.Refused
	case r.State == StateComplete && r.Namespace == "":
		return false, "the capture was recorded under an older rule, without its members' namespace dependence; its configuration is captured again"
	case r.BoundNamespace != "" && r.BoundNamespace != ns:
		by := ""
		if r.BoundBy != "" {
			by = " (" + r.BoundBy + ")"
		}
		return false, "the capture depends on its namespace " + r.BoundNamespace + by + " in a way a restore elsewhere cannot follow; it restores only there"
	case r.State == StateComplete && ns != r.Namespace && !r.ServicesRecorded:
		return false, "the capture did not record the Services of its namespace " + r.Namespace + ", whose names and addresses a restore elsewhere points at the new namespace's: restored there, a name of them its processes hold would reach the captured instance; it restores only into " + r.Namespace + ", and its configuration is captured again"
	case r.State == StateComplete:
	case r.State == StateVerifying && r.SourceNamespace == ns:
	case r.State == StateVerifying:
		return false, "the capture is being verified by its own namespace"
	default:
		return false, "the capture is " + r.State
	}
	for i, id := range r.Checkpoints {
		if id == "" {
			return false, fmt.Sprintf("member %d has no checkpoint", i)
		}
	}
	return true, ""
}

// For returns r as a restore into namespace ns uses it, or why it does
// not restore there (Restorable). Into the captured namespace, or into
// any when no member depends on it, that is r. Into another, the members
// of r's ColdElsewhere controllers are left out (Record.LeftOut): their
// pods start cold, as a left-out member's do, and the rest restore into
// slots renumbered in order. Admission, the restore driver and the
// restore's checks all read the record through For, so they agree on the
// slots.
func (r Record) For(ns string) (Record, bool, string) {
	if ok, why := r.Restorable(ns); !ok {
		return Record{}, false, why
	}
	if ns == r.Namespace || len(r.ColdElsewhere) == 0 {
		return r, true, ""
	}
	cold := map[string]bool{}
	for _, l := range r.ColdElsewhere {
		cold[l.Controller] = true
	}
	v := r
	v.GroupSize, v.GroupRanks = len(r.Slots), 0
	for i := range r.Slots {
		if i < len(r.GPU) && r.GPU[i] {
			v.GroupRanks++
		}
	}
	v.Slots, v.Checkpoints, v.Nodes, v.Containers, v.GPU, v.Bundles = nil, nil, nil, nil, nil, nil
	v.Identity, v.DependsOn, v.Registrations, v.ColdElsewhere = nil, nil, nil, nil
	v.LeftOut = append([]LeftOutMember(nil), r.LeftOut...)
	v.Controllers = map[string]int{}
	for k, n := range r.Controllers {
		if !cold[k] {
			v.Controllers[k] = n
		}
	}
	for i, s := range r.Slots {
		if cold[s.ControllerKey()] {
			continue
		}
		v.Slots = append(v.Slots, s)
		v.Checkpoints = append(v.Checkpoints, at(r.Checkpoints, i))
		v.Nodes = append(v.Nodes, at(r.Nodes, i))
		v.Containers = append(v.Containers, at(r.Containers, i))
		v.Bundles = append(v.Bundles, at(r.Bundles, i))
		v.GPU = append(v.GPU, i < len(r.GPU) && r.GPU[i])
		var id map[string]string
		if i < len(r.Identity) {
			id = r.Identity[i]
		}
		v.Identity = append(v.Identity, id)
		v.DependsOn = append(v.DependsOn, at(r.DependsOn, i))
		v.Registrations = append(v.Registrations, at(r.Registrations, i))
	}
	for _, l := range r.ColdElsewhere {
		v.LeftOut = append(v.LeftOut, LeftOutMember{Pod: l.Pod, Controller: l.Controller,
			Why: "it depends on its namespace " + r.Namespace + " (" + l.Why + ") and starts cold outside it"})
	}
	if len(v.Slots) == 0 {
		return Record{}, false, "every member of the capture depends on its namespace " + r.Namespace + " and starts cold outside it"
	}
	return v, true, ""
}

// IdentityDrift says why placeholders (by slot, Placeholders) do not carry
// their members' admission identity as the capture recorded it, "" when
// they do. A placeholder that lacks a recorded annotation is drift in any
// namespace: a container that starts cold in it would not read what the
// captured one read (a sidecar that sets its registration namespace from
// one, say), and the restored member would register apart from its
// instance. In the verify restore (ns is the record's source namespace),
// a different value of an annotation in byValue (Config.IdentityValues) is
// drift too: the same controller recreates the same pod there. Elsewhere a
// value may differ with the namespace.
func IdentityDrift(rec Record, ns string, byValue []string, placeholders []*corev1.Pod) string {
	verify := rec.State == StateVerifying && rec.SourceNamespace == ns
	compared := map[string]bool{}
	for _, k := range byValue {
		compared[k] = true
	}
	for i, p := range placeholders {
		if i >= len(rec.Identity) || p == nil {
			continue
		}
		keys := make([]string, 0, len(rec.Identity[i]))
		for k := range rec.Identity[i] {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			want := rec.Identity[i][k]
			got, ok := p.Annotations[k]
			switch {
			case !ok:
				return fmt.Sprintf("placeholder %s of slot %d lacks %s, which its captured member carried (%q): it would not start as the captured member did", p.Name, i, k, want)
			case verify && compared[k] && got != want:
				return fmt.Sprintf("placeholder %s of slot %d has %s=%q, its captured member had %q", p.Name, i, k, got, want)
			}
		}
	}
	return ""
}

// RecordedServices lists every Service of svcs, sorted (Record.Services):
// one with cluster addresses as "name=IP[/IP]", every address of it (a
// dual-stack Service's IPv4 and IPv6), a headless one as "name=None". A
// headless Service's own name resolves to its endpoints, which a restore
// elsewhere points at the same-named Service's in the new namespace. An
// ExternalName Service is "name=ExternalName": its name resolves only
// through its namespace's DNS record, which a restore elsewhere cannot
// point at another name, so it restores only into its own namespace.
func RecordedServices(svcs []corev1.Service) []string {
	var out []string
	for _, s := range svcs {
		if strings.ContainsAny(s.Name, ",=/") {
			continue
		}
		if s.Spec.Type == corev1.ServiceTypeExternalName {
			out = append(out, s.Name+"="+ExternalNameService)
			continue
		}
		if s.Spec.ClusterIP == corev1.ClusterIPNone {
			out = append(out, s.Name+"="+corev1.ClusterIPNone)
			continue
		}
		var ips []string
		for _, ip := range ServiceClusterIPs(s) {
			ips = append(ips, ip)
		}
		if len(ips) > 0 {
			out = append(out, s.Name+"="+strings.Join(ips, "/"))
		}
	}
	sort.Strings(out)
	return out
}

// ExternalNameService marks an ExternalName Service in Record.Services.
const ExternalNameService = "ExternalName"

// ServiceClusterIPs are s's cluster addresses: every one of
// Spec.ClusterIPs (a dual-stack Service has two), else Spec.ClusterIP.
func ServiceClusterIPs(s corev1.Service) []string {
	all := s.Spec.ClusterIPs
	if len(all) == 0 && s.Spec.ClusterIP != "" {
		all = []string{s.Spec.ClusterIP}
	}
	var out []string
	for _, ip := range all {
		if ip != corev1.ClusterIPNone && net.ParseIP(ip) != nil {
			out = append(out, ip)
		}
	}
	return out
}
