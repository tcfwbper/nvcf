// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
)

// FingerprintAnnotation stamps a member with the fingerprint of its spec
// as it was submitted, before any admission patch: the capture reads the
// stamp, since the running pod's spec carries the webhook's patches.
const FingerprintAnnotation = "nvsnap.io/ns-fingerprint"

// Slot is where a member restores into: its direct controller, the
// fingerprint of its spec, and its index among that controller's pods.
// Two deploys of one function version give every member the same slot.
type Slot struct {
	// Group and Kind are the direct controller's API group ("" for the
	// core group) and kind; Name is its name with what changes between
	// deploys of one configuration taken out (StableName).
	Group, Kind, Name string
	// Fingerprint is of the pod spec as submitted (Fingerprint).
	Fingerprint string
	// Index is the pod's index among its controller's pods, from the
	// controller's own labels; empty for a pod with none, which is one of
	// an interchangeable pool of its controller and fingerprint.
	Index string
}

// ControllerKey names the slot's controller: "<group>/<Kind>/<name>".
func (s Slot) ControllerKey() string { return s.Group + "/" + s.Kind + "/" + s.Name }

// Pool reports a slot without an index.
func (s Slot) Pool() bool { return s.Index == "" }

func (s Slot) String() string {
	return s.ControllerKey() + "/" + s.Fingerprint + "/" + s.Index
}

// ParseSlot reads a slot written by String.
func ParseSlot(v string) (Slot, error) {
	f := strings.Split(v, "/")
	if len(f) != 5 || f[1] == "" || f[2] == "" || f[3] == "" {
		return Slot{}, fmt.Errorf("slot %q: want <group>/<Kind>/<name>/<fingerprint>/<index>", v)
	}
	return Slot{Group: f[0], Kind: f[1], Name: f[2], Fingerprint: f[3], Index: f[4]}, nil
}

// Matches reports whether a pod of slot p may restore slot s: the same
// controller and fingerprint, and the same index, or both of a pool.
func (s Slot) Matches(p Slot) bool {
	return s.ControllerKey() == p.ControllerKey() && s.Fingerprint == p.Fingerprint && s.Index == p.Index
}

// Less orders slots: by controller, fingerprint, then index, numbers by
// value.
func Less(a, b Slot) bool {
	if a.ControllerKey() != b.ControllerKey() {
		return a.ControllerKey() < b.ControllerKey()
	}
	if a.Fingerprint != b.Fingerprint {
		return a.Fingerprint < b.Fingerprint
	}
	ai, aerr := strconv.Atoi(a.Index)
	bi, berr := strconv.Atoi(b.Index)
	if aerr == nil && berr == nil {
		return ai < bi
	}
	return a.Index < b.Index
}

var (
	// ErrNoController is a member no controller owns: deleted for its
	// restore, nothing would recreate it (refused, structural).
	ErrNoController = errors.New("the pod has no controller")
	// ErrNoFingerprint is a member admitted without the fingerprint
	// stamp (before namespace capture was on): its spec as submitted is
	// not known.
	ErrNoFingerprint = errors.New("the pod was admitted without its spec fingerprint")
)

// SlotOf is the slot of a running member, from its fingerprint stamp. A
// stamp of an older rule (FingerprintRule) is no fingerprint: a restore
// admitted under this rule would never match it.
func (c Config) SlotOf(p *corev1.Pod) (Slot, error) {
	fp := p.Annotations[FingerprintAnnotation]
	if fp == "" {
		return Slot{}, ErrNoFingerprint
	}
	if !CurrentFingerprint(fp) {
		return Slot{}, fmt.Errorf("%w under rule %s (its stamp %s is of an older rule)", ErrNoFingerprint, FingerprintRule, fp)
	}
	return c.slotWith(p, fp)
}

// SlotOfSubmitted is the slot of a pod being admitted, its spec as
// submitted, in its namespace.
func (c Config) SlotOfSubmitted(p *corev1.Pod) (Slot, error) {
	return c.slotWith(p, Fingerprint(&p.Spec, p.Namespace))
}

func (c Config) slotWith(p *corev1.Pod, fp string) (Slot, error) {
	ref := metav1.GetControllerOf(p)
	if ref == nil || ref.Kind == "" || ref.Name == "" {
		return Slot{}, ErrNoController
	}
	gv, err := schema.ParseGroupVersion(ref.APIVersion)
	if err != nil {
		return Slot{}, fmt.Errorf("controller %s/%s: %w", ref.Kind, ref.Name, err)
	}
	return Slot{
		Group:       gv.Group,
		Kind:        ref.Kind,
		Name:        StableName(ref.Name, p),
		Fingerprint: fp,
		Index:       c.Index(p),
	}, nil
}

// hashLabels are the labels a controller sets to the hash of the template
// it made the pod from, which its own name may end in (a Deployment's
// ReplicaSet: <deployment>-<pod-template-hash>).
var hashLabels = []string{"pod-template-hash", "controller-revision-hash"}

// StableName is a controller's name with what changes between deploys of
// one configuration taken out: a trailing segment that is the pod's
// template hash, and the pod's namespace where the name embeds it.
func StableName(name string, p *corev1.Pod) string {
	for _, l := range hashLabels {
		if h := p.Labels[l]; h != "" && strings.HasSuffix(name, "-"+h) {
			name = strings.TrimSuffix(name, "-"+h)
		}
	}
	return stripNamespace(name, p.Namespace)
}

// nsToken stands for the namespace in a stable name.
const nsToken = "{ns}"

// stripNamespace replaces ns where it is a whole dash-separated run of
// name's segments.
func stripNamespace(name, ns string) string {
	if ns == "" || !strings.Contains(name, ns) {
		return name
	}
	segs := strings.Split(name, "-")
	nsSegs := strings.Split(ns, "-")
	var out []string
	for i := 0; i < len(segs); {
		if i+len(nsSegs) <= len(segs) && equal(segs[i:i+len(nsSegs)], nsSegs) {
			out = append(out, nsToken)
			i += len(nsSegs)
			continue
		}
		out = append(out, segs[i])
		i++
	}
	return strings.Join(out, "-")
}

func equal(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// Index is a pod's index from the first configured label it carries: the
// value, or the number a value like "<name>-<n>" ends in. Empty for none.
func (c Config) Index(p *corev1.Pod) string {
	for _, k := range c.IndexLabelKeys {
		v := p.Labels[k]
		if v == "" {
			continue
		}
		if _, err := strconv.Atoi(v); err == nil {
			return v
		}
		if i := strings.LastIndex(v, "-"); i >= 0 {
			if _, err := strconv.Atoi(v[i+1:]); err == nil {
				return v[i+1:]
			}
		}
		return v
	}
	return ""
}

// containerFP is what the fingerprint keeps of a container: what makes its
// process, not where it runs.
type containerFP struct {
	Name     string            `json:"n"`
	Image    string            `json:"i"`
	Command  []string          `json:"c,omitempty"`
	Args     []string          `json:"a,omitempty"`
	Env      []string          `json:"e,omitempty"`
	Limits   map[string]string `json:"l,omitempty"`
	Requests map[string]string `json:"r,omitempty"`
	Init     bool              `json:"init,omitempty"`
}

// FingerprintRule names the rule Fingerprint hashes under. Every
// fingerprint starts with it ("<rule>-<hash>"), so a stamp or a record of
// an older rule, whose fingerprints no pod admitted now matches, is told
// apart (SlotOf, RecordedUnderOlderRule). Change it with the rule.
const FingerprintRule = "n1"

// CurrentFingerprint reports a fingerprint of the current rule.
func CurrentFingerprint(fp string) bool { return strings.HasPrefix(fp, FingerprintRule+"-") }

// NamespaceToken stands for a pod's namespace where a value names it.
const NamespaceToken = "$(namespace)"

// NamespacePattern matches namespace ns as a whole token of a value: not
// preceded or followed by a lowercase letter or digit (<ns>-<name>,
// <name>.<ns>.svc). Submatches 1 and 3 are the characters around it.
func NamespacePattern(ns string) *regexp.Regexp {
	return regexp.MustCompile(`(^|[^a-z0-9])` + regexp.QuoteMeta(ns) + `([^a-z0-9]|$)`)
}

// NormalizeNamespace is s with each whole-token occurrence of ns
// (NamespacePattern) replaced by NamespaceToken; s when ns is "".
func NormalizeNamespace(s, ns string) string {
	if ns == "" || !strings.Contains(s, ns) {
		return s
	}
	// One scan of s, each boundary checked in s itself (the
	// NamespacePattern rule), so two occurrences that share a separator
	// are both replaced and the inserted token is never scanned again: a
	// namespace named after the token's word terminates.
	word := func(i int) bool {
		return i >= 0 && i < len(s) && (s[i] >= 'a' && s[i] <= 'z' || s[i] >= '0' && s[i] <= '9')
	}
	var b strings.Builder
	last := 0
	for i := 0; i+len(ns) <= len(s); {
		j := strings.Index(s[i:], ns)
		if j < 0 {
			break
		}
		j += i
		if !word(j-1) && !word(j+len(ns)) {
			b.WriteString(s[last:j])
			b.WriteString(NamespaceToken)
			last = j + len(ns)
			i = last
			continue
		}
		i = j + 1
	}
	b.WriteString(s[last:])
	return b.String()
}

// Fingerprint hashes a pod spec's containers (init containers too): image,
// command, args, env names and resources. Env values are left out (they
// carry per-pod values the platform sets, such as an instance id); env
// names are kept, so a changed set of settings is a changed spec.
//
// The pod's namespace ns is normalized out of command and args
// (NormalizeNamespace): every deployment runs in its own namespace, and a
// container that names it there (an init that waits for
// <service>.<ns>.svc) has the same spec in any of them. A restore is safe
// across it: init containers and containers that are not dumped start
// again in the placeholder from the new namespace's spec, and a dumped
// container whose command or args name its namespace is found by the
// capture's NamespaceDependence, which binds the capture to it or starts
// that member cold elsewhere. The image is kept as it is: no check reads
// it for the namespace, and the restored container runs on it.
func Fingerprint(spec *corev1.PodSpec, ns string) string {
	norm := func(v []string) []string {
		if ns == "" || len(v) == 0 {
			return v
		}
		out := make([]string, len(v))
		for i, s := range v {
			out[i] = NormalizeNamespace(s, ns)
		}
		return out
	}
	var cs []containerFP
	add := func(list []corev1.Container, init bool) {
		for _, c := range list {
			fp := containerFP{Name: c.Name, Image: c.Image, Command: norm(c.Command), Args: norm(c.Args), Init: init}
			for _, e := range c.Env {
				fp.Env = append(fp.Env, e.Name)
			}
			sort.Strings(fp.Env)
			fp.Limits = quantities(c.Resources.Limits)
			fp.Requests = quantities(c.Resources.Requests)
			cs = append(cs, fp)
		}
	}
	add(spec.InitContainers, true)
	add(spec.Containers, false)
	b, _ := json.Marshal(cs) // map keys are sorted by encoding/json
	sum := sha256.Sum256(b)
	return FingerprintRule + "-" + hex.EncodeToString(sum[:8])
}

func quantities(rl corev1.ResourceList) map[string]string {
	if len(rl) == 0 {
		return nil
	}
	out := make(map[string]string, len(rl))
	for k, v := range rl {
		out[string(k)] = v.String()
	}
	return out
}
