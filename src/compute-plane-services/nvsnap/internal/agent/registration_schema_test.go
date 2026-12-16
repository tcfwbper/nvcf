// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Tests of the registration schema (registration_schema.go): every
// restore, in the capture's namespace, into another, and through the
// namespace restore, publishes a registration only when each leaf is one
// the schema lists. An addr leaf must name the captured pod's own host,
// and is rewritten to the restored pod's; a data leaf is copied; any
// other leaf refuses with REGISTRATION_SCHEMA_UNKNOWN.

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"regexp"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// corpusRecord is one registration of the corpus
// (testdata/kube_discovery_corpus.json): DynamoWorkerMetadata specs and
// etcd instances from Dynamo deployments and test beds, anonymized
// (names, namespaces and model names replaced, node addresses in
// 192.0.2.0/24, pod addresses in 10.0.0.0/8), with the pod identity each
// was captured under.
type corpusRecord struct {
	Src string `json:"src"`
	ID  struct {
		IPs                                  []string
		Hostname, Subdomain, Namespace, Node string
	} `json:"id"`
	Spec json.RawMessage `json:"spec"`
}

const corpusFile = "testdata/kube_discovery_corpus.json"

// schemaCorpus reads the corpus records.
func schemaCorpus(t *testing.T) []corpusRecord {
	t.Helper()
	b, err := os.ReadFile(corpusFile)
	if err != nil {
		t.Fatal(err)
	}
	var cs []corpusRecord
	if err := json.Unmarshal(b, &cs); err != nil {
		t.Fatal(err)
	}
	if len(cs) != 75 {
		t.Fatalf("corpus holds %d records, want 75", len(cs))
	}
	return cs
}

func corpusIdentity(c corpusRecord) podIdentity {
	return podIdentity{IPs: c.ID.IPs, Hostname: c.ID.Hostname, Subdomain: c.ID.Subdomain, Namespace: c.ID.Namespace, Node: c.ID.Node}
}

// restoredIdentity is where a test restores c: new addresses and
// hostname, in the same namespace or in sr-restored-0000.
func restoredIdentity(c corpusRecord, crossNamespace bool) podIdentity {
	old := corpusIdentity(c)
	nw := old
	nw.IPs = nil
	for i := range old.IPs {
		nw.IPs = append(nw.IPs, fmt.Sprintf("10.99.7.%d", 200+i))
	}
	if old.Hostname != "" {
		nw.Hostname = "restored-ph-9"
	}
	if crossNamespace {
		nw.Namespace = "sr-restored-0000"
	}
	nw.Node = "192.0.2.250"
	return nw
}

// addrLeaf reports whether path (keys from the spec's root, map entries'
// own keys included) is one a peer connects to: Dynamo's request plane
// transport (TransportType::Tcp), an event plane ZMQ endpoint
// (EventTransport::Zmq), a model card's file URL (CheckedFile).
func addrLeaf(path []string) bool {
	n := len(path)
	switch {
	case n >= 2 && path[n-2] == "transport" && path[n-1] == "tcp":
		return true
	case n >= 3 && path[n-3] == "transport" && path[n-2] == "config" && path[n-1] == "endpoint":
		return true
	case path[n-1] == "path" && strings.Contains(strings.Join(path, "/"), "/card_json/"):
		return true
	}
	return false
}

// walkLeaves calls f on every string leaf of v with its path.
func walkLeaves(v any, path []string, f func(path []string, s string)) {
	switch t := v.(type) {
	case map[string]any:
		for k, e := range t {
			walkLeaves(e, append(append([]string(nil), path...), k), f)
		}
	case []any:
		for _, e := range t {
			walkLeaves(e, path, f)
		}
	case string:
		f(path, t)
	}
}

// hostOf is the host of an addr value: [scheme://]host:port[/...].
func hostOf(s string) string {
	if i := strings.Index(s, "://"); i >= 0 {
		s = s[i+3:]
	}
	if i := strings.IndexByte(s, '/'); i >= 0 {
		s = s[:i]
	}
	h, _, err := net.SplitHostPort(s)
	if err != nil {
		return s
	}
	return h
}

// Every corpus record is a DynamoWorkerMetadata spec as Dynamo writes it:
// its data holds only Dynamo's four maps (lib/runtime/src/discovery/
// metadata.rs:38). The 22 etcd instance records were kept under a key
// Dynamo never writes (data.x) until the fixture was converted.
func TestRegistrationSchema_CorpusHoldsOnlyDynamoMaps(t *testing.T) {
	for _, c := range schemaCorpus(t) {
		var spec struct {
			Data map[string]json.RawMessage `json:"data"`
		}
		if err := json.Unmarshal(c.Spec, &spec); err != nil {
			t.Fatal(err)
		}
		for k := range spec.Data {
			switch k {
			case "endpoints", "model_cards", "event_channels", "event_sources":
			default:
				t.Errorf("%s: data.%s is not a Dynamo discovery map", c.Src, k)
			}
		}
	}
}

// All 75 corpus records restore in their namespace, none refused, and
// into another, all but those whose Dynamo namespace holds the captured
// Kubernetes namespace, which checkDynns refuses and only there; every
// addr leaf of the result names only the restored pod, and every other
// leaf is the captured one, unchanged.
func TestRegistrationSchema_CorpusRestoresEverywhere(t *testing.T) {
	refused, byDynns := 0, 0
	for _, cross := range []bool{false, true} {
		for _, c := range schemaCorpus(t) {
			old, nw := corpusIdentity(c), restoredIdentity(c, cross)
			out, err := moveRegistration(c.Spec, old, nw)
			named := slices.ContainsFunc(dynnsValues(t, c.Spec), func(v string) bool { return webhook.NamesNamespace(v, old.Namespace) })
			if cross && named {
				if err == nil || !strings.Contains(err.Error(), "names the captured pod's namespace") {
					t.Errorf("cross-namespace %s: its Dynamo namespace names %s; err %v, want refused by checkDynns", c.Src, old.Namespace, err)
				}
				byDynns++
				continue
			}
			if err != nil {
				refused++
				t.Errorf("cross-namespace=%v %s: refused: %v", cross, c.Src, err)
				continue
			}
			var in map[string]any
			if err := json.Unmarshal(c.Spec, &in); err != nil {
				t.Fatal(err)
			}
			got := map[string][]string{}
			walkLeaves(out, nil, func(p []string, s string) { k := strings.Join(p, "/"); got[k] = append(got[k], s) })
			want := map[string][]string{}
			walkLeaves(in, nil, func(p []string, s string) { k := strings.Join(p, "/"); want[k] = append(want[k], s) })
			for k, ws := range want {
				gs := append([]string(nil), got[k]...)
				if len(gs) != len(ws) {
					t.Errorf("%s %s: %d values, want %d", c.Src, k, len(gs), len(ws))
					continue
				}
				p := strings.Split(k, "/")
				for i := range ws {
					if !addrLeaf(p) {
						if gs[i] != ws[i] {
							t.Errorf("%s %s: data changed %q -> %q", c.Src, k, ws[i], gs[i])
						}
						continue
					}
					h := hostOf(gs[i])
					if !containsFold(nw.IPs, h) {
						t.Errorf("%s %s: restored addr %q names %q, not the restored pod %v", c.Src, k, gs[i], h, nw.IPs)
					}
					if strings.Replace(gs[i], h, hostOf(ws[i]), 1) != ws[i] {
						t.Errorf("%s %s: more than the host moved: %q -> %q", c.Src, k, ws[i], gs[i])
					}
				}
			}
		}
	}
	t.Logf("refused %d of %d otherwise; %d cross-namespace restores refused by the Dynamo namespace rule", refused, 2*75, byDynns)
}

// dynnsValues are spec's Dynamo namespaces: the registration maps' keys
// and the leaves registrationSchema marks dynns.
func dynnsValues(t *testing.T, spec json.RawMessage) []string {
	t.Helper()
	var v any
	if err := json.Unmarshal(spec, &v); err != nil {
		t.Fatal(err)
	}
	var out []string
	var walk func(v any, path []string)
	walk = func(v any, path []string) {
		switch x := v.(type) {
		case map[string]any:
			for k, e := range x {
				p := schemaPath(path, k)
				if p[len(p)-1] == "*" {
					out = append(out, k)
				}
				walk(e, p)
			}
		case []any:
			for _, e := range x {
				walk(e, path)
			}
		case string:
			if registrationSchema[strings.Join(path, "/")] == leafDynns {
				out = append(out, x)
			}
		}
	}
	walk(v, nil)
	return out
}

func containsFold(l []string, s string) bool {
	for _, x := range l {
		if strings.EqualFold(x, s) {
			return true
		}
	}
	return false
}

// setAddr sets one addr leaf of spec of kind ("tcp", "endpoint" or
// "path") to v; false when spec has none.
func setAddr(t *testing.T, spec json.RawMessage, kind, v string) (json.RawMessage, bool) {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(spec, &m); err != nil {
		t.Fatal(err)
	}
	done := false
	var walk func(x any, path []string)
	walk = func(x any, path []string) {
		switch tt := x.(type) {
		case map[string]any:
			for k, e := range tt {
				p := append(append([]string(nil), path...), k)
				if _, ok := e.(string); ok && !done && addrLeaf(p) && kindOf(p) == kind {
					tt[k] = v
					done = true
					continue
				}
				walk(e, p)
			}
		case []any:
			for _, e := range tt {
				walk(e, path)
			}
		}
	}
	walk(m, nil)
	b, _ := json.Marshal(m)
	return b, done
}

func kindOf(p []string) string {
	switch p[len(p)-1] {
	case "tcp":
		return "tcp"
	case "endpoint":
		return "endpoint"
	}
	return "path"
}

// For each addr kind, a value naming another host than the captured
// pod's refuses the restore, in its namespace and into another: a short
// name, a qualified name, another address, and the external review's
// gateway shapes.
func TestRegistrationSchema_AnAddrNamingAnotherHostRefuses(t *testing.T) {
	var rec corpusRecord
	for _, c := range schemaCorpus(t) {
		if strings.Contains(c.Src, "disagg-dwm") && c.ID.Namespace != "" {
			rec = c
			break
		}
	}
	if rec.Src == "" {
		t.Fatal("no disaggregated record in the corpus")
	}
	ns := rec.ID.Namespace
	hostile := map[string][]string{
		"tcp":      {"gateway:43591/x", "gateway." + ns + ".svc.cluster.local:43591/x", "10.20.99.99:43591/x", "dns:///gateway", "host=gateway port=5432", "gateway"},
		"endpoint": {"tcp://gateway:38815", "tcp://gateway." + ns + ":38815", "tcp://10.20.99.99:38815", "dns:///gateway", "host=gateway port=5432", "gateway"},
		"path":     {"http://gateway:9190/v1/x", "http://gateway." + ns + ".svc:9190/v1/x", "http://10.20.99.99:9190/v1/x", "dns:///gateway", "host=gateway port=5432", "gateway"},
	}
	for kind, vals := range hostile {
		for _, v := range vals {
			spec, ok := setAddr(t, rec.Spec, kind, v)
			if !ok {
				t.Fatalf("%s has no %s leaf", rec.Src, kind)
			}
			for _, cross := range []bool{false, true} {
				if _, err := moveRegistration(spec, corpusIdentity(rec), restoredIdentity(rec, cross)); err == nil {
					t.Errorf("%s = %q, cross-namespace=%v: restored; want refused", kind, v, cross)
				}
			}
		}
	}
}

// Each corpus record with one leaf the schema does not list refuses, in
// its namespace and into another, with REGISTRATION_SCHEMA_UNKNOWN naming
// the leaf.
func TestRegistrationSchema_AnUnknownLeafRefusesWithItsCode(t *testing.T) {
	for _, c := range schemaCorpus(t) {
		var m map[string]any
		if err := json.Unmarshal(c.Spec, &m); err != nil {
			t.Fatal(err)
		}
		data := m["data"].(map[string]any)
		keys := make([]string, 0, len(data))
		for k := range data {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		added := false
		for _, k := range keys {
			entries, _ := data[k].(map[string]any)
			for _, e := range entries {
				if em, ok := e.(map[string]any); ok {
					em["nvsnap_probe_field"] = "10.20.30.40:1"
					added = true
					break
				}
			}
			if added {
				break
			}
		}
		if !added {
			t.Fatalf("%s: no entry to add a leaf to", c.Src)
		}
		spec, _ := json.Marshal(m)
		for _, cross := range []bool{false, true} {
			_, err := moveRegistration(spec, corpusIdentity(c), restoredIdentity(c, cross))
			if err == nil || !strings.Contains(err.Error(), "REGISTRATION_SCHEMA_UNKNOWN") || !strings.Contains(err.Error(), "nvsnap_probe_field") {
				t.Errorf("%s, cross-namespace=%v: err %v; want REGISTRATION_SCHEMA_UNKNOWN naming the leaf", c.Src, cross, err)
			}
		}
	}
}

// A Dynamo namespace that holds the captured pod's Kubernetes namespace
// refuses a restore into another namespace: the restored process answers
// under the captured instance's name (capture's ownInstanceBlocks). In
// the capture's own namespace (the identity restore's only target) it is
// copied unchanged. Nothing in it is ever rewritten.
func TestRegistrationSchema_ADynamoNamespaceNamingTheSourceNamespaceRefuses(t *testing.T) {
	old := podIdentity{IPs: []string{"10.0.0.5"}, Hostname: "w-0", Namespace: "fn-a"}
	nw := podIdentity{IPs: []string{"10.0.1.5"}, Hostname: "w-0", Namespace: "fn-b"}
	same := nw
	same.Namespace = old.Namespace
	for _, dynns := range []string{"fn-a", "fn-a-graph", "dyn.fn-a"} {
		spec := workerSpec("10.0.0.5")
		for _, e := range spec["data"].(map[string]any)["endpoints"].(map[string]any) {
			e.(map[string]any)["namespace"] = dynns
		}
		raw, _ := json.Marshal(spec)
		if _, err := moveRegistration(raw, old, nw); err == nil {
			t.Errorf("Dynamo namespace %q restored into %s; want refused", dynns, nw.Namespace)
		}
		out, err := moveRegistration(raw, old, same)
		if err != nil {
			t.Errorf("Dynamo namespace %q refused in its own namespace: %v", dynns, err)
			continue
		}
		for _, e := range out["data"].(map[string]any)["endpoints"].(map[string]any) {
			if got := e.(map[string]any)["namespace"]; got != dynns {
				t.Errorf("in place, the Dynamo namespace became %v; want %q, unchanged", got, dynns)
			}
		}
	}
	// As a registration map's key too.
	spec := workerSpec("10.0.0.5")
	eps := spec["data"].(map[string]any)["endpoints"].(map[string]any)
	for k, e := range eps {
		delete(eps, k)
		eps["fn-a/backend/generate/1c4c"] = e
	}
	raw, _ := json.Marshal(spec)
	if _, err := moveRegistration(raw, old, nw); err == nil {
		t.Errorf("a key naming %s restored into %s; want refused", old.Namespace, nw.Namespace)
	}
	// One that does not name it is copied unchanged.
	raw, _ = json.Marshal(workerSpec("10.0.0.5"))
	out, err := moveRegistration(raw, old, nw)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range out["data"].(map[string]any)["endpoints"].(map[string]any) {
		if got := e.(map[string]any)["namespace"]; got != "qwen" {
			t.Errorf("the Dynamo namespace became %v; want qwen, unchanged", got)
		}
	}
}

// The captured pod's own names in an addr leaf follow it: its hostname
// names and its pod DNS name are rewritten to the restored pod's, in its
// namespace and into another.
func TestRegistrationSchema_OwnNamesMove(t *testing.T) {
	old := podIdentity{IPs: []string{"10.0.0.5"}, Hostname: "w-0", Subdomain: "hs", Namespace: "fn-a"}
	nw := podIdentity{IPs: []string{"10.0.1.5"}, Hostname: "w-9", Subdomain: "hs", Namespace: "fn-b"}
	for _, tc := range []struct{ in, want string }{
		{"10.0.0.5:44325/x/generate", "10.0.1.5:44325/x/generate"},
		{"w-0.hs.fn-a.svc.cluster.local:44325/x", "w-9.hs.fn-b.svc.cluster.local:44325/x"},
		{"w-0.hs:44325/x", "w-9.hs:44325/x"},
		{"10-0-0-5.fn-a.pod.cluster.local:44325/x", "10-0-1-5.fn-b.pod.cluster.local:44325/x"},
	} {
		spec := workerSpec("10.0.0.5")
		for _, e := range spec["data"].(map[string]any)["endpoints"].(map[string]any) {
			e.(map[string]any)["transport"] = map[string]any{"tcp": tc.in}
		}
		raw, _ := json.Marshal(spec)
		out, err := moveRegistration(raw, old, nw)
		if err != nil {
			t.Errorf("%q: %v", tc.in, err)
			continue
		}
		for _, e := range out["data"].(map[string]any)["endpoints"].(map[string]any) {
			if got := e.(map[string]any)["transport"].(map[string]any)["tcp"]; got != tc.want {
				t.Errorf("%q -> %v, want %q", tc.in, got, tc.want)
			}
		}
	}
}

// A capture whose registration has a leaf the schema does not list is
// captured, and recorded as not restorable: its restore refuses with
// REGISTRATION_SCHEMA_UNKNOWN before it runs, in its namespace and into
// another.
func TestRegistrationSchema_CaptureRecordsAnUnknownLeaf(t *testing.T) {
	ctx := context.Background()
	spec := workerSpec("10.0.0.1")
	spec["data"].(map[string]any)["endpoints"].(map[string]any)["qwen/backend/generate/1c4c"].(map[string]any)["nvsnap_probe_field"] = "x"
	src := &Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, spec)), log: logrus.New()}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes")})
	if err != nil {
		t.Fatalf("capture refused: %v; want captured and recorded not restorable", err)
	}
	for _, ns := range []string{"a", "b"} {
		dst := &Agent{kubeClient: noServices(), dynClient: fakeDyn(), log: logrus.New()}
		_, err := dst.writeRegistrations(ctx, "attempt-1", record, []*corev1.Pod{kubeRank(ns, "w-new", "u-new", "10.0.0.9", "kubernetes")})
		if err == nil || !strings.Contains(err.Error(), "REGISTRATION_SCHEMA_UNKNOWN") {
			t.Errorf("restore into %s: err %v; want REGISTRATION_SCHEMA_UNKNOWN", ns, err)
		}
	}
}

// Capture refuses a registration whose addr leaf names a host other than
// its pod's own: no restore could move it.
func TestRegistrationSchema_CaptureRefusesAForeignAddr(t *testing.T) {
	for _, v := range []string{"10.0.0.2:44325/x", "gateway:44325/x", "dns:///gateway"} {
		spec := workerSpec("10.0.0.1")
		for _, e := range spec["data"].(map[string]any)["endpoints"].(map[string]any) {
			e.(map[string]any)["transport"] = map[string]any{"tcp": v}
		}
		pod := kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes")
		item := workerCR("a", "w-old", "w-old", "u-old", true, spec)
		if _, err := registrationsIn(pod, []unstructured.Unstructured{*item}); err == nil {
			t.Errorf("transport %q captured; want refused", v)
		}
	}
}

// The namespace restore (v2) writes registrations through the same
// schema: an unknown leaf refuses it with REGISTRATION_SCHEMA_UNKNOWN.
func TestRegistrationSchema_NamespaceRestoreUsesTheSchema(t *testing.T) {
	spec := workerSpec("10.0.0.1")
	spec["data"].(map[string]any)["model_cards"].(map[string]any)["qwen/backend/generate/1c4c"].(map[string]any)["nvsnap_probe_field"] = "x"
	raw, _ := json.Marshal(spec)
	regs, err := json.Marshal(rankRegistrations{PodIP: "10.0.0.1", PodIPs: []string{"10.0.0.1"}, Hostname: "w-old", Namespace: "a",
		Objects: []workerRegistration{{Suffix: "", Controller: true, Spec: raw}},
		Group:   []capturedMember{{PodIPs: []string{"10.0.0.1"}, Hostname: "w-old", Namespace: "a"}}})
	if err != nil {
		t.Fatal(err)
	}
	rec := nscapture.Record{Namespace: "a", GPU: []bool{true}, Registrations: []string{string(regs)}}
	dst := &Agent{kubeClient: noServices(), dynClient: fakeDyn(), log: logrus.New()}
	for _, ns := range []string{"a", "b"} {
		_, err := dst.writeNamespaceRegistrations(context.Background(), rec, []*corev1.Pod{kubeRank(ns, "w-new", "u-new", "10.0.0.9", "kubernetes")})
		if err == nil || !strings.Contains(err.Error(), "REGISTRATION_SCHEMA_UNKNOWN") {
			t.Errorf("namespace restore into %s: err %v; want REGISTRATION_SCHEMA_UNKNOWN", ns, err)
		}
	}
}

// withCardPath is workerSpec(ip) with its model card file at path.
func withCardPath(ip, path string) map[string]any {
	spec := workerSpec(ip)
	for _, mc := range spec["data"].(map[string]any)["model_cards"].(map[string]any) {
		mc.(map[string]any)["card_json"].(map[string]any)["extra_files"] = []any{map[string]any{"path": path}}
	}
	return spec
}

// cardPath is the model card file location of a moved registration.
func cardPath(t *testing.T, m map[string]any) string {
	t.Helper()
	for _, mc := range m["data"].(map[string]any)["model_cards"].(map[string]any) {
		return mc.(map[string]any)["card_json"].(map[string]any)["extra_files"].([]any)[0].(map[string]any)["path"].(string)
	}
	t.Fatal("no model card")
	return ""
}

// A model card file's location (CheckedFile path, Either<PathBuf, Url>)
// is one of three shapes Dynamo writes (lib/llm/src/local_model.rs:
// 705-760): the worker's self-hosted http URL, which moves like an addr;
// the file's path on the worker's disk, or an hf:// URL when the model is
// not on disk, which are copied as they are. Capture records each, and a
// restore in the namespace and into another publishes it. Any other shape
// refuses.
func TestRegistrationSchema_AModelFileLocationIsAnAddrOrData(t *testing.T) {
	from := podIdentity{IPs: []string{"10.0.0.1"}, Hostname: "w-old", Namespace: "a"}
	for _, c := range []struct{ path, want string }{
		{"/models/Qwen3-0.6B/config.json", "/models/Qwen3-0.6B/config.json"},
		{"hf://Qwen/Qwen3-0.6B/config.json", "hf://Qwen/Qwen3-0.6B/config.json"},
		{"http://10.0.0.1:9090/v1/metadata/qwen/config.json", "http://10.0.0.9:9090/v1/metadata/qwen/config.json"},
		{"https://10.0.0.1:9090/v1/metadata/qwen/config.json", "https://10.0.0.9:9090/v1/metadata/qwen/config.json"},
	} {
		spec := withCardPath("10.0.0.1", c.path)
		regs, err := registrationsIn(kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes"), []unstructured.Unstructured{*workerCR("a", "w-old", "w-old", "u-old", true, spec)})
		if err != nil || regs.Unrestorable != "" {
			t.Errorf("capture of %q: err %v, unrestorable %q; want recorded restorable", c.path, err, regs.Unrestorable)
			continue
		}
		for _, ns := range []string{"a", "b"} {
			to := podIdentity{IPs: []string{"10.0.0.9"}, Hostname: "w-new", Namespace: ns}
			moved, err := moveRegistration(regs.Objects[0].Spec, from, to)
			if err != nil {
				t.Errorf("restore of %q into %s: %v", c.path, ns, err)
				continue
			}
			if got := cardPath(t, moved); got != c.want {
				t.Errorf("restore of %q into %s: path %q, want %q", c.path, ns, got, c.want)
			}
		}
	}
	for _, path := range []string{"models/config.json", "file:///models/config.json", "s3://bucket/config.json", "ngc://org/team/model:1/config.json", "http://gateway:9090/x", ""} {
		raw, _ := json.Marshal(withCardPath("10.0.0.1", path))
		for _, ns := range []string{"a", "b"} {
			if _, err := moveRegistration(raw, from, podIdentity{IPs: []string{"10.0.0.9"}, Hostname: "w-new", Namespace: ns}); err == nil {
				t.Errorf("file location %q into %s: restored; want refused", path, ns)
			}
		}
	}
}

// dynamoFieldsFile lists every serde field reachable from Dynamo's
// DiscoveryMetadata at one Dynamo commit, with its kind and its source
// line (generated from the Dynamo tree; the generator is cited in the
// commit that added it).
const dynamoFieldsFile = "testdata/dynamo_registration_fields.json"

// dynamoFieldsCommit is the Dynamo commit the fixture was generated at.
const dynamoFieldsCommit = "2fd65eb40ce026a57327ab083f4912d41966671a"

type dynamoField struct {
	Path, Kind, Source, Note string
	// DerivedFrom is the Dynamo line that builds the field's value,
	// DerivedText that line, Origin where the value comes from.
	DerivedFrom string `json:"derived_from"`
	DerivedText string `json:"derived_text"`
	Origin      string
}

// podAddressSource matches a Dynamo writer line that builds a value from
// the pod's own address or hostname.
var podAddressSource = regexp.MustCompile(`gethostname|HOSTNAME|POD_IP|get_actual_tcp_rpc_address|advertised_socket_addr|advertised_host|` +
	`resolve_local_host|get_local_ip|local_ip_for_advertise|advertise_host|dist_init|to_tcp\(`)

// copiedKinds are the fixture kinds whose values the restore copies as
// they are (a dynns is checked, not moved).
var copiedKinds = map[string]bool{"data": true, "dynns": true, "tree": true, "map": true}

// The schema is Dynamo's: each field the fixture lists is in the schema
// with its kind, and the schema lists nothing the fixture does not.
func TestRegistrationSchema_CoversEveryDynamoField(t *testing.T) {
	b, err := os.ReadFile(dynamoFieldsFile)
	if err != nil {
		t.Fatal(err)
	}
	var fx struct {
		Commit string
		Fields []dynamoField
	}
	if err := json.Unmarshal(b, &fx); err != nil {
		t.Fatal(err)
	}
	if fx.Commit != dynamoFieldsCommit {
		t.Fatalf("fixture of Dynamo %s, want %s", fx.Commit, dynamoFieldsCommit)
	}
	kinds := map[string]leafKind{"data": leafData, "addr": leafAddr, "dynns": leafDynns, "host": leafHost, "file": leafFile,
		"embedded_addr": leafEmbeddedAddr, "host_tag": leafHostTag, "own_name": leafOwnName, "service": leafService, "placement": leafPlacement}
	leaves, maps, trees := map[string]bool{}, map[string]bool{}, map[string]bool{}
	for _, f := range fx.Fields {
		if f.Source == "" {
			t.Errorf("%s: no Dynamo source line", f.Path)
		}
		if err := copiedFromThePod(f); err != nil {
			t.Error(err)
		}
		switch f.Kind {
		case "map":
			maps[f.Path] = true
			if !registrationMapPositions[f.Path] {
				t.Errorf("%s (%s): a map of names the schema does not key by \"*\"", f.Path, f.Source)
			}
		case "tree":
			trees[f.Path] = true
			if !slices.Contains(registrationDataTrees, f.Path) {
				t.Errorf("%s (%s): a JSON value the schema does not copy whole", f.Path, f.Source)
			}
		default:
			leaves[f.Path] = true
			want, known := kinds[f.Kind]
			got, listed := registrationSchema[f.Path]
			switch {
			case !known:
				t.Errorf("%s: kind %q", f.Path, f.Kind)
			case !listed:
				t.Errorf("%s (%s, %s): not in the schema", f.Path, f.Kind, f.Source)
			case got != want:
				t.Errorf("%s (%s): schema kind %d, Dynamo's %s", f.Path, f.Source, got, f.Kind)
			}
		}
	}
	for p := range registrationSchema {
		if !leaves[p] {
			t.Errorf("schema leaf %s is no Dynamo field", p)
		}
	}
	for p := range registrationMapPositions {
		if !maps[p] {
			t.Errorf("schema map %s is no Dynamo map", p)
		}
	}
	for _, p := range registrationDataTrees {
		if !trees[p] {
			t.Errorf("schema data tree %s is no Dynamo field", p)
		}
	}
}

// copiedFromThePod refuses fixture field f when the restore would copy a
// value its writer builds from the pod's own address, hostname or name
// (its origin, or the writer line it cites), or another service's address
// with no kind that names it in the target namespace. A pod-name hash is
// the restored process's own identity, which it keeps.
func copiedFromThePod(f dynamoField) error {
	switch {
	case f.DerivedFrom == "" || f.DerivedText == "" || f.Origin == "":
		return fmt.Errorf("%s: no writer line (derived_from), its text or the value's origin", f.Path)
	case !copiedKinds[f.Kind]:
		return nil
	case slices.Contains([]string{"pod_address", "pod_hostname", "pod_name", "embedded_pod_address"}, f.Origin):
		return fmt.Errorf("%s (%s): kind %s copies a value built from the pod (%s, %s: %s)", f.Path, f.Source, f.Kind, f.Origin, f.DerivedFrom, f.DerivedText)
	case podAddressSource.MatchString(f.DerivedText):
		return fmt.Errorf("%s (%s): kind %s copies a value its writer builds from the pod's address (%s: %s)", f.Path, f.Source, f.Kind, f.DerivedFrom, f.DerivedText)
	case f.Origin == "other_service_address":
		return fmt.Errorf("%s (%s): kind %s copies another service's address (%s: %s)", f.Path, f.Source, f.Kind, f.DerivedFrom, f.DerivedText)
	case f.Origin == "pod_placement":
		return fmt.Errorf("%s (%s): kind %s copies a value built from the pod's labels or its node's placement (%s: %s)", f.Path, f.Source, f.Kind, f.DerivedFrom, f.DerivedText)
	}
	return nil
}

// The fixture rule itself: a copied field whose writer builds it from the
// pod refuses, by its origin or by the writer line it cites.
func TestRegistrationSchema_ACopiedFieldBuiltFromThePodFails(t *testing.T) {
	ok := dynamoField{Path: "p", Kind: "data", DerivedFrom: "f:1", DerivedText: "x = config.x", Origin: "config"}
	if err := copiedFromThePod(ok); err != nil {
		t.Fatalf("config data refused: %v", err)
	}
	for name, f := range map[string]dynamoField{
		"group id (R1)":         {Path: "p", Kind: "data", DerivedFrom: "f:1", DerivedText: `return f"dist_init:{resolved.to_tcp()}"`, Origin: "config"},
		"gateway engine":        {Path: "p", Kind: "data", DerivedFrom: "f:1", DerivedText: `return f"{socket.gethostname()}:{pid}"`, Origin: "other"},
		"origin pod address":    {Path: "p", Kind: "tree", DerivedFrom: "f:1", DerivedText: "x", Origin: "pod_address"},
		"pod name":              {Path: "p", Kind: "data", DerivedFrom: "f:1", DerivedText: "x", Origin: "pod_name"},
		"a service":             {Path: "p", Kind: "data", DerivedFrom: "f:1", DerivedText: "x", Origin: "other_service_address"},
		"node placement (N2)":   {Path: "p", Kind: "data", DerivedFrom: "f:1", DerivedText: "value = topology_file.read_text().strip()", Origin: "pod_placement"},
		"no writer":             {Path: "p", Kind: "addr", Origin: "pod_address"},
		"dynns from the pod ip": {Path: "p", Kind: "dynns", DerivedFrom: "f:1", DerivedText: `ns = os.environ["POD_IP"]`, Origin: "config"},
	} {
		if copiedFromThePod(f) == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if err := copiedFromThePod(dynamoField{Path: "p", Kind: "embedded_addr", DerivedFrom: "f:1", DerivedText: "dist_init", Origin: "embedded_pod_address"}); err != nil {
		t.Errorf("a moved kind refused: %v", err)
	}
	if err := copiedFromThePod(dynamoField{Path: "p", Kind: "placement", DerivedFrom: "f:1", DerivedText: "x", Origin: "pod_placement"}); err != nil {
		t.Errorf("a rebuilt placement refused: %v", err)
	}
}

// firstCard is the first model card of spec m.
func firstCard(m map[string]any) map[string]any {
	for _, v := range m["data"].(map[string]any)["model_cards"].(map[string]any) {
		return v.(map[string]any)["card_json"].(map[string]any)
	}
	return nil
}

// runtimeConfig is the first model card's runtime_config of spec m.
func runtimeConfig(m map[string]any) map[string]any {
	c := firstCard(m)
	rc, _ := c["runtime_config"].(map[string]any)
	if rc == nil {
		rc = map[string]any{}
		c["runtime_config"] = rc
	}
	return rc
}

// runtimeData is the first model card's runtime_data of spec m.
func runtimeData(m map[string]any) map[string]any {
	rc := runtimeConfig(m)
	rd, _ := rc["runtime_data"].(map[string]any)
	if rd == nil {
		rd = map[string]any{}
		rc["runtime_data"] = rd
	}
	return rd
}

// The shapes Dynamo's types give a registration (the external review's
// cases), each in a captured worker's registration: capture records it
// restorable, and a restore in the namespace and into another publishes
// it. A null stands at any object or map position.
func TestRegistrationSchema_DynamoShapesRestore(t *testing.T) {
	cases := map[string]func(m map[string]any){
		"card file on disk": func(m map[string]any) {
			firstCard(m)["model_info"] = map[string]any{"hf_config_json": map[string]any{"path": "/models/Qwen3-0.6B/config.json", "checksum": "blake3:00"}}
		},
		"card file on hub": func(m map[string]any) {
			firstCard(m)["model_info"] = map[string]any{"hf_config_json": map[string]any{"path": "hf://Qwen/Qwen3-0.6B/config.json", "checksum": "blake3:00"}}
		},
		"data null":           func(m map[string]any) { m["data"] = nil },
		"event_channels null": func(m map[string]any) { m["data"].(map[string]any)["event_channels"] = nil },
		"model_info null":     func(m map[string]any) { firstCard(m)["model_info"] = nil },
		"runtime_data null":   func(m map[string]any) { runtimeConfig(m)["runtime_data"] = nil },
		"spec_decode": func(m map[string]any) {
			runtimeData(m)["spec_decode"] = map[string]any{"nextn": 1, "source": "backend_config", "method": "mtp"}
		},
		"reasoning gate":    func(m map[string]any) { runtimeData(m)["tool_call_structural_tag_reasoning_gate"] = true },
		"tokenizer backend": func(m map[string]any) { runtimeConfig(m)["tokenizer_backend"] = "fastokens" },
		"kv_state_endpoint": func(m map[string]any) {
			runtimeConfig(m)["kv_state_endpoint"] = map[string]any{"namespace": "qwen", "component": "backend", "name": "kv"}
		},
		"topology": func(m map[string]any) {
			rc := runtimeConfig(m)
			rc["topology_domains"] = map[string]any{"zone": "us-east-1a"}
			rc["taints"] = []any{"dynamo.topology/zone=us-east-1a"}
			rc["kv_transfer_domain"] = "zone"
		},
		"lora": func(m map[string]any) { firstCard(m)["lora"] = map[string]any{"name": "a", "max_gpu_lora_count": 4} },
		"user_data": func(m map[string]any) {
			firstCard(m)["user_data"] = map[string]any{"k": []any{"v", map[string]any{"x": 1}}}
		},
		"aliases": func(m map[string]any) { firstCard(m)["aliases"] = []any{"qwen-small"} },
		"media decoder": func(m map[string]any) {
			firstCard(m)["media_decoder"] = map[string]any{"image": map[string]any{"limits": map[string]any{"max_alloc": 1}}}
		},
		"kv routing hint": func(m map[string]any) {
			runtimeData(m)["router_hint_source_control_endpoints"] = map[string]any{"0": "tcp://10.0.0.1:23280"}
			runtimeData(m)["router_hint"] = true
		},
		"mooncake": func(m map[string]any) {
			runtimeData(m)["sglang_hicache_mooncake"] = map[string]any{"backend": "mooncake", "kv_events_endpoint": "tcp://mooncake-master:5557", "page_size": 64}
		},
		"nats request plane": func(m map[string]any) {
			for _, e := range m["data"].(map[string]any)["endpoints"].(map[string]any) {
				e.(map[string]any)["transport"] = map[string]any{"nats_tcp": "qwen_backend.generate-1c4c"}
			}
		},
	}
	from := podIdentity{IPs: []string{"10.0.0.1"}, Hostname: "w-old", Namespace: "a"}
	for name, mut := range cases {
		spec := workerSpec("10.0.0.1")
		mut(spec)
		regs, err := registrationsIn(kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes"), []unstructured.Unstructured{*workerCR("a", "w-old", "w-old", "u-old", true, spec)})
		if err != nil || regs.Unrestorable != "" {
			t.Errorf("%s: capture err %v, unrestorable %q; want recorded restorable", name, err, regs.Unrestorable)
			continue
		}
		for _, ns := range []string{"a", "b"} {
			if _, err := moveRegistration(regs.Objects[0].Spec, from, podIdentity{IPs: []string{"10.0.0.9"}, Hostname: "w-new", Namespace: ns}); err != nil {
				t.Errorf("%s: restore into %s: %v", name, ns, err)
			}
		}
	}
}

// The KV routing hint's source control endpoint is the worker's address:
// moved to the restored pod's, and one naming another host refuses. A
// null where the schema lists no field refuses as an unknown leaf.
func TestRegistrationSchema_RuntimeDataAddrsMoveAndUnlistedNullsRefuse(t *testing.T) {
	from := podIdentity{IPs: []string{"10.0.0.1"}, Hostname: "w-old", Namespace: "a"}
	to := podIdentity{IPs: []string{"10.0.0.9"}, Hostname: "w-new", Namespace: "a"}
	spec := workerSpec("10.0.0.1")
	runtimeData(spec)["router_hint_source_control_endpoints"] = map[string]any{"0": "tcp://10.0.0.1:23280", "1": "tcp://10.0.0.1:23281"}
	raw, _ := json.Marshal(spec)
	moved, err := moveRegistration(raw, from, to)
	if err != nil {
		t.Fatal(err)
	}
	got := runtimeData(moved)["router_hint_source_control_endpoints"].(map[string]any)
	if got["0"] != "tcp://10.0.0.9:23280" || got["1"] != "tcp://10.0.0.9:23281" {
		t.Errorf("source control endpoints %v, want the restored pod's", got)
	}
	runtimeData(spec)["router_hint_source_control_endpoints"] = map[string]any{"0": "tcp://cache-owner.example:23280"}
	raw, _ = json.Marshal(spec)
	if _, err := moveRegistration(raw, from, to); err == nil {
		t.Error("a source control endpoint on another host restored; want refused")
	}
	for name, mut := range map[string]func(m map[string]any){
		"card":         func(m map[string]any) { firstCard(m)["nvsnap_probe_field"] = nil },
		"runtime_data": func(m map[string]any) { runtimeData(m)["nvsnap_probe_field"] = nil },
	} {
		spec := workerSpec("10.0.0.1")
		mut(spec)
		raw, _ := json.Marshal(spec)
		if _, err := moveRegistration(raw, from, to); err == nil || !strings.Contains(err.Error(), "REGISTRATION_SCHEMA_UNKNOWN") {
			t.Errorf("an unlisted %s field holding null: err %v; want REGISTRATION_SCHEMA_UNKNOWN", name, err)
		}
	}
}
