// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package fnstatus

import (
	"reflect"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

func TestIdentity(t *testing.T) {
	for _, tc := range []struct {
		name   string
		labels map[string]string
		tenant string
		want   map[string]string
	}{
		{"nvcf", map[string]string{"function-version-id": "v1", "function-id": "f1", "nca-id": "t1"}, "nca-id",
			map[string]string{LabelNamespace: "ns", LabelFunctionVersion: "v1", LabelFunction: "f1", LabelTenant: "t1"}},
		{"upper case", map[string]string{"FUNCTION_VERSION_ID": "v1", "FUNCTION_ID": "f1"}, "",
			map[string]string{LabelNamespace: "ns", LabelFunctionVersion: "v1", LabelFunction: "f1"}},
		{"lower case first", map[string]string{"function-version-id": "v1", "FUNCTION_VERSION_ID": "v2"}, "",
			map[string]string{LabelNamespace: "ns", LabelFunctionVersion: "v1"}},
		{"outside nvcf", map[string]string{"team": "x"}, "nca-id", map[string]string{LabelNamespace: "ns"}},
		{"invalid value left out", map[string]string{"function-version-id": "a b", "function-id": strings.Repeat("x", 64)}, "",
			map[string]string{LabelNamespace: "ns"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := Identity("ns", tc.labels, tc.tenant); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("Identity = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestObjectName(t *testing.T) {
	for _, tc := range []struct {
		labels map[string]string
		want   string
	}{
		{map[string]string{LabelFunctionVersion: "v1", LabelNamespace: "ns"}, "v1"},
		{map[string]string{LabelNamespace: "ns"}, "ns-ns"},
		{nil, ""},
	} {
		if got := ObjectName(tc.labels); got != tc.want {
			t.Errorf("ObjectName(%v) = %q, want %q", tc.labels, got, tc.want)
		}
	}
}

func record(name string, labels, data map[string]string) corev1.ConfigMap {
	return corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: name, Labels: labels}, Data: data}
}

var v1 = map[string]string{LabelFunctionVersion: "v1", LabelFunction: "f1", LabelTenant: "t1", LabelNamespace: "sr-1"}

func complete(size string, extra map[string]string) map[string]string {
	d := map[string]string{"state": StateComplete, "size": size, "verifiedAt": "2026-11-03T10:00:00Z"}
	for k, v := range extra {
		d[k] = v
	}
	return d
}

func TestProject(t *testing.T) {
	recs := []corev1.ConfigMap{
		record(GroupRecordPrefix+"a", v1, complete("2", map[string]string{
			"checkpoint.0": "c0", "checkpoint.1": "c1", "node.0": "n0", "node.1": "n1", "captures": "1",
			"restores": "2026-11-03T10:05:00Z=80.0 2026-11-03T11:00:00Z=42.5", "gpuFaults": "1",
		})),
		// A second configuration of v1 that fell back to a complete cachedir.
		record(GroupRecordPrefix+"b", v1, map[string]string{"state": StateFailed, "size": "1", "reason": "preflight: MPTCP socket"}),
		record(CachedirRecordPrefix+"b", nil, map[string]string{"rank.0": StateComplete, "node.0": "n2"}),
		// Skipped: an alias, a record not named yet, other ConfigMaps.
		record(GroupRecordPrefix+"c", v1, map[string]string{"state": StateAlias, "alias": "a"}),
		record(GroupRecordPrefix+"d", nil, complete("1", map[string]string{"checkpoint.0": "x"})),
		record("nvsnap-cachedir-env", nil, map[string]string{"x": "y"}),
		// A version outside NVCF.
		record(GroupRecordPrefix+"e", map[string]string{LabelNamespace: "team"}, map[string]string{"state": StateCapturing, "size": "1"}),
	}
	got := Project(recs)
	if len(got) != 2 {
		t.Fatalf("Project named %d versions, want 2: %v", len(got), got)
	}
	s := got["v1"]
	if s.FunctionID != "f1" || s.Tenant != "t1" || s.Namespace != "sr-1" || s.FunctionVersionID != "v1" {
		t.Errorf("identity = %+v", s)
	}
	if s.State != StateComplete || s.Method != MethodCRIU || s.Ranks != 2 || s.Reason != "" || s.LastRestoreSecs != 42.5 {
		t.Errorf("summary = %+v", s)
	}
	if len(s.Configurations) != 2 || s.Configurations[0].Key != "a" || s.Configurations[1].Key != "b" {
		t.Fatalf("configurations = %+v", s.Configurations)
	}
	a, b := s.Configurations[0], s.Configurations[1]
	if !reflect.DeepEqual(a.Nodes, []string{"n0", "n1"}) || a.Restores != 2 || a.LastRestoreAt != "2026-11-03T11:00:00Z" || a.GPUFaults != 1 {
		t.Errorf("configuration a = %+v", a)
	}
	if b.Method != MethodCachedir || b.Cachedir != "1/1" || b.Reason != "preflight: MPTCP socket" {
		t.Errorf("configuration b = %+v", b)
	}
	if e := got["ns-team"]; e.State != StateCapturing || e.Method != "" || e.Namespace != "team" {
		t.Errorf("outside NVCF = %+v", e)
	}
}

func TestProject_Summary(t *testing.T) {
	for _, tc := range []struct {
		name               string
		data               []map[string]string
		cachedir           map[string]string
		state, method, why string
	}{
		{"stalled capture starts cold", []map[string]string{complete("1", map[string]string{"checkpoint.0": "c", "stalls": "3"})}, nil,
			StateStalled, "", ""},
		{"verifying restores its own instance", []map[string]string{{"state": StateVerifying, "size": "1", "checkpoint.0": "c", "sourceNamespace": "ns"}}, nil,
			StateVerifying, MethodCRIU, ""},
		{"abandoned verification is not restored", []map[string]string{{"state": StateVerifying, "size": "1", "checkpoint.0": "c", "sourceNamespace": "ns",
			AbandonedKey: "2026-11-08T00:00:00Z", "reason": "abandoned: namespace ns was removed"}}, nil,
			StateAbandoned, "", "abandoned: namespace ns was removed"},
		{"failure without a cachedir capture is cold", []map[string]string{{"state": StateRestoreFailed, "size": "1", "lastRestoreFailure": "boom"}}, nil,
			StateRestoreFailed, "", "boom"},
		{"partial cachedir capture is cold", []map[string]string{{"state": StateGPUShareFailed, "size": "2", "gpushareFailure": "exit 1"}},
			map[string]string{"rank.0": StateComplete, "rank.1": StateCapturing}, StateGPUShareFailed, "", "exit 1"},
		{"capturing beats failed", []map[string]string{{"state": StateFailed, "size": "1"}, {"state": StateCapturing, "size": "1"}}, nil,
			StateCapturing, "", ""},
		{"complete without every checkpoint is not restored", []map[string]string{complete("2", map[string]string{"checkpoint.0": "c"})}, nil,
			StateComplete, "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var recs []corev1.ConfigMap
			for i, d := range tc.data {
				key := string(rune('a' + i))
				recs = append(recs, record(GroupRecordPrefix+key, v1, d))
				if tc.cachedir != nil {
					recs = append(recs, record(CachedirRecordPrefix+key, nil, tc.cachedir))
				}
			}
			s := Project(recs)["v1"]
			if s.State != tc.state || s.Method != tc.method || s.Reason != tc.why {
				t.Errorf("summary = %q/%q/%q, want %q/%q/%q", s.State, s.Method, s.Reason, tc.state, tc.method, tc.why)
			}
		})
	}
}

func TestProject_ReasonBounded(t *testing.T) {
	s := Project([]corev1.ConfigMap{record(GroupRecordPrefix+"a", v1, map[string]string{"state": StateFailed, "reason": strings.Repeat("x", 500)})})["v1"]
	if len(s.Reason) != reasonMax {
		t.Errorf("reason is %d bytes, want %d", len(s.Reason), reasonMax)
	}
}

// TestReasonSummary_SaysWhatFailed: a long group failure keeps its count,
// its first member and that member's cause, not just the start of the
// member's HTTP error.
func TestReasonSummary_SaysWhatFailed(t *testing.T) {
	member := func(pod, cause string) string {
		return "ns/" + pod + ": 500 Internal Server Error: checkpoint failed: CRIU dump failed (criu-v2): gpushare suspend: " + cause
	}
	busy := "nvsnap-gpu-suspend suspend: exit status 1: pid=1152 quiesce: err busy (GPU work did not drain) (480 times) (command: nvsnap-gpu-suspend --timeout-ms 120000 suspend 1 934 1150 1152; output: pid=1156 resume: ok resumed)"
	cases := map[string]struct{ in, want string }{
		"gpu tool reply": {
			"group checkpoint s1: 2 of 2 members failed: " + member("rank-0", busy) + "; " + member("rank-1", busy),
			"group checkpoint s1: 2 of 2 members failed; ns/rank-0: pid=1152 quiesce: err busy (GPU work did not drain) (480 times)",
		},
		"older record, reply between output lines": {
			"group checkpoint s1: 2 of 2 members failed: " + member("rank-0", "nvsnap-gpu-suspend --timeout-ms 120000 suspend 1 934 11 … d (0 multicast) | pid=1150 quiesce: ok quiesced | pid=1152 quiesce: err busy (GPU work did not drain) | pid=1150 resume: ok resumed "+strings.Repeat("x", 300)) + "; " + member("rank-1", "x"),
			"group checkpoint s1: 2 of 2 members failed; ns/rank-0: pid=1152 quiesce: err busy (GPU work did not drain)",
		},
		"no tool reply": {
			"group restore s2: 6 of 6 members failed: ns/ldr-0: 500 Internal Server Error: restore failed: failed to find placeholder container: ListContainers: rpc error: code = Unavailable desc = connection error; ns/wkr-0: " + strings.Repeat("y", 300),
			"group restore s2: 6 of 6 members failed; ns/ldr-0: restore failed: failed to find placeholder container: ListContainers: rpc error: code = Unavailable desc = connection error",
		},
		"short": {"preflight: MPTCP socket", "preflight: MPTCP socket"},
		"member error with newlines": {
			"group checkpoint s1: 2 of 2 members failed: " + member("rank-0", "nvsnap-gpu-suspend suspend: exit status 1: pid=7 load: err out of memory\n(command: x)\n"+strings.Repeat("z", 300)) + "; " + member("rank-1", "x"),
			"group checkpoint s1: 2 of 2 members failed; ns/rank-0: pid=7 load: err out of memory",
		},
	}
	for name, c := range cases {
		if got := reasonSummary(c.in); got != c.want {
			t.Errorf("%s:\n got %q\nwant %q", name, got, c.want)
		}
	}
	if got := reasonSummary("group checkpoint s1: 1 of 1 members failed: ns/p: " + strings.Repeat("é", 400)); len(got) > reasonMax || !utf8.ValidString(got) {
		t.Errorf("summary is %d bytes (valid UTF-8 %v), want at most %d and valid", len(got), utf8.ValidString(got), reasonMax)
	}
}

// A failed configuration's reason says where its record keeps the
// failure's evidence (the failed containers' log scans), within
// reasonMax however long the reason.
func TestConfiguration_ReasonPointsAtTheEvidence(t *testing.T) {
	d := map[string]string{"state": StateRestoreFailed, "reason": strings.Repeat("criu restore: exit status 1 ", 40),
		"restoreEvidence": "{}", "gpushareEvidence": "{}"}
	r := configuration("k1", d, nil).Reason
	want := "(evidence: nvsnap-criu-group-k1 gpushareEvidence, restoreEvidence)"
	if !strings.HasSuffix(r, want) || len(r) > reasonMax || !strings.HasPrefix(r, "criu restore") {
		t.Errorf("reason %q (%d bytes), want it to end %q within %d", r, len(r), want, reasonMax)
	}
	delete(d, "restoreEvidence")
	delete(d, "gpushareEvidence")
	if r := configuration("k1", d, nil).Reason; strings.Contains(r, "evidence") {
		t.Errorf("reason %q points at evidence the record does not have", r)
	}
	if r := configuration("k1", map[string]string{"state": StateComplete, "captureEvidence": "{}"}, nil).Reason; r != "" {
		t.Errorf("a configuration that has not failed has reason %q", r)
	}
}

// A configuration whose restores stalled MaxStalls times says why, the
// last stall, and where its record keeps the evidence; one that stalled
// fewer times is complete and says nothing.
func TestConfiguration_StalledReasonIsTheLastStall(t *testing.T) {
	d := map[string]string{"state": StateComplete, "size": "1", "checkpoint.0": "c",
		"stalls": strconv.Itoa(MaxStalls), "lastStall": "restore did not reach Ready in 10m0s",
		"restoreEvidence": "{}"}
	cfg := configuration("k1", d, nil)
	want := "restore did not reach Ready in 10m0s (evidence: nvsnap-criu-group-k1 restoreEvidence)"
	if cfg.State != StateStalled || cfg.Reason != want {
		t.Errorf("state %q reason %q, want %q and %q", cfg.State, cfg.Reason, StateStalled, want)
	}
	// An earlier restore failure on the record does not hide the stall.
	d["lastRestoreFailure"], d["reason"] = "criu restore: exit status 1", "criu restore: exit status 1"
	if cfg := configuration("k1", d, nil); cfg.Reason != want {
		t.Errorf("with an earlier restore failure: reason %q, want %q", cfg.Reason, want)
	}
	delete(d, "lastRestoreFailure")
	delete(d, "reason")
	d["stalls"] = strconv.Itoa(MaxStalls - 1)
	if cfg := configuration("k1", d, nil); cfg.State != StateComplete || cfg.Reason != "" {
		t.Errorf("below the stall bound: state %q reason %q, want %q and none", cfg.State, cfg.Reason, StateComplete)
	}
}
