// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"errors"
	"testing"
)

// External review of b7e292534 (P2-b): every form a pod's resolver
// expands to a name of the captured pod's namespace (<svc>.<ns>,
// <svc>.<ns>.svc, <svc>.<ns>.svc.<domain>, a pod's
// <host>.<subdomain>.<ns>) is a name of that namespace. In a restore into
// another namespace a service leaf names it in the restored pod's
// namespace, and any other kind refuses: it is never copied. A bare name
// is relative to the pod's own namespace and stays.
func TestRegistrationSchema_EverySearchPathFormOfTheSourceNamespace(t *testing.T) {
	mooncake := func(ep string) func(m map[string]any) {
		return func(m map[string]any) {
			runtimeData(m)["sglang_hicache_mooncake"] = map[string]any{"backend": "mooncake", "kv_events_endpoint": ep}
		}
	}
	endpointOf := func(m map[string]any) any {
		return runtimeData(m)["sglang_hicache_mooncake"].(map[string]any)["kv_events_endpoint"]
	}
	// service: moved to the restored pod's namespace, or kept.
	for ep, want := range map[string]string{
		"tcp://mooncake-master.a:5557":                     "tcp://mooncake-master.b:5557",
		"tcp://mooncake-master.a.svc:5557":                 "tcp://mooncake-master.b.svc:5557",
		"tcp://mooncake-master.a.svc.cluster.local:5557":   "tcp://mooncake-master.b.svc.cluster.local:5557",
		"mooncake-master.a":                                "mooncake-master.b",
		"mooncake-master.a.svc":                            "mooncake-master.b.svc",
		"tcp://MOONCAKE-MASTER.A:5557":                     "tcp://MOONCAKE-MASTER.b:5557",
		"tcp://w-1.workers.a:5557":                         "tcp://w-1.workers.b:5557",
		"tcp://mooncake-master:5557":                       "tcp://mooncake-master:5557",
		"mooncake-master":                                  "mooncake-master",
		"tcp://mooncake-master.other:5557":                 "tcp://mooncake-master.other:5557",
		"tcp://mooncake-master.ab:5557":                    "tcp://mooncake-master.ab:5557",
		"tcp://mooncake-master.a.example.com:5557":         "tcp://mooncake-master.a.example.com:5557",
		"tcp://mooncake-master.a.svcx:5557":                "tcp://mooncake-master.a.svcx:5557",
		"tcp://mooncake-master.a.svc.cluster.local:5557/x": "tcp://mooncake-master.b.svc.cluster.local:5557/x",
		// Review of 2de5a983d, F5: a bracketed host keeps its brackets.
		"tcp://[mooncake-master.a]:5557": "tcp://[mooncake-master.b]:5557",
	} {
		out, err := moveSpec(t, mooncake(ep), "b")
		if err != nil {
			t.Errorf("service %s into b: %v", ep, err)
			continue
		}
		if got := endpointOf(out); got != want {
			t.Errorf("service %s into b = %v, want %s", ep, got, want)
		}
		if out, err := moveSpec(t, mooncake(ep), "a"); err != nil || endpointOf(out) != ep {
			t.Errorf("service %s in its own namespace = %v, %v; want it kept", ep, out, err)
		}
	}
	forms := []string{"mooncake-master.a", "mooncake-master.a.svc", "mooncake-master.a.svc.cluster.local", "MOONCAKE-MASTER.A"}
	// addr and embedded_addr: a host of no member refuses, in any
	// namespace, whatever its form.
	for _, h := range append(forms, "mooncake-master") {
		for name, mut := range map[string]func(m map[string]any){
			"addr": func(m map[string]any) {
				m["data"].(map[string]any)["event_channels"].(map[string]any)["kv"].(map[string]any)["transport"].(map[string]any)["config"].(map[string]any)["endpoint"] = "tcp://" + h + ":34203"
			},
			"embedded_addr": func(m map[string]any) { runtimeData(m)["sglang_worker_group_id"] = "dist_init:tcp://" + h + ":5000" },
		} {
			for _, ns := range []string{"a", "b"} {
				if _, err := moveSpec(t, mut, ns); err == nil {
					t.Errorf("%s naming %s into %s: copied", name, h, ns)
				}
			}
		}
	}
	// data: refused into another namespace, copied in its own.
	for _, h := range append(forms, "mooncake-master.a.", "mooncake-master.a.svc.", "mooncake-master.a.svc.cluster.local.") {
		for _, v := range []string{h, "tcp://" + h + ":5557", "http://" + h + "/x"} {
			mut := func(m map[string]any) { runtimeData(m)["grpc_service"] = v }
			if _, err := moveSpec(t, mut, "b"); !errors.Is(err, errRegistrationSourceNamespace) {
				t.Errorf("data %s into b: %v, want %v", v, err, errRegistrationSourceNamespace)
			}
			if _, err := moveSpec(t, mut, "a"); err != nil {
				t.Errorf("data %s in its own namespace: %v", v, err)
			}
		}
	}
	for _, v := range []string{"mooncake-master", "tcp://mooncake-master:5557", "mooncake-master.ab", "model.a.example.com", "Qwen3.ab c", "/models/.a"} {
		if _, err := moveSpec(t, func(m map[string]any) { runtimeData(m)["grpc_service"] = v }, "b"); err != nil {
			t.Errorf("data %s, no name of the source namespace, into b: %v", v, err)
		}
	}
	// Review of 2de5a983d, F4: the name ends at any byte that cannot
	// continue a host (a query, a separator, white space), not only at a
	// port, a path or a bracket. Data refuses; a service moves or refuses,
	// and is never copied.
	for _, v := range []string{"mooncake-master.a?x", "x=mooncake-master.a;y", "mooncake-master.a,b", "mooncake-master.a\tx", "mooncake-master.a b", "mooncake-master.a.svc;x"} {
		mut := func(m map[string]any) { runtimeData(m)["grpc_service"] = v }
		if _, err := moveSpec(t, mut, "b"); !errors.Is(err, errRegistrationSourceNamespace) {
			t.Errorf("data %q into b: %v, want %v", v, err, errRegistrationSourceNamespace)
		}
		if _, err := moveSpec(t, mut, "a"); err != nil {
			t.Errorf("data %q in its own namespace: %v", v, err)
		}
	}
	for _, ep := range []string{"tcp://mooncake-master.a.svc?x", "mooncake-master.a:5557,other:5558", "tcp://mooncake-master.a;x", "mooncake-master.a b"} {
		out, err := moveSpec(t, mooncake(ep), "b")
		if err != nil {
			continue // refused
		}
		if got, _ := endpointOf(out).(string); got == ep {
			t.Errorf("service %q into b: copied", ep)
		} else if _, names := sourceServiceAt(got, "a"); names {
			t.Errorf("service %q into b = %q: still names the source namespace", ep, got)
		}
	}
}
