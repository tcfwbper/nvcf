// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"bytes"
	"context"
	"strings"
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// TestFirstFailedRunCutScanStaysPartial puts the first failed run's fatal
// line past the scan's byte bound: the scan is cut, so it is not the
// run's whole log. It is not logged as the run's; once the tries are
// spent, its part is logged at Warn, as a part, marked cut.
func TestFirstFailedRunCutScanStaysPartial(t *testing.T) {
	a, cs := fallbackAgent(t)
	line := strings.Repeat("y", tenantLineMax-1) + "\n"
	body := strings.Repeat(line, tenantLogBytes/len(line)+2) + oomLine + "\n"
	a.kubeClient = plantedLogs{Interface: cs, body: body, previous: body}
	var buf bytes.Buffer
	a.log = sinkLogger(&buf)
	ctx := context.Background()
	pod := withLibrary(crashing(enginePod(0), 1, 1))
	pod.OwnerReferences = []metav1.OwnerReference{ownedBy("ReplicaSet", true)}
	if _, err := cs.CoreV1().Pods("fn").Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c := &criuAutoRestorer{a: a}
	c.considerFallback(ctx, pod)
	if fl := firstRunLines(buf.String()); len(fl) != 0 {
		t.Fatalf("a cut scan was logged as the first run's log after one read: %q", fl)
	}
	for i := 0; i < gpushareFirstLogTries+1; i++ {
		c.considerFallback(ctx, pod)
	}
	fl := firstRunLines(buf.String())
	if len(fl) != 1 || !strings.Contains(fl[0], "level=warning") || !strings.Contains(fl[0], "part of it") ||
		!strings.Contains(fl[0], "logCut=") {
		t.Errorf("want the cut part logged once at Warn, as a part, marked cut; got %q", fl)
	}
}
