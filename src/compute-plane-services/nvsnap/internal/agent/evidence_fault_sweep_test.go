// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A fault-injection sweep over the record writes and API reads the
// failure-evidence paths make: each write is made to land and then fail
// (503 then 401, 503 then 409, 409, NotFound) or not to land (500 on its
// read), and each read fails with a 500. The record is checked after:
// what it held before stays, evidence is there whenever the write
// landed, and a write reported done landed.

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

// recordFault is a fault on the group record's API calls.
type recordFault string

const (
	faultLands503Then401 recordFault = "lands, 503; the retry's read 401"
	faultLands503Then409 recordFault = "lands, 503; the retry's write 409"
	faultLands409        recordFault = "lands, 409"
	faultLandsNotFound   recordFault = "lands, NotFound"
	faultRead500         recordFault = "500 on every read"
)

var allRecordFaults = []recordFault{faultLands503Then401, faultLands503Then409, faultLands409, faultLandsNotFound, faultRead500}

// injectRecordFault makes cs's ConfigMap writes and reads fail as f says.
// A write that lands is applied to the tracker before its error. It
// reports whether a write landed.
func injectRecordFault(t *testing.T, cs *fake.Clientset, f recordFault) *atomic.Bool {
	t.Helper()
	gr := schema.GroupResource{Resource: "configmaps"}
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	var landed atomic.Bool
	var writes atomic.Int32
	land := func(verb, ns string, obj runtime.Object) error {
		cm := obj.(*corev1.ConfigMap).DeepCopy()
		cm.Namespace = ns
		if verb == "create" {
			return cs.Tracker().Create(gvr, cm, ns)
		}
		return cs.Tracker().Update(gvr, cm, ns)
	}
	for _, verb := range []string{"create", "update"} {
		verb := verb
		cs.PrependReactor(verb, "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
			if f == faultRead500 {
				return false, nil, nil
			}
			obj := action.(interface{ GetObject() runtime.Object }).GetObject()
			name := obj.(*corev1.ConfigMap).Name
			if writes.Add(1) > 1 {
				if f == faultLands503Then409 {
					return true, nil, apierrors.NewConflict(gr, name, errors.New("synthetic conflict"))
				}
				return false, nil, nil
			}
			if err := land(verb, action.GetNamespace(), obj); err != nil {
				return true, nil, err
			}
			landed.Store(true)
			switch f {
			case faultLands503Then401, faultLands503Then409:
				return true, nil, apierrors.NewServiceUnavailable("synthetic: landed, then 503")
			case faultLands409:
				return true, nil, apierrors.NewConflict(gr, name, errors.New("synthetic: landed, then 409"))
			default:
				return true, nil, apierrors.NewNotFound(gr, name)
			}
		})
	}
	cs.PrependReactor("get", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		switch {
		case f == faultRead500:
			return true, nil, apierrors.NewInternalError(errors.New("synthetic 500"))
		case f == faultLands503Then401 && landed.Load():
			return true, nil, apierrors.NewUnauthorized("synthetic 401")
		}
		return false, nil, nil
	})
	return &landed
}

// fastRecordRetry makes updateGroupRecord's retries short and bounded.
func fastRecordRetry(t *testing.T) {
	oldT, oldR := groupRecordWriteTimeout, groupRecordRetry
	groupRecordWriteTimeout = time.Second
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Millisecond, 5*time.Millisecond, 300*time.Millisecond
	t.Cleanup(func() { groupRecordWriteTimeout, groupRecordRetry = oldT, oldR })
}

// sweepRecord is a committed group record of a failed capture: what it
// holds must survive every write to it.
func sweepRecord(state string) map[string]string {
	return map[string]string{"state": state, "checkpoint.0": "ck-committed", "startedAt": "2026-12-14T00:00:00Z",
		groupAgentBundleKey: fbBundle}
}

func checkSweep(t *testing.T, site string, f recordFault, before, after map[string]string, evidenceKey string, landed bool, err error) {
	t.Helper()
	for _, k := range []string{"checkpoint.0", "startedAt"} {
		if before[k] != "" && after[k] != before[k] {
			t.Errorf("%s, %s: committed %s %q became %q", site, f, k, before[k], after[k])
		}
	}
	if landed && !strings.Contains(after[evidenceKey], "SWEEPEVIDENCE") {
		t.Errorf("%s, %s: the write landed but the record has no evidence: %v", site, f, after)
	}
	if !landed && after[evidenceKey] != "" {
		t.Errorf("%s, %s: evidence on a record no write landed on", site, f)
	}
	if err == nil && !landed && f != faultRead500 {
		t.Errorf("%s, %s: reported done, nothing landed", site, f)
	}
	if f == faultRead500 && err == nil {
		t.Errorf("%s, %s: reported done with every read failing", site, f)
	}
	tokens := 0
	for k := range after {
		if strings.HasPrefix(k, groupWritePrefix) {
			tokens++
		}
	}
	if tokens > 1 {
		t.Errorf("%s, %s: %d writes recorded for one call", site, f, tokens)
	}
}

func sweepRecordData(t *testing.T, cs *fake.Clientset, a *Agent, key string) map[string]string {
	t.Helper()
	obj, err := cs.Tracker().Get(corev1.SchemeGroupVersion.WithResource("configmaps"), a.criuFailedNamespace(), criuGroupConfigMapName(key))
	if err != nil {
		return nil
	}
	return obj.(*corev1.ConfigMap).Data
}

// The evidence writes: the gpushare mark (an existing record, and one it
// creates), its clear, and the restore evidence (withRestoreEvidence, the
// change of criu_group.go's restore-failure writes and restored_watch.go's
// GPU-fault write).
func TestEvidenceWriteSweep(t *testing.T) {
	fastRecordRetry(t)
	evidence := report.Msg("SWEEPEVIDENCE")
	sites := map[string]struct {
		record      map[string]string // nil: no record
		evidenceKey string
		write       func(ctx context.Context, c *criuAutoRestorer, key string) error
	}{
		"markGPUShareFailed, existing record": {sweepRecord(criuGroupStateFailed), groupGPUShareEvidenceKey,
			func(ctx context.Context, c *criuAutoRestorer, key string) error {
				_, err := c.markGPUShareFailed(ctx, key, fbBundle, report.Msg("exit 1"), evidence, enginePod(0), 0)
				return err
			}},
		"markGPUShareFailed, record created": {nil, groupGPUShareEvidenceKey,
			func(ctx context.Context, c *criuAutoRestorer, key string) error {
				_, err := c.markGPUShareFailed(ctx, key, fbBundle, report.Msg("exit 1"), evidence, enginePod(0), 0)
				return err
			}},
		"clearGPUShareFailed": {sweepRecord(criuGroupStateGPUShareFailed), groupFallbackEvidenceKey,
			func(ctx context.Context, c *criuAutoRestorer, key string) error {
				cleared, err := c.clearGPUShareFailed(ctx, key, fbBundle, report.Msg("exit 1"), evidence)
				if err == nil && !cleared {
					return errors.New("not cleared")
				}
				return err
			}},
		"withRestoreEvidence": {sweepRecord(criuGroupStateFailed), groupRestoreEvidenceKey,
			func(ctx context.Context, c *criuAutoRestorer, key string) error {
				return c.updateGroupRecord(ctx, key, withRestoreEvidence(evidence, func(d map[string]string) bool {
					setFailure(d, groupLastRestoreFailureKey, report.Msg("restore failed"))
					return true
				}))
			}},
	}
	for site, s := range sites {
		for _, f := range allRecordFaults {
			a, cs := fallbackAgent(t)
			key := fnKey(t, a)
			if s.record != nil {
				if _, err := cs.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(context.Background(), &corev1.ConfigMap{
					ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Namespace: a.criuFailedNamespace()},
					Data:       s.record}, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
			}
			landed := injectRecordFault(t, cs, f)
			err := s.write(context.Background(), a.criuRestorer(), key)
			checkSweep(t, site, f, s.record, sweepRecordData(t, cs, a, key), s.evidenceKey, landed.Load(), err)
			t.Logf("%s | %s | landed %v | err %v", site, f, landed.Load(), err)
		}
	}
}

// Each API read the evidence makes fails with a 500: the pod read back
// (currentPods, the scans' samePod and liveRestartCount), its events
// (podEvents) and its log (scanTenantLog). The evidence is still made,
// and a scan whose read failed carries its error or is unverified, never
// signatures of a run it did not read.
func TestEvidenceReadSweep(t *testing.T) {
	for _, read := range []string{"get pods", "list events", "get pods/log"} {
		a, cs := fallbackAgent(t)
		pod := createdPod(t, cs, withLibrary(crashing(enginePod(0), 2, 137)))
		verb, res, _ := strings.Cut(read, " ")
		res, sub, _ := strings.Cut(res, "/")
		var calls atomic.Int32
		cs.PrependReactor(verb, res, func(action k8stesting.Action) (bool, runtime.Object, error) {
			if action.GetSubresource() != sub {
				return false, nil, nil
			}
			calls.Add(1)
			return true, nil, apierrors.NewInternalError(errors.New("synthetic 500"))
		})
		logged := false
		withLogs(a, func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
			logged = true
			if sub == "log" {
				calls.Add(1)
				return nil, apierrors.NewInternalError(errors.New("synthetic 500"))
			}
			return []byte(oomLine + "\n"), nil
		})
		l := logrus.New()
		l.SetOutput(&bytes.Buffer{})
		raw := a.gpushareFailureEvidence(context.Background(), pod, logrus.NewEntry(l))
		if raw.IsZero() {
			t.Errorf("%s 500: no evidence", read)
			continue
		}
		var e gpushareEvidence
		if err := decodeReport([]byte(raw.String()), &e); err != nil {
			t.Fatalf("%s 500: evidence %q: %v", read, raw.String(), err)
		}
		if calls.Load() == 0 {
			t.Errorf("%s 500: the fault was never hit", read)
		}
		for _, s := range e.LogScans {
			if read != "list events" && len(s.Signatures) > 0 && !s.Pointer.Unverified {
				t.Errorf("%s 500: scan %+v keeps signatures as the run's", read, s)
			}
		}
		t.Logf("%s 500 | %d calls | log read %v | scans %+v", read, calls.Load(), logged, e.LogScans)
	}
}

// A first failed run whose log cannot be read (every log read fails) is
// read at most gpushareFirstLogTries times over 50 of its pod's events,
// and leaves nothing pending.
func TestFirstFailedRunLog_PersistentFailureBounded(t *testing.T) {
	a, cs := fallbackAgent(t)
	pod := createdPod(t, cs, withLibrary(crashing(enginePod(0), 1, 137)))
	var reads atomic.Int32
	withLogs(a, func(context.Context, string, string, *corev1.PodLogOptions) ([]byte, error) {
		reads.Add(1)
		return nil, apierrors.NewInternalError(errors.New("synthetic 500"))
	})
	l := logrus.New()
	l.SetOutput(&bytes.Buffer{})
	a.log = l
	c := a.criuRestorer()
	entries := func() int {
		n := 0
		c.attempted.Range(func(any, any) bool { n++; return true })
		return n
	}
	var after3 int
	for i := 0; i < 50; i++ {
		c.logFirstFailedRun(context.Background(), pod)
		if i == gpushareFirstLogTries-1 {
			after3 = entries()
		}
	}
	if got := reads.Load(); got > 2*gpushareFirstLogTries*int32(gpushareFirstLogTries) {
		t.Errorf("%d log reads over 50 events, want at most %d tries' worth", got, gpushareFirstLogTries)
	}
	if entries() != after3 {
		t.Errorf("pending entries %d after 50 events, %d after %d: not flat", entries(), after3, gpushareFirstLogTries)
	}
	t.Logf("50 events: %d log reads, %d attempted entries", reads.Load(), entries())
}
