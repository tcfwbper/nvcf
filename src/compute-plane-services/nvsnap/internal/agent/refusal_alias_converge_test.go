// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// Pass-17 review, finding 3: a refusal is written durably, but its
// companion's alias write fails once, and the instance is released. Once
// the API recovers, every later leader of the namespace is admitted to
// fall back and never reaches captureGroup's settled branch, which used
// to be the only place a missing alias was written: the companion's
// configuration never saw the refusal. A later fallback leader writes it.
func TestRefusalAliasConvergesThroughALaterFallbackLeader(t *testing.T) {
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	scope := fnScope(t, a)
	drv := a.keyDriver(ctx)
	leader := withLibrary(admittedPod(0, 1, time.Second))
	uris := []string{criuURI(leader), "cache://companion"}
	if uris[0] == "" {
		t.Fatal("the leader has no configuration")
	}
	key := criuGroupKeyDriver(instanceConfigURIOf(uris), scope, drv)
	rankAlias := criuGroupConfigMapName(criuGroupKeyDriver(uris[0], scope, drv))
	companionAlias := criuGroupConfigMapName(criuGroupKeyDriver(uris[1], scope, drv))
	broken := true
	cs.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
		if ok && broken && cm.Name == companionAlias {
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		return false, nil, nil
	})
	log := logrus.NewEntry(logrus.New())
	err := c.recordRefusal(ctx, key, scope, drv, uris, 1, leader, "fn-uid", report.Msg(preflightRefusalPrefix+"etcd: MPTCP"), log)
	if !errors.Is(err, errRefusalAliasUnwritten) {
		t.Fatalf("recordRefusal = %v, want the refusal written without the companion's alias", err)
	}
	cms := cs.CoreV1().ConfigMaps(a.criuFailedNamespace())
	if _, err := cms.Get(ctx, companionAlias, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Fatalf("the companion's alias exists (%v): the test did not fail its write", err)
	}
	if cm, err := cms.Get(ctx, rankAlias, metav1.GetOptions{}); err != nil || cm.Data["alias"] != key {
		t.Fatalf("the rank's alias is not written (%v): the later leader could not find the refusal", err)
	}
	// The API recovers; a later leader of the namespace is admitted to
	// fall back on the refusal.
	broken = false
	later := leader.DeepCopy()
	later.Name, later.UID = "engine-0-later", types.UID("later-uid")
	later.Annotations[webhook.FallbackReasonAnnotation] = criuGroupStateFailed
	if c.considerGroupCapture(ctx, later) {
		t.Error("a fallback leader was left undecided")
	}
	cm, err := cms.Get(ctx, companionAlias, metav1.GetOptions{})
	if err != nil || cm.Data["state"] != criuGroupStateAlias || cm.Data["alias"] != key {
		t.Fatalf("the companion's alias = %v (%v), want it to lead to the refusal %s", cm, err, key)
	}
	if d := getRecord(t, a, criuGroupConfigMapName(key)); !isRefusal(d) {
		t.Errorf("the refusal changed: %v", d)
	}
}

// The repair writes only what the refusal's own plan names, and tries
// again on the leader's next event while it cannot.
func TestRefusalAliasRepairRetriesUntilWritten(t *testing.T) {
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	scope := fnScope(t, a)
	drv := a.keyDriver(ctx)
	leader := withLibrary(admittedPod(0, 1, time.Second))
	uris := []string{criuURI(leader), "cache://companion"}
	key := criuGroupKeyDriver(instanceConfigURIOf(uris), scope, drv)
	companionAlias := criuGroupConfigMapName(criuGroupKeyDriver(uris[1], scope, drv))
	fails := 2 // the refusal's own write, then the first repair
	cs.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
		if ok && cm.Name == companionAlias && fails > 0 {
			fails--
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		return false, nil, nil
	})
	_ = c.recordRefusal(ctx, key, scope, drv, uris, 1, leader, "fn-uid", report.Msg(preflightRefusalPrefix+"etcd: MPTCP"), logrus.NewEntry(logrus.New()))
	later := leader.DeepCopy()
	later.Name, later.UID = "engine-0-later", types.UID("later-uid")
	later.Annotations[webhook.FallbackReasonAnnotation] = criuGroupStateFailed
	c.considerGroupCapture(ctx, later)
	cms := cs.CoreV1().ConfigMaps(a.criuFailedNamespace())
	if _, err := cms.Get(ctx, companionAlias, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Fatalf("written on the failing try (%v)", err)
	}
	c.considerGroupCapture(ctx, later) // the leader's next event
	if cm, err := cms.Get(ctx, companionAlias, metav1.GetOptions{}); err != nil || cm.Data["alias"] != key {
		t.Fatalf("the companion's alias = %v (%v) after the leader's next event", cm, err)
	}
}

// The repair writes only aliases that are missing (review): a companion
// alias another configuration's record wrote since (the two share the
// companion's configuration) is left leading there, not repointed on
// every fallback leader. Its key is forgotten with the pod.
func TestRefusalAliasRepairLeavesAnotherRecordsAlias(t *testing.T) {
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	scope := fnScope(t, a)
	drv := a.keyDriver(ctx)
	leader := withLibrary(admittedPod(0, 1, time.Second))
	uris := []string{criuURI(leader), "cache://companion"}
	key := criuGroupKeyDriver(instanceConfigURIOf(uris), scope, drv)
	companionAlias := criuGroupConfigMapName(criuGroupKeyDriver(uris[1], scope, drv))
	broken := true
	cs.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
		if ok && broken && cm.Name == companionAlias {
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		return false, nil, nil
	})
	_ = c.recordRefusal(ctx, key, scope, drv, uris, 1, leader, "fn-uid", report.Msg(preflightRefusalPrefix+"etcd: MPTCP"), logrus.NewEntry(logrus.New()))
	broken = false
	cms := cs.CoreV1().ConfigMaps(a.criuFailedNamespace())
	other := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: companionAlias, Namespace: a.criuFailedNamespace()},
		Data:       map[string]string{"state": criuGroupStateAlias, "alias": "another-configuration", "slot": "1"},
	}
	if _, err := cms.Create(ctx, other, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	later := leader.DeepCopy()
	later.Name, later.UID = "engine-0-later", types.UID("later-uid")
	later.Annotations[webhook.FallbackReasonAnnotation] = criuGroupStateFailed
	c.considerGroupCapture(ctx, later)
	if cm, err := cms.Get(ctx, companionAlias, metav1.GetOptions{}); err != nil || cm.Data["alias"] != "another-configuration" {
		t.Fatalf("the companion's alias = %v (%v): the repair repointed another record's alias", cm, err)
	}
	if _, ok := c.attempted.Load("alias-repair/" + string(later.UID)); !ok {
		t.Fatal("the repair was not recorded done for the pod")
	}
	c.forgetPod(later)
	if _, ok := c.attempted.Load("alias-repair/" + string(later.UID)); ok {
		t.Error("the repair's entry outlives its pod")
	}
}
