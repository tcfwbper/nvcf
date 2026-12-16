// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"sync"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
)

// Allowed reports whether the agent runs only because of the escape hatch
// (--allow-data-on-image-fs): its data is on the image filesystem, or it
// could not tell. Later changes read it to keep bulk work off such nodes.
func (v DataFSVerdict) Allowed() bool {
	return v.Result == DataFSOnImageAllowed || v.Result == DataFSUnknownAllowed
}

// DataFSEventReason is the reason of the node event a blocked verdict v
// records: NvsnapPrivateDirUnsafe for a private directory the agent cannot
// use, NvsnapDataOnImageFS otherwise.
func DataFSEventReason(v DataFSVerdict) string {
	if v.Result == DataFSPrivateDirUnsafe {
		return eventPrivateDirUnsafe.String()
	}
	return eventDataFSBlocked.String()
}

// RecordDataFSBlockedEvent records a Warning Event on the node when the
// guard blocks the agent. A blocked agent runs nothing, so its refusal must
// reach the cluster without it: the startup log, nvsnap_agent_data_fs_check
// on the blocked agent's /metrics, and this event, which `kubectl describe
// node` and `kubectl get events` show even when nothing scrapes a pod that
// is not ready. It is written once, at startup.
func RecordDataFSBlockedEvent(ctx context.Context, kc kubernetes.Interface, node string, v DataFSVerdict) error {
	if node == "" {
		return errors.New("no node name (NODE_NAME unset)")
	}
	// The verdict's reason names paths and can carry what a mount's
	// options held: it is kept in the tool log on the node, and the event
	// names it.
	msg := dataFSFailure(v).Safe().Cut(eventMessageMax)
	now := metav1.NewTime(time.Now())
	ev := &corev1.Event{
		ObjectMeta: metav1.ObjectMeta{GenerateName: node + ".nvsnap-data-fs.", Namespace: metav1.NamespaceDefault},
		// Nodes are cluster-scoped; the kubelet records their events in
		// "default" with the node's name as UID, and so does this.
		InvolvedObject: corev1.ObjectReference{Kind: "Node", Name: node, UID: types.UID(node)},
		Reason:         DataFSEventReason(v),
		Message:        msg.String(),
		Type:           corev1.EventTypeWarning,
		Source:         corev1.EventSource{Component: "nvsnap-agent", Host: node},
		FirstTimestamp: now,
		LastTimestamp:  now,
		Count:          1,
	}
	_, err := kc.CoreV1().Events(metav1.NamespaceDefault).Create(ctx, ev, metav1.CreateOptions{})
	return err
}

// RecoverWhileBlocked releases what an earlier run of the agent left
// behind, for an agent the data filesystem guard blocks: pods it held
// frozen for a capture are thawed (invariant: every hold is released on
// every path, an agent restart included), and pods whose dump it cut short
// are deleted for their controllers to replace, in the background while
// the blocked agent serves. It starts no capture or restore. kc may be nil;
// interrupted dumps are then left for a later run with a client.
func RecoverWhileBlocked(ctx context.Context, cfg Config, kc kubernetes.Interface, log *logrus.Entry) {
	a := &Agent{config: cfg, kubeClient: kc, log: log.Logger}
	a.recoverPodHolds(log.WithField("subsys", "pod-hold"))
	if kc != nil {
		go a.recoverInterruptedSources(ctx, log.WithField("subsys", "capture-marker"))
	}
}

// dataFSFailure is the blocked verdict v as a Failure: DATA_FS_BLOCKED,
// its result, and the tool log keeping the verdict whole (its reason, its
// directories), written once per verdict.
func dataFSFailure(v DataFSVerdict) report.Failure {
	dataFSLogOnce.Do(func() {
		if b, err := json.Marshal(v); err == nil {
			dataFSLogRef = toollog.WriteBytes(context.Background(), "data-fs", b)
		}
	})
	f := report.Fail(codeDataFSBlocked, report.Msg("nvsnap-agent will not run ("), dataFSResult(v.Result), report.Msg(")"))
	if !dataFSLogRef.IsZero() {
		f.Refs = []report.LogRef{dataFSLogRef}
		f.Detail = report.Join(f.Detail, dataFSLogRef.Safe())
	}
	return f
}

var (
	dataFSLogOnce sync.Once
	dataFSLogRef  report.LogRef
)

// dataFSResult is a verdict's result as Safe text.
func dataFSResult(r string) report.Safe {
	switch r {
	case DataFSOK:
		return report.Msg(DataFSOK)
	case DataFSShared:
		return report.Msg(DataFSShared)
	case DataFSOnImage:
		return report.Msg(DataFSOnImage)
	case DataFSOnImageAllowed:
		return report.Msg(DataFSOnImageAllowed)
	case DataFSUnknown:
		return report.Msg(DataFSUnknown)
	case DataFSUnknownAllowed:
		return report.Msg(DataFSUnknownAllowed)
	case DataFSPrivateDirUnsafe:
		return report.Msg(DataFSPrivateDirUnsafe)
	}
	return report.Msg("other")
}
