// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The worker hold's agent side (design rev 11 §2a): the lease renewal,
// its release when the namespace is decided, and the worker's state file,
// read on its node.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/gorilla/mux"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// nsWorkerHoldLimit bounds how long after its pod was created a worker's
// hold is renewed (nscapture.HoldLimit). Past it, the hold lapses within
// HoldLease even if no decision cleared it (its leader's agent gone).
const nsWorkerHoldLimit = nscapture.HoldLimit

// renewWorkerHold renews pod's hold to HoldLease ahead when HoldRenewEvery
// has passed since it was last set, while the pod is younger than
// nsWorkerHoldLimit. The patch applies only while the hold read is still
// on the pod, so a renewal never brings back a hold a decision cleared.
func (n *nsCapture) renewWorkerHold(ctx context.Context, pod *corev1.Pod) {
	old, ok := pod.Annotations[nscapture.HoldAnnotation]
	if !ok {
		return
	}
	now := time.Now()
	if now.Sub(pod.CreationTimestamp.Time) > nsWorkerHoldLimit {
		return
	}
	if dl, ok := nscapture.HoldDeadline(pod); ok && dl.Sub(now) > nscapture.HoldLease-nscapture.HoldRenewEvery {
		return
	}
	path := "/metadata/annotations/" + strings.ReplaceAll(nscapture.HoldAnnotation, "/", "~1")
	patch, err := json.Marshal([]map[string]string{
		{"op": "test", "path": path, "value": old},
		{"op": "replace", "path": path, "value": nscapture.FormatHold(now.Add(nscapture.HoldLease))},
	})
	if err != nil {
		return
	}
	if _, err := n.a.kubeClient.CoreV1().Pods(pod.Namespace).Patch(ctx, pod.Name, types.JSONPatchType, patch, metav1.PatchOptions{}); err != nil {
		n.a.log.WithError(err).WithField("pod", pod.Namespace+"/"+pod.Name).Debug("namespace capture: worker hold not renewed (released meanwhile, or the patch failed)")
	}
}

// ReleaseWorkers clears the worker hold on every pod of ns that carries it.
func (e *nsEngine) ReleaseWorkers(ctx context.Context, ns string) error {
	pods, err := e.n.a.kubeClient.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{})
	if err != nil {
		return err
	}
	path := "/metadata/annotations/" + strings.ReplaceAll(nscapture.HoldAnnotation, "/", "~1")
	patch, _ := json.Marshal([]map[string]string{{"op": "remove", "path": path}})
	var errs []error
	for i := range pods.Items {
		p := &pods.Items[i]
		if _, ok := p.Annotations[nscapture.HoldAnnotation]; !ok {
			continue
		}
		if _, err := e.n.a.kubeClient.CoreV1().Pods(ns).Patch(ctx, p.Name, types.JSONPatchType, patch, metav1.PatchOptions{}); err != nil {
			errs = append(errs, fmt.Errorf("pod %s: %w", p.Name, err))
		}
	}
	return errors.Join(errs...)
}

// WorkerState reads worker container c's state file: on this node through
// /proc/<pid>/root, on another through that node's agent.
func (e *nsEngine) WorkerState(ctx context.Context, p *corev1.Pod, c string) (nscapture.WorkerState, bool, error) {
	a := e.n.a
	if p.Spec.NodeName == a.config.NodeName {
		return a.localWorkerState(ctx, p.Namespace, p.Name, c)
	}
	base, err := a.peerAgentURL(ctx, p.Spec.NodeName)
	if err != nil {
		return nscapture.WorkerState{}, false, err
	}
	return fetchWorkerState(ctx, base, p.Namespace, p.Name, c)
}

// workerProcBase is the host's /proc as the agent sees it.
var workerProcBase = hostProcBase

func (a *Agent) localWorkerState(ctx context.Context, ns, pod, c string) (nscapture.WorkerState, bool, error) {
	info, err := a.runtime.FindContainerByPod(ctx, ns, pod, c)
	if err != nil {
		return nscapture.WorkerState{}, false, err
	}
	if info == nil || info.PID == 0 {
		return nscapture.WorkerState{}, false, fmt.Errorf("container %s of %s/%s not found", c, ns, pod)
	}
	return workerStateAt(workerProcBase(), int(info.PID))
}

// workerStateAt reads the state file in the root of process pid; present is
// false when there is none.
func workerStateAt(procBase string, pid int) (nscapture.WorkerState, bool, error) {
	b, err := os.ReadFile(filepath.Join(procBase, strconv.Itoa(pid), "root", nscapture.WorkerStateDir, nscapture.WorkerStateFile))
	if errors.Is(err, fs.ErrNotExist) {
		return nscapture.WorkerState{}, false, nil
	}
	if err != nil {
		return nscapture.WorkerState{}, false, err
	}
	st, err := nscapture.ParseWorkerState(b)
	if err != nil {
		return nscapture.WorkerState{}, false, fmt.Errorf("worker state: %w", err)
	}
	return st, true, nil
}

// workerStateReply is the peer answer: the state, or none written.
type workerStateReply struct {
	Present bool                  `json:"present"`
	State   nscapture.WorkerState `json:"state"`
}

// workerStateHandler answers a peer agent with the state of a worker
// container of this node (?container=).
func (a *Agent) workerStateHandler(w http.ResponseWriter, r *http.Request) {
	v := mux.Vars(r)
	st, present, err := a.localWorkerState(r.Context(), v["namespace"], v["pod"], r.URL.Query().Get("container"))
	if err != nil {
		failErr(w, http.StatusInternalServerError, err, codeInternal)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(workerStateReply{Present: present, State: st})
}

func fetchWorkerState(ctx context.Context, base, ns, pod, c string) (nscapture.WorkerState, bool, error) {
	ctx, cancel := context.WithTimeout(ctx, peersTimeout)
	defer cancel()
	u := fmt.Sprintf("%s/v1/pods/%s/%s/worker-state?container=%s", base, url.PathEscape(ns), url.PathEscape(pod), url.QueryEscape(c))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nscapture.WorkerState{}, false, err
	}
	resp, err := fabricHTTPClient.Do(req)
	if err != nil {
		return nscapture.WorkerState{}, false, err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
	if resp.StatusCode != http.StatusOK {
		return nscapture.WorkerState{}, false, peerBodyFailure(ctx, "worker-state", resp.StatusCode, b)
	}
	var out workerStateReply
	if err := json.Unmarshal(b, &out); err != nil {
		return nscapture.WorkerState{}, false, err
	}
	return out.State, out.Present, nil
}
