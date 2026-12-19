// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The CRIU driver gate (docs/design/CRIU-CAPTURE-FALLBACK.md §2.8).
//
// A driver older than CRIUMinDriverMajor cannot restore every workload:
// driver 580 cannot restore multicast (NVLS) objects, which tensor-parallel
// engines on NVSwitch systems use (docs/design/GPUSHARE.md, Requirements
// and limits). And a capture is restored only under the driver major it
// was taken with.
//
// Each agent reads its node's driver when it starts and stamps the major
// on its own pod (DriverMajorAnnotation). Admission does not know which
// node a pod will run on, so it goes by every GPU node's: CRIU serves a
// configuration only when every agent that reports a driver reports the
// same major, and that major is at least the minimum. Otherwise a GPU pod
// falls back to the cachedir (reason "driver"), a companion starts cold,
// and nothing is captured with CRIU. The major is part of the group record
// key (criuGroupKeyDriver) and is kept in the record, so a capture is
// never restored under another driver. With no agent reporting a driver
// (an agent build before this one), nothing changes.
//
// Holding a pod for its capture needs more: a held pod waits on a capture
// only an eligible node runs, so admission holds one only when the view is
// known to be complete (driverHoldable). Every agent must report, and
// every GPU node in the agent's placement must have a driver report.
// Otherwise the pod starts cold, unheld.

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/types"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

const (
	// DriverMajorAnnotation is the NVIDIA driver major of the agent's
	// node, on the agent's own pod.
	DriverMajorAnnotation = "nvsnap.io/driver-major"

	// DriverNoGPU is DriverMajorAnnotation on an agent whose node has no
	// GPUs: it has reported, and reports no driver.
	DriverNoGPU = "none"

	// DefaultCRIUMinDriverMajor is the oldest driver major CRIU serves:
	// 610 restores multicast objects, 580 does not.
	DefaultCRIUMinDriverMajor = 610

	// recordDriverKey is the driver major a group record was captured
	// under.
	recordDriverKey = "driver"

	driverViewTTL = time.Minute
)

// Variables for tests.
var (
	nvidiaVersionFile = "/proc/driver/nvidia/version"
	serviceAccountNS  = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
	driverReportRetry = 30 * time.Second
	// driverReportRefresh is how often a reported driver is read again.
	driverReportRefresh = time.Minute
)

// "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  610.57.04  Release Build ..."
var nvrmVersion = regexp.MustCompile(`^NVRM version:.*?\s(\d{3,})\.\d+(?:\.\d+)?\s`)

// parseDriverMajor is the driver major in the first line of
// /proc/driver/nvidia/version; 0 when it has none.
func parseDriverMajor(text string) int {
	line, _, _ := strings.Cut(text, "\n")
	m := nvrmVersion.FindStringSubmatch(line + " ")
	if m == nil {
		return 0
	}
	n, _ := strconv.Atoi(m[1])
	return n
}

// nodeDriverMajor is the driver major of the agent's node: from the
// kernel module, else from the GPU feature labels on its node; 0 when it
// has none. gpuNode reports a node with GPUs (capacity or the GPU feature
// label), whose driver may not be loaded yet. err is a failed node read.
func (a *Agent) nodeDriverMajor(ctx context.Context) (major int, gpuNode bool, err error) {
	if b, rerr := os.ReadFile(nvidiaVersionFile); rerr == nil {
		if n := parseDriverMajor(string(b)); n > 0 {
			a.ownDriver.Store(int64(n))
			return n, true, nil
		}
	}
	if a.kubeClient == nil || a.config.NodeName == "" {
		return 0, false, nil
	}
	node, err := a.kubeClient.CoreV1().Nodes().Get(ctx, a.config.NodeName, metav1.GetOptions{})
	if err != nil {
		return 0, false, err
	}
	major, gpuNode = nodeDriverInfo(node)
	if major > 0 {
		a.ownDriver.Store(int64(major))
	}
	return major, gpuNode, nil
}

// nodeDriverInfo uses the same GPU evidence for reporting and for checking
// coverage, including the chart's affinity labels before the device plugin
// advertises capacity.
func nodeDriverInfo(node *corev1.Node) (major int, gpuNode bool) {
	major, _ = strconv.Atoi(node.Labels["nvidia.com/cuda.driver.major"])
	capacity := node.Status.Capacity["nvidia.com/gpu"]
	allocatable := node.Status.Allocatable["nvidia.com/gpu"]
	return major, major > 0 || !capacity.IsZero() || !allocatable.IsZero() ||
		node.Labels["nvidia.com/gpu.present"] == "true" || node.Labels["cloud.google.com/gke-gpu"] == "true" ||
		node.Labels["feature.node.kubernetes.io/pci-10de.present"] == "true"
}

// agentNamespace is the namespace the agents run in.
func (a *Agent) agentNamespace() string {
	if b, err := os.ReadFile(serviceAccountNS); err == nil {
		if ns := strings.TrimSpace(string(b)); ns != "" {
			return ns
		}
	}
	return a.criuFailedNamespace()
}

// startDriverReport stamps the node's driver major on the agent's own pod,
// trying again until it has, then reads it again every
// driverReportRefresh: a node drained for a driver upgrade keeps its
// agent pod (a DaemonSet's), which must then report the new driver.
func (a *Agent) startDriverReport(ctx context.Context) {
	if a.kubeClient == nil || a.config.NodeName == "" {
		return
	}
	go func() {
		for {
			wait := driverReportRefresh
			if done, err := a.reportDriver(ctx); !done {
				a.log.WithError(err).Warn("driver report: cannot stamp the node's driver on this agent's pod; trying again")
				wait = driverReportRetry
			}
			select {
			case <-ctx.Done():
				return
			case <-time.After(wait):
			}
		}
	}()
}

// reportDriver stamps the node's driver major on the agent's pod. done is
// true once it has, or when there is nothing to stamp.
func (a *Agent) reportDriver(ctx context.Context) (done bool, err error) {
	major, gpuNode, err := a.nodeDriverMajor(ctx)
	switch {
	case err != nil:
		return false, err
	case major == 0 && gpuNode:
		// Its driver is not loaded yet (the agent can start before the
		// GPU operator): a GPU node must report, or the gate misses it.
		return false, fmt.Errorf("node %s has GPUs but no driver loaded yet", a.config.NodeName)
	}
	stamp := strconv.Itoa(major)
	if major == 0 {
		stamp = DriverNoGPU
	}
	pods := a.kubeClient.CoreV1().Pods(a.agentNamespace())
	list, err := pods.List(ctx, metav1.ListOptions{LabelSelector: agentLabelSelector, FieldSelector: "spec.nodeName=" + a.config.NodeName})
	if err != nil {
		return false, err
	}
	patch := fmt.Sprintf(`{"metadata":{"annotations":{%q:%q}}}`, DriverMajorAnnotation, stamp)
	stamped, patched := 0, 0
	for i := range list.Items {
		p := &list.Items[i]
		if p.DeletionTimestamp != nil || p.Spec.NodeName != a.config.NodeName {
			continue
		}
		if p.Annotations[DriverMajorAnnotation] != stamp {
			if _, err := pods.Patch(ctx, p.Name, types.MergePatchType, []byte(patch), metav1.PatchOptions{}); err != nil {
				return false, err
			}
			patched++
		}
		stamped++
	}
	if stamped == 0 {
		return false, fmt.Errorf("no agent pod on node %s", a.config.NodeName)
	}
	if patched > 0 {
		a.log.WithField("driverMajor", stamp).Info("driver report: stamped this node's driver on the agent's pod")
	}
	return true, nil
}

// clusterDriver is the drivers the agents report.
type clusterDriver struct {
	// Majors are the distinct majors reported, ascending.
	Majors []int
}

// Major is the one major every reporting agent has; 0 when none report
// or they differ. It keys the group records.
func (d clusterDriver) Major() int {
	if len(d.Majors) != 1 {
		return 0
	}
	return d.Majors[0]
}

// Gate is why the drivers keep CRIU from serving, "" when they do not:
// several majors, or one older than min. No reports keep nothing.
func (d clusterDriver) Gate(min int) string {
	switch {
	case len(d.Majors) == 0:
		return ""
	case len(d.Majors) > 1:
		s := make([]string, len(d.Majors))
		for i, m := range d.Majors {
			s[i] = strconv.Itoa(m)
		}
		return "the GPU nodes run driver majors " + strings.Join(s, ", ") + "; a CRIU capture restores only under the driver it was taken with"
	case d.Majors[0] < min:
		return fmt.Sprintf("the GPU nodes run driver %d; CRIU needs %d or later", d.Majors[0], min)
	}
	return ""
}

// driverView caches the cluster's drivers for driverViewTTL.
type driverView struct {
	mu       sync.Mutex
	at       time.Time
	failedAt time.Time
	view     clusterDriver
	ok       bool
	// unreported is the agents of the last read that have not reported
	// their node's driver yet.
	unreported []string
	// Check node coverage only if admission would otherwise hold a pod.
	// Restores don't need it.
	checkNodes func() string
}

// clusterDriver returns the drivers the agents report, cached for
// driverViewTTL. On a failed read it returns the last view read, else
// none (nothing gated, keys as before).
func (a *Agent) clusterDriver(ctx context.Context) clusterDriver {
	v := &a.drivers
	v.mu.Lock()
	if (v.ok || !v.failedAt.IsZero()) && time.Since(maxTime(v.at, v.failedAt)) < driverViewTTL {
		view := v.view
		v.mu.Unlock()
		return a.withOwnDriver(view)
	}
	v.mu.Unlock()
	if a.kubeClient == nil {
		return a.withOwnDriver(clusterDriver{})
	}
	// Not under the lock, and bounded: admissions wait on it.
	lctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
	defer cancel()
	list, err := a.kubeClient.CoreV1().Pods(a.agentNamespace()).List(lctx, metav1.ListOptions{LabelSelector: agentLabelSelector})
	if err != nil {
		v.mu.Lock()
		v.failedAt = time.Now() // tried again after the TTL, not per admission
		view := v.view
		v.mu.Unlock()
		a.log.WithError(err).Warn("driver gate: cannot list the agents to read their drivers; using the last view and this node's driver")
		return a.withOwnDriver(view)
	}
	seen := map[int]bool{}
	reported := make(map[string]bool, len(list.Items))
	var unreported []string
	for i := range list.Items {
		p := &list.Items[i]
		if p.DeletionTimestamp != nil || p.Status.Phase == corev1.PodFailed || p.Status.Phase == corev1.PodSucceeded {
			continue
		}
		stamp := p.Annotations[DriverMajorAnnotation]
		if n, err := strconv.Atoi(stamp); err == nil && n > 0 {
			seen[n] = true
			reported[p.Spec.NodeName] = true
		} else if stamp != DriverNoGPU {
			unreported = append(unreported, p.Name)
		}
	}
	sort.Strings(unreported)
	view := clusterDriver{}
	for n := range seen {
		view.Majors = append(view.Majors, n)
	}
	sort.Ints(view.Majors)
	v.mu.Lock()
	if v.ok && fmt.Sprint(view.Majors) != fmt.Sprint(v.view.Majors) {
		a.log.WithFields(logrus.Fields{"was": v.view.Majors, "now": view.Majors}).Info("driver gate: the GPU nodes' drivers changed")
	}
	if fmt.Sprint(unreported) != fmt.Sprint(v.unreported) && len(unreported) > 0 {
		a.log.WithField("agents", unreported).Info("driver gate: agents have not reported their node's driver; no pod is held for a capture until they have")
	}
	v.view, v.at, v.ok, v.failedAt, v.unreported = view, time.Now(), true, time.Time{}, unreported
	v.checkNodes = sync.OnceValue(func() string { return a.missingDriverReport(reported) })
	v.mu.Unlock()
	return a.withOwnDriver(view)
}

// withOwnDriver adds this node's driver to view: known before its stamp
// is, and when the agents cannot be read.
func (a *Agent) withOwnDriver(view clusterDriver) clusterDriver {
	own := int(a.ownDriver.Load())
	if own <= 0 {
		return view
	}
	for _, m := range view.Majors {
		if m == own {
			return view
		}
	}
	out := clusterDriver{Majors: append(append([]int(nil), view.Majors...), own)}
	sort.Ints(out.Majors)
	return out
}

func maxTime(a, b time.Time) time.Time {
	if a.After(b) {
		return a
	}
	return b
}

// seedDrivers sets the cluster's drivers as read now: for tests.
func (a *Agent) seedDrivers(majors ...int) {
	a.drivers.mu.Lock()
	defer a.drivers.mu.Unlock()
	a.drivers.view, a.drivers.at, a.drivers.ok = clusterDriver{Majors: majors}, time.Now(), true
	a.drivers.failedAt, a.drivers.unreported, a.drivers.checkNodes = time.Time{}, nil, nil
}

// criuMinDriverMajor is the configured minimum, or the default.
func (a *Agent) criuMinDriverMajor() int {
	if a.config.CRIUMinDriverMajor > 0 {
		return a.config.CRIUMinDriverMajor
	}
	return DefaultCRIUMinDriverMajor
}

// driverGate is why the cluster's drivers keep CRIU from serving, "" when
// they do not.
func (a *Agent) driverGate(ctx context.Context) string {
	return a.clusterDriver(ctx).Gate(a.criuMinDriverMajor())
}

// driverHoldable returns why a first capture may not hold its pods.
func (a *Agent) driverHoldable(ctx context.Context) string {
	a.clusterDriver(ctx)
	// A concurrent refresh can replace the view. Take its drivers and
	// coverage together, and do no API calls with the cache locked.
	v := &a.drivers
	v.mu.Lock()
	view, unreported, check := v.view, v.unreported, v.checkNodes
	ok := v.ok && v.failedAt.IsZero()
	v.mu.Unlock()
	switch {
	case !ok || check == nil:
		return "the agents' drivers cannot be read"
	case len(unreported) > 0:
		return "agents " + strings.Join(unreported, ", ") + " have not reported their node's driver"
	}
	if why := a.withOwnDriver(view).Gate(a.criuMinDriverMajor()); why != "" {
		return why
	}
	return check()
}

// A successful agent list can omit a GPU node between DaemonSet pods.
// A report of "none" also cannot cover a node that now advertises GPUs.
func (a *Agent) missingDriverReport(reported map[string]bool) string {
	// Bound the shared read independently of the first caller.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	nodes, err := a.kubeClient.CoreV1().Nodes().List(ctx, metav1.ListOptions{})
	if err != nil {
		return "cannot list nodes: " + err.Error()
	}
	for i := range nodes.Items {
		node := &nodes.Items[i]
		if reported[node.Name] {
			continue
		}
		if _, gpu := nodeDriverInfo(node); !gpu {
			continue
		}
		if a.config.Webhook.AgentPlacement != "" {
			// Match the selector and required affinity by name and labels.
			// Ignore taints: a pending pod can land here when a taint
			// lifts, without going through admission a second time.
			placed, err := a.placesAgent(&corev1.Node{ObjectMeta: node.ObjectMeta})
			if err != nil {
				return err.Error()
			}
			if !placed {
				continue
			}
		}
		return "no driver report for GPU node " + node.Name
	}
	return ""
}

// keyDriver is the driver major group record keys are made with now.
func (a *Agent) keyDriver(ctx context.Context) int {
	return a.clusterDriver(ctx).Major()
}

// criuGroupKeyDriver is the group record key of a configuration in a
// tenant scope under driver major driver; 0 is the key without a driver
// (no agent reports one, or they differ).
func criuGroupKeyDriver(cacheURI, scope string, driver int) string {
	if driver <= 0 {
		return criuGroupKey(cacheURI, scope)
	}
	return criuGroupKey(cacheURI, scope+"\x00driver="+strconv.Itoa(driver))
}

// recordDriver is the driver major group record data d was captured
// under; 0 for none recorded.
func recordDriver(d map[string]string) int {
	n, _ := strconv.Atoi(d[recordDriverKey])
	return n
}

// driverMismatch is why this node may not restore from group record key:
// its driver major is not the one the capture was taken under (a pod
// admitted before a node of another driver joined, or before the agents'
// view caught up). "" when it may, or when either is unknown.
func (c *criuAutoRestorer) driverMismatch(ctx context.Context, key string) string {
	if key == "" {
		return ""
	}
	d, err := c.a.groupRecordData(ctx, key)
	if err != nil && !apierrors.IsNotFound(err) {
		return "cannot read the capture's driver"
	}
	want := recordDriver(d)
	if want == 0 {
		return ""
	}
	own := int(c.a.ownDriver.Load())
	if own == 0 {
		own, _, err = c.a.nodeDriverMajor(ctx)
		if err != nil {
			return "cannot read this node's driver"
		}
	}
	if own == 0 || own == want {
		return ""
	}
	return fmt.Sprintf("this node runs driver %d; the capture was taken under %d", own, want)
}

// groupDriverMismatch is driverMismatch for a group restore: why ranks
// may not be restored from group record key, because the node one of them
// runs on reports another driver major than the capture's. Each rank is
// restored on its own node, so the leader's driver alone does not answer
// for the others: a node's driver is the one its agent stamps on its pod
// (DriverMajorAnnotation), this node's its own. "" when every rank may,
// or when the record's driver or a node's is unknown.
func (c *criuAutoRestorer) groupDriverMismatch(ctx context.Context, key string, ranks []*corev1.Pod) string {
	if key == "" {
		return ""
	}
	d, err := c.a.groupRecordData(ctx, key)
	if err != nil && !apierrors.IsNotFound(err) {
		return "cannot read the capture's driver"
	}
	want := recordDriver(d)
	if want == 0 {
		return ""
	}
	nodes := map[string]int{}
	if list, lerr := c.a.kubeClient.CoreV1().Pods(c.a.agentNamespace()).List(ctx, metav1.ListOptions{LabelSelector: agentLabelSelector}); lerr == nil {
		for i := range list.Items {
			p := &list.Items[i]
			if p.DeletionTimestamp != nil || p.Spec.NodeName == "" {
				continue
			}
			if n, aerr := strconv.Atoi(p.Annotations[DriverMajorAnnotation]); aerr == nil && n > 0 {
				// Overlapping agents can report different majors. A
				// later matching report cannot rule out the mismatch.
				if nodes[p.Spec.NodeName] == 0 || n != want {
					nodes[p.Spec.NodeName] = n
				}
			}
		}
	} else {
		c.a.log.WithError(lerr).Warn("CRIU group restore: cannot list the agents to read the ranks' drivers")
		return "cannot verify the ranks' drivers"
	}
	if own := int(c.a.ownDriver.Load()); own > 0 && c.a.config.NodeName != "" {
		nodes[c.a.config.NodeName] = own
	}
	for _, p := range ranks {
		if n := nodes[p.Spec.NodeName]; n > 0 && n != want {
			return fmt.Sprintf("rank %s is on node %s, which runs driver %d; the capture was taken under %d", p.Name, p.Spec.NodeName, n, want)
		}
	}
	return ""
}
