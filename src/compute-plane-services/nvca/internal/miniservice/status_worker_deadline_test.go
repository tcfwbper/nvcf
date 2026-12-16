/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package mscontroller

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/serializer"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/internal/miniservice/chartcache"
	nvcak8sutil "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/internal/util/k8sutil"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/apis/nvca/v1alpha1"
	nvcav2beta1 "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/apis/nvca/v2beta1"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/featureflag"
	"github.com/dsx-ai-factory/nvcf/src/libraries/go/lib/pkg/icms-translate/translate/common"
	"github.com/dsx-ai-factory/nvcf/src/libraries/go/lib/pkg/icms-translate/translate/function"
	"github.com/dsx-ai-factory/nvcf/src/libraries/go/lib/pkg/icms-translate/translate/task"
)

const deadlineTestNamespace = "test-deadline-ns"

// notReadyPod returns a scheduled, running, initialized pod whose single container is running but not ready.
// The pod started at started and its PodReady=False condition last transitioned at notReadySince. When
// notReadySince equals started, the pod has never been ready.
func notReadyPod(name, container string, restartPolicy corev1.RestartPolicy, started, notReadySince time.Time) *corev1.Pod {
	return &corev1.Pod{
		TypeMeta:   metav1.TypeMeta{APIVersion: "v1", Kind: "Pod"},
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: deadlineTestNamespace},
		Spec: corev1.PodSpec{
			RestartPolicy: restartPolicy,
			Containers:    []corev1.Container{{Name: container}},
		},
		Status: corev1.PodStatus{
			Phase:     corev1.PodRunning,
			StartTime: &metav1.Time{Time: started},
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodScheduled, Status: corev1.ConditionTrue},
				{Type: corev1.PodInitialized, Status: corev1.ConditionTrue},
				{Type: corev1.ContainersReady, Status: corev1.ConditionFalse, Reason: "ContainersNotReady"},
				{
					Type:               corev1.PodReady,
					Status:             corev1.ConditionFalse,
					Reason:             "ContainersNotReady",
					LastTransitionTime: metav1.Time{Time: notReadySince},
				},
			},
			ContainerStatuses: []corev1.ContainerStatus{{
				Name:  container,
				Ready: false,
				State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{
					StartedAt: metav1.Time{Time: started},
				}},
			}},
		},
	}
}

// notReadyUtilsPod returns the utils pod built by notReadyPod.
func notReadyUtilsPod(restartPolicy corev1.RestartPolicy, started, notReadySince time.Time) *corev1.Pod {
	return notReadyPod(common.UtilsPodName, common.UtilsContainerName, restartPolicy, started, notReadySince)
}

// readyUtilsPod returns a running utils pod that has been ready since readySince.
func readyUtilsPod(restartPolicy corev1.RestartPolicy, started, readySince time.Time) *corev1.Pod {
	pod := notReadyUtilsPod(restartPolicy, started, readySince)
	for i := range pod.Status.Conditions {
		switch pod.Status.Conditions[i].Type {
		case corev1.ContainersReady, corev1.PodReady:
			pod.Status.Conditions[i].Status = corev1.ConditionTrue
			pod.Status.Conditions[i].Reason = ""
		}
	}
	pod.Status.ContainerStatuses[0].Ready = true
	return pod
}

// pendingPod returns a pending pod with a single container. A scheduled pod started at launched, and its container
// is waiting to start. An unscheduled pod was created at launched and has no container statuses.
func pendingPod(name, container string, scheduled bool, launched time.Time) *corev1.Pod {
	pod := &corev1.Pod{
		TypeMeta: metav1.TypeMeta{APIVersion: "v1", Kind: "Pod"},
		ObjectMeta: metav1.ObjectMeta{
			Name:              name,
			Namespace:         deadlineTestNamespace,
			CreationTimestamp: metav1.NewTime(launched),
		},
		Spec: corev1.PodSpec{
			RestartPolicy: corev1.RestartPolicyAlways,
			Containers:    []corev1.Container{{Name: container}},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodPending,
			// The kubelet reports container statuses only for a pod bound to its node.
			Conditions: []corev1.PodCondition{{
				Type:   corev1.PodScheduled,
				Status: corev1.ConditionFalse,
				Reason: corev1.PodReasonUnschedulable,
			}},
		},
	}
	if scheduled {
		pod.Status.StartTime = &metav1.Time{Time: launched}
		pod.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodScheduled, Status: corev1.ConditionTrue}}
		pod.Status.ContainerStatuses = []corev1.ContainerStatus{{
			Name:  container,
			State: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "ContainerCreating"}},
		}}
	}
	return pod
}

// restartingUtilsPod returns the utils pod built by notReadyUtilsPod after container restarted restarts times, each
// run exiting with code 1. When worker is set, the utils container carries the instance ID, so the restart loop
// check scores its restarts as the NVCA worker's.
func restartingUtilsPod(started, notReadySince time.Time, container string, restarts int32, worker bool) *corev1.Pod {
	pod := notReadyUtilsPod(corev1.RestartPolicyAlways, started, notReadySince)
	if worker {
		pod.Spec.Containers[0].Env = []corev1.EnvVar{{Name: nvcak8sutil.InstanceIDEnvKey, Value: "instance-1"}}
	}
	lastRun := corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{
		ExitCode:   1,
		StartedAt:  metav1.NewTime(notReadySince.Add(-time.Minute)),
		FinishedAt: metav1.NewTime(notReadySince.Add(-30 * time.Second)),
	}}
	if container == common.UtilsContainerName {
		pod.Status.ContainerStatuses[0].RestartCount = restarts
		pod.Status.ContainerStatuses[0].LastTerminationState = lastRun
		return pod
	}
	pod.Spec.Containers = append(pod.Spec.Containers, corev1.Container{Name: container})
	pod.Status.ContainerStatuses = append(pod.Status.ContainerStatuses, corev1.ContainerStatus{
		Name:                 container,
		RestartCount:         restarts,
		State:                corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(notReadySince)}},
		LastTerminationState: lastRun,
	})
	return pod
}

// statusCheck describes one status check of a MiniService in the deadline test namespace.
type statusCheck struct {
	// workerReadiness selects doStatusByWorkerReadiness instead of doStatusAggressive.
	workerReadiness bool
	// maxQueuedDuration makes the request a task when set.
	maxQueuedDuration string
	// pods are the live pods in the namespace, including the utils pod.
	pods []*corev1.Pod
	// renderedPods are the pods in pods that the workload chart rendered.
	renderedPods []*corev1.Pod
	// objects are other objects in the cluster, like events.
	objects []client.Object
	// conditions are the MiniService conditions before the check.
	conditions []metav1.Condition
	// timeConfig changes the reconciler's default time config when set.
	timeConfig func(*nvcak8sutil.TimeConfig)
	now        time.Time
}

func (sc statusCheck) icmsRequest() *nvcav2beta1.ICMSRequest {
	icmsReq := &nvcav2beta1.ICMSRequest{
		ObjectMeta: metav1.ObjectMeta{Name: "deadline-test-icms", Namespace: "nvcf-backend"},
		Spec:       nvcav2beta1.ICMSRequestSpec{Action: common.RequestICMSInstances},
	}
	if sc.maxQueuedDuration != "" {
		icmsReq.Spec.Action = common.RequestICMSInstancesForTask
		icmsReq.Spec.CreationMsgInfo.TaskLaunchSpecification = &task.LaunchSpecification{
			MaxQueuedDuration:  sc.maxQueuedDuration,
			MaxRuntimeDuration: "PT8H",
		}
	}
	return icmsReq
}

// newDeadlineTestReconciler returns a reconciler whose clock reads now and whose client holds the deadline test
// namespace and pods.
func newDeadlineTestReconciler(t *testing.T, now time.Time, pods ...*corev1.Pod) *Reconciler {
	t.Helper()
	objs := make([]client.Object, 0, len(pods))
	for _, pod := range pods {
		objs = append(objs, pod)
	}
	return newDeadlineTestReconcilerWithObjects(t, now, objs...)
}

// newDeadlineTestReconcilerWithObjects is newDeadlineTestReconciler for any objects.
func newDeadlineTestReconcilerWithObjects(t *testing.T, now time.Time, objs ...client.Object) *Reconciler {
	t.Helper()
	objs = append([]client.Object{&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: deadlineTestNamespace}}}, objs...)
	c, _ := newFakeClient(mgrScheme, objs...)
	cache := chartcache.New(t.TempDir())
	require.NoError(t, cache.Start(newTestContext()))

	r := &Reconciler{
		ControllerOptions:     ControllerOptions{K8sTimeConfig: (&nvcak8sutil.TimeConfig{}).Complete()},
		Client:                c,
		Decoder:               serializer.NewCodecFactory(mgrScheme).UniversalDeserializer(),
		chartCache:            cache,
		newPermissionsChecker: newFakePermissionsChecker,
		now:                   func() time.Time { return now },
	}
	r.statusCheckers = r.makeStatusCheckers()
	return r
}

func (sc statusCheck) run(t *testing.T) (*v1alpha1.MiniService, reconcile.Result, error) {
	t.Helper()
	ctx := newTestContext()
	ms := &v1alpha1.MiniService{
		ObjectMeta: metav1.ObjectMeta{Name: "deadline-test-ms", UID: "deadline-test-uid"},
		Spec: v1alpha1.MiniServiceSpec{
			Namespace:       deadlineTestNamespace,
			ICMSRequestName: "deadline-test-icms",
		},
		Status: v1alpha1.MiniServiceStatus{
			Phase:      v1alpha1.MiniServiceInstalled,
			Conditions: sc.conditions,
		},
	}
	if sc.workerReadiness {
		ms.Spec.WorkloadConfig = &v1alpha1.WorkloadConfig{
			FeatureFlags: map[string]bool{featureflag.StatusByWorkerReadiness: true},
		}
	}

	objs := make([]client.Object, 0, len(sc.pods)+len(sc.objects))
	for _, pod := range sc.pods {
		objs = append(objs, pod)
	}
	r := newDeadlineTestReconcilerWithObjects(t, sc.now, append(objs, sc.objects...)...)
	if sc.timeConfig != nil {
		sc.timeConfig(r.K8sTimeConfig)
	}
	rendered := make([]json.RawMessage, 0, len(sc.renderedPods))
	for _, pod := range sc.renderedPods {
		raw, err := json.Marshal(pod)
		require.NoError(t, err)
		rendered = append(rendered, raw)
	}
	renderedData, err := json.Marshal(rendered)
	require.NoError(t, err)
	require.NoError(t, r.saveRenderedData(ctx, ms, renderedData))

	res, err := r.doStatus(ctx, ms, sc.icmsRequest())
	return ms, res, err
}

// assertRequeueNear checks that the status check requeues for want from now. Stored pod times are truncated
// to whole seconds, so the deadline can be up to a second earlier than requested.
func assertRequeueNear(t *testing.T, want time.Duration, res reconcile.Result) {
	t.Helper()
	assert.Greater(t, res.RequeueAfter, want-2*time.Second, "requeued too early")
	assert.LessOrEqual(t, res.RequeueAfter, want+2*time.Second, "requeued too late")
}

// TestDoStatusByWorkerReadiness_ScheduledWorkerIsStarting checks that a scheduled worker that is not ready
// yet moves the MiniService to Starting with a message saying it is scheduled, without moving the transition
// time of the WorkersHealthy condition that the pending timeout is measured from.
func TestDoStatusByWorkerReadiness_ScheduledWorkerIsStarting(t *testing.T) {
	now := time.Now()
	waitingSince := metav1.NewTime(now.Add(-time.Hour))

	ms, _, err := statusCheck{
		workerReadiness: true,
		pods:            []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyAlways, now.Add(-time.Minute), now.Add(-time.Minute))},
		conditions: []metav1.Condition{{
			Type:               v1alpha1.MiniServiceConditionWorkersHealthy,
			Status:             metav1.ConditionFalse,
			Reason:             v1alpha1.MiniServiceStatusReasonWaitingObjectReadiness,
			Message:            "Worker pod is not scheduled",
			LastTransitionTime: waitingSince,
		}},
		now: now,
	}.run(t)
	require.NoError(t, err)

	assert.Equal(t, v1alpha1.MiniServiceStarting, ms.Status.Phase)
	cond := meta.FindStatusCondition(ms.Status.Conditions, v1alpha1.MiniServiceConditionWorkersHealthy)
	require.NotNil(t, cond)
	assert.Equal(t, v1alpha1.MiniServiceStatusReasonWaitingObjectReadiness, cond.Reason)
	assert.Contains(t, cond.Message, "Worker pod is scheduled, waiting on readiness")
	assert.True(t, waitingSince.Equal(&cond.LastTransitionTime), "condition transition time moved")
}

// TestDoStatus_RequeuesAtWorkerDeadline checks that a status check that finds a pod that is not ready requeues
// for the moment that pod's degradation deadline passes, when the pod is one the status path judges for
// degradation. Otherwise a pod that stays not ready without changing is failed only at the next scheduling
// requeue. For tasks, only the utils pod's deadline after it was ready is used. In the worker readiness path, an
// unscheduled worker requeues at its scheduling timeout, and a scheduled worker requeues at its own deadline
// only, or at the scheduling requeue when it has no deadline to requeue for.
func TestDoStatus_RequeuesAtWorkerDeadline(t *testing.T) {
	timeConfig := (&nvcak8sutil.TimeConfig{}).Complete()
	wdp := timeConfig.WorkerDegradationTimeout
	startup := timeConfig.WorkerStartupTimeout
	schedulingTimeout := timeConfig.PodScheduledThreshold
	now := time.Now()
	started := now.Add(-time.Hour)
	const taskMQD, taskMQDDuration = "PT24H", 24 * time.Hour

	chartPod := func(notReadySince time.Time) *corev1.Pod {
		return notReadyPod("chart-pod", "app", corev1.RestartPolicyAlways, started, notReadySince)
	}
	readyUtils := func() *corev1.Pod { return readyUtilsPod(corev1.RestartPolicyAlways, started, started) }
	readyTaskUtils := func() *corev1.Pod { return readyUtilsPod(corev1.RestartPolicyNever, started, started) }

	// unscheduledUtils is the utils pod waiting for a node since since, with the timestamps given.
	unscheduledUtils := func(since time.Time, mutate func(*corev1.Pod)) *corev1.Pod {
		pod := pendingPod(common.UtilsPodName, common.UtilsContainerName, false, since)
		if mutate != nil {
			mutate(pod)
		}
		return pod
	}

	tests := []struct {
		name         string
		check        statusCheck
		wantPhase    v1alpha1.MiniServicePhase
		wantRequeue  time.Duration
		wantCondType string
		wantMessage  string
	}{
		{
			name: "worker readiness, function worker not ready after being ready",
			check: statusCheck{
				workerReadiness: true,
				pods:            []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyAlways, started, now.Add(-wdp+5*time.Minute))},
			},
			wantRequeue: 5 * time.Minute,
		},
		{
			name: "worker readiness, function worker never ready",
			check: statusCheck{
				workerReadiness: true,
				pods: []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyAlways,
					now.Add(-startup+3*time.Minute), now.Add(-startup+3*time.Minute))},
			},
			wantRequeue: 3 * time.Minute,
		},
		{
			name: "worker readiness, scheduled function worker deadline after the scheduling timeout",
			check: statusCheck{
				workerReadiness: true,
				pods:            []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyAlways, started, now.Add(-time.Minute))},
			},
			wantPhase:   v1alpha1.MiniServiceStarting,
			wantRequeue: wdp - time.Minute,
		},
		{
			name: "worker readiness, unscheduled chart pod does not move the worker deadline requeue",
			check: statusCheck{
				workerReadiness: true,
				pods: []*corev1.Pod{
					notReadyUtilsPod(corev1.RestartPolicyAlways, started, now.Add(-wdp+20*time.Minute)),
					pendingPod("chart-pod", "app", false, now.Add(-schedulingTimeout+3*time.Minute)),
				},
			},
			wantPhase:   v1alpha1.MiniServiceStarting,
			wantRequeue: 20 * time.Minute,
		},
		{
			name: "worker readiness, scheduled worker not running yet keeps the scheduling requeue",
			check: statusCheck{
				workerReadiness: true,
				pods: []*corev1.Pod{
					pendingPod(common.UtilsPodName, common.UtilsContainerName, true, now.Add(-time.Minute)),
				},
			},
			wantPhase:   v1alpha1.MiniServiceStarting,
			wantRequeue: schedulingTimeout,
		},
		{
			name: "worker readiness, unscheduled worker requeues at its scheduling timeout",
			check: statusCheck{
				workerReadiness: true,
				pods: []*corev1.Pod{
					pendingPod(common.UtilsPodName, common.UtilsContainerName, false, now.Add(-schedulingTimeout+3*time.Minute)),
				},
			},
			wantPhase:   v1alpha1.MiniServiceInstalled,
			wantRequeue: 3 * time.Minute,
			wantMessage: "Worker pod is not scheduled",
		},
		{
			name: "worker readiness, unscheduled worker without a scheduled condition counts from its creation",
			check: statusCheck{
				workerReadiness: true,
				pods: []*corev1.Pod{unscheduledUtils(now.Add(-schedulingTimeout+3*time.Minute), func(p *corev1.Pod) {
					p.Status.Conditions = nil
				})},
			},
			wantPhase:   v1alpha1.MiniServiceInstalled,
			wantRequeue: 3 * time.Minute,
			wantMessage: "Worker pod is not scheduled",
		},
		{
			name: "worker readiness, unscheduled task worker requeues at its max queued duration",
			check: statusCheck{
				workerReadiness:   true,
				maxQueuedDuration: taskMQD,
				pods:              []*corev1.Pod{unscheduledUtils(now.Add(-time.Hour), nil)},
			},
			wantPhase:   v1alpha1.MiniServiceInstalled,
			wantRequeue: taskMQDDuration - time.Hour,
			wantMessage: "Worker pod is not scheduled",
		},
		{
			name: "worker readiness, unscheduled chart pod does not move the unscheduled worker requeue",
			check: statusCheck{
				workerReadiness: true,
				pods: []*corev1.Pod{
					unscheduledUtils(now.Add(-time.Minute), nil),
					pendingPod("chart-pod", "app", false, now.Add(-schedulingTimeout+time.Minute)),
				},
			},
			wantPhase:   v1alpha1.MiniServiceInstalled,
			wantRequeue: schedulingTimeout - time.Minute,
		},
		{
			name: "worker readiness, unscheduled worker without a launch time keeps the namespace scheduling requeue",
			check: statusCheck{
				workerReadiness: true,
				pods: []*corev1.Pod{unscheduledUtils(now, func(p *corev1.Pod) {
					p.CreationTimestamp = metav1.Time{}
					p.Status.Conditions = nil
				})},
			},
			wantPhase:   v1alpha1.MiniServiceInstalled,
			wantRequeue: schedulingTimeout,
		},
		{
			name: "worker readiness, scheduled worker without container statuses keeps the scheduling requeue",
			check: statusCheck{
				workerReadiness: true,
				pods: []*corev1.Pod{func() *corev1.Pod {
					pod := pendingPod(common.UtilsPodName, common.UtilsContainerName, true, now.Add(-time.Minute))
					pod.Status.ContainerStatuses = nil
					return pod
				}()},
			},
			wantPhase:   v1alpha1.MiniServiceStarting,
			wantRequeue: schedulingTimeout,
			wantMessage: "Worker pod is scheduled, waiting on readiness",
		},
		{
			name: "worker readiness, task worker not ready after being ready",
			check: statusCheck{
				workerReadiness:   true,
				maxQueuedDuration: taskMQD,
				pods:              []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyNever, started, now.Add(-time.Minute))},
			},
			wantRequeue: wdp - time.Minute,
		},
		{
			name: "worker readiness, task worker never ready gets no startup deadline",
			check: statusCheck{
				workerReadiness:   true,
				maxQueuedDuration: taskMQD,
				pods: []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyNever,
					now.Add(-startup+3*time.Minute), now.Add(-startup+3*time.Minute))},
			},
			wantRequeue: taskMQDDuration,
		},
		{
			name: "aggressive, function utils not ready after being ready",
			check: statusCheck{
				pods: []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyAlways, started, now.Add(-wdp+5*time.Minute))},
			},
			wantPhase:    v1alpha1.MiniServiceStarting,
			wantRequeue:  5 * time.Minute,
			wantCondType: v1alpha1.MiniServiceConditionObjectsHealthy,
		},
		{
			name: "aggressive, function chart pod never ready",
			check: statusCheck{
				pods:         []*corev1.Pod{readyUtils(), notReadyPod("chart-pod", "app", corev1.RestartPolicyAlways, now.Add(-startup+4*time.Minute), now.Add(-startup+4*time.Minute))},
				renderedPods: []*corev1.Pod{notReadyPod("chart-pod", "app", corev1.RestartPolicyAlways, now.Add(-startup+4*time.Minute), now.Add(-startup+4*time.Minute))},
			},
			wantPhase:    v1alpha1.MiniServiceStarting,
			wantRequeue:  4 * time.Minute,
			wantCondType: v1alpha1.MiniServiceConditionObjectsHealthy,
		},
		{
			name: "aggressive, function chart pod not ready after being ready",
			check: statusCheck{
				pods:         []*corev1.Pod{readyUtils(), chartPod(now.Add(-wdp + 4*time.Minute))},
				renderedPods: []*corev1.Pod{chartPod(now.Add(-wdp + 4*time.Minute))},
			},
			wantPhase:    v1alpha1.MiniServiceStarting,
			wantRequeue:  4 * time.Minute,
			wantCondType: v1alpha1.MiniServiceConditionObjectsHealthy,
		},
		{
			name: "aggressive, function pod the chart did not render",
			check: statusCheck{
				pods: []*corev1.Pod{
					notReadyUtilsPod(corev1.RestartPolicyAlways, started, now.Add(-time.Minute)),
					chartPod(now.Add(-wdp + 4*time.Minute)),
				},
			},
			wantPhase:    v1alpha1.MiniServiceStarting,
			wantRequeue:  schedulingTimeout,
			wantCondType: v1alpha1.MiniServiceConditionObjectsHealthy,
		},
		{
			name: "aggressive, task utils not ready after being ready",
			check: statusCheck{
				maxQueuedDuration: taskMQD,
				pods:              []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyNever, started, now.Add(-time.Minute))},
			},
			wantPhase:    v1alpha1.MiniServiceStarting,
			wantRequeue:  wdp - time.Minute,
			wantCondType: v1alpha1.MiniServiceConditionObjectsHealthy,
		},
		{
			name: "aggressive, task utils never ready gets no startup deadline",
			check: statusCheck{
				maxQueuedDuration: taskMQD,
				pods: []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyNever,
					now.Add(-startup+3*time.Minute), now.Add(-startup+3*time.Minute))},
			},
			wantPhase:    v1alpha1.MiniServiceStarting,
			wantRequeue:  taskMQDDuration,
			wantCondType: v1alpha1.MiniServiceConditionObjectsHealthy,
		},
		{
			name: "aggressive, task chart pod keeps the scheduling requeue",
			check: statusCheck{
				maxQueuedDuration: taskMQD,
				pods:              []*corev1.Pod{readyTaskUtils(), chartPod(now.Add(-wdp + 4*time.Minute))},
				renderedPods:      []*corev1.Pod{chartPod(now.Add(-wdp + 4*time.Minute))},
			},
			wantPhase:    v1alpha1.MiniServiceStarting,
			wantRequeue:  taskMQDDuration,
			wantCondType: v1alpha1.MiniServiceConditionObjectsHealthy,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.check.now = now
			ms, res, err := tt.check.run(t)
			require.NoError(t, err)

			condType := tt.wantCondType
			if condType == "" {
				condType = v1alpha1.MiniServiceConditionWorkersHealthy
			}
			cond := meta.FindStatusCondition(ms.Status.Conditions, condType)
			require.NotNil(t, cond)
			assert.Equal(t, v1alpha1.MiniServiceStatusReasonWaitingObjectReadiness, cond.Reason)
			assert.Contains(t, cond.Message, tt.wantMessage)
			if tt.wantPhase != "" {
				assert.Equal(t, tt.wantPhase, ms.Status.Phase)
			}
			assertRequeueNear(t, tt.wantRequeue, res)
		})
	}
}

// TestDoStatus_FailsWorkerAtDeadline checks the status check that the deadline requeue runs: a worker past its
// deadline fails as degraded, even when the health condition is older than the pending timeout, and a worker
// that became ready before its deadline is running. In the aggressive path, a chart-rendered Pod past its
// deadline fails the workload while utils is healthy. Task chart Pods get no deadline requeue, but any status
// check that runs after their deadline still fails them as before.
func TestDoStatus_FailsWorkerAtDeadline(t *testing.T) {
	timeConfig := (&nvcak8sutil.TimeConfig{}).Complete()
	wdp := timeConfig.WorkerDegradationTimeout
	now := time.Now()
	started := now.Add(-5 * time.Hour)
	pastDeadline := now.Add(-wdp - time.Second)
	// Older than MaxRunningTimeout, so a pending check would time out.
	longAgo := metav1.NewTime(now.Add(-4 * time.Hour))
	waiting := func(condType string) []metav1.Condition {
		return []metav1.Condition{{
			Type:               condType,
			Status:             metav1.ConditionFalse,
			Reason:             v1alpha1.MiniServiceStatusReasonWaitingObjectReadiness,
			LastTransitionTime: longAgo,
		}}
	}
	expiredChartPod := func() *corev1.Pod {
		return notReadyPod("chart-pod", "app", corev1.RestartPolicyAlways, started, pastDeadline)
	}

	tests := []struct {
		name       string
		check      statusCheck
		condType   string
		wantReason string
		wantPhase  v1alpha1.MiniServicePhase
		wantErr    bool
	}{
		{
			name: "worker readiness, function past its deadline",
			check: statusCheck{
				workerReadiness: true,
				pods:            []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyAlways, started, pastDeadline)},
				conditions:      waiting(v1alpha1.MiniServiceConditionWorkersHealthy),
			},
			condType:   v1alpha1.MiniServiceConditionWorkersHealthy,
			wantReason: "WorkerTerminalBadState",
			wantErr:    true,
		},
		{
			name: "worker readiness, task past its deadline",
			check: statusCheck{
				workerReadiness:   true,
				maxQueuedDuration: "PT24H",
				pods:              []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyNever, started, pastDeadline)},
				conditions:        waiting(v1alpha1.MiniServiceConditionWorkersHealthy),
			},
			condType:   v1alpha1.MiniServiceConditionWorkersHealthy,
			wantReason: "WorkerTerminalBadState",
			wantErr:    true,
		},
		{
			name: "aggressive, function past its deadline",
			check: statusCheck{
				pods:       []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyAlways, started, pastDeadline)},
				conditions: waiting(v1alpha1.MiniServiceConditionObjectsHealthy),
			},
			condType:   v1alpha1.MiniServiceConditionObjectsHealthy,
			wantReason: v1alpha1.MiniServiceStatusReasonDegradedWorker,
			wantErr:    true,
		},
		{
			name: "aggressive, task past its deadline",
			check: statusCheck{
				maxQueuedDuration: "PT24H",
				pods:              []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyNever, started, pastDeadline)},
				conditions:        waiting(v1alpha1.MiniServiceConditionObjectsHealthy),
			},
			condType:   v1alpha1.MiniServiceConditionObjectsHealthy,
			wantReason: v1alpha1.MiniServiceStatusReasonDegradedWorker,
			wantErr:    true,
		},
		{
			name: "aggressive, function chart pod past its deadline with healthy utils",
			check: statusCheck{
				pods:         []*corev1.Pod{readyUtilsPod(corev1.RestartPolicyAlways, started, started), expiredChartPod()},
				renderedPods: []*corev1.Pod{expiredChartPod()},
				conditions:   waiting(v1alpha1.MiniServiceConditionObjectsHealthy),
			},
			condType:   v1alpha1.MiniServiceConditionObjectsHealthy,
			wantReason: v1alpha1.MiniServiceStatusReasonDegradedWorker,
			wantErr:    true,
		},
		{
			name: "aggressive, task chart pod past its deadline with healthy utils",
			check: statusCheck{
				maxQueuedDuration: "PT24H",
				pods:              []*corev1.Pod{readyUtilsPod(corev1.RestartPolicyNever, started, started), expiredChartPod()},
				renderedPods:      []*corev1.Pod{expiredChartPod()},
				conditions:        waiting(v1alpha1.MiniServiceConditionObjectsHealthy),
			},
			condType:   v1alpha1.MiniServiceConditionObjectsHealthy,
			wantReason: v1alpha1.MiniServiceStatusReasonDegradedWorker,
			wantErr:    true,
		},
		{
			name: "worker readiness, function ready again before its deadline",
			check: statusCheck{
				workerReadiness: true,
				pods:            []*corev1.Pod{readyUtilsPod(corev1.RestartPolicyAlways, started, now.Add(-time.Minute))},
				conditions:      waiting(v1alpha1.MiniServiceConditionWorkersHealthy),
			},
			condType:   v1alpha1.MiniServiceConditionWorkersHealthy,
			wantReason: "WorkersReady",
			wantPhase:  v1alpha1.MiniServiceRunning,
		},
		{
			name: "aggressive, function ready again before its deadline",
			check: statusCheck{
				pods:       []*corev1.Pod{readyUtilsPod(corev1.RestartPolicyAlways, started, now.Add(-time.Minute))},
				conditions: waiting(v1alpha1.MiniServiceConditionObjectsHealthy),
			},
			condType:   v1alpha1.MiniServiceConditionObjectsHealthy,
			wantReason: "ObjectsReady",
			wantPhase:  v1alpha1.MiniServiceRunning,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.check.now = now
			ms, res, err := tt.check.run(t)
			if tt.wantErr {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
				assert.Zero(t, res.RequeueAfter)
			}

			cond := meta.FindStatusCondition(ms.Status.Conditions, tt.condType)
			require.NotNil(t, cond)
			assert.Equal(t, tt.wantReason, cond.Reason)
			if tt.wantPhase != "" {
				assert.Equal(t, tt.wantPhase, ms.Status.Phase)
			}
		})
	}
}

// TestDoStatusByWorkerReadiness_RequeuesAtWorkerHealthDeadline checks that a scheduled worker that is not ready
// requeues for the earliest worker-health deadline the worker readiness path enforces: its degradation deadline,
// the pending timeout measured from when WorkersHealthy became False, and a worker container's restart loop
// deadline. A worker without a degradation deadline to requeue for keeps the scheduling requeue.
func TestDoStatusByWorkerReadiness_RequeuesAtWorkerHealthDeadline(t *testing.T) {
	wdp := (&nvcak8sutil.TimeConfig{}).Complete().WorkerDegradationTimeout
	now := time.Now()
	utils := common.UtilsContainerName
	maxRunning := func(c *nvcak8sutil.TimeConfig) { c.MaxRunningTimeout = 15 * time.Minute }
	workersHealthy := func(status metav1.ConditionStatus, since time.Time) []metav1.Condition {
		return []metav1.Condition{{
			Type:               v1alpha1.MiniServiceConditionWorkersHealthy,
			Status:             status,
			Reason:             v1alpha1.MiniServiceStatusReasonWaitingObjectReadiness,
			LastTransitionTime: metav1.NewTime(since),
		}}
	}
	neverReady := []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyAlways, now.Add(-time.Minute), now.Add(-time.Minute))}
	// Started 9 minutes ago and not ready for 1 minute: the degradation deadline is in wdp minus 1 minute, and the
	// default 10 minute restart loop grace ends in 1 minute.
	started, notReadySince := now.Add(-9*time.Minute), now.Add(-time.Minute)
	decayedScore := restartingUtilsPod(now.Add(-11*time.Minute), notReadySince, utils, 4, true)
	score, err := json.Marshal(nvcak8sutil.WorkerRestartScore{Score: 4, RestartCount: 4, RecordedAt: now.Add(-2 * time.Hour)})
	require.NoError(t, err)
	decayedScore.Annotations = map[string]string{nvcak8sutil.WorkerRestartScoreAnnotationKey: string(score)}

	tests := []struct {
		name        string
		check       statusCheck
		wantRequeue time.Duration
	}{
		{
			name:        "pending timeout before the startup deadline, condition set by this check",
			check:       statusCheck{pods: neverReady, timeConfig: maxRunning},
			wantRequeue: 15 * time.Minute,
		},
		{
			name: "pending timeout keeps the start of a False condition",
			check: statusCheck{
				pods:       neverReady,
				conditions: workersHealthy(metav1.ConditionFalse, now.Add(-5*time.Minute)),
				timeConfig: maxRunning,
			},
			wantRequeue: 10 * time.Minute,
		},
		{
			name: "pending timeout starts now after a True condition",
			check: statusCheck{
				pods:       neverReady,
				conditions: workersHealthy(metav1.ConditionTrue, now.Add(-time.Hour)),
				timeConfig: maxRunning,
			},
			wantRequeue: 15 * time.Minute,
		},
		{
			name: "pending timeout starts now after an Unknown condition",
			check: statusCheck{
				pods:       neverReady,
				conditions: workersHealthy(metav1.ConditionUnknown, now.Add(-5*time.Minute)),
				timeConfig: maxRunning,
			},
			wantRequeue: 15 * time.Minute,
		},
		{
			name: "degradation deadline before the pending timeout",
			check: statusCheck{
				pods:       []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyAlways, now.Add(-time.Hour), now.Add(-wdp+5*time.Minute))},
				timeConfig: maxRunning,
			},
			wantRequeue: 5 * time.Minute,
		},
		{
			name:        "restart loop grace before the degradation and pending deadlines",
			check:       statusCheck{pods: []*corev1.Pod{restartingUtilsPod(started, notReadySince, utils, 4, false)}},
			wantRequeue: time.Minute,
		},
		{
			name:        "restart count below the threshold sets no restart deadline",
			check:       statusCheck{pods: []*corev1.Pod{restartingUtilsPod(started, notReadySince, utils, 2, false)}},
			wantRequeue: wdp - time.Minute,
		},
		{
			name: "configured restart loop grace",
			check: statusCheck{
				pods: []*corev1.Pod{restartingUtilsPod(started, notReadySince, utils, 4, false)},
				timeConfig: func(c *nvcak8sutil.TimeConfig) {
					c.PodLaunchThresholdSecondsOnFailedRestarts = 25 * time.Minute
				},
			},
			wantRequeue: 16 * time.Minute,
		},
		{
			name:        "worker restart score decayed below the threshold after the grace",
			check:       statusCheck{pods: []*corev1.Pod{decayedScore}},
			wantRequeue: wdp - time.Minute,
		},
		{
			name:        "restart loop of a container other than the worker",
			check:       statusCheck{pods: []*corev1.Pod{restartingUtilsPod(started, notReadySince, "sidecar", 4, false)}},
			wantRequeue: wdp - time.Minute,
		},
		{
			name: "task worker without a deadline keeps the scheduling requeue",
			check: statusCheck{
				maxQueuedDuration: "PT24H",
				pods:              []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyNever, now.Add(-time.Minute), now.Add(-time.Minute))},
				timeConfig:        maxRunning,
			},
			wantRequeue: 24 * time.Hour,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.check.workerReadiness = true
			tt.check.now = now
			ms, res, err := tt.check.run(t)
			require.NoError(t, err)

			assert.Equal(t, v1alpha1.MiniServiceStarting, ms.Status.Phase)
			cond := meta.FindStatusCondition(ms.Status.Conditions, v1alpha1.MiniServiceConditionWorkersHealthy)
			require.NotNil(t, cond)
			assert.Equal(t, metav1.ConditionFalse, cond.Status)
			assertRequeueNear(t, tt.wantRequeue, res)
		})
	}
}

// TestDoStatusByWorkerReadiness_FailsAtWorkerHealthDeadline checks the status check that a pending timeout or restart
// loop requeue runs: the worker fails by the rule whose deadline passed, not later through the degradation check.
func TestDoStatusByWorkerReadiness_FailsAtWorkerHealthDeadline(t *testing.T) {
	now := time.Now()
	tests := []struct {
		name        string
		check       statusCheck
		wantReason  string
		wantMessage string
	}{
		{
			name: "restart loop grace passed",
			check: statusCheck{pods: []*corev1.Pod{
				restartingUtilsPod(now.Add(-11*time.Minute), now.Add(-time.Minute), common.UtilsContainerName, 4, false),
			}},
			wantReason:  "WorkerTerminalBadState",
			wantMessage: "ContainersInRestartLoop",
		},
		{
			name: "restart loop of the worker listed after a sidecar in a restart loop",
			check: statusCheck{pods: []*corev1.Pod{func() *corev1.Pod {
				pod := restartingUtilsPod(now.Add(-11*time.Minute), now.Add(-time.Minute), common.UtilsContainerName, 4, false)
				// The kubelet lists container statuses by name, so this sidecar comes before utils.
				sidecar := pod.Status.ContainerStatuses[0].DeepCopy()
				sidecar.Name = common.ByooOTelCollectorPodNameBase
				pod.Spec.Containers = append(pod.Spec.Containers, corev1.Container{Name: sidecar.Name})
				pod.Status.ContainerStatuses = append([]corev1.ContainerStatus{*sidecar}, pod.Status.ContainerStatuses...)
				return pod
			}()}},
			wantReason:  "WorkerTerminalBadState",
			wantMessage: "ContainersInRestartLoop",
		},
		{
			name: "pending timeout passed",
			check: statusCheck{
				pods: []*corev1.Pod{notReadyUtilsPod(corev1.RestartPolicyAlways, now.Add(-time.Minute), now.Add(-time.Minute))},
				conditions: []metav1.Condition{{
					Type:               v1alpha1.MiniServiceConditionWorkersHealthy,
					Status:             metav1.ConditionFalse,
					Reason:             v1alpha1.MiniServiceStatusReasonWaitingObjectReadiness,
					LastTransitionTime: metav1.NewTime(now.Add(-16 * time.Minute)),
				}},
				timeConfig: func(c *nvcak8sutil.TimeConfig) { c.MaxRunningTimeout = 15 * time.Minute },
			},
			wantReason: v1alpha1.MiniServiceStatusReasonPendingTimeout,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.check.workerReadiness = true
			tt.check.now = now
			ms, _, err := tt.check.run(t)
			require.Error(t, err)

			cond := meta.FindStatusCondition(ms.Status.Conditions, v1alpha1.MiniServiceConditionWorkersHealthy)
			require.NotNil(t, cond)
			assert.Equal(t, tt.wantReason, cond.Reason)
			assert.Contains(t, cond.Message, tt.wantMessage)
			assert.NotContains(t, cond.Message, "ContainersNotReady", "failed through the degradation check")
		})
	}
}

// TestDoStatusByWorkerReadiness_FailsOnWorkerPodTerminalStatus checks that a terminal status of the whole worker
// pod, one that names no container, fails the worker instead of leaving it waiting.
func TestDoStatusByWorkerReadiness_FailsOnWorkerPodTerminalStatus(t *testing.T) {
	timeConfig := (&nvcak8sutil.TimeConfig{}).Complete()
	now := time.Now()
	started := now.Add(-time.Hour)

	failedPod := func(reason string) *corev1.Pod {
		pod := notReadyUtilsPod(corev1.RestartPolicyAlways, started, now.Add(-time.Minute))
		pod.Status.Phase = corev1.PodFailed
		pod.Status.Reason = reason
		return pod
	}
	// The init containers have run longer than the init failure threshold without a restart loop.
	initStuck := func() *corev1.Pod {
		launched := now.Add(-timeConfig.PodLaunchThresholdMinutesOnInitFailure - time.Minute)
		pod := pendingPod(common.UtilsPodName, common.UtilsContainerName, true, launched)
		pod.Spec.InitContainers = []corev1.Container{{Name: common.InitContainerName}}
		pod.Status.Conditions = append(pod.Status.Conditions,
			corev1.PodCondition{Type: corev1.PodInitialized, Status: corev1.ConditionFalse})
		pod.Status.InitContainerStatuses = []corev1.ContainerStatus{{
			Name:  common.InitContainerName,
			State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(launched)}},
		}}
		return pod
	}
	tests := []struct {
		name        string
		check       statusCheck
		wantMessage string
	}{
		{
			name: "unscheduled past its scheduling timeout",
			check: statusCheck{pods: []*corev1.Pod{pendingPod(common.UtilsPodName, common.UtilsContainerName, false,
				now.Add(-timeConfig.PodScheduledThreshold-time.Minute))}},
			wantMessage: "PodStuckScheduling",
		},
		{
			name: "unscheduled task past its max queued duration",
			check: statusCheck{
				maxQueuedDuration: "PT2M",
				pods: []*corev1.Pod{pendingPod(common.UtilsPodName, common.UtilsContainerName, false,
					now.Add(-3*time.Minute))},
			},
			wantMessage: "PodStuckScheduling",
		},
		{
			name:        "evicted",
			check:       statusCheck{pods: []*corev1.Pod{failedPod("Evicted")}},
			wantMessage: "Evicted",
		},
		{
			name: "rejected at admission before reporting container statuses",
			check: statusCheck{pods: []*corev1.Pod{func() *corev1.Pod {
				pod := failedPod(nvcak8sutil.UnexpectedAdmissionErrReason)
				pod.Status.ContainerStatuses = nil
				return pod
			}()}},
			wantMessage: nvcak8sutil.UnexpectedAdmissionErrReason,
		},
		{
			name:        "init containers stuck past the threshold names no container",
			check:       statusCheck{pods: []*corev1.Pod{initStuck()}},
			wantMessage: "ContainerStuckAfterThreshold",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.check.workerReadiness = true
			tt.check.now = now
			ms, res, err := tt.check.run(t)
			require.Error(t, err)
			assert.ErrorIs(t, err, reconcile.TerminalError(nil))
			assert.Zero(t, res.RequeueAfter)

			cond := meta.FindStatusCondition(ms.Status.Conditions, v1alpha1.MiniServiceConditionWorkersHealthy)
			require.NotNil(t, cond)
			assert.Equal(t, metav1.ConditionFalse, cond.Status)
			assert.Equal(t, "WorkerTerminalBadState", cond.Reason)
			assert.Contains(t, cond.Message, tt.wantMessage)
			assert.NotEqual(t, v1alpha1.MiniServiceStarting, ms.Status.Phase)
		})
	}
}

// TestDoStatusByWorkerReadiness_ReportsErrorEventsWithoutFailing checks that an error event on the utils pod, which
// can be left over from a problem that resolved, is reported but does not fail a worker that is within its
// allowance. The worker keeps its own deadline.
func TestDoStatusByWorkerReadiness_ReportsErrorEventsWithoutFailing(t *testing.T) {
	timeConfig := (&nvcak8sutil.TimeConfig{}).Complete()
	now := time.Now()
	// A mount error from before the init containers completed.
	resolvedMountError := &corev1.Event{
		ObjectMeta: metav1.ObjectMeta{Name: "utils-mount-error", Namespace: deadlineTestNamespace},
		InvolvedObject: corev1.ObjectReference{
			APIVersion: "v1",
			Kind:       "Pod",
			Name:       common.UtilsPodName,
			Namespace:  deadlineTestNamespace,
		},
		Type:   corev1.EventTypeWarning,
		Reason: "FailedMount",
		Message: `MountVolume.SetUp failed for volume "secrets" : secrets "worker-secrets" is forbidden: ` +
			`no relationship found between node 'node-1' and this object`,
	}

	tests := []struct {
		name        string
		pod         *corev1.Pod
		wantRequeue time.Duration
	}{
		{
			name: "worker warming up within its startup allowance",
			pod: notReadyUtilsPod(corev1.RestartPolicyAlways,
				now.Add(-10*time.Minute), now.Add(-10*time.Minute)),
			wantRequeue: timeConfig.WorkerStartupTimeout - 10*time.Minute,
		},
		{
			name: "worker not ready within its degradation period",
			pod: notReadyUtilsPod(corev1.RestartPolicyAlways,
				now.Add(-time.Hour), now.Add(-5*time.Minute)),
			wantRequeue: timeConfig.WorkerDegradationTimeout - 5*time.Minute,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			check := statusCheck{
				workerReadiness: true,
				now:             now,
				pods:            []*corev1.Pod{tt.pod},
				objects:         []client.Object{resolvedMountError},
			}
			ms, res, err := check.run(t)
			require.NoError(t, err)
			assert.Equal(t, v1alpha1.MiniServiceStarting, ms.Status.Phase)
			assertRequeueNear(t, tt.wantRequeue, res)

			cond := meta.FindStatusCondition(ms.Status.Conditions, v1alpha1.MiniServiceConditionWorkersHealthy)
			require.NotNil(t, cond)
			assert.Equal(t, v1alpha1.MiniServiceStatusReasonWaitingObjectReadiness, cond.Reason)
			assert.Contains(t, cond.Message, "no relationship found between node", "the event is reported")
			assert.NotContains(t, cond.Message, terminalErrorEventReason)
		})
	}
}

// TestDoStatusByWorkerReadiness_IgnoresSidecarOnlyTerminalStatus checks that a terminal status that names only a
// container other than the worker leaves a worker that is not ready, but within its degradation period, waiting.
func TestDoStatusByWorkerReadiness_IgnoresSidecarOnlyTerminalStatus(t *testing.T) {
	now := time.Now()
	// The sidecar has restarted 4 times and the pod is past the restart loop grace. The worker is not ready for
	// 5 minutes, well within its degradation period.
	pod := restartingUtilsPod(now.Add(-30*time.Minute), now.Add(-5*time.Minute), "sidecar", 4, false)
	check := statusCheck{workerReadiness: true, now: now, pods: []*corev1.Pod{pod}}

	ms, res, err := check.run(t)
	require.NoError(t, err)
	assert.Positive(t, res.RequeueAfter)
	assert.Equal(t, v1alpha1.MiniServiceStarting, ms.Status.Phase)

	cond := meta.FindStatusCondition(ms.Status.Conditions, v1alpha1.MiniServiceConditionWorkersHealthy)
	require.NotNil(t, cond)
	assert.Equal(t, v1alpha1.MiniServiceStatusReasonWaitingObjectReadiness, cond.Reason)
	// The utils pod status is terminal because of the sidecar, so the check above ignored it on purpose.
	assert.Contains(t, cond.Message, "ContainersInRestartLoop")
}

// TestPodSchedulingDeadlineRequeueAfter checks that the scheduling deadline requeue of a pod uses the same launch
// time as the scheduling timeout check, and retries shortly for a deadline that already passed.
func TestPodSchedulingDeadlineRequeueAfter(t *testing.T) {
	now := time.Now().Truncate(time.Second)
	const timeout = 10 * time.Minute
	pod := func(creation time.Time, start *time.Time, conds ...corev1.PodCondition) *corev1.Pod {
		p := &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: common.UtilsPodName, CreationTimestamp: metav1.NewTime(creation)},
			Status:     corev1.PodStatus{Phase: corev1.PodPending, Conditions: conds},
		}
		if start != nil {
			p.Status.StartTime = &metav1.Time{Time: *start}
		}
		return p
	}
	unschedulable := func(since time.Time) corev1.PodCondition {
		return corev1.PodCondition{Type: corev1.PodScheduled, Status: corev1.ConditionFalse,
			Reason: corev1.PodReasonUnschedulable, LastTransitionTime: metav1.NewTime(since)}
	}
	startedAt := now.Add(-5 * time.Minute)

	tests := []struct {
		name   string
		pod    *corev1.Pod
		want   time.Duration
		wantOK bool
	}{
		{
			name:   "unschedulable counts from creation",
			pod:    pod(now.Add(-7*time.Minute), nil, unschedulable(now.Add(-6*time.Minute))),
			want:   3*time.Minute + podDeadlineRequeueSlack,
			wantOK: true,
		},
		{
			name:   "no scheduled condition counts from creation",
			pod:    pod(now.Add(-7*time.Minute), nil),
			want:   3*time.Minute + podDeadlineRequeueSlack,
			wantOK: true,
		},
		{
			name:   "start time takes precedence over creation",
			pod:    pod(now.Add(-7*time.Minute), &startedAt),
			want:   5*time.Minute + podDeadlineRequeueSlack,
			wantOK: true,
		},
		{
			name:   "unschedulable without creation counts from the condition",
			pod:    pod(time.Time{}, nil, unschedulable(now.Add(-6*time.Minute))),
			want:   4*time.Minute + podDeadlineRequeueSlack,
			wantOK: true,
		},
		{
			name:   "deadline passed after the status check retries after the slack",
			pod:    pod(now.Add(-timeout-time.Minute), nil, unschedulable(now.Add(-timeout-time.Minute))),
			want:   podDeadlineRequeueSlack,
			wantOK: true,
		},
		{
			name: "no usable timestamp",
			pod:  pod(time.Time{}, nil),
		},
		{
			name: "unknown scheduled condition without a start time",
			pod:  pod(now.Add(-7*time.Minute), nil, corev1.PodCondition{Type: corev1.PodScheduled, Status: corev1.ConditionUnknown}),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := newDeadlineTestReconciler(t, now)
			got, ok := r.podSchedulingDeadlineRequeueAfter(tt.pod, timeout)
			assert.Equal(t, tt.wantOK, ok)
			assert.Equal(t, tt.want, got)
		})
	}
}

// TestUtilsPodInitRequeueAfter checks the requeue while the utils pod's init containers have not completed: an
// unscheduled pod is checked again at its scheduling deadline, and any other pod waits for a pod update.
func TestUtilsPodInitRequeueAfter(t *testing.T) {
	now := time.Now().Truncate(time.Second)
	const timeout = 10 * time.Minute
	scheduled := pendingPod(common.UtilsPodName, common.UtilsContainerName, true, now.Add(-time.Hour))
	unscheduled := pendingPod(common.UtilsPodName, common.UtilsContainerName, false, now.Add(-7*time.Minute))
	noLaunchTime := pendingPod(common.UtilsPodName, common.UtilsContainerName, false, time.Time{})
	noLaunchTime.Status.Conditions = nil

	tests := []struct {
		name string
		pod  *corev1.Pod
		want time.Duration
	}{
		{name: "scheduled pod waits for a pod update", pod: scheduled},
		{name: "unscheduled pod requeues at its scheduling deadline", pod: unscheduled, want: 3*time.Minute + podDeadlineRequeueSlack},
		{name: "unscheduled pod without a launch time waits for a pod update", pod: noLaunchTime},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := newDeadlineTestReconciler(t, now)
			assert.Equal(t, tt.want, r.utilsPodInitRequeueAfter(newTestContext(), tt.pod, timeout))
		})
	}
}

// TestScheduledWorkerRequeueAfter checks how the worker readiness path chooses the next status check of a scheduled
// worker from its worker-health deadlines, including deadlines that passed after the pod status was evaluated.
func TestScheduledWorkerRequeueAfter(t *testing.T) {
	maxRunning := (&nvcak8sutil.TimeConfig{}).Complete().MaxRunningTimeout
	// Stored pod times are truncated to whole seconds, so start from a whole second to compare exact delays.
	now := time.Now().Truncate(time.Second)
	utilsPod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: common.UtilsPodName, Namespace: deadlineTestNamespace}}
	worker := func(restartIn time.Duration, containers ...string) ObjectStatus {
		s := ObjectStatus{
			Object:  utilsPod,
			Status:  statusStarting,
			Pending: true,
			DegradationDeadline: &nvcak8sutil.DegradationDeadline{
				At:   now.Add(20 * time.Minute),
				Kind: nvcak8sutil.DegradationDeadlineDegradation,
			},
		}
		if len(containers) > 0 {
			s.RestartLoopDeadline = &nvcak8sutil.RestartLoopDeadline{At: now.Add(restartIn), Containers: containers}
		}
		return s
	}

	tests := []struct {
		name         string
		worker       ObjectStatus
		pendingSince time.Time
		want         time.Duration
	}{
		{name: "degradation deadline", worker: worker(0), pendingSince: now, want: 20*time.Minute + podDeadlineRequeueSlack},
		{
			name:         "pending timeout that passed after the status was evaluated",
			worker:       worker(0),
			pendingSince: now.Add(-maxRunning - time.Minute),
			want:         podDeadlineRequeueSlack,
		},
		{
			name:         "restart loop deadline that passed after the status was evaluated",
			worker:       worker(-5*time.Second, common.UtilsContainerName),
			pendingSince: now,
			want:         podDeadlineRequeueSlack,
		},
		{
			name:         "restart loop deadline of the LLM worker container",
			worker:       worker(3*time.Minute, "sidecar", function.LLMWorkerContainerName),
			pendingSince: now,
			want:         3*time.Minute + podDeadlineRequeueSlack,
		},
		{
			name:         "restart loop deadline of another container is ignored",
			worker:       worker(-5*time.Second, "sidecar"),
			pendingSince: now,
			want:         20*time.Minute + podDeadlineRequeueSlack,
		},
		{
			name:         "restart loop deadline after the degradation deadline",
			worker:       worker(30*time.Minute, common.UtilsContainerName),
			pendingSince: now,
			want:         20*time.Minute + podDeadlineRequeueSlack,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := newDeadlineTestReconciler(t, now)
			got := r.scheduledWorkerRequeueAfter(newTestContext(), deadlineTestNamespace, statusCheck{}.icmsRequest(),
				tt.worker, tt.pendingSince)
			assert.Equal(t, tt.want, got)
		})
	}
}

// TestWaitingStatusRequeueAfter checks how the aggressive status path chooses the next status check from the
// scheduling requeue and the degradation deadlines of the pods it judges.
func TestWaitingStatusRequeueAfter(t *testing.T) {
	timeConfig := (&nvcak8sutil.TimeConfig{}).Complete()
	schedulingTimeout := timeConfig.PodScheduledThreshold
	// Stored pod times are truncated to whole seconds, so start from a whole second to compare exact delays.
	now := time.Now().Truncate(time.Second)
	const taskMQD = 24 * time.Hour

	utilsPod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: common.UtilsPodName, Namespace: deadlineTestNamespace}}
	chartPod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "chart-pod", Namespace: deadlineTestNamespace}}
	deployment := &appsv1.Deployment{ObjectMeta: metav1.ObjectMeta{Name: "chart-pod", Namespace: deadlineTestNamespace}}
	withDeadline := func(obj client.Object, in time.Duration, kind nvcak8sutil.DegradationDeadlineKind) ObjectStatus {
		return ObjectStatus{
			Object:              obj,
			Status:              statusStarting,
			Pending:             true,
			DegradationDeadline: &nvcak8sutil.DegradationDeadline{At: now.Add(in), Kind: kind},
		}
	}
	const (
		startupKind     = nvcak8sutil.DegradationDeadlineStartup
		degradationKind = nvcak8sutil.DegradationDeadlineDegradation
	)

	tests := []struct {
		name       string
		task       bool
		pods       []*corev1.Pod
		candidates ObjectStatuses
		want       time.Duration
	}{
		{
			name: "no deadline keeps the scheduling requeue",
			candidates: ObjectStatuses{{
				Object: utilsPod, Status: statusStarting, Pending: true,
			}},
			want: schedulingTimeout,
		},
		{
			name:       "deadline before the scheduling requeue",
			candidates: ObjectStatuses{withDeadline(utilsPod, 3*time.Minute, degradationKind)},
			want:       3*time.Minute + podDeadlineRequeueSlack,
		},
		{
			name: "earliest deadline wins",
			candidates: ObjectStatuses{
				withDeadline(utilsPod, 7*time.Minute, startupKind),
				withDeadline(chartPod, 2*time.Minute, degradationKind),
			},
			want: 2*time.Minute + podDeadlineRequeueSlack,
		},
		{
			name:       "deadline after the scheduling requeue",
			candidates: ObjectStatuses{withDeadline(utilsPod, schedulingTimeout+time.Minute, degradationKind)},
			want:       schedulingTimeout,
		},
		{
			name:       "deadline at the scheduling requeue",
			candidates: ObjectStatuses{withDeadline(utilsPod, schedulingTimeout-podDeadlineRequeueSlack, degradationKind)},
			want:       schedulingTimeout,
		},
		{
			name:       "deadline already passed requeues after the slack",
			candidates: ObjectStatuses{withDeadline(utilsPod, -time.Minute, degradationKind)},
			want:       podDeadlineRequeueSlack,
		},
		{
			name:       "deadline now requeues after the slack",
			candidates: ObjectStatuses{withDeadline(utilsPod, 0, degradationKind)},
			want:       podDeadlineRequeueSlack,
		},
		{
			name: "earlier unscheduled pod deadline wins",
			pods: []*corev1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:              "unscheduled",
					Namespace:         deadlineTestNamespace,
					CreationTimestamp: metav1.NewTime(now.Add(-schedulingTimeout + 30*time.Second)),
				},
				Status: corev1.PodStatus{Phase: corev1.PodPending},
			}},
			candidates: ObjectStatuses{withDeadline(utilsPod, 3*time.Minute, degradationKind)},
			want:       30*time.Second + podSchedulingRequeueSlack,
		},
		{
			name: "child pod deadline is ignored",
			candidates: ObjectStatuses{{
				Object:       deployment,
				Status:       statusStarting,
				Pending:      true,
				ChildObjects: ObjectStatuses{withDeadline(chartPod, 3*time.Minute, degradationKind)},
			}},
			want: schedulingTimeout,
		},
		{
			name:       "task utils degradation deadline",
			task:       true,
			candidates: ObjectStatuses{withDeadline(utilsPod, 3*time.Minute, degradationKind)},
			want:       3*time.Minute + podDeadlineRequeueSlack,
		},
		{
			name:       "task utils startup deadline is ignored",
			task:       true,
			candidates: ObjectStatuses{withDeadline(utilsPod, 3*time.Minute, startupKind)},
			want:       taskMQD,
		},
		{
			name:       "task chart pod deadline is ignored",
			task:       true,
			candidates: ObjectStatuses{withDeadline(chartPod, 3*time.Minute, degradationKind)},
			want:       taskMQD,
		},
		{
			name:       "task object named utils that is not a pod is ignored",
			task:       true,
			candidates: ObjectStatuses{withDeadline(&appsv1.Deployment{ObjectMeta: metav1.ObjectMeta{Name: common.UtilsPodName}}, 3*time.Minute, degradationKind)},
			want:       taskMQD,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := newDeadlineTestReconciler(t, now, tt.pods...)
			sc := statusCheck{}
			if tt.task {
				sc.maxQueuedDuration = "PT24H"
			}
			got := r.waitingStatusRequeueAfter(newTestContext(), deadlineTestNamespace, sc.icmsRequest(), tt.candidates)
			assert.Equal(t, tt.want, got)
		})
	}
}

// TestGetPodStatus_RecordsDegradationDeadline checks that only a running pod that is not ready and not degraded
// carries its degradation deadline.
func TestGetPodStatus_RecordsDegradationDeadline(t *testing.T) {
	timeConfig := (&nvcak8sutil.TimeConfig{}).Complete()
	wdp := timeConfig.WorkerDegradationTimeout
	now := time.Now()
	started := now.Add(-time.Hour)

	t.Run("not ready after being ready", func(t *testing.T) {
		notReadySince := now.Add(-time.Minute)
		status := getPodStatus(notReadyUtilsPod(corev1.RestartPolicyAlways, started, notReadySince), timeConfig, time.Hour)
		require.NotNil(t, status.DegradationDeadline)
		assert.Equal(t, nvcak8sutil.DegradationDeadlineDegradation, status.DegradationDeadline.Kind)
		assert.True(t, notReadySince.Add(wdp).Equal(status.DegradationDeadline.At))
		assert.True(t, status.Pending)
	})
	t.Run("ready", func(t *testing.T) {
		status := getPodStatus(readyUtilsPod(corev1.RestartPolicyAlways, started, started), timeConfig, time.Hour)
		assert.Nil(t, status.DegradationDeadline)
	})
	t.Run("degraded", func(t *testing.T) {
		status := getPodStatus(notReadyUtilsPod(corev1.RestartPolicyAlways, started, now.Add(-wdp-time.Minute)), timeConfig, time.Hour)
		assert.True(t, status.TerminalBad)
		assert.Nil(t, status.DegradationDeadline)
	})
	t.Run("not initialized", func(t *testing.T) {
		pod := notReadyUtilsPod(corev1.RestartPolicyAlways, started, now.Add(-time.Minute))
		for i := range pod.Status.Conditions {
			if pod.Status.Conditions[i].Type == corev1.PodInitialized {
				pod.Status.Conditions[i].Status = corev1.ConditionFalse
			}
		}
		status := getPodStatus(pod, timeConfig, time.Hour)
		assert.True(t, status.Pending)
		assert.Nil(t, status.DegradationDeadline)
	})
}

// TestGetPodStatus_RecordsRestartLoopDeadline checks that a running pod that is not ready, not degraded, and not
// stuck yet carries the restart loop deadline of the containers that qualify for the restart loop check.
func TestGetPodStatus_RecordsRestartLoopDeadline(t *testing.T) {
	timeConfig := (&nvcak8sutil.TimeConfig{}).Complete()
	now := time.Now()
	started, notReadySince := now.Add(-9*time.Minute), now.Add(-time.Minute)

	t.Run("qualifying container", func(t *testing.T) {
		status := getPodStatus(restartingUtilsPod(started, notReadySince, "sidecar", 4, false), timeConfig, time.Hour)
		require.NotNil(t, status.RestartLoopDeadline)
		assert.True(t, started.Add(timeConfig.PodLaunchThresholdSecondsOnFailedRestarts).Equal(status.RestartLoopDeadline.At))
		assert.Equal(t, []string{"sidecar"}, status.RestartLoopDeadline.Containers)
		assert.NotNil(t, status.DegradationDeadline)
	})
	t.Run("restart count below the threshold", func(t *testing.T) {
		status := getPodStatus(restartingUtilsPod(started, notReadySince, "sidecar", 2, false), timeConfig, time.Hour)
		assert.Nil(t, status.RestartLoopDeadline)
	})
	t.Run("past the grace the pod is stuck instead", func(t *testing.T) {
		status := getPodStatus(restartingUtilsPod(now.Add(-11*time.Minute), notReadySince, "sidecar", 4, false), timeConfig, time.Hour)
		assert.True(t, status.TerminalBad)
		assert.Nil(t, status.RestartLoopDeadline)
	})
}
