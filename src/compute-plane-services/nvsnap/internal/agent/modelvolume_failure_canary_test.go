// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/toollog"
)

// A failed model download's text (the Job's condition message, the
// download container's termination message: the function's own init, so
// tenant or tool output) stays on the node. The failure record's
// annotation and the failure marker on the shared model volume, which
// every reader pod of the model mounts, carry a code and a tool log ref;
// the text is in the tool log (I1).
func TestModelVolumeFailure_CanaryStaysOnTheNode(t *testing.T) {
	root := t.TempDir()
	t.Cleanup(toollog.Configure(root, "n0"))
	ctx := context.Background()
	kc, p, minter := sharedFilesystemFixture(t)
	sysNS := p.Cfg.SystemNamespace()
	jobPod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: modelvolume.JobName(mvURI) + "-x1", Namespace: "sr-fn",
			Labels: map[string]string{"batch.kubernetes.io/job-name": modelvolume.JobName(mvURI)}},
		Spec: corev1.PodSpec{NodeName: "node-a"},
		Status: corev1.PodStatus{Phase: corev1.PodFailed, ContainerStatuses: []corev1.ContainerStatus{{Name: modelvolume.DownloadContainer,
			State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 1, Reason: "Error",
				Message: "token=" + canaryToken + " PermissionError: /model/hub"}}}}},
	}
	if _, err := kc.CoreV1().Pods("sr-fn").Create(ctx, jobPod, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	job := downloadJob(0)
	job.UID = "job-uid-1"
	job.Status.Failed = 6
	job.Status.Conditions = []batchv1.JobCondition{{Type: batchv1.JobFailed, Status: corev1.ConditionTrue,
		Reason: "BackoffLimitExceeded", Message: "backoff " + canaryToken}}
	vol := t.TempDir()
	c := &ModelVolumeController{Kube: kc, Provisioner: p, Minter: minter, NodeName: "node-a", Log: logrus.New()}
	c.collectAttach = func(context.Context, string, string, string) (string, func(context.Context) error, error) {
		return vol, func(context.Context) error { return nil }, nil
	}

	recordHolds := func(step string) {
		t.Helper()
		rec, err := kc.CoreV1().ConfigMaps(sysNS).Get(ctx, p.Cfg.FailureRecordName(mvURI), metav1.GetOptions{})
		if err != nil {
			t.Fatalf("%s: no failure record: %v", step, err)
		}
		for _, m := range []map[string]string{rec.Annotations, rec.Labels, rec.Data} {
			for k, v := range m {
				if strings.Contains(k+v, canaryToken) {
					t.Errorf("%s: the failure record's %s holds the canary: %q", step, k, v)
				}
			}
		}
		if got := rec.Annotations[modelvolume.FailedAnnotation]; !strings.HasPrefix(got, "MODEL_DOWNLOAD_FAILED") || !strings.Contains(got, "log=n0/") {
			t.Errorf("%s: the record carries the code and the tool log ref, got %q", step, got)
		}
	}

	c.HandleJob(ctx, job)
	recordHolds("failed Job")
	b, err := os.ReadFile(filepath.Join(vol, modelvolume.FailedMarkerFile))
	if err != nil {
		t.Fatalf("the failure marker is not written: %v", err)
	}
	if strings.Contains(string(b), canaryToken) {
		t.Errorf("the failure marker on the shared volume holds the canary: %q", b)
	}
	if !strings.HasPrefix(string(b), "MODEL_DOWNLOAD_FAILED") {
		t.Errorf("the failure marker carries the code, got %q", b)
	}

	// The staging path gives up with the staging pod's last words.
	c.giveUp(ctx, mvURI, "sr-fn", codeModelDownloadFailed, "download init restarted 3 times: exit 1 Error "+canaryToken, logrus.NewEntry(logrus.New()))
	recordHolds("staging give-up")

	if !canaryInToolLog(t, root) {
		t.Error("no tool log holds the canary: the reason is lost to the operator")
	}
}
