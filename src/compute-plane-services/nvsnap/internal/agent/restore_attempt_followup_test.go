package agent

import (
	"context"
	"strconv"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// A restore that cannot tell whether the instance's other driver is still
// there (the pod list fails) does not take the instance over: it records
// nothing and retries on the leader's next event.
func TestBeginAttempt_DriverUnknownDoesNotTakeOver(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	other := leader.DeepCopy()
	other.Name, other.UID, other.ResourceVersion = "kimi-0x", "x-kimi-0", ""
	if _, err := kc.CoreV1().Pods("fn").Create(ctx, other, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	startAttempt(t, kc, other)
	before := groupData(t, kc)[groupAttemptKey(leader)]
	kc.PrependReactor("list", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
	})
	ok, err := c.beginAttempt(ctx, "k1", leader)
	if err == nil || ok {
		t.Errorf("beginAttempt = %v, %v with the driver's pod unknown; want an error", ok, err)
	}
	if got := groupData(t, kc)[groupAttemptKey(leader)]; got != before {
		t.Errorf("attempt %q -> %q: taken over from a driver that may be live", before, got)
	}
	c.attempted.Store("restore/"+string(leader.UID), struct{}{})
	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	c.restoreGroup(rctx, leader, "k1", 2)
	if rctx.Err() != nil {
		t.Error("the restore went on without knowing whether another driver is there")
	}
	if _, held := c.attempted.Load("restore/" + string(leader.UID)); held {
		t.Error("the attempt was not released for the leader's next event")
	}
}

// Review probe (f16b3e41a): the replicas of a Deployment share one
// ReplicaSet and are each an instance of one pod. Their attempts are their
// own: one replica's restore never holds another's.
func TestBeginAttempt_ReplicaSetReplicasAreSeparateInstances(t *testing.T) {
	c, kc, _ := groupFixture(t)
	ctx := context.Background()
	isc := true
	mk := func(name string) *corev1.Pod {
		p := stsRank(name, "0", "1", "rs-uid", false)
		p.OwnerReferences = []metav1.OwnerReference{{Kind: "ReplicaSet", Name: "w-abc", UID: "rs-uid", Controller: &isc}}
		p.Annotations[webhook.CRIUGroupAnnotation] = "k1"
		p.Annotations[webhook.CRIURestoreAnnotation] = "c0"
		q, err := kc.CoreV1().Pods("fn").Create(ctx, &p, metav1.CreateOptions{})
		if err != nil {
			t.Fatal(err)
		}
		return q
	}
	a, b := mk("w-a"), mk("w-b")
	if groupAttemptKey(a) == groupAttemptKey(b) {
		t.Error("two replicas of one ReplicaSet share an attempt key")
	}
	if ok, err := c.beginAttempt(ctx, "k1", a); err != nil || !ok {
		t.Fatalf("A: beginAttempt = %v, %v", ok, err)
	}
	if ok, err := c.beginAttempt(ctx, "k1", b); err != nil || !ok {
		t.Errorf("B: beginAttempt = %v, %v; held by another replica's restore", ok, err)
	}
	// A StatefulSet's ranks are one instance: one key.
	r0, _ := kc.CoreV1().Pods("fn").Get(ctx, "kimi-0", metav1.GetOptions{})
	r1, _ := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{})
	if groupAttemptKey(r0) != groupAttemptKey(r1) {
		t.Error("the ranks of one StatefulSet instance have different attempt keys")
	}
}

// A restore that cannot record its attempt because the record is full of
// running instances' attempts waits at most groupPlaceholderWait: then its
// instance ends as a node refusal (it starts cold for the hold), not as a
// stall of the capture.
func TestRestoreGroup_AttemptsFullEndsAfterTheWait(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	savedWait := groupPlaceholderWait
	t.Cleanup(func() { groupPlaceholderWait = savedWait })
	groupPlaceholderWait = 50 * time.Millisecond
	other, _ := kc.CoreV1().Pods("fn").Get(ctx, "other-0", metav1.GetOptions{})
	fill := map[string]string{}
	for i := 0; i < groupAttemptsMax; i++ {
		fill[groupAttemptPrefix+strconv.Itoa(i)] = "fn/" + string(other.UID) + "@2026-01-01T00:00:00Z"
	}
	setRecord(t, kc, fill)
	run := func() {
		c.attempted.Store("restore/"+string(leader.UID), struct{}{})
		rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
		defer cancel()
		c.restoreGroup(rctx, leader, "k1", 2)
	}
	run()
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-0", metav1.GetOptions{}); err != nil {
		t.Fatalf("ended before the wait ran out (%v)", err)
	}
	time.Sleep(2 * groupPlaceholderWait)
	run()
	for _, n := range []string{"kimi-0", "kimi-1"} {
		if _, err := kc.CoreV1().Pods("fn").Get(ctx, n, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
			t.Errorf("%s: still waiting after the wait ran out (%v)", n, err)
		}
	}
	d := groupData(t, kc)
	if d["stalls"] != "" || d[groupNodeRefusalsKey] != "1" {
		t.Errorf("stalls=%q nodeRefusals=%q: want one node refusal, no stall", d["stalls"], d[groupNodeRefusalsKey])
	}
}
