package agent

import (
	"context"
	corev1 "k8s.io/api/core/v1"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// Complete given the placeholders out of slot order writes each
// registration for its own slot's pod (inSlotOrder). Review R4-1: exit 1
// on 05150c1c5.
func TestNSRestoreCompleteRegistersEachSlotsOwnPod(t *testing.T) {
	b := newCrossBed(t)
	view, ph, _ := b.collisionBed(t, "10.1.0.6")
	n := &nsCapture{a: b.a, c: b.c, cfg: nscapture.DefaultConfig()}
	listOrder := []*corev1.Pod{ph[2], ph[0], ph[1]}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	if err := (&nsRestoreEngine{n: n, log: quietEntry()}).Complete(ctx, view, listOrder, time.Time{}, func(context.Context) (bool, error) { return true, nil }); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	l, err := b.a.dynClient.Resource(dynamoWorkerMetadata).Namespace("a").List(ctx, metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	// The fixture keeps one registration, the GPU worker's (slot 2).
	if len(l.Items) != 1 {
		t.Fatalf("%d registrations, want the worker's one", len(l.Items))
	}
	var owner *metav1.OwnerReference
	for _, r := range l.Items[0].GetOwnerReferences() {
		if r.Controller != nil && *r.Controller {
			owner = &r
		}
	}
	if owner == nil || owner.Name != ph[2].Name || owner.UID != ph[2].UID {
		t.Fatalf("registration %s is controlled by %+v, not the GPU worker %s (%s)", l.Items[0].GetName(), owner, ph[2].Name, ph[2].UID)
	}
}
