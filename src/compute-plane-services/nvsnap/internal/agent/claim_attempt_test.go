package agent

import (
	"context"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/nscapture"
)

// A claim of an instance ID is held by the restore attempt that took it,
// not by its pod (claimInstanceID, releaseInstanceID).

// claimAttemptRecord is a group record of two ranks, registered as
// instances 111 and 222.
func claimAttemptRecord(t *testing.T) map[string]string {
	t.Helper()
	s0, s1 := workerSpecID("10.0.0.1", 111), workerSpecID("10.0.0.2", 222)
	record, err := (&Agent{kubeClient: noServices(), dynClient: fakeDyn(workerCR("a", "w-0", "w-0", "u0", true, s0), workerCR("a", "w-1", "w-1", "u1", true, s1))}).
		recordRegistrations(context.Background(), []*corev1.Pod{kubeRank("a", "w-0", "u0", "10.0.0.1", "kubernetes"), kubeRank("a", "w-1", "u1", "10.0.0.2", "kubernetes")})
	if err != nil {
		t.Fatal(err)
	}
	return record
}

// claimHolders is each instance claim of ns, as "id=pod/attempt".
func claimHolders(t *testing.T, kc *k8sfake.Clientset, ns string) []string {
	t.Helper()
	cms, err := kc.CoreV1().ConfigMaps(ns).List(context.Background(), metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, cm := range cms.Items {
		if id, ok := strings.CutPrefix(cm.Name, instanceClaimPrefix); ok {
			out = append(out, id+"="+cm.Data["pod"]+"/"+cm.Data[instanceClaimAttempt])
		}
	}
	sort.Strings(out)
	return out
}

// enforceConfigMapVersions makes kc's ConfigMaps behave as the API server's
// do for the claims: every write gets a new resourceVersion, and an update
// or a delete whose resourceVersion (or UID) precondition is stale fails
// with a conflict (an update with none is unconditional). The fake
// tracker does neither. It returns a write for reactors, which may not
// call the client: cm stored with a new resourceVersion.
func enforceConfigMapVersions(kc *k8sfake.Clientset) func(cm *corev1.ConfigMap) error {
	var mu sync.Mutex
	n := 1000
	next := func() string { n++; return strconv.Itoa(n) }
	gvr := schema.GroupVersionResource{Version: "v1", Resource: "configmaps"}
	kc.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		mu.Lock()
		defer mu.Unlock()
		cm := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
		cm.ResourceVersion = next()
		cm.UID = types.UID("uid-" + cm.ResourceVersion)
		return false, nil, nil
	})
	kc.PrependReactor("update", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		mu.Lock()
		defer mu.Unlock()
		cm := act.(k8stesting.UpdateAction).GetObject().(*corev1.ConfigMap)
		o, err := kc.Tracker().Get(gvr, cm.Namespace, cm.Name)
		if err != nil {
			return true, nil, err
		}
		cur := o.(*corev1.ConfigMap)
		if cm.ResourceVersion != "" && cm.ResourceVersion != cur.ResourceVersion {
			return true, nil, apierrors.NewConflict(gvr.GroupResource(), cm.Name, fmt.Errorf("resourceVersion %s is not %s", cm.ResourceVersion, cur.ResourceVersion))
		}
		cm.UID = cur.UID
		cm.ResourceVersion = next()
		return false, nil, nil
	})
	kc.PrependReactor("delete", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		mu.Lock()
		defer mu.Unlock()
		d := act.(k8stesting.DeleteActionImpl)
		o, err := kc.Tracker().Get(gvr, d.Namespace, d.Name)
		if err != nil {
			return true, nil, err
		}
		cur := o.(*corev1.ConfigMap)
		if pre := d.DeleteOptions.Preconditions; pre != nil {
			if (pre.ResourceVersion != nil && *pre.ResourceVersion != cur.ResourceVersion) || (pre.UID != nil && *pre.UID != cur.UID) {
				return true, nil, apierrors.NewConflict(gvr.GroupResource(), d.Name, fmt.Errorf("precondition failed"))
			}
		}
		return false, nil, nil
	})
	return func(cm *corev1.ConfigMap) error {
		mu.Lock()
		defer mu.Unlock()
		cm.ResourceVersion = next()
		return kc.Tracker().Update(gvr, cm, cm.Namespace)
	}
}

// Regression (review of b7e292534, E1): attempt A and then attempt B
// restore onto the same pods; A ends unpublished and releases. B's
// claims are kept, a third replica C restoring from the same capture is
// refused, and every instance has one route: B's.
func TestClaimInstanceID_AnEarlierAttemptOnTheSamePodsLeavesTheLaterOnesClaims(t *testing.T) {
	ctx := context.Background()
	record := claimAttemptRecord(t)
	kc := k8sfake.NewSimpleClientset()
	enforceConfigMapVersions(kc)
	a := &Agent{dynClient: fakeDyn(), kubeClient: kc, log: logrus.New()}
	p0, p1 := kubeRank("a", "p-0", "n0", "10.0.9.1", "kubernetes"), kubeRank("a", "p-1", "n1", "10.0.9.2", "kubernetes")
	q0, q1 := kubeRank("a", "q-0", "m0", "10.0.8.1", "kubernetes"), kubeRank("a", "q-1", "m1", "10.0.8.2", "kubernetes")
	createPods(t, kc, p0, p1, q0, q1)

	laterA, err := a.writeRegistrations(ctx, "attempt-A", record, []*corev1.Pod{p0, p1})
	if err != nil {
		t.Fatal(err)
	}
	laterB, err := a.writeRegistrations(ctx, "attempt-B", record, []*corev1.Pod{p0, p1})
	if err != nil {
		t.Fatalf("attempt B on the same pods: %v", err)
	}
	want := []string{"111=p-0/attempt-B", "222=p-1/attempt-B"}
	if got := claimHolders(t, kc, "a"); !slices.Equal(got, want) {
		t.Fatalf("after B: claims %v, want %v (B takes A's over)", got, want)
	}
	a.releaseClaimsOf(ctx, laterA) // A ends unpublished
	if got := claimHolders(t, kc, "a"); !slices.Equal(got, want) {
		t.Fatalf("after A's release: claims %v, want %v (B's kept)", got, want)
	}
	if _, err := a.writeRegistrations(ctx, "attempt-C", record, []*corev1.Pod{q0, q1}); err == nil || !strings.Contains(err.Error(), "held by pod") {
		t.Fatalf("replica C restoring from the same capture while B holds its instances: %v, want refused", err)
	}
	if got := claimHolders(t, kc, "a"); !slices.Equal(got, want) {
		t.Fatalf("after C's refusal: claims %v, want %v", got, want)
	}
	if err := a.writeRestoredRegistrations(ctx, laterB); err != nil {
		t.Fatal(err)
	}
	l, err := a.dynClient.Resource(dynamoWorkerMetadata).Namespace("a").List(ctx, metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	routes := map[string][]string{}
	for _, o := range l.Items {
		for _, e := range o.Object["spec"].(map[string]any)["data"].(map[string]any)["endpoints"].(map[string]any) {
			id := fmt.Sprint(e.(map[string]any)["instance_id"])
			routes[id] = append(routes[id], o.GetName())
		}
	}
	if len(routes) != 2 {
		t.Fatalf("routes %v, want instances 111 and 222", routes)
	}
	for id, by := range routes {
		if len(by) != 1 || !strings.HasPrefix(by[0], "p-") {
			t.Errorf("instance %s routed by %v, want one of B's pods only", id, by)
		}
	}
}

// The same attempt claiming again keeps its claim, unchanged.
func TestClaimInstanceID_TheSameAttemptKeepsItsClaim(t *testing.T) {
	ctx := context.Background()
	kc := k8sfake.NewSimpleClientset()
	enforceConfigMapVersions(kc)
	a := &Agent{kubeClient: kc, log: logrus.New()}
	p := kubeRank("a", "p-0", "n0", "10.0.9.1", "kubernetes")
	createPods(t, kc, p)
	if err := a.claimInstanceID(ctx, "attempt-A", p, "7"); err != nil {
		t.Fatal(err)
	}
	before, err := kc.CoreV1().ConfigMaps("a").Get(ctx, instanceClaimPrefix+"7", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if err := a.claimInstanceID(ctx, "attempt-A", p, "7"); err != nil {
		t.Fatal(err)
	}
	after, err := kc.CoreV1().ConfigMaps("a").Get(ctx, instanceClaimPrefix+"7", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if after.ResourceVersion != before.ResourceVersion || after.Data[instanceClaimAttempt] != "attempt-A" {
		t.Errorf("claim rewritten: %s -> %s, attempt %q", before.ResourceVersion, after.ResourceVersion, after.Data[instanceClaimAttempt])
	}
}

// A takeover from an earlier attempt on the same pod that loses its
// compare-and-swap fails, and the claim stays as the winner wrote it.
func TestClaimInstanceID_ATakeoverThatLosesTheRaceFails(t *testing.T) {
	ctx := context.Background()
	kc := k8sfake.NewSimpleClientset()
	write := enforceConfigMapVersions(kc)
	a := &Agent{kubeClient: kc, log: logrus.New()}
	p := kubeRank("a", "p-0", "n0", "10.0.9.1", "kubernetes")
	createPods(t, kc, p)
	if err := a.claimInstanceID(ctx, "attempt-A", p, "7"); err != nil {
		t.Fatal(err)
	}
	// Between attempt B's read and its update, attempt C takes the claim.
	fired := false
	kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if fired || act.(k8stesting.GetAction).GetName() != instanceClaimPrefix+"7" {
			return false, nil, nil
		}
		fired = true
		o, err := kc.Tracker().Get(act.GetResource(), "a", instanceClaimPrefix+"7")
		if err != nil {
			return true, nil, err
		}
		read := o.(*corev1.ConfigMap).DeepCopy()
		won := read.DeepCopy()
		won.Data[instanceClaimAttempt] = "attempt-C"
		if err := write(won); err != nil {
			return true, nil, err
		}
		return true, read, nil // B read the claim as it was before
	})
	err := a.claimInstanceID(ctx, "attempt-B", p, "7")
	if !fired {
		t.Fatal("the race hook did not run")
	}
	if err == nil || !apierrors.IsConflict(err) {
		t.Fatalf("takeover that lost the race: %v, want a conflict", err)
	}
	if got, want := claimHolders(t, kc, "a"), []string{"7=p-0/attempt-C"}; !slices.Equal(got, want) {
		t.Errorf("claims %v, want %v", got, want)
	}
}

// A release whose claim another attempt on the same pod takes over
// between the release's read and its delete keeps the claim: the delete
// is bound to the version read.
func TestReleaseInstanceID_ATakeoverBetweenTheReadAndTheDeleteKeepsTheClaim(t *testing.T) {
	ctx := context.Background()
	kc := k8sfake.NewSimpleClientset()
	enforceConfigMapVersions(kc)
	a := &Agent{kubeClient: kc, log: logrus.New()}
	p := kubeRank("a", "p-0", "n0", "10.0.9.1", "kubernetes")
	createPods(t, kc, p)
	if err := a.claimInstanceID(ctx, "attempt-A", p, "7"); err != nil {
		t.Fatal(err)
	}
	fired := false
	claimReleaseReadHook = func() {
		fired = true
		if err := a.claimInstanceID(ctx, "attempt-B", p, "7"); err != nil {
			t.Errorf("attempt B's takeover: %v", err)
		}
	}
	t.Cleanup(func() { claimReleaseReadHook = nil })
	if err := a.releaseInstanceID(ctx, "attempt-A", p, "7"); err != nil {
		t.Fatal(err)
	}
	if !fired {
		t.Fatal("the race hook did not run")
	}
	if got, want := claimHolders(t, kc, "a"), []string{"7=p-0/attempt-B"}; !slices.Equal(got, want) {
		t.Errorf("claims %v, want %v (B's takeover kept)", got, want)
	}
}

// A release by the attempt that holds the claim deletes it; one by
// another attempt, or for another pod, leaves it.
func TestReleaseInstanceID_OnlyTheHoldingAttemptReleases(t *testing.T) {
	ctx := context.Background()
	kc := k8sfake.NewSimpleClientset()
	enforceConfigMapVersions(kc)
	a := &Agent{kubeClient: kc, log: logrus.New()}
	p, o := kubeRank("a", "p-0", "n0", "10.0.9.1", "kubernetes"), kubeRank("a", "o-0", "o0", "10.0.9.7", "kubernetes")
	createPods(t, kc, p, o)
	if err := a.claimInstanceID(ctx, "attempt-A", p, "7"); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		attempt string
		pod     *corev1.Pod
	}{{"attempt-B", p}, {"", p}, {"attempt-A", o}} {
		if err := a.releaseInstanceID(ctx, c.attempt, c.pod, "7"); err != nil {
			t.Fatal(err)
		}
		if got, want := claimHolders(t, kc, "a"), []string{"7=p-0/attempt-A"}; !slices.Equal(got, want) {
			t.Fatalf("release by %q for %s: claims %v, want %v", c.attempt, c.pod.Name, got, want)
		}
	}
	if err := a.releaseInstanceID(ctx, "attempt-A", p, "7"); err != nil {
		t.Fatal(err)
	}
	if got := claimHolders(t, kc, "a"); len(got) != 0 {
		t.Errorf("claims %v after the holder's release, want none", got)
	}
}

// A namespace restore's two preparations (before the restore, and
// Complete, by whichever driver) are one attempt: the claims stay as the
// first wrote them.
func TestWriteNamespaceRegistrations_OneAttemptPerSession(t *testing.T) {
	if a, b := nsClaimAttempt(nscapture.Record{Key: "k1"}), nsClaimAttempt(nscapture.Record{Key: "k1"}); a != b || a == "" {
		t.Errorf("one session's attempts %q, %q: want equal and set", a, b)
	}
	if nsClaimAttempt(nscapture.Record{Key: "k1"}) == nsClaimAttempt(nscapture.Record{Key: "k2"}) {
		t.Error("two records name one attempt")
	}
}

// A failed claim can already be on the API server. Exercise the
// registration caller's undo for a create and a same-pod takeover.
func TestWriteRegistrations_LostClaimReply(t *testing.T) {
	ctx := context.Background()
	record := claimAttemptRecord(t)
	for _, verb := range []string{"create", "update"} {
		for _, readFault := range []string{"none", "401", "500", "notfound"} {
			t.Run(verb+"/"+readFault, func(t *testing.T) {
				p0, p1 := kubeRank("a", "p-0", "n0", "10.0.9.1", "kubernetes"), kubeRank("a", "p-1", "n1", "10.0.9.2", "kubernetes")
				kc := k8sfake.NewSimpleClientset(p0, p1)
				a := &Agent{kubeClient: kc, dynClient: fakeDyn(), log: logrus.New()}
				if verb == "update" {
					if err := a.claimInstanceID(ctx, "earlier", p1, "222"); err != nil {
						t.Fatal(err)
					}
				}
				landed, failedRead := false, false
				kc.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
					name := act.(k8stesting.GetAction).GetName()
					if !landed || readFault == "none" || failedRead || name != instanceClaimPrefix+"222" {
						return false, nil, nil
					}
					failedRead = true
					switch readFault {
					case "401":
						return true, nil, apierrors.NewUnauthorized("temporary denial")
					case "500":
						return true, nil, apierrors.NewInternalError(fmt.Errorf("temporary outage"))
					default:
						return true, nil, apierrors.NewNotFound(corev1.Resource("configmaps"), name)
					}
				})
				kc.PrependReactor(verb, "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
					k, ok := writeKeyOf(act)
					if !ok || k.name != instanceClaimPrefix+"222" {
						return false, nil, nil
					}
					handled, _, err := k8stesting.ObjectReaction(kc.Tracker())(act)
					if !handled || err != nil {
						return handled, nil, err
					}
					landed = true
					return true, nil, apierrors.NewServiceUnavailable("claim reply lost")
				})
				_, err := a.writeRegistrations(ctx, "attempt", record, []*corev1.Pod{p0, p1})
				if !landed || err == nil || readFault != "none" && !failedRead {
					t.Fatalf("fault did not trigger: landed %v, read failed %v, err %v", landed, failedRead, err)
				}
				if left := claimHolders(t, kc, "a"); len(left) != 0 {
					t.Fatalf("claims left after undo: %v", left)
				}
			})
		}
	}
}
