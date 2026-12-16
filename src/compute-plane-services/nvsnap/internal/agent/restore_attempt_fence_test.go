package agent

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// startAttempt records on group record k1, as the restore of leader's
// instance does when it starts, that leader (by UID) drives it: written
// straight to the record, as another node's agent would.
func startAttempt(t *testing.T, kc *k8sfake.Clientset, leader *corev1.Pod) string {
	t.Helper()
	sum := sha256.Sum256([]byte(leader.Namespace + "\x00" + instanceIdentity(leader)))
	k := "attempt." + hex.EncodeToString(sum[:8])
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	o, err := kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
	if err != nil {
		t.Fatal(err)
	}
	cm := o.(*corev1.ConfigMap).DeepCopy()
	cm.Data[k] = leader.Namespace + "/" + string(leader.UID) + "@" + time.Now().UTC().Format(time.RFC3339)
	if err := kc.Tracker().Update(gvr, cm, "nvsnap-system"); err != nil {
		t.Fatal(err)
	}
	return cm.Data[k]
}

// begunAttempt is startAttempt for an attempt c drives, as
// beginAttemptToken leaves it: c knows it began on the group record
// (attemptOwns). Its token.
func begunAttempt(t *testing.T, c *criuAutoRestorer, kc *k8sfake.Clientset, leader *corev1.Pod) string {
	t.Helper()
	token := startAttempt(t, kc, leader)
	c.begun.Store(token, attemptBegun{home: criuGroupConfigMapName("k1")})
	return token
}

func groupData(t *testing.T, kc *k8sfake.Clientset) map[string]string {
	t.Helper()
	cm, err := kc.CoreV1().ConfigMaps("nvsnap-system").Get(context.Background(), criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	return cm.Data
}

// Review probe (2dde18031): a restored engine dies while its pod is being
// deleted. Its restore is still the instance's current one: the failure is
// recorded (or its checkpoint blocked), and the restore's live rank ends.
func TestFailRestored_TerminatingDeadPodStillRecordsAndEndsTheRestore(t *testing.T) {
	c, kc, _ := rev4171Restored(t)
	ctx := context.Background()
	r0, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-0", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	ref, ok, err := c.restoredBy(ctx, r0)
	if err != nil || !ok {
		t.Fatalf("not watched (%v)", err)
	}
	before := groupData(t, kc)
	now := metav1.Now()
	r0.DeletionTimestamp = &now
	if _, err := kc.CoreV1().Pods("fn").Update(ctx, r0, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	c.failRestored(ctx, r0, ref, errors.New("the restored engine is gone: container engine restarted after the restore"))
	after := groupData(t, kc)
	blocked := c.Blocked(ctx, after["checkpoint.0"]) || c.Blocked(ctx, after["checkpoint.1"])
	if !blocked && after[groupRestoreFailuresKey] == before[groupRestoreFailuresKey] && after["state"] == before["state"] {
		t.Error("a restored engine that died recorded nothing because its pod was terminating")
	}
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("the dead restore's live follower keeps running (%v)", err)
	}
}

// Review probe (2dde18031), as it happens: the rollout deletes the leader
// and its replacement's restore starts while this restore counts the
// collision. The superseded restore counts nothing and replaces nothing.
func TestReplaceColliding_SupersededAfterTheRead(t *testing.T) {
	c, kc, leader := groupFixture(t)
	uidDeleteKube(kc)
	ctx := context.Background()
	gvr := corev1.SchemeGroupVersion.WithResource("pods")
	fired := false
	kc.PrependReactor("get", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if !fired && a.(k8stesting.GetAction).GetName() == criuGroupConfigMapName("k1") {
			fired = true
			_ = kc.Tracker().Delete(gvr, "fn", "kimi-0")
			b := leader.DeepCopy()
			b.UID, b.ResourceVersion = "b-kimi-0", ""
			_ = kc.Tracker().Add(b)
			startAttempt(t, kc, b)
		}
		return false, nil, nil
	})
	token := begunAttempt(t, c, kc, leader)
	c.replaceColliding(ctx, leader, "k1", token, namedPods(t, kc, "fn", "kimi-0", "kimi-1"), &addressCollision{Pods: []string{"fn/kimi-1"}}, logrus.NewEntry(logrus.New()))
	if !fired {
		t.Fatal("the record was never read")
	}
	if d := groupData(t, kc); d["replacements"] != "" {
		t.Errorf("replacements=%q: a superseded restore counted a replacement", d["replacements"])
	}
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{}); err != nil {
		t.Errorf("a superseded restore replaced a rank (%v)", err)
	}
}

// Every write a restore's end makes is fenced on the instance's current
// attempt: a superseded restore writes nothing; the current one writes.
func TestEndGroup_WritesOnlyForTheCurrentAttempt(t *testing.T) {
	type check func(t *testing.T, c *criuAutoRestorer, kc *k8sfake.Clientset, wrote bool)
	for _, tc := range []struct {
		name          string
		restoreFailed bool
		cause         error
		record        map[string]string
		check         check
	}{
		{"not run: a stall", false, errors.New("registrations: boom"), nil,
			func(t *testing.T, _ *criuAutoRestorer, kc *k8sfake.Clientset, wrote bool) {
				if got := groupData(t, kc)["stalls"] != ""; got != wrote {
					t.Errorf("stall counted=%v, want %v", got, wrote)
				}
			}},
		{"failed: checkpoints blocked", true, &groupRestoreFailure{err: errors.New("criu restore: exit status 1")}, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "fn"},
			func(t *testing.T, c *criuAutoRestorer, kc *k8sfake.Clientset, wrote bool) {
				ctx := context.Background()
				if got := c.Blocked(ctx, "c0") && c.Blocked(ctx, "c1"); got != wrote {
					t.Errorf("checkpoints blocked=%v, want %v", got, wrote)
				}
				if got := groupData(t, kc)["state"] == criuGroupStateRestoreFailed; got != wrote {
					t.Errorf("capture ended=%v, want %v", got, wrote)
				}
			}},
		{"failed on a faulty GPU: counted apart", true, &gpuFaultError{Faults: []gpuFault{{}}, cause: errors.New("init")}, nil,
			func(t *testing.T, _ *criuAutoRestorer, kc *k8sfake.Clientset, wrote bool) {
				if got := groupData(t, kc)[groupGPUFaultsKey] != ""; got != wrote {
					t.Errorf("GPU fault counted=%v, want %v", got, wrote)
				}
			}},
	} {
		for _, superseded := range []bool{true, false} {
			t.Run(tc.name+map[bool]string{true: "/superseded", false: "/current"}[superseded], func(t *testing.T) {
				c, kc, leader := groupFixture(t)
				uidDeleteKube(kc)
				ctx := context.Background()
				if tc.record != nil {
					setRecord(t, kc, tc.record)
				}
				startAttempt(t, kc, leader)
				ranks := namedPods(t, kc, "fn", "kimi-0", "kimi-1")
				if superseded {
					b := replaceRanks(t, kc, "kimi-0", "kimi-1")
					bl, _ := kc.CoreV1().Pods("fn").Get(ctx, "kimi-0", metav1.GetOptions{})
					startAttempt(t, kc, bl)
					defer func() {
						for n, uid := range b {
							if p, err := kc.CoreV1().Pods("fn").Get(ctx, n, metav1.GetOptions{}); err != nil || p.UID != uid {
								t.Errorf("%s: the current attempt's pod was deleted (%v)", n, err)
							}
						}
					}()
				}
				c.failRanks(ctx, leader, "k1", ranks, tc.restoreFailed, tc.cause, logrus.NewEntry(logrus.New()))
				tc.check(t, c, kc, !superseded)
			})
		}
	}
}

// The restored-pod watch's end is fenced the same way: a restore of the
// instance started since (its ranks replaced) makes the dead restore's end
// write nothing and delete nothing.
func TestFailRestored_SupersededWritesNothing(t *testing.T) {
	c, kc, _ := rev4171Restored(t)
	ctx := context.Background()
	r0, _ := kc.CoreV1().Pods("fn").Get(ctx, "kimi-0", metav1.GetOptions{})
	ref, ok, err := c.restoredBy(ctx, r0)
	if err != nil || !ok {
		t.Fatalf("not watched (%v)", err)
	}
	before := groupData(t, kc)
	b := r0.DeepCopy()
	b.Name, b.UID, b.ResourceVersion = "kimi-0b", "b-kimi-0", ""
	if _, err := kc.CoreV1().Pods("fn").Create(ctx, b, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	startAttempt(t, kc, b)
	c.failRestored(ctx, r0, ref, errors.New("the restored engine is gone"))
	after := groupData(t, kc)
	if after[groupRestoreFailuresKey] != before[groupRestoreFailuresKey] || after["state"] != before["state"] ||
		c.Blocked(ctx, after["checkpoint.0"]) || c.Blocked(ctx, after["checkpoint.1"]) {
		t.Errorf("a superseded restore's end wrote: %v -> %v", before, after)
	}
	// Its restored follower runs the superseded attempt's engine, which
	// the current attempt does not hold: it ends with the attempt
	// (endGroup's superseded exit), and its replacement restores again.
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("the superseded attempt's restored follower is still there (%v)", err)
	}
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-0b", metav1.GetOptions{}); err != nil {
		t.Errorf("the current attempt's leader was deleted (%v)", err)
	}
}

// A collision of the current attempt is counted and replaces the rank.
func TestReplaceColliding_CurrentAttemptCounts(t *testing.T) {
	c, kc, leader := groupFixture(t)
	uidDeleteKube(kc)
	ctx := context.Background()
	token := begunAttempt(t, c, kc, leader)
	c.replaceColliding(ctx, leader, "k1", token, namedPods(t, kc, "fn", "kimi-0", "kimi-1"), &addressCollision{Pods: []string{"fn/kimi-1"}}, logrus.NewEntry(logrus.New()))
	if d := groupData(t, kc); d["replacements"] != "1" {
		t.Errorf("replacements=%q, want 1", d["replacements"])
	}
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Errorf("the colliding rank was not replaced (%v)", err)
	}
}

// A collision whose record cannot be read counts nothing and replaces
// nothing; the leader's next event drives the restore again.
func TestReplaceColliding_UnreadableRecordRetries(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	saved := groupRecordRetry
	t.Cleanup(func() { groupRecordRetry = saved })
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Millisecond, time.Millisecond, 50*time.Millisecond
	kc.PrependReactor("get", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.(k8stesting.GetAction).GetName() == criuGroupConfigMapName("k1") {
			return true, nil, apierrors.NewServiceUnavailable("etcd leader change")
		}
		return false, nil, nil
	})
	c.attempted.Store("restore/"+string(leader.UID), struct{}{})
	token := begunAttempt(t, c, kc, leader)
	c.replaceColliding(ctx, leader, "k1", token, namedPods(t, kc, "fn", "kimi-0", "kimi-1"), &addressCollision{Pods: []string{"fn/kimi-1"}}, logrus.NewEntry(logrus.New()))
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{}); err != nil {
		t.Errorf("a rank was replaced with the record unread (%v)", err)
	}
	if _, held := c.attempted.Load("restore/" + string(leader.UID)); held {
		t.Error("the attempt was not released for the leader's next event")
	}
}

// A new restore of an instance takes it over from a leader that is gone,
// and waits while another live leader drives it.
func TestBeginAttempt(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	other := leader.DeepCopy()
	other.Name, other.UID, other.ResourceVersion = "kimi-0x", "x-kimi-0", ""
	if _, err := kc.CoreV1().Pods("fn").Create(ctx, other, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	startAttempt(t, kc, other)
	c.attempted.Store("restore/"+string(leader.UID), struct{}{})
	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	c.restoreGroup(rctx, leader, "k1", 2)
	if _, held := c.attempted.Load("restore/" + string(leader.UID)); held {
		t.Error("a restore held by another live leader did not release its attempt to retry")
	}
	if err := kc.CoreV1().Pods("fn").Delete(ctx, "kimi-0x", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	if ok, err := c.beginAttempt(ctx, "k1", leader); err != nil || !ok {
		t.Errorf("beginAttempt = %v, %v over a gone leader; want taken over", ok, err)
	}
}

// A restore whose attempt cannot be recorded when it starts (the record
// cannot be written) does nothing and lets the leader's next event drive
// it again.
func TestRestoreGroup_UnreadableAttemptRetries(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	saved := groupRecordRetry
	t.Cleanup(func() { groupRecordRetry = saved })
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Millisecond, time.Millisecond, 50*time.Millisecond
	kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.(k8stesting.UpdateAction).GetObject().(metav1.Object).GetName() == criuGroupConfigMapName("k1") {
			return true, nil, apierrors.NewServiceUnavailable("etcd leader change")
		}
		return false, nil, nil
	})
	c.attempted.Store("restore/"+string(leader.UID), struct{}{})
	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	c.restoreGroup(rctx, leader, "k1", 2)
	if rctx.Err() != nil {
		t.Error("the restore waited instead of returning")
	}
	if _, held := c.attempted.Load("restore/" + string(leader.UID)); held {
		t.Error("the attempt was not released for the leader's next event")
	}
	for _, n := range []string{"kimi-0", "kimi-1"} {
		if _, err := kc.CoreV1().Pods("fn").Get(ctx, n, metav1.GetOptions{}); err != nil {
			t.Errorf("%s deleted with the record unread (%v)", n, err)
		}
	}
}

// A restore's end whose record cannot be written, or whose tenant scope
// cannot be read, does not know whether it is still the instance's
// current attempt: it records and blocks nothing and releases the attempt.
// A restore that chose its ranks still ends them, each by its UID; one
// that did not ends nothing.
func TestEndGroup_UnknownCurrencyRecordsNothing(t *testing.T) {
	for _, tc := range []struct {
		name  string
		fail  func(kc *k8sfake.Clientset)
		ranks bool
	}{
		{"record unwritable, ranks chosen", failRecordUpdate, true},
		{"record unwritable, ranks not chosen", failRecordUpdate, false},
		{"tenant scope unreadable, ranks chosen", failNamespaceRead, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, kc, leader := groupFixture(t)
			ctx := context.Background()
			saved := groupRecordRetry
			t.Cleanup(func() { groupRecordRetry = saved })
			groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Millisecond, time.Millisecond, 50*time.Millisecond
			setRecord(t, kc, map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "fn"})
			if tc.ranks {
				// A restore that ran wrote its restoring claim first.
				for _, n := range []string{"kimi-0", "kimi-1"} {
					setClaim(t, kc, n, claimRestoring+" fn/"+string(leader.UID)+"@2026-12-12T00:00:00Z#a")
				}
			}
			ranks := namedPods(t, kc, "fn", "kimi-0", "kimi-1")
			tc.fail(kc)
			c.attempted.Store("restore/"+string(leader.UID), struct{}{})
			cause := &groupRestoreFailure{err: errors.New("criu restore: exit status 1")}
			if tc.ranks {
				c.failRanks(ctx, leader, "k1", ranks, true, cause, logrus.NewEntry(logrus.New()))
			} else {
				c.failGroup(ctx, leader, "k1", true, cause, logrus.NewEntry(logrus.New()))
			}
			if c.Blocked(ctx, "c0") || c.Blocked(ctx, "c1") {
				t.Error("checkpoints blocked without knowing the attempt is current")
			}
			if d := groupData(t, kc); d["state"] != criuGroupStateVerifying {
				t.Errorf("state=%q: recorded without knowing the attempt is current", d["state"])
			}
			for _, n := range []string{"kimi-0", "kimi-1"} {
				_, err := kc.CoreV1().Pods("fn").Get(ctx, n, metav1.GetOptions{})
				if tc.ranks && !apierrors.IsNotFound(err) {
					t.Errorf("%s: the restore's own rank was not ended (%v)", n, err)
				}
				if !tc.ranks && err != nil {
					t.Errorf("%s: deleted by a restore that had not chosen its ranks (%v)", n, err)
				}
			}
			if _, held := c.attempted.Load("restore/" + string(leader.UID)); held {
				t.Error("the attempt was not released for the leader's next event")
			}
		})
	}
}

func failRecordUpdate(kc *k8sfake.Clientset) {
	kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if a.(k8stesting.UpdateAction).GetObject().(metav1.Object).GetName() == criuGroupConfigMapName("k1") {
			return true, nil, apierrors.NewServiceUnavailable("etcd leader change")
		}
		return false, nil, nil
	})
}

func failNamespaceRead(kc *k8sfake.Clientset) {
	criuScopeCache.Delete("fn")
	kc.PrependReactor("get", "namespaces", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
	})
}

// The replacement's restore starts between the collision's record read and
// its write: the write conflicts, and the retry reads the new attempt and
// counts and replaces nothing.
func TestReplaceColliding_SupersededBetweenReadAndWrite(t *testing.T) {
	c, kc, leader := groupFixture(t)
	uidDeleteKube(kc)
	ctx := context.Background()
	startAttempt(t, kc, leader)
	gvr := corev1.SchemeGroupVersion.WithResource("pods")
	fired := false
	kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if fired || a.(k8stesting.UpdateAction).GetObject().(metav1.Object).GetName() != criuGroupConfigMapName("k1") {
			return false, nil, nil
		}
		fired = true
		_ = kc.Tracker().Delete(gvr, "fn", "kimi-0")
		b := leader.DeepCopy()
		b.UID, b.ResourceVersion = "b-kimi-0", ""
		_ = kc.Tracker().Add(b)
		startAttempt(t, kc, b)
		return true, nil, apierrors.NewConflict(corev1.Resource("configmaps"), criuGroupConfigMapName("k1"), errors.New("the object has been modified"))
	})
	token := begunAttempt(t, c, kc, leader)
	c.replaceColliding(ctx, leader, "k1", token, namedPods(t, kc, "fn", "kimi-0", "kimi-1"), &addressCollision{Pods: []string{"fn/kimi-1"}}, logrus.NewEntry(logrus.New()))
	if !fired {
		t.Fatal("the record was never written")
	}
	if d := groupData(t, kc); d["replacements"] != "" {
		t.Errorf("replacements=%q: the retry after the conflict counted a replacement", d["replacements"])
	}
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{}); err != nil {
		t.Errorf("a superseded restore replaced a rank (%v)", err)
	}
}

// A restore that another one of the instance superseded while it restored
// does not take the instance back: the newer attempt's entry stays.
func TestRestoreGroup_SupersededSuccessKeepsTheNewerAttempt(t *testing.T) {
	c, kc, leader, dyn := kubeGroupRestoreFixture(t)
	ctx := context.Background()
	b := leader.DeepCopy()
	b.Name, b.UID, b.ResourceVersion = "kimi-0b", "b-kimi-0", ""
	before := groupData(t, kc)
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		// The takeover production allows: the leader is being deleted,
		// and the new leader's beginAttempt takes the instance over.
		a, err := kc.CoreV1().Pods("fn").Get(ctx, leader.Name, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		now := metav1.Now()
		a.DeletionTimestamp = &now
		if _, err := kc.CoreV1().Pods("fn").Update(ctx, a, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		if _, err := kc.CoreV1().Pods("fn").Create(ctx, b, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		if ok, err := c.beginAttempt(ctx, "k1", b); err != nil || !ok {
			t.Fatalf("beginAttempt = %v, %v: no takeover from a leader being deleted", ok, err)
		}
		return &GroupRestoreResult{}, nil
	}
	rctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	follower, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-1", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	c.restoreGroup(rctx, leader, "k1", 2)
	d := groupData(t, kc)
	_, driver, ranks := parseAttempt(d[groupAttemptKey(leader)])
	if driver != b.UID || ranks != nil {
		t.Errorf("attempt driver=%s ranks=%v: the superseded restore took the instance back", driver, ranks)
	}
	if d[groupRestoredPodsKey] != before[groupRestoredPodsKey] {
		t.Errorf("restoredPods=%q: a superseded restore published its result", d[groupRestoredPodsKey])
	}
	// The one restored-pod watch is each pod's own entry
	// (restored_watch_entries.go): a superseded restore writes none.
	for _, uid := range []types.UID{leader.UID, follower.UID} {
		if _, ok, err := c.restoredWatchOf(ctx, uid); err != nil || ok {
			t.Errorf("%s: watched (%v, %v): a superseded restore wrote a watch entry", uid, ok, err)
		}
	}
	if l, err := dyn.Resource(dynamoWorkerMetadata).Namespace("fn").List(ctx, metav1.ListOptions{}); err != nil || len(l.Items) != 0 {
		t.Errorf("registrations left (%v): a superseded restore published a route", err)
	}
	// Restored, unpublished and superseded: its ranks end with it, by
	// UID (the leader was being deleted already), so none is left a
	// running restored engine that looks like a placeholder.
	for _, n := range []string{"kimi-0", "kimi-1"} {
		p, err := kc.CoreV1().Pods("fn").Get(ctx, n, metav1.GetOptions{})
		if err == nil && p.DeletionTimestamp == nil {
			t.Errorf("%s: left running by a superseded restore that restored it", n)
		}
		if err == nil && p.Annotations[webhook.CRIURestoredAnnotation] != "" {
			t.Errorf("%s: marked restored by a superseded restore", n)
		}
	}
	if _, err := kc.CoreV1().Pods("fn").Get(ctx, "kimi-0b", metav1.GetOptions{}); err != nil {
		t.Errorf("the newer leader was deleted (%v)", err)
	}
}

// A restore whose tenant scope cannot be read when it starts cannot tell
// whether it may record its attempt: it does nothing and retries.
func TestRestoreGroup_UnreadableTenantScopeRetries(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	criuScopeCache.Delete("fn")
	kc.PrependReactor("get", "namespaces", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
	})
	c.attempted.Store("restore/"+string(leader.UID), struct{}{})
	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	c.restoreGroup(rctx, leader, "k1", 2)
	if rctx.Err() != nil {
		t.Error("the restore went on without knowing whether it may record its attempt")
	}
	if _, held := c.attempted.Load("restore/" + string(leader.UID)); held {
		t.Error("the attempt was not released for the leader's next event")
	}
	if d := groupData(t, kc); d[groupAttemptKey(leader)] != "" {
		t.Errorf("an attempt was recorded: %q", d[groupAttemptKey(leader)])
	}
}

// A restore's end leaves a rank that is already being deleted to that
// delete, and ends the rest.
func TestEndGroup_TerminatingRankIsLeftToItsDelete(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	ranks := namedPods(t, kc, "fn", "kimi-0", "kimi-1")
	now := metav1.Now()
	ranks[1].DeletionTimestamp = &now
	if _, err := kc.CoreV1().Pods("fn").Update(ctx, ranks[1], metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	deletes := map[string]int{}
	kc.PrependReactor("delete", "pods", func(a k8stesting.Action) (bool, runtime.Object, error) {
		deletes[a.(k8stesting.DeleteAction).GetName()]++
		return false, nil, nil
	})
	c.failRanks(ctx, leader, "k1", ranks, false, errors.New("registrations: boom"), logrus.NewEntry(logrus.New()))
	if deletes["kimi-1"] != 0 || deletes["kimi-0"] == 0 {
		t.Errorf("deletes=%v: want the live leader deleted and the terminating rank left", deletes)
	}
	if groupData(t, kc)["stalls"] != "1" {
		t.Error("the stall was not counted")
	}
}

// A record full of attempt entries makes room only from entries none of
// whose pods (driver or restored ranks) is there; an entry of a live
// restore is never dropped, and with no room the new restore does not
// start.
func TestBeginAttempt_FullRecordKeepsLiveFences(t *testing.T) {
	for _, live := range []bool{false, true} {
		t.Run(map[bool]string{false: "gone drivers make room", true: "live drivers refuse"}[live], func(t *testing.T) {
			c, kc, leader := groupFixture(t)
			ctx := context.Background()
			fill := map[string]string{}
			for i := 0; i < groupAttemptsMax; i++ {
				driver := "gone-" + strconv.Itoa(i)
				if live {
					driver = "uid-other-0"
				}
				fill[groupAttemptPrefix+strconv.Itoa(i)] = "fn/" + driver + "@2026-01-01T00:00:00Z"
			}
			// An old takeover of a live instance: the oldest entry.
			other, err := kc.CoreV1().Pods("fn").Get(ctx, "other-0", metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			fill[groupAttemptPrefix+"live"] = "fn/" + string(other.UID) + "@2000-01-01T00:00:00Z"
			// A restored instance whose driver is gone but whose ranks run.
			fill[groupAttemptPrefix+"ranks"] = "fn/gone-driver@2000-01-01T00:00:00Z;" + string(other.UID)
			if live {
				for k := range fill {
					fill[k] = "fn/" + string(other.UID) + "@2000-01-01T00:00:00Z"
				}
			}
			setRecord(t, kc, fill)
			ok, err := c.beginAttempt(ctx, "k1", leader)
			d := groupData(t, kc)
			if d[groupAttemptPrefix+"live"] == "" || d[groupAttemptPrefix+"ranks"] == "" {
				t.Error("the entry of a live restore was dropped")
			}
			if live {
				if err == nil || ok || d[groupAttemptKey(leader)] != "" {
					t.Errorf("beginAttempt = %v, %v on a record full of live restores; want an error and no entry", ok, err)
				}
				return
			}
			if err != nil || !ok || d[groupAttemptKey(leader)] == "" {
				t.Errorf("beginAttempt = %v, %v; want registered after the gone entries made room", ok, err)
			}
		})
	}
}

// A full record's room is judged on each read: a restore whose pod and
// entry appear between beginAttempt's first read and its retry after a
// conflict keeps its entry.
func TestBeginAttempt_FullRecordRetryRelistsPods(t *testing.T) {
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	fill := map[string]string{}
	for i := 0; i < groupAttemptsMax; i++ {
		fill[groupAttemptPrefix+strconv.Itoa(i)] = "fn/gone-" + strconv.Itoa(i) + "@2026-01-01T00:00:00Z"
	}
	setRecord(t, kc, fill)
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	fired := false
	kc.PrependReactor("update", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
		if fired || a.(k8stesting.UpdateAction).GetObject().(metav1.Object).GetName() != criuGroupConfigMapName("k1") {
			return false, nil, nil
		}
		fired = true
		x := leader.DeepCopy()
		x.Name, x.UID, x.ResourceVersion, x.OwnerReferences = "late-0", "late-uid", "", nil
		_ = kc.Tracker().Add(x)
		o, _ := kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
		cm := o.(*corev1.ConfigMap).DeepCopy()
		cm.Data[groupAttemptPrefix+"late"] = "fn/late-uid@2026-12-12T00:00:00Z"
		_ = kc.Tracker().Update(gvr, cm, "nvsnap-system")
		return true, nil, apierrors.NewConflict(corev1.Resource("configmaps"), criuGroupConfigMapName("k1"), errors.New("the object has been modified"))
	})
	ok, err := c.beginAttempt(ctx, "k1", leader)
	if !fired {
		t.Fatal("the record was never written")
	}
	d := groupData(t, kc)
	if d[groupAttemptPrefix+"late"] == "" {
		t.Error("the entry of a restore whose pod appeared after the first list was dropped")
	}
	if err != nil || !ok {
		t.Errorf("beginAttempt = %v, %v; want registered", ok, err)
	}
}

// publishFixture is a kube-discovery group restore whose restore succeeds,
// with every route Create and every pod patch counted. supersede runs on
// the route Create (create) or restored-mark patch (mark) numbered at,
// from 1, before that write goes through: another restore of the instance
// starts then (the reviewer's pass-16 scenario).
type publishFixture struct {
	c       *criuAutoRestorer
	kc      *k8sfake.Clientset
	leader  *corev1.Pod
	creates []string
	marks   []string
	deletes map[string]int
}

func newPublishFixture(t *testing.T, onCreate, onMark func(n int)) *publishFixture {
	t.Helper()
	c, kc, leader, dyn := kubeGroupRestoreFixture(t)
	f := &publishFixture{c: c, kc: kc, leader: leader, deletes: map[string]int{}}
	dyn.PrependReactor("create", "dynamoworkermetadatas", func(act k8stesting.Action) (bool, runtime.Object, error) {
		f.creates = append(f.creates, act.(k8stesting.CreateAction).GetObject().(metav1.Object).GetName())
		if onCreate != nil {
			onCreate(len(f.creates))
		}
		return false, nil, nil
	})
	kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if p := act.(k8stesting.PatchAction); strings.Contains(string(p.GetPatch()), webhook.CRIURestoredAnnotation) {
			f.marks = append(f.marks, p.GetName())
			if onMark != nil {
				onMark(len(f.marks))
			}
		}
		return false, nil, nil
	})
	kc.PrependReactor("delete", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		f.deletes[act.(k8stesting.DeleteAction).GetName()]++
		return false, nil, nil
	})
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		return &GroupRestoreResult{}, nil
	}
	return f
}

// supersede starts another restore of f's instance the way production
// can: f's leader is being deleted, so a new leader's beginAttempt takes
// the instance over. Pod writes go through the tracker, as this runs inside
// the client's reactors. viaBeginAttempt takes the instance over through
// beginAttempt itself; inside a reactor of the pods' client (whose lock it
// holds) that would deadlock, and the entry beginAttempt writes is written
// straight to the record instead (startAttempt).
func (f *publishFixture) supersede(t *testing.T, viaBeginAttempt bool) *corev1.Pod {
	t.Helper()
	gvr := corev1.SchemeGroupVersion.WithResource("pods")
	o, err := f.kc.Tracker().Get(gvr, "fn", f.leader.Name)
	if err != nil {
		t.Fatal(err)
	}
	a := o.(*corev1.Pod).DeepCopy()
	now := metav1.Now()
	a.DeletionTimestamp = &now
	if err := f.kc.Tracker().Update(gvr, a, "fn"); err != nil {
		t.Fatal(err)
	}
	b := f.leader.DeepCopy()
	b.Name, b.UID, b.ResourceVersion = "kimi-0b", "b-kimi-0", ""
	if err := f.kc.Tracker().Add(b); err != nil {
		t.Fatal(err)
	}
	if !viaBeginAttempt {
		startAttempt(t, f.kc, b)
		return b
	}
	if ok, err := f.c.beginAttempt(context.Background(), "k1", b); err != nil || !ok {
		t.Fatalf("beginAttempt = %v, %v: the new leader did not take over from a leader being deleted", ok, err)
	}
	return b
}

func (f *publishFixture) run(t *testing.T) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	f.c.restoreGroup(ctx, f.leader, "k1", 2)
}

// routesLeft lists the DynamoWorkerMetadata objects in the restore's
// namespace.
func (f *publishFixture) routesLeft(t *testing.T) []string {
	t.Helper()
	l, err := f.c.a.dynClient.Resource(dynamoWorkerMetadata).Namespace("fn").List(context.Background(), metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	out := make([]string, 0, len(l.Items))
	for _, o := range l.Items {
		out = append(out, o.GetName())
	}
	return out
}

// The fixture publishes more than one route and marks both ranks when
// nothing supersedes it: the tests below would otherwise prove nothing.
func TestRestoreGroup_PublishFixturePublishesEveryRouteAndMark(t *testing.T) {
	f := newPublishFixture(t, nil, nil)
	f.run(t)
	if len(f.creates) < 2 || len(f.marks) != 2 || len(f.routesLeft(t)) != len(f.creates) {
		t.Fatalf("creates=%v marks=%v routes=%v: want at least two routes and both ranks marked", f.creates, f.marks, f.routesLeft(t))
	}
}

// Pass-16 review (f16b3e41a): another restore of the instance takes over
// during the first route Create, after this restore wrote the group
// record. This restore publishes no later route, marks no rank restored,
// and withdraws the route it wrote; its ranks are the rollout's (no
// delete), and the newer attempt keeps the instance.
func TestRestoreGroup_SupersededDuringTheFirstRouteCreatePublishesNothingMore(t *testing.T) {
	var f *publishFixture
	var b *corev1.Pod
	f = newPublishFixture(t, func(n int) {
		if n == 1 {
			b = f.supersede(t, true)
		}
	}, nil)
	f.run(t)
	if len(f.creates) != 1 {
		t.Errorf("creates=%v: a superseded restore published a later route", f.creates)
	}
	if len(f.marks) != 0 {
		t.Errorf("marks=%v: a superseded restore marked a rank restored", f.marks)
	}
	if r := f.routesLeft(t); len(r) != 0 {
		t.Errorf("routes=%v: the superseded restore's route was not withdrawn", r)
	}
	f.assertSupersededEnded(t)
	if _, driver, _ := parseAttempt(groupData(t, f.kc)[groupAttemptKey(f.leader)]); b == nil || driver != b.UID {
		t.Errorf("attempt driver=%s: the newer attempt lost the instance", driver)
	}
}

// Superseded during the last route Create: every route was written, and
// the check before the first mark finds the restore superseded. No rank is marked
// and the routes are withdrawn.
func TestRestoreGroup_SupersededDuringTheLastRouteCreateMarksNothing(t *testing.T) {
	total := len(func() []string {
		f := newPublishFixture(t, nil, nil)
		f.run(t)
		return f.creates
	}())
	var f *publishFixture
	f = newPublishFixture(t, func(n int) {
		if n == total {
			f.supersede(t, true)
		}
	}, nil)
	f.run(t)
	if len(f.creates) != total {
		t.Fatalf("creates=%v: want all %d routes written before the takeover", f.creates, total)
	}
	if len(f.marks) != 0 {
		t.Errorf("marks=%v: a superseded restore marked a rank restored", f.marks)
	}
	if r := f.routesLeft(t); len(r) != 0 {
		t.Errorf("routes=%v: the superseded restore's routes were not withdrawn", r)
	}
	f.assertSupersededEnded(t)
}

// Superseded during the leader's restored mark: the follower is not
// marked, and the routes are withdrawn. The follower, restored though
// unmarked, ends with the attempt (by UID); the newer leader stays.
func TestRestoreGroup_SupersededDuringTheFirstMarkMarksNoFollower(t *testing.T) {
	var f *publishFixture
	f = newPublishFixture(t, nil, func(n int) {
		if n == 1 {
			f.supersede(t, false)
		}
	})
	f.run(t)
	if len(f.marks) != 1 {
		t.Errorf("marks=%v: a superseded restore marked its follower restored", f.marks)
	}
	if r := f.routesLeft(t); len(r) != 0 {
		t.Errorf("routes=%v: the superseded restore's routes were not withdrawn", r)
	}
	f.assertSupersededEnded(t)
}

// assertSupersededEnded checks a superseded restore's end
// (endGroup): every rank it restored is deleted or being deleted, so none
// is left a running restored engine; the newer leader is never deleted.
func (f *publishFixture) assertSupersededEnded(t *testing.T) {
	t.Helper()
	for _, n := range []string{"kimi-0", "kimi-1"} {
		p, err := f.kc.CoreV1().Pods("fn").Get(context.Background(), n, metav1.GetOptions{})
		if err == nil && p.DeletionTimestamp == nil && f.deletes[n] == 0 {
			t.Errorf("%s: restored by the superseded restore and left running (deletes=%v)", n, f.deletes)
		}
	}
	if f.deletes["kimi-0b"] != 0 {
		t.Errorf("deletes=%v: the newer leader was deleted", f.deletes)
	}
}

// The record cannot be read during the route writes: whether the restore
// is still the instance's cannot be told. It publishes nothing more,
// withdraws its route and ends its own ranks, which restore again.
func TestRestoreGroup_UnreadableRecordDuringTheRoutesPublishesNothingMore(t *testing.T) {
	var f *publishFixture
	f = newPublishFixture(t, func(n int) {
		if n == 1 {
			f.kc.PrependReactor("get", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
				return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
			})
		}
	}, nil)
	f.run(t)
	if len(f.creates) != 1 {
		t.Errorf("creates=%v: a restore that cannot tell it is current published a later route", f.creates)
	}
	if len(f.marks) != 0 {
		t.Errorf("marks=%v: a restore that cannot tell it is current marked a rank restored", f.marks)
	}
	if r := f.routesLeft(t); len(r) != 0 {
		t.Errorf("routes=%v: the route was not withdrawn", r)
	}
	if f.deletes["kimi-0"] == 0 || f.deletes["kimi-1"] == 0 {
		t.Errorf("deletes=%v: want the restore's own ranks ended", f.deletes)
	}
}

// The record cannot be read during the leader's restored mark: the
// follower is not marked, the routes are withdrawn and the restore's own
// ranks end.
func TestRestoreGroup_UnreadableRecordDuringTheMarksMarksNoFollower(t *testing.T) {
	var broken atomic.Bool
	f := newPublishFixture(t, nil, func(n int) { broken.Store(true) })
	f.kc.PrependReactor("get", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		if broken.Load() {
			return true, nil, apierrors.NewServiceUnavailable("apiserver unavailable")
		}
		return false, nil, nil
	})
	f.run(t)
	if len(f.marks) != 1 {
		t.Errorf("marks=%v: a restore that cannot tell it is current marked its follower restored", f.marks)
	}
	if r := f.routesLeft(t); len(r) != 0 {
		t.Errorf("routes=%v: the routes were not withdrawn", r)
	}
	if f.deletes["kimi-0"] == 0 || f.deletes["kimi-1"] == 0 {
		t.Errorf("deletes=%v: want the restore's own ranks ended", f.deletes)
	}
}
