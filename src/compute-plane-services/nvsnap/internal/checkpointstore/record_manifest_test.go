// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package checkpointstore

import (
	"context"
	"errors"
	"maps"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

// A record without data is readable by hash, and a later record for the
// same hash from another node adds that node.
func TestRecordManifest_ReadableByHash(t *testing.T) {
	local, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	cm := NewConfigMapBackend(local, fake.NewSimpleClientset(), "nvsnap-system", logrus.New())
	chain := &Chain{Members: []Backend{cm}}
	ctx := context.Background()
	hash := "d9a846172fb1663b4e26ea05c4425ab454386b7dd45d5c01bafbd42445439f93"
	m := Manifest{Hash: hash, CaptureMethod: "criu", CapturedOnNodes: []string{"n1"},
		SourcePodMeta: map[string]string{"engine": "criu", "checkpoint_id": "d9a8__20261008-160856"}}
	if err := chain.RecordManifest(ctx, hash, m); err != nil {
		t.Fatal(err)
	}
	m.CapturedOnNodes = []string{"n2"}
	if err := chain.RecordManifest(ctx, hash, m); err != nil {
		t.Fatal(err)
	}
	got, err := chain.Stat(ctx, hash)
	if err != nil {
		t.Fatal(err)
	}
	if got.CaptureMethod != "criu" || got.SourcePodMeta["checkpoint_id"] != "d9a8__20261008-160856" || len(got.CapturedOnNodes) != 2 {
		t.Errorf("record = %+v", got)
	}
	if err := (&Chain{Members: []Backend{local}}).RecordManifest(ctx, hash, m); !errors.Is(err, ErrUnsupported) {
		t.Errorf("a chain without a record store must say so, got %v", err)
	}
}

func TestFilesystemScopeUsesTheOriginalNamespaceIdentity(t *testing.T) {
	original := FilesystemScope{Namespace: "source", UID: "old", Tenant: "tenant:org=A", Function: "v"}
	meta := map[string]string{}
	original.Stamp(meta)
	for _, tc := range []struct {
		scope FilesystemScope
		want  bool
	}{
		{original, true},
		{FilesystemScope{"source", "new", original.Tenant, "v"}, false},
		{FilesystemScope{"source", "old", "tenant:org=B", "v"}, false},
		{FilesystemScope{"source", "old", original.Tenant, "new"}, false},
		{FilesystemScope{"sibling", "other", original.Tenant, ""}, true},
		{FilesystemScope{"sibling", "other", "tenant:org=B", "v"}, false},
		{FilesystemScope{"sibling", "other", "", "v"}, false},
		{FilesystemScope{"sibling", "", original.Tenant, ""}, false},
	} {
		if got := tc.scope.Allows(meta); got != tc.want {
			t.Errorf("%+v allowed = %v, want %v", tc.scope, got, tc.want)
		}
	}
	delete(meta, SourceNamespaceUIDMetaKey)
	if original.Allows(meta) {
		t.Fatal("accepted a name-only capture")
	}
	original.Tenant = ""
	original.Stamp(meta)
	if !(FilesystemScope{Namespace: "other", UID: "new", Function: "v"}).Allows(meta) {
		t.Fatal("cannot share a captured function version")
	}
}

func TestFilesystemScopeActiveNamespace(t *testing.T) {
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "ns", UID: "uid", Labels: map[string]string{"org": "test", "FUNCTION_VERSION_ID": "fallback", "function-version-id": "current"}}}
	want := FilesystemScope{Namespace: "ns", UID: "uid", Tenant: "tenant:org=test", Function: "current"}
	if got := NewFilesystemScope(ns, "org"); got != want {
		t.Fatalf("scope %+v, want %+v", got, want)
	}
	delete(ns.Labels, "function-version-id")
	want.Tenant, want.Function = "", "fallback"
	if got := NewFilesystemScope(ns, ""); got != want {
		t.Fatalf("scope %+v, want %+v", got, want)
	}
	now := metav1.Now()
	ns.DeletionTimestamp = &now
	for _, invalid := range []*corev1.Namespace{nil, ns, {ObjectMeta: metav1.ObjectMeta{Name: "ns"}}} {
		if got := NewFilesystemScope(invalid, "org"); got != (FilesystemScope{}) {
			t.Errorf("invalid namespace produced %+v", got)
		}
	}
}

func TestFilesystemOwnerAllowsOnlyExactHashAndScope(t *testing.T) {
	ctx := t.Context()
	src := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "source", UID: "old"}}
	hash := "d9a846172fb1663b4e26ea05c4425ab454386b7dd45d5c01bafbd42445439f93"
	owner := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: ownerRecordName(hash), Namespace: "system"}, Data: map[string]string{"hash": hash}}
	NewFilesystemScope(src, "").Stamp(owner.Data)
	kc := fake.NewSimpleClientset(src, owner)
	check := func(h string, want bool) {
		t.Helper()
		if ok, err := FilesystemOwnerAllows(ctx, kc, "system", h, "source", ""); err != nil || ok != want {
			t.Fatalf("owner check for %s: %v err=%v, want %v", h, ok, err, want)
		}
	}
	check(hash, true)
	check(hash[:63]+"4", false)
	delete(owner.Data, SourceNamespaceUIDMetaKey)
	if _, err := kc.CoreV1().ConfigMaps("system").Update(ctx, owner, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	check(hash, false)
}

// An evicted capture may still have a cached copy. Reading the cache
// cannot publish a deleted manifest to the next admission.
func TestStatNeverReRegistersEvictedCapture(t *testing.T) {
	local, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	k := fake.NewSimpleClientset()
	cm := NewConfigMapBackend(local, k, "system", logrus.New())
	const hash = "1111111111111111111111111111111111111111111111111111111111111111"
	if _, err = cm.Put(t.Context(), hash, nil, Manifest{}); err != nil {
		t.Fatal(err)
	}
	if err = k.CoreV1().ConfigMaps("system").Delete(t.Context(), CMNameFor(hash), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, err = cm.Stat(t.Context(), hash); !errors.Is(err, ErrNotFound) {
		t.Fatal("orphan became eligible for restore")
	}
}

func TestPublishLocalManifestLostReply(t *testing.T) {
	ctx := t.Context()
	const hash = "1111111111111111111111111111111111111111111111111111111111111111"
	local, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	client := fake.NewSimpleClientset()
	client.PrependReactor("create", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
		obj := action.(k8stesting.CreateAction).GetObject()
		if createErr := client.Tracker().Create(action.GetResource(), obj, action.GetNamespace()); createErr != nil {
			t.Fatal(createErr)
		}
		return true, nil, errors.New("lost create reply")
	})
	b := NewConfigMapBackend(local, client, "system", nil)
	m := Manifest{CaptureMethod: "cachedir", CapturedOnNodes: []string{"A"}}
	if _, err = b.Put(ctx, hash, nil, m); err != nil {
		t.Fatalf("lost committed capture: %v", err)
	}
	if _, err = local.Stat(ctx, hash); err != nil {
		t.Fatal(err)
	}
	if _, err = b.Stat(ctx, hash); err != nil {
		t.Fatal(err)
	}
}

func TestPublishLocalManifestFailureAllowsRetry(t *testing.T) {
	ctx := t.Context()
	const hash = "1111111111111111111111111111111111111111111111111111111111111111"
	local, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	client := fake.NewSimpleClientset()
	first := true
	client.PrependReactor("create", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		if first {
			first = false
			return true, nil, errors.New("temporarily unavailable")
		}
		return false, nil, nil
	})
	b := NewConfigMapBackend(local, client, "system", nil)
	m := Manifest{CaptureMethod: "cachedir", CapturedOnNodes: []string{"A"}}
	if _, err = b.Put(ctx, hash, nil, m); err == nil {
		t.Fatal("missed publish failure")
	}
	if _, err = b.Put(ctx, hash, nil, m); err != nil {
		t.Fatalf("retry blocked by orphan: %v", err)
	}
	if _, err = b.Stat(ctx, hash); err != nil {
		t.Fatal(err)
	}
}

func TestPublishLocalManifestGenerationCollision(t *testing.T) {
	ctx := t.Context()
	const hash = "1111111111111111111111111111111111111111111111111111111111111111"
	client := fake.NewSimpleClientset()
	makeStore := func() *ConfigMapBackend {
		l, err := NewLocal(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		return NewConfigMapBackend(l, client, "system", nil)
	}
	a, b := makeStore(), makeStore()
	m := Manifest{CaptureMethod: "rootfs", CapturedAt: time.Now().UTC(), CapturedOnNodes: []string{"A"}}
	if _, err := a.Put(ctx, hash, nil, m); err != nil {
		t.Fatal(err)
	}
	other := m
	other.CapturedAt = m.CapturedAt.Add(time.Hour)
	other.CapturedOnNodes = []string{"B"}
	if _, err := b.Put(ctx, hash, nil, other); err == nil {
		t.Fatal("different generations merged")
	}
	got, err := a.Stat(ctx, hash)
	if err != nil || !got.CapturedAt.Equal(m.CapturedAt) || len(got.CapturedOnNodes) != 1 || got.CapturedOnNodes[0] != "A" {
		t.Fatalf("original registration changed: %+v %v", got, err)
	}
	// The second importer already has a pending local tree when the
	// first importer wins registration. Retry must add the second node.
	fail := true
	client.PrependReactor("create", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		if fail {
			return true, nil, errors.New("offline")
		}
		return false, nil, nil
	})
	client.PrependReactor("get", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
		if fail && action.(k8stesting.GetAction).GetName() == CMNameFor(hash) {
			return true, nil, errors.New("offline")
		}
		return false, nil, nil
	})
	other.CapturedAt = m.CapturedAt
	if _, err = b.Put(ctx, hash, nil, other); err == nil {
		t.Fatal("expected interrupted publication")
	}
	fail = false
	if _, err = b.Put(ctx, hash, nil, other); err != nil {
		t.Fatal(err)
	}
	if got, err = a.Stat(ctx, hash); err != nil || len(got.CapturedOnNodes) != 2 {
		t.Fatalf("same-generation retry failed: %+v %v", got, err)
	}
}

func TestManifestRetryAfterRegistryOutage(t *testing.T) {
	ctx := t.Context()
	const hash = "1111111111111111111111111111111111111111111111111111111111111111"
	local, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	k := fake.NewSimpleClientset()
	down := true
	k.PrependReactor("*", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		if down {
			return true, nil, errors.New("API outage")
		}
		return false, nil, nil
	})
	b := NewConfigMapBackend(local, k, "system", nil)
	m := Manifest{CaptureMethod: "rootfs", CapturedOnNodes: []string{"A"}, SourcePodMeta: map[string]string{SourceNamespaceUIDMetaKey: "uid"}}
	if _, err = b.Put(ctx, hash, nil, m); err == nil {
		t.Fatal("outage missed")
	}
	original, err := local.Stat(ctx, hash)
	if err != nil {
		t.Fatal("cannot remove bytes on ambiguous create")
	}
	down = false
	b = NewConfigMapBackend(local, k, "system", nil)
	if _, err = b.Stat(ctx, hash); !errors.Is(err, ErrNotFound) {
		t.Fatal("cache read published the capture")
	}
	wrong := m
	wrong.SourcePodMeta = map[string]string{SourceNamespaceUIDMetaKey: "replacement"}
	if _, err = b.Put(ctx, hash, nil, wrong); err == nil || errors.Is(err, ErrExists) {
		t.Fatal("stale namespace adopted unpublished bytes")
	}
	got, err := b.Put(ctx, hash, nil, m)
	if err != nil || !got.CapturedAt.Equal(original.CapturedAt) {
		t.Fatalf("failed to resume publication: %v", err)
	}
}

func TestManifestLostReplyDuringRetirement(t *testing.T) {
	ctx := t.Context()
	const hash = "1111111111111111111111111111111111111111111111111111111111111111"
	local, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	k := fake.NewSimpleClientset()
	lost := true
	k.PrependReactor("create", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
		if !lost {
			return false, nil, nil
		}
		obj := action.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
		obj.Annotations[CMRetiring] = "true"
		if createErr := k.Tracker().Create(action.GetResource(), obj, action.GetNamespace()); createErr != nil {
			t.Fatal(createErr)
		}
		return true, nil, errors.New("lost reply")
	})
	b := NewConfigMapBackend(local, k, "system", nil)
	if _, err = b.Put(ctx, hash, nil, Manifest{CaptureMethod: "rootfs", CapturedOnNodes: []string{"A"}}); err == nil {
		t.Fatal("retiring generation became usable")
	}
	if _, err = local.Stat(ctx, hash); err != nil {
		t.Fatal("deleted an admitted capture without checking consumers")
	}
	// The node is offline when the controller finishes retiring this
	// generation. A pending publication on disk must not revive it.
	lost = false
	stored, err := local.Stat(ctx, hash)
	if err != nil {
		t.Fatal(err)
	}
	cms := k.CoreV1().ConfigMaps("system")
	cleanup := DeferredRetirement("system", "A", hash, stored.CapturedAt)
	if _, err = cms.Create(ctx, cleanup, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	if err = cms.Delete(ctx, CMNameFor(hash), metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	stored.CapturedAt = time.Time{} // ordinary retry uses the timestamp from disk
	if _, err = b.Put(ctx, hash, nil, stored); !errors.Is(err, errRetiring) {
		t.Fatalf("resumed retired publication: %v", err)
	}
	if _, err = b.Stat(ctx, hash); !errors.Is(err, ErrNotFound) {
		t.Fatalf("retired generation is visible: %v", err)
	}

}

func TestRegistryReplayPromotesTheOriginalTree(t *testing.T) {
	ctx := t.Context()
	const hash = "1111111111111111111111111111111111111111111111111111111111111111"
	first, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	second, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	client := fake.NewSimpleClientset()
	down := true
	client.PrependReactor("*", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		if down {
			return true, nil, errors.New("no registry")
		}
		return false, nil, nil
	})
	chain := Chain{Members: []Backend{NewConfigMapBackend(first, client, "system", nil), second}}
	dir := t.TempDir()
	sources := []CaptureSource{{SrcPath: dir, Kind: SourceKindRootfs}}
	m := Manifest{CaptureMethod: "rootfs", CapturedOnNodes: []string{"A"}}
	for _, body := range []string{"original", "new"} {
		if err = os.WriteFile(filepath.Join(dir, "file"), []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err = chain.Put(ctx, hash, sources, m); (err != nil) != down {
			t.Fatalf("publication while down=%t: %v", down, err)
		}
		down = false
	}
	body, err := os.ReadFile(filepath.Join(second.Root(), hash, "tree", "file"))
	if err != nil || string(body) != "original" {
		t.Fatalf("promoted different bytes: %q %v", body, err)
	}
}

// Retention may have removed the manifest and the volume while the
// original owner is still reserved in the system namespace.
func TestChainPutAfterNamespaceRecreation(t *testing.T) {
	const hash = "1111111111111111111111111111111111111111111111111111111111111111"
	unavailable := errors.New("read temporarily unavailable")
	for _, tc := range []struct {
		name string
		want error
	}{
		{"old UID", ErrScopeConflict},
		{"owner read failed", unavailable},
		{"namespace read failed", unavailable},
		{"namespace changed", nil},
		{"incomplete owner", nil},
		{"short hash collision", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "source", UID: "new"}}
			pvc := newTestBackend(t)
			owner := &corev1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{Name: ownerRecordName(hash), Namespace: pvc.Namespace},
				Data:       map[string]string{"hash": hash},
			}
			FilesystemScope{Namespace: ns.Name, UID: "old"}.Stamp(owner.Data)
			switch tc.name {
			case "incomplete owner":
				delete(owner.Data, SourceNamespaceUIDMetaKey)
			case "short hash collision":
				owner.Data["hash"] = hash[:63] + "2"
			}
			kc := fake.NewSimpleClientset(ns, owner)
			ownerRead := false
			kc.PrependReactor("get", "configmaps", func(a k8stesting.Action) (bool, runtime.Object, error) {
				if a.(k8stesting.GetAction).GetName() == owner.Name && !ownerRead {
					ownerRead = true
					if tc.name == "owner read failed" {
						return true, nil, unavailable
					}
				}
				return false, nil, nil
			})
			kc.PrependReactor("get", "namespaces", func(k8stesting.Action) (bool, runtime.Object, error) {
				if ownerRead {
					switch tc.name {
					case "namespace read failed":
						return true, nil, unavailable
					case "namespace changed":
						replacement := ns.DeepCopy()
						replacement.UID = "replacement"
						return true, replacement, nil
					}
				}
				return false, nil, nil
			})
			pvc.KubeClient = kc
			local, err := NewLocal(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			chain := Chain{Members: []Backend{NewConfigMapBackend(local, kc, pvc.Namespace, nil), pvc}}
			m := Manifest{CaptureMethod: "cachedir", SourcePodMeta: map[string]string{}, CapturedOnNodes: []string{"A"}}
			NewFilesystemScope(ns, "").Stamp(m.SourcePodMeta)
			_, err = chain.Put(ctx, hash, nil, m)
			if !ownerRead || err == nil {
				t.Fatalf("expected an owner rejection, read=%t err=%v", ownerRead, err)
			}
			if errors.Is(err, ErrScopeConflict) != errors.Is(tc.want, ErrScopeConflict) || (tc.want != nil && !errors.Is(err, tc.want)) {
				t.Errorf("chain.Put returned %v, want rejection with cause %v", err, tc.want)
			}
			got, err := kc.CoreV1().ConfigMaps(pvc.Namespace).Get(ctx, owner.Name, metav1.GetOptions{})
			if err != nil || !maps.Equal(got.Data, owner.Data) {
				t.Errorf("owner was removed or changed: %v %v", got, err)
			}
			if _, err := chain.Stat(ctx, hash); !errors.Is(err, ErrNotFound) {
				t.Errorf("manifest remained after rejection: %v", err)
			}
			if _, err := local.Stat(ctx, hash); !errors.Is(err, ErrNotFound) {
				t.Errorf("local capture remained after rejection: %v", err)
			}
		})
	}
}

func TestImportWaitsForDeferredRetirement(t *testing.T) {
	ctx := t.Context()
	hash := "1111111111111111111111111111111111111111111111111111111111111111"
	local, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	m := Manifest{Hash: hash, CaptureMethod: "rootfs", CapturedOnNodes: []string{"dest"}, CapturedAt: time.Now().UTC().Add(-time.Hour)}
	ticket := DeferredRetirement("system", "dest", hash, m.CapturedAt)
	k := fake.NewSimpleClientset(ticket)
	b := NewConfigMapBackend(local, k, "system", nil)
	if _, err = b.Put(ctx, hash, nil, m); !errors.Is(err, errRetiring) {
		t.Fatalf("replica occupied a generation awaiting local cleanup: %v", err)
	}
	if _, err = local.Stat(ctx, hash); !errors.Is(err, ErrNotFound) {
		t.Fatalf("pending import left bytes: %v", err)
	}
	if err = k.CoreV1().ConfigMaps("system").Delete(ctx, ticket.Name, metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, err = b.Put(ctx, hash, nil, m); err != nil {
		t.Fatalf("reimport after cleanup: %v", err)
	}
}

func TestPendingRetirementStopsCaptureChain(t *testing.T) {
	ctx := t.Context()
	hash := "1111111111111111111111111111111111111111111111111111111111111111"
	local, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	other, err := NewLocal(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	old, err := local.Put(ctx, hash, nil, Manifest{CaptureMethod: "rootfs", CapturedOnNodes: []string{"source"}})
	if err != nil {
		t.Fatal(err)
	}
	k := fake.NewSimpleClientset(DeferredRetirement("system", "peer", hash, old.CapturedAt))
	chain := Chain{Members: []Backend{NewConfigMapBackend(local, k, "system", nil), other}}
	if _, err = chain.Put(ctx, hash, nil, Manifest{CaptureMethod: "rootfs", CapturedOnNodes: []string{"peer"}}); !errors.Is(err, errRetiring) {
		t.Fatalf("stale peer accepted as complete: %v", err)
	}
	if _, err = other.Stat(ctx, hash); !errors.Is(err, ErrNotFound) {
		t.Fatalf("wrote secondary before registry: %v", err)
	}
}
