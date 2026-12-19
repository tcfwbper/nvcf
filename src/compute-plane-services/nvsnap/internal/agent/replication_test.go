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

package agent

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/objectstore"
)

// fakeBucket is an in-memory objectstore.Bucket for tests.
type fakeBucket struct {
	name      string
	mu        sync.Mutex
	objs      map[string][]byte
	beforeGet func(context.Context, string) error
}

func newFakeBucket(name string) *fakeBucket {
	return &fakeBucket{name: name, objs: map[string][]byte{}}
}

func (b *fakeBucket) Name() string { return b.name }

func (b *fakeBucket) Head(_ context.Context, key string) (objectstore.ObjectInfo, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	v, ok := b.objs[key]
	if !ok {
		return objectstore.ObjectInfo{}, objectstore.ErrNotFound
	}
	return objectstore.ObjectInfo{Key: key, Size: int64(len(v))}, nil
}

func (b *fakeBucket) Get(ctx context.Context, key string) (io.ReadCloser, error) {
	if b.beforeGet != nil {
		if err := b.beforeGet(ctx, key); err != nil {
			return nil, err
		}
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	v, ok := b.objs[key]
	if !ok {
		return nil, objectstore.ErrNotFound
	}
	return io.NopCloser(bytes.NewReader(v)), nil
}

func (b *fakeBucket) Put(_ context.Context, key string, r io.Reader, _ int64) error {
	data, err := io.ReadAll(r)
	if err != nil {
		return err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.objs[key] = data
	return nil
}

func (b *fakeBucket) List(_ context.Context, prefix string) ([]objectstore.ObjectInfo, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	var out []objectstore.ObjectInfo
	for k, v := range b.objs {
		if len(k) >= len(prefix) && k[:len(prefix)] == prefix {
			out = append(out, objectstore.ObjectInfo{Key: k, Size: int64(len(v))})
		}
	}
	return out, nil
}

func testAgent(t *testing.T, cacheDir string) *Agent {
	t.Helper()
	a := &Agent{log: logrus.New()}
	a.config.RootfsCapture.CacheDir = cacheDir
	a.config.NodeName = "local-node"
	a.kubeClient = fake.NewSimpleClientset(&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "nvcf-backend", UID: "local-uid", Labels: map[string]string{"function-version-id": "fn"}}})
	return a
}

func TestProbeBucketsForHash(t *testing.T) {
	hash := "abc123"
	home := newFakeBucket("home")
	peer := newFakeBucket("peer")
	a := testAgent(t, t.TempDir())
	a.objectStoreHome = home
	a.objectStorePeers = []objectstore.Bucket{peer}

	// Miss everywhere.
	if _, err := a.probeBucketsForHash(context.Background(), hash); !errors.Is(err, checkpointstore.ErrNotFound) {
		t.Fatalf("expected ErrNotFound, got %v", err)
	}

	// Hit on peer only → peer wins.
	_ = peer.Put(context.Background(), hash+replicaKey, bytes.NewReader([]byte("{}")), 2)
	got, err := a.probeBucketsForHash(context.Background(), hash)
	if err != nil {
		t.Fatalf("probe: %v", err)
	}
	if got.Name() != "peer" {
		t.Fatalf("want peer, got %s", got.Name())
	}

	// Hit on home too → home wins (probed first).
	_ = home.Put(context.Background(), hash+replicaKey, bytes.NewReader([]byte("{}")), 2)
	got, _ = a.probeBucketsForHash(context.Background(), hash)
	if got.Name() != "home" {
		t.Fatalf("want home, got %s", got.Name())
	}
}

func TestUploadCaptureToObjectStore_KeysAndIdempotency(t *testing.T) {
	cacheDir := t.TempDir()
	hash := "deadbeef"
	// Local capture layout: <cache>/<hash>/{manifest.json,tree/rootfs/f}
	capDir := filepath.Join(cacheDir, hash)
	mustWrite(t, filepath.Join(capDir, "manifest.json"), `{"hash":"deadbeef","file_count":1,"total_size_bytes":5}`)
	mustWrite(t, filepath.Join(capDir, "tree", "rootfs", "f"), "hello")

	home := newFakeBucket("home")
	a := testAgent(t, cacheDir)
	a.objectStoreHome = home

	if err := a.UploadCaptureToObjectStore(context.Background(), hash); err != nil {
		t.Fatalf("upload: %v", err)
	}
	c, err := fetchReplica(t.Context(), home, hash)
	if err != nil {
		t.Fatal(err)
	}
	if got := string(home.objs[hash+"/"+c.Generation+"/tree/rootfs/f"]); got != "hello" {
		t.Errorf("tree file content = %q, want hello", got)
	}
	// Replacing same-length bytes must never change an outstanding read.
	mustWrite(t, filepath.Join(capDir, "tree", "rootfs", "f"), "other")
	if uploadErr := a.UploadCaptureToObjectStore(t.Context(), hash); uploadErr != nil {
		t.Fatal(uploadErr)
	}
	next, err := fetchReplica(t.Context(), home, hash)
	if err != nil {
		t.Fatal(err)
	}
	if string(home.objs[hash+"/"+c.Generation+"/tree/rootfs/f"]) != "hello" || string(home.objs[hash+"/"+next.Generation+"/tree/rootfs/f"]) != "other" {
		t.Fatal("generation was overwritten or same-sized data skipped")
	}
}

func seedReplica(t *testing.T, home *fakeBucket, m checkpointstore.Manifest, path string) {
	t.Helper()
	c := replicaCommit{Generation: "first", Manifest: m, Files: []replicaFile{{Path: path, Size: 5, SHA256: fmt.Sprintf("%x", sha256.Sum256([]byte("hello")))}}}
	data, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	home.objs[m.Hash+replicaKey] = data
	home.objs[m.Hash+"/first/"+path] = []byte("hello")
}

func TestUploadCaptureToObjectStore_DisabledNoop(t *testing.T) {
	a := testAgent(t, t.TempDir())
	a.objectStoreHome = nil // replication disabled
	if err := a.UploadCaptureToObjectStore(context.Background(), "x"); err != nil {
		t.Fatalf("disabled replication should no-op, got %v", err)
	}
}

// TestReplicateFromObjectStore_RoundTrip pushes a capture into a fake home bucket,
// then replicates it through a real Local backend and asserts the committed
// tree + manifest land on disk — the cross-cluster pull→replay path.
func TestReplicateFromObjectStore_RoundTrip(t *testing.T) {
	cacheDir := t.TempDir()
	hash := "f00dcafe"

	// Seed a home bucket with manifest.json + a tree file, keyed <hash>/...
	home := newFakeBucket("home")
	m := checkpointstore.Manifest{
		Hash:                 hash,
		CaptureMethod:        "rootfs",
		CaptureFormatVersion: checkpointstore.CaptureFormatVersion,
		CapturedOnNodes:      []string{"source-cluster-node"},
		SourcePodMeta:        map[string]string{"namespace": "nvcf-backend", "namespace_uid": "remote-uid", "source_function": "fn"},
		TotalSizeBytes:       5,
		FileCount:            1,
	}
	seedReplica(t, home, m, "tree/rootfs/weights.bin")

	// Real Local backend rooted at the cache dir (matches production).
	local, err := checkpointstore.NewLocal(cacheDir)
	if err != nil {
		t.Fatalf("new local: %v", err)
	}
	a := testAgent(t, cacheDir)
	a.objectStoreHome = home
	a.captureBackend = local

	if repErr := a.ReplicateFromObjectStore(context.Background(), hash); repErr != nil {
		t.Fatalf("replicate: %v", repErr)
	}

	// The Local backend should now Stat the hash and the tree file exists.
	if committed, statErr := local.Stat(context.Background(), hash); statErr != nil {
		t.Fatalf("expected committed capture, Stat: %v", statErr)
	} else if len(committed.CapturedOnNodes) != 1 || committed.CapturedOnNodes[0] != a.config.NodeName {
		t.Fatalf("local copy not registered for retirement: %v", committed.CapturedOnNodes)
	}
	got, err := os.ReadFile(filepath.Join(cacheDir, hash, "tree", "rootfs", "weights.bin"))
	if err != nil {
		t.Fatalf("read committed file: %v", err)
	}
	if string(got) != "hello" {
		t.Errorf("committed content = %q, want hello", got)
	}
	// Staging must be cleaned up.
	if _, err := os.Stat(filepath.Join(cacheDir, ".pull", hash)); !os.IsNotExist(err) {
		t.Errorf("staging dir not cleaned up")
	}

	// Idempotent: second replicate hits the fast path (already committed).
	if err := a.ReplicateFromObjectStore(context.Background(), hash); err != nil {
		t.Fatalf("second replicate should no-op, got %v", err)
	}
}

// stubL2 implements the StatInNamespace interface the replicate path
// type-asserts a.l2Backend to. roxNS records the namespace it was
// queried with; present controls whether the rox PVC "exists".
type stubL2 struct {
	checkpointstore.Backend
	present  bool
	gotNS    string
	statErr  error
	statHash string
}

func (s *stubL2) StatInNamespace(_ context.Context, hash, ns string) (checkpointstore.Manifest, error) {
	s.gotNS = ns
	s.statHash = hash
	if s.statErr != nil {
		return checkpointstore.Manifest{}, s.statErr
	}
	if s.present {
		return checkpointstore.Manifest{Hash: hash}, nil
	}
	return checkpointstore.Manifest{}, checkpointstore.ErrNotFound
}

// Bug 3: idempotency must gate on the L2 rox PVC (what cross-cluster
// restore mounts), scoped to the source pod's namespace — NOT the
// chain Stat (which succeeds when only L1 has the hash). When the L2
// rox is present the replicate short-circuits without re-promoting;
// when it is missing the replicate proceeds (self-heals a prior L2
// failure that left only L1 committed).
func TestReplicateFromObjectStore_L2IdempotencyCheck(t *testing.T) {
	seed := func(t *testing.T) (*Agent, *fakeBucket, string, *checkpointstore.Local) { //nolint:unparam // fakeBucket returned for test symmetry across seed variants
		t.Helper()
		cacheDir := t.TempDir()
		hash := "abcdef0123456789"
		home := newFakeBucket("home")
		m := checkpointstore.Manifest{
			Hash:                 hash,
			CaptureMethod:        "rootfs",
			CaptureFormatVersion: checkpointstore.CaptureFormatVersion,
			TotalSizeBytes:       5,
			FileCount:            1,
			SourcePodMeta:        map[string]string{"namespace": "nvcf-backend", "namespace_uid": "remote-uid", "source_function": "fn"},
		}
		seedReplica(t, home, m, "tree/rootfs/w.bin")
		local, err := checkpointstore.NewLocal(cacheDir)
		if err != nil {
			t.Fatalf("new local: %v", err)
		}
		a := testAgent(t, cacheDir)
		a.objectStoreHome = home
		a.captureBackend = local
		return a, home, hash, local
	}

	t.Run("rox present → skip, no L1 commit", func(t *testing.T) {
		a, _, hash, local := seed(t)
		l2 := &stubL2{present: true}
		a.l2Backend = l2
		if err := a.ReplicateFromObjectStore(context.Background(), hash); err != nil {
			t.Fatalf("replicate: %v", err)
		}
		if l2.gotNS != "nvcf-backend" {
			t.Errorf("StatInNamespace queried ns %q, want nvcf-backend (source pod ns from manifest)", l2.gotNS)
		}
		// Skipped before download/Put — nothing committed to L1.
		if _, err := local.Stat(context.Background(), hash); err == nil {
			t.Error("expected no L1 commit when L2 rox already present")
		}
	})

	t.Run("rox missing → proceeds and commits", func(t *testing.T) {
		a, _, hash, local := seed(t)
		l2 := &stubL2{present: false}
		a.l2Backend = l2
		if err := a.ReplicateFromObjectStore(context.Background(), hash); err != nil {
			t.Fatalf("replicate: %v", err)
		}
		if l2.gotNS != "nvcf-backend" {
			t.Errorf("StatInNamespace queried ns %q, want nvcf-backend", l2.gotNS)
		}
		// Proceeded to commit (self-heal of a prior L2-only failure).
		if _, err := local.Stat(context.Background(), hash); err != nil {
			t.Errorf("expected L1 commit when L2 rox missing, Stat: %v", err)
		}
	})
}

// A bucket key that climbs out of its capture is refused before anything
// is written, and nothing lands outside the cache.
func TestReplicateFromObjectStore_RejectsKeyEscapingCapture(t *testing.T) {
	base := t.TempDir()
	cacheDir := filepath.Join(base, "cache")
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		t.Fatal(err)
	}
	hash := "f00dcafe"
	home := newFakeBucket("home")
	m := checkpointstore.Manifest{Hash: hash, FileCount: 1, TotalSizeBytes: 5, CaptureMethod: "rootfs", CaptureFormatVersion: checkpointstore.CaptureFormatVersion}
	seedReplica(t, home, m, "tree/../../../escaped")

	local, err := checkpointstore.NewLocal(cacheDir)
	if err != nil {
		t.Fatal(err)
	}
	a := testAgent(t, cacheDir)
	a.objectStoreHome = home
	a.captureBackend = local
	if err := a.ReplicateFromObjectStore(context.Background(), hash); err == nil {
		t.Fatal("replicate must fail on a key that escapes the capture")
	}
	found := ""
	_ = filepath.Walk(base, func(p string, info os.FileInfo, err error) error {
		if err == nil && info.Name() == "escaped" {
			found = p
		}
		return nil
	})
	if found != "" {
		t.Fatalf("escaping key was written at %s", found)
	}
	if _, err := local.Stat(context.Background(), hash); err == nil {
		t.Fatal("a refused pull must not commit the capture")
	}
}

func TestReplicateFromObjectStore_NotFound(t *testing.T) {
	cacheDir := t.TempDir()
	local, _ := checkpointstore.NewLocal(cacheDir)
	a := testAgent(t, cacheDir)
	a.objectStoreHome = newFakeBucket("home") // empty
	a.captureBackend = local
	if err := a.ReplicateFromObjectStore(context.Background(), "missing"); !errors.Is(err, checkpointstore.ErrNotFound) {
		t.Fatalf("expected ErrNotFound, got %v", err)
	}
}

func TestReplicateFromObjectStore_DisabledErrors(t *testing.T) {
	a := testAgent(t, t.TempDir())
	a.objectStoreHome = nil
	if err := a.ReplicateFromObjectStore(context.Background(), "x"); err == nil {
		t.Fatal("expected error when replication disabled")
	}
}

func mustWrite(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// A symlink already in the staging tree, even one whose target does not
// exist yet, is not followed when an object lands at its name.
func TestDownloadOneObject_DoesNotFollowStagingSymlinks(t *testing.T) {
	staging, outside := t.TempDir(), t.TempDir()
	if err := os.MkdirAll(filepath.Join(staging, "tree"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(outside, "new"), filepath.Join(staging, "tree", "x")); err != nil {
		t.Fatal(err)
	}
	home := newFakeBucket("home")
	_ = home.Put(context.Background(), "h/tree/x", bytes.NewReader([]byte("payload")), 7)
	root, err := os.OpenRoot(staging)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = root.Close() }()

	if err := downloadOneObject(t.Context(), home, "h/tree/x", root, replicaFile{Path: "tree/x", Size: 7, SHA256: fmt.Sprintf("%x", sha256.Sum256([]byte("payload")))}); err == nil {
		t.Fatal("download must not write through a symlink in staging")
	}
	if _, err := os.Lstat(filepath.Join(outside, "new")); err == nil {
		t.Fatal("the object was written outside staging")
	}
}

type blockedUpload struct {
	*fakeBucket
	started chan struct{}
	release chan struct{}
}

func (b *blockedUpload) Put(ctx context.Context, k string, r io.Reader, n int64) error {
	if strings.HasSuffix(k, "/tree/second") {
		close(b.started)
		select {
		case <-b.release:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return b.fakeBucket.Put(ctx, k, r, n)
}

func TestReplicationCommitAfterAllShards(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	peer := &blockedUpload{newFakeBucket("peer"), make(chan struct{}), make(chan struct{})}
	a := testAgent(t, t.TempDir())
	a.objectStoreHome = peer
	hash := "abcdef"
	dir := filepath.Join(a.config.RootfsCapture.CacheDir, hash)
	mustWrite(t, filepath.Join(dir, "manifest.json"), `{"hash":"abcdef","file_count":2,"total_size_bytes":6,"capture_method":"cachedir","source_pod_meta":{"namespace":"nvcf-backend","namespace_uid":"remote-uid","source_function":"fn"}}`)
	for _, name := range []string{"first", "second"} {
		mustWrite(t, filepath.Join(dir, "tree", name), "abc")
	}
	done := make(chan error, 1)
	go func() { done <- a.UploadCaptureToObjectStore(ctx, hash) }()
	select {
	case <-peer.started:
	case err := <-done:
		t.Fatalf("upload finished too soon: %v", err)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	waitUntil(t, "first shard", func() bool {
		objects, _ := peer.List(ctx, hash+"/")
		for _, o := range objects {
			if strings.HasSuffix(o.Key, "/tree/first") {
				return true
			}
		}
		return false
	})
	b := testAgent(t, t.TempDir())
	home := newFakeBucket("home")
	b.objectStoreHome = home
	b.objectStorePeers = []objectstore.Bucket{peer}
	local, err := checkpointstore.NewLocal(b.config.RootfsCapture.CacheDir)
	if err != nil {
		t.Fatal(err)
	}
	b.captureBackend = local
	assertRefused := func() {
		t.Helper()
		if err := b.ReplicateFromObjectStore(ctx, hash); err == nil {
			t.Fatal("incomplete replica accepted")
		}
		if _, err := local.Stat(ctx, hash); err == nil || len(home.objs) != 0 {
			t.Fatal("incomplete replica installed or re-uploaded")
		}
	}
	assertRefused()
	close(peer.release)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	commit, fetchErr := fetchReplica(ctx, peer, hash)
	if fetchErr != nil {
		t.Fatal(fetchErr)
	}
	k := hash + "/" + commit.Generation + "/tree/second"
	v := peer.objs[k]
	delete(peer.objs, k)
	assertRefused()
	peer.objs[k] = []byte("bad")
	assertRefused()
	peer.objs[k] = v
	if err := b.ReplicateFromObjectStore(ctx, hash); err != nil {
		t.Fatal(err)
	}
	if len(home.objs) == 0 {
		t.Fatal("missing pull-through")
	}
	for _, name := range []string{"first", "second"} {
		data, err := os.ReadFile(filepath.Join(b.config.RootfsCapture.CacheDir, hash, "tree", name))
		if err != nil || string(data) != "abc" {
			t.Fatalf("shard %s: %q, %v", name, data, err)
		}
	}
}

func TestReplicaImportScope(t *testing.T) {
	const nsName = "nvcf-backend"
	const tenant = "tenant:org=alpha"
	hash := strings.Repeat("a", 64)
	short := checkpointstore.ShortHash(hash)
	for _, tc := range []struct {
		name, tenant, function, localTenant, localFunction string
		ok                                                 bool
	}{
		{"tenant", tenant, "src", "alpha", "dest", true},
		{"function", "", "fn", "", "fn", true},
		{"new deployment", "", "fn", "", "fn", true},
		{"new tenant deployment", tenant, "fn", "alpha", "fn", true},
		{"ambiguous deployment", "", "fn", "", "fn", false},
		{"new deployment wrong tenant", tenant, "fn", "beta", "fn", false},
		{"name only", "", "", "", "", false},
		{"other tenant", tenant, "fn", "beta", "fn", false},
		{"missing tenant", tenant, "fn", "", "fn", false},
		{"unexpected tenant", "", "fn", "alpha", "fn", false},
		{"other function", "", "fn", "", "different", false},
		{"missing UID", tenant, "fn", "alpha", "fn", false},
		{"recreated during download", tenant, "fn", "alpha", "fn", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: nsName, UID: "local-uid", Labels: map[string]string{"org": tc.localTenant, "function-version-id": tc.localFunction}}}
			localScope := checkpointstore.NewFilesystemScope(ns, "org")
			agent := testAgent(t, t.TempDir())
			agent.config.TenantLabel = "org"
			home, peer := newFakeBucket("home"), newFakeBucket("peer")
			agent.objectStoreHome = home
			agent.objectStorePeers = []objectstore.Bucket{peer}
			src := checkpointstore.FilesystemScope{Namespace: nsName, UID: "remote-uid", Tenant: tc.tenant, Function: tc.function}
			if strings.HasPrefix(tc.name, "new ") || tc.name == "ambiguous deployment" {
				src.Namespace = "sr-old"
			}
			m := checkpointstore.Manifest{Hash: hash, CaptureMethod: "cachedir", SourcePodMeta: map[string]string{}, TotalSizeBytes: 5, FileCount: 1}
			if tc.name == "missing UID" {
				src.UID = ""
			}
			src.Stamp(m.SourcePodMeta)
			seedReplica(t, peer, m, "tree/file")
			local, err := checkpointstore.NewLocal(agent.config.RootfsCapture.CacheDir)
			if err != nil {
				t.Fatal(err)
			}
			agent.kubeClient = fake.NewSimpleClientset(ns)
			if tc.name == "ambiguous deployment" {
				other := ns.DeepCopy()
				other.Name = "sr-other"
				other.UID = "other"
				if _, err = agent.kubeClient.CoreV1().Namespaces().Create(ctx, other, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
			}
			if tc.name == "recreated during download" {
				peer.beforeGet = func(ctx context.Context, key string) error {
					if strings.HasSuffix(key, "/tree/file") {
						replacement := ns.DeepCopy()
						replacement.UID = "new-uid"
						_, e := agent.kubeClient.CoreV1().Namespaces().Update(ctx, replacement, metav1.UpdateOptions{})
						return e
					}
					return nil
				}
			}
			agent.captureBackend = local
			if tc.ok {
				// Exercise the production L2 ownership recheck on a retry where
				// the local catalog must be repaired from the remote copy.
				sc, group := "hyperdisk-ml", "snapshot.storage.k8s.io"
				reader := &corev1.PersistentVolumeClaim{
					ObjectMeta: metav1.ObjectMeta{Namespace: nsName, Name: "rox-" + short,
						Labels:      map[string]string{"nvsnap.io/per-capture": "true", "nvsnap.io/hash-short": short, "app.kubernetes.io/managed-by": "nvsnap", "nvsnap.io/role": "reader"},
						Annotations: map[string]string{"nvsnap.io/capture-hash": hash}},
					Spec: corev1.PersistentVolumeClaimSpec{AccessModes: []corev1.PersistentVolumeAccessMode{corev1.ReadOnlyMany}, StorageClassName: &sc, DataSource: &corev1.TypedLocalObjectReference{APIGroup: &group, Kind: "VolumeSnapshot", Name: "snap-" + short}},
				}
				owner := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Namespace: "system", Name: "nvsnap-owner-" + short}, Data: map[string]string{"hash": hash}}
				localScope.Stamp(owner.Data)
				agent.kubeClient = fake.NewSimpleClientset(ns, reader, owner)
				l2 := &checkpointstore.PerCapturePVCBackend{KubeClient: agent.kubeClient, Namespace: "system", TenantLabel: "org", StorageClass: sc, HolderID: "local"}
				agent.captureBackend = &checkpointstore.Chain{Members: []checkpointstore.Backend{local, l2}}
			}
			err = agent.ReplicateFromObjectStore(ctx, hash)
			if !tc.ok {
				if tc.name == "recreated during download" && (err == nil || !strings.Contains(err.Error(), "destination changed")) {
					t.Fatalf("namespace replacement not detected: %v", err)
				}
				if err == nil || len(home.objs) > 0 {
					t.Fatal("unauthorized replica imported")
				}
				if _, statErr := local.Stat(ctx, hash); statErr == nil {
					t.Fatal("unauthorized replica installed")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			committed, err := local.Stat(ctx, hash)
			if err != nil || !localScope.Allows(committed.SourcePodMeta) || committed.SourcePodMeta["replica_origin_namespace_uid"] != src.UID {
				t.Fatalf("destination identity or provenance missing: %v %v", committed.SourcePodMeta, err)
			}
			if len(committed.CapturedOnNodes) != 1 || committed.CapturedOnNodes[0] != agent.config.NodeName {
				t.Fatalf("local copy not registered for retirement: %v", committed.CapturedOnNodes)
			}
			cached, err := fetchReplica(ctx, home, hash)
			if err != nil || !src.Allows(cached.Manifest.SourcePodMeta) {
				t.Fatalf("home copy lost the original identity: %v", err)
			}
			// A local re-upload must not present this cluster as the source.
			agent.objectStoreHome = newFakeBucket("reexport")
			if err = agent.UploadCaptureToObjectStore(ctx, hash); err != nil {
				t.Fatal(err)
			}
			uploaded, err := fetchReplica(ctx, agent.objectStoreHome, hash)
			if err != nil || !src.Allows(uploaded.Manifest.SourcePodMeta) {
				t.Fatalf("re-export lost the original identity: %v", err)
			}
		})
	}
}

func TestReplicaDestinationSelection(t *testing.T) {
	a := testAgent(t, t.TempDir())
	a.config.TenantLabel = "org"
	ns := func(name, tenant string) *corev1.Namespace {
		return &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: name, UID: "uid", Labels: map[string]string{"org": tenant, "FUNCTION_VERSION_ID": "f"}}}
	}
	a.kubeClient = fake.NewSimpleClientset(ns("one", "a"), ns("two", "a"), ns("wrong", "b"))
	m := checkpointstore.Manifest{CaptureMethod: "cachedir", SourcePodMeta: map[string]string{}}
	src := checkpointstore.FilesystemScope{Namespace: "old", UID: "remote", Tenant: "tenant:org=a", Function: "f"}
	src.Stamp(m.SourcePodMeta)
	check := func(requested, want string) {
		t.Helper()
		got, err := a.replicaDestination(t.Context(), m, requested)
		if (err != nil) != (want == "") || got.Namespace != want {
			t.Fatalf("for %q got %q, %v, want %q", requested, got.Namespace, err, want)
		}
	}
	check("", "")
	check("two", "two")
	check("wrong", "")
	check("missing", "")
	if err := a.kubeClient.CoreV1().Namespaces().Delete(t.Context(), "two", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	check("", "one")
	src.Function = ""
	src.Stamp(m.SourcePodMeta)
	check("", "one")
}
