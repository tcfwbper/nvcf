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
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"strings"
	"sync"
	"time"

	"go.opentelemetry.io/otel/attribute"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/objectstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/tracing"
)

const replicaConcurrency = 8
const maxReplicaRecord = 64 << 20

// One atomic PUT of this record makes a generation discoverable. A legacy
// manifest.json does not prove that its corresponding tree was ever complete.
const replicaKey = "/replica-v1.json"

type replicaCommit struct {
	Generation string                   `json:"generation"`
	Manifest   checkpointstore.Manifest `json:"manifest"`
	Files      []replicaFile            `json:"files"`
}

type replicaFile struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

func (c *replicaCommit) validate(hash string) error {
	if c.Manifest.Hash != hash || !fs.ValidPath(hash) || strings.Contains(hash, "/") || hash == "." ||
		!fs.ValidPath(c.Generation) || strings.Contains(c.Generation, "/") || c.Generation == "." {
		return errors.New("invalid replica identity")
	}
	seen := make(map[string]bool, len(c.Files))
	remaining := c.Manifest.TotalSizeBytes
	for _, f := range c.Files {
		if !fs.ValidPath(f.Path) || !strings.HasPrefix(f.Path, "tree/") || seen[f.Path] ||
			f.Size < 0 || f.Size > remaining || len(f.SHA256) != 2*sha256.Size {
			return fmt.Errorf("invalid replica entry %q", f.Path)
		}
		seen[f.Path] = true
		remaining -= f.Size
	}
	if remaining != 0 || len(c.Files) == 0 || int64(len(c.Files)) != c.Manifest.FileCount {
		return errors.New("replica inventory disagrees with capture manifest")
	}
	return nil
}

// startReplication opens the shared object-store client and resolves the
// home + peer bucket handles when replication is enabled (provider AND
// HomeBucket set). No-op otherwise. Called once during agent startup, after
// the rootfs-capture wiring. The bucket handles are stored on the Agent for
// the push (UploadCaptureToObjectStore) and pull (ReplicateFromObjectStore)
// paths.
func (a *Agent) startReplication(ctx context.Context) error {
	cfg := a.config.Replication.ObjectStore
	if cfg.Provider == "" || cfg.HomeBucket == "" {
		return nil
	}
	home, closeFn, err := objectstore.NewBucket(ctx, cfg.Provider, cfg.HomeBucket)
	if err != nil {
		return fmt.Errorf("replication object store: %w", err)
	}
	a.objectStoreClose = closeFn
	a.objectStoreHome = home
	for _, name := range cfg.PeerBuckets {
		if name == "" || name == cfg.HomeBucket {
			continue
		}
		peer, _, perr := objectstore.NewBucket(ctx, cfg.Provider, name)
		if perr != nil {
			return fmt.Errorf("replication object store peer %q: %w", name, perr)
		}
		a.objectStorePeers = append(a.objectStorePeers, peer)
	}
	a.log.WithFields(map[string]any{
		"provider":     cfg.Provider,
		"home_bucket":  cfg.HomeBucket,
		"peer_buckets": cfg.PeerBuckets,
	}).Info("cross-cluster replication enabled")
	return nil
}

// postCaptureCommit is the rootfs PostCommit hook: when cross-cluster
// replication is enabled it pushes a committed capture to this cluster's
// home bucket (the L4 cross-cluster tier). Best-effort: a failure is
// logged and does not roll back the capture.
func (a *Agent) postCaptureCommit(ctx context.Context, hash string) error {
	if err := a.UploadCaptureToObjectStore(ctx, hash); err != nil {
		a.log.WithError(err).WithField("hash", hash).Warn("replication push failed")
		return err
	}
	return nil
}

// UploadCaptureToObjectStore publishes a complete local capture to the home
// bucket. A failed upload leaves any previously committed generation intact.
func (a *Agent) UploadCaptureToObjectStore(ctx context.Context, hash string) error {
	if a.objectStoreHome == nil {
		return nil // replication disabled
	}
	ctx, span := tracing.Tracer().Start(ctx, "capture.replication_push")
	defer span.End()
	span.SetAttributes(
		attribute.String("nvsnap.hash", hash),
		attribute.String("nvsnap.object_store_bucket", a.objectStoreHome.Name()),
	)
	if !fs.ValidPath(hash) || strings.Contains(hash, "/") || hash == "." {
		return errors.New("hash required")
	}
	cacheRoot := a.config.RootfsCapture.CacheDir
	if cacheRoot == "" {
		return errors.New("UploadCaptureToObjectStore: RootfsCapture.CacheDir empty")
	}
	cache, err := os.OpenRoot(cacheRoot)
	if err != nil {
		return err
	}
	defer func() { _ = cache.Close() }()
	root, err := cache.OpenRoot(hash)
	if err != nil {
		return fmt.Errorf("open capture: %w", err)
	}
	defer func() { _ = root.Close() }()

	log := a.log.WithFields(map[string]any{"hash": hash, "bucket": a.objectStoreHome.Name()})
	log.Info("UploadCaptureToObjectStore: starting")
	start := time.Now()

	data, err := root.ReadFile("manifest.json")
	if err != nil {
		return err
	}
	var c replicaCommit
	if decodeErr := json.Unmarshal(data, &c.Manifest); decodeErr != nil {
		return fmt.Errorf("decode capture manifest: %w", decodeErr)
	}
	if meta := c.Manifest.SourcePodMeta; meta["replica_origin_"+checkpointstore.SourceNamespaceUIDMetaKey] != "" {
		for _, k := range replicaScopeKeys {
			meta[k] = meta["replica_origin_"+k]
			delete(meta, "replica_origin_"+k)
		}
	}
	err = fs.WalkDir(root.FS(), "tree", func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		info, statErr := d.Info()
		if statErr != nil {
			return statErr
		}
		if info.Mode().IsRegular() {
			c.Files = append(c.Files, replicaFile{Path: path, Size: info.Size()})
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("walk capture dir: %w", err)
	}
	if err := a.publishReplica(ctx, hash, root, c); err != nil {
		return err
	}
	total := c.Manifest.TotalSizeBytes
	span.SetAttributes(
		attribute.Int("nvsnap.file_count", len(c.Files)),
		attribute.Int64("nvsnap.total_bytes", total),
	)
	log.WithFields(map[string]any{
		"file_count": len(c.Files),
		"bytes":      total,
		"elapsed":    time.Since(start).String(),
	}).Info("UploadCaptureToObjectStore: complete")
	return nil
}

// Locally stamped fields whose original values must travel with the bytes.
var replicaScopeKeys = [...]string{
	checkpointstore.SourceNamespaceUIDMetaKey, checkpointstore.SourceTenantMetaKey, checkpointstore.SourceFunctionMetaKey,
}

// publishReplica uploads into an unshared generation. A pull-through passes
// the downloaded inventory, so we can also verify the bytes as we copy them
// to home, even if another writer has already populated the local cache.
func (a *Agent) publishReplica(ctx context.Context, hash string, root *os.Root, c replicaCommit) error {
	if c.Manifest.Hash != hash {
		return errors.New("replica hash mismatch")
	}
	c.Generation = rand.Text()
	transferErr := c.transfer(ctx, func(ctx context.Context, key string, f *replicaFile) error {
		fh, err := root.Open(f.Path)
		if err != nil {
			return err
		}
		defer func() { _ = fh.Close() }()
		h := sha256.New()
		r := &io.LimitedReader{R: io.TeeReader(fh, h), N: f.Size + 1}
		if err := a.objectStoreHome.Put(ctx, key, r, f.Size); err != nil {
			return fmt.Errorf("put %s: %w", key, err)
		}
		digest := hex.EncodeToString(h.Sum(nil))
		if r.N != 1 || (f.SHA256 != "" && f.SHA256 != digest) {
			return fmt.Errorf("replica source changed: %s", f.Path)
		}
		f.SHA256 = digest
		return nil
	})
	if transferErr != nil {
		return transferErr
	}
	if err := c.validate(hash); err != nil {
		return err
	}
	data, err := json.Marshal(c)
	if err != nil {
		return err
	}
	if len(data) > maxReplicaRecord {
		return errors.New("replica commit too large")
	}
	return a.objectStoreHome.Put(ctx, hash+replicaKey, bytes.NewReader(data), int64(len(data)))
}

// Each worker owns the digest of its current file. Cancellation or a worker
// failure prevents the caller from publishing a partially transferred tree.
func (c *replicaCommit) transfer(ctx context.Context, fn func(context.Context, string, *replicaFile) error) error {
	prefix := c.Manifest.Hash + "/" + c.Generation + "/"
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	jobs := make(chan *replicaFile, len(c.Files))
	for i := range c.Files {
		jobs <- &c.Files[i]
	}
	close(jobs)
	var wg sync.WaitGroup
	for range replicaConcurrency {
		wg.Go(func() {
			for f := range jobs {
				if ctx.Err() != nil {
					return
				}
				if err := fn(ctx, prefix+f.Path, f); err != nil {
					cancel(err)
					return
				}
			}
		})
	}
	wg.Wait()
	return context.Cause(ctx)
}
