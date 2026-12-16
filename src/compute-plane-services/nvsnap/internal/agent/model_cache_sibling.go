// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"path/filepath"
	"time"

	"github.com/sirupsen/logrus"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelcache"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// Sibling keys (docs/design/node-model-cache.md, "Sibling keys"). A Dynamo
// frontend's download init and its workers' download one model version
// with different recipes, so under two keys of one family. A key with no
// generation on this node is given one that shares a sibling's files
// (modelcache.Store.Link): the pod seeds from it, every file checked
// against the manifest as it copies, instead of downloading the model
// again, and the node keeps one copy.
//
// Only an unambiguous, readable sibling is used:
//   - the download writes nothing but its volume (no --watch volumes): a
//     seed would not produce another output;
//   - every sibling generation on the node holds the same content
//     (modelcache.ContentDigest): a metadata-only download beside a full
//     one leaves no way to tell which the pod's recipe makes;
//   - any user can read the tree (modelcache.WorldReadable): it was
//     written by another recipe, perhaps as another user;
//   - before the pod's own download has run, the sibling's tree is the
//     whole tree this key's recipe is known to make (Store.RecipeTreeOf:
//     recorded when the key's own download or fetch last published, or
//     matched a sibling). A recipe that also generates files the
//     sibling's does not (a chat template) would otherwise start without
//     them, its init skipped by the seed; with no record, the recipe's
//     own init runs. And the completeness rule proves
//     the sibling's tree complete (modelcache.Complete). A tree the rule
//     cannot judge (a frontend's tokenizer-only download) says nothing of
//     what this key's recipe writes, and could hand a worker a tree
//     without its weights. After the download, a sibling is linked only
//     when it holds exactly the pod's own tree, owners and modes included
//     (modelcache.TreeMatches), which harvest has already judged for this
//     key.
//
// A linked generation's owners are the sibling's: the helper seeds it only
// where that changes no owner (modelcache.LinkedOwnersMatch). A pod that
// downloaded instead has its download kept for the key, replacing the link
// (harvest, removeLinked).

// recordKey records what the node keeps of d's key beside its
// generations: its family and its sharing parameters.
func (c *nodeModelCache) recordKey(d webhook.ModelCacheDownload) {
	c.recordFamily(d)
	c.recordSharing(d)
}

// recordSharing records d's sharing parameters for its key once the key
// has a generation (harvested, fetched, linked, or from an earlier
// version), so the agent's next start can judge the key's generations
// again with no pod of the key on the node (restampAtStart).
func (c *nodeModelCache) recordSharing(d webhook.ModelCacheDownload) {
	if sh, ok := c.store.SharingOf(d.Key); ok && sh == d.Sharing() {
		return
	}
	if len(c.store.Generations(d.Key)) == 0 {
		return
	}
	if err := c.store.SetSharing(d.Key, d.Sharing()); err != nil {
		c.log.WithError(err).WithField("key", d.Key).Warn("model cache: cannot record the key's sharing parameters")
	}
}

// recordFamily records d's family for its key once the key has a
// generation, so the key can serve as a sibling.
func (c *nodeModelCache) recordFamily(d webhook.ModelCacheDownload) {
	if d.Family == "" || c.store.FamilyOf(d.Key) == d.Family {
		return
	}
	if _, _, ok := c.store.Latest(d.Key); !ok {
		return
	}
	if err := c.store.SetFamily(d.Key, d.Family); err != nil {
		c.log.WithError(err).WithField("key", d.Key).Warn("model cache: cannot record the key's family")
	}
}

// siblingSource is the sibling generation d's key may be linked to, ok
// false when there is none to use.
func (c *nodeModelCache) siblingSource(d webhook.ModelCacheDownload, log logrus.FieldLogger) (key, gen string, m modelcache.Manifest, ok bool) {
	if d.Family == "" || len(d.Watch) > 0 {
		return "", "", m, false
	}
	digest := ""
	for _, k := range c.store.Siblings(d.Family, d.Key) {
		g, mm, have := c.store.Latest(k)
		if !have {
			continue
		}
		dg := modelcache.ContentDigest(mm)
		if digest != "" && dg != digest {
			log.Info("model cache: sibling keys on this node hold different trees; not linking")
			return "", "", m, false
		}
		if digest == "" {
			key, gen, m, digest = k, g, mm, dg
		}
	}
	if digest == "" {
		return "", "", m, false
	}
	if !modelcache.WorldReadable(m) {
		log.WithField("sibling", key).Info("model cache: the sibling's tree is not readable by every user; not linking")
		return "", "", m, false
	}
	return key, gen, m, true
}

// linkSibling gives d's key, which a pod is yet to download, a generation
// sharing a sibling's files, and reports whether the key has one now.
func (c *nodeModelCache) linkSibling(ctx context.Context, d webhook.ModelCacheDownload) bool {
	if !c.begin(d.Key, true) {
		return false
	}
	defer c.end(d.Key)
	return c.linkHeld(ctx, d, nil)
}

// linkHeld is linkSibling for a caller that holds d's key. With match, the
// sibling is used only if match accepts its manifest (a finished download
// holds the same content).
func (c *nodeModelCache) linkHeld(ctx context.Context, d webhook.ModelCacheDownload, match func(modelcache.Manifest) bool) bool {
	log := c.log.WithFields(logrus.Fields{"key": d.Key, "model": d.ShareKey})
	src, gen, m, ok := c.siblingSource(d, log)
	if !ok {
		return false
	}
	// Read: an eviction does not start on the sibling while it is linked.
	if !c.begin(src, false) {
		return false
	}
	defer c.end(src)
	if _, _, have := c.store.Latest(d.Key); have {
		return true
	}
	if match == nil && !m.Complete {
		log.WithField("sibling", src).Info("model cache: the sibling's tree is not proven complete; not linking")
		metrics.CountModelCacheOp("link", "skipped")
		return false
	}
	if match == nil && c.store.RecipeTreeOf(d.Key) != modelcache.ContentDigest(m) {
		// Before the key's download has run, a sibling's tree stands in
		// for it only when it is known to be the whole tree the key's own
		// recipe makes: a recipe that also generates files (a chat
		// template, say) would otherwise start without them, its init
		// skipped by the seed. The recipe's own init runs instead.
		log.WithField("sibling", src).Info("model cache: the sibling's tree is not known to be the whole tree this key's recipe makes; not linking")
		metrics.CountModelCacheOp("link", "skipped")
		return false
	}
	if match != nil && !match(m) {
		return false
	}
	start := time.Now()
	// Without match, only a complete tree; with it, the tree is the pod's
	// own download, judged for d's key as a harvest would.
	out, err := c.store.Link(d.Key, gen, m, modelcache.Limits{Sharing: d.Sharing(), Family: d.Family, CompleteOnly: match == nil})
	if err != nil {
		log.WithError(err).WithField("sibling", src).Warn("model cache: linking the sibling's copy failed")
		metrics.CountModelCacheOp("link", "error")
		return false
	}
	if err := c.store.SetFamily(d.Key, d.Family); err != nil {
		log.WithError(err).Warn("model cache: cannot record the linked key's family")
	}
	if match != nil {
		// The key's own download made exactly the sibling's tree.
		if err := c.store.SetRecipeTree(d.Key, modelcache.ContentDigest(m)); err != nil {
			log.WithError(err).Warn("model cache: cannot record the tree the key's recipe makes")
		}
	}
	metrics.CountModelCacheOp("link", "ok")
	log.WithFields(logrus.Fields{"sibling": src, "bytes": m.Bytes, "seconds": time.Since(start).Seconds()}).
		Info("model cache: linked the key to a sibling's copy of the same model; no second copy")
	if err := c.register(ctx, d.Key, filepath.Base(out)); err != nil {
		log.WithError(err).Warn("model cache: registering the linked key failed")
	}
	return true
}
