// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Who may change a cachedir capture's directory on a node
// (<CheckpointDir>/<id>) and its ready marker
// (<CheckpointDir>/.cachedir-ready/<id>/ready):
//
//   - one actor at a time, holding the capture's directory lock
//     (lockCachedirDir): the writer (captureCachedir), the installer of a
//     fetch (installStagedCachedir), and the retirement of a capture
//     (retireCachedirCapture). Each changes the directory only under it.
//   - a fetch writes only into a staging directory of its own
//     (<CheckpointDir>/.cachedir-staging/<id>.<random>/<id>), which no
//     other actor touches while the fetch runs, and which it removes on
//     every return. Its install moves the staged tree and manifest into
//     the capture's directory with rename, under the lock.
//   - the ready marker is written only by publishCachedirLocked, under the
//     lock, after the directory is checked to hold every file its manifest
//     lists at its listed size, and nothing else (validCachedirCapture).
//     A directory that fails the check loses its marker.
//
// Every state has a bounded exit: a staging directory goes with its fetch,
// or with the reaper's sweep once no fetch of this agent owns it and it is
// older than cachedirStagingStale (an agent that stopped mid-fetch); an
// unpublished directory is published, or replaced, by the next fetch or
// capture of it, or retired by the reaper (checkpoint_reaper.go).

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	// cachedirStagingDirName holds, under the checkpoint directory, the
	// staging directories of the cachedir fetches. A name with a leading
	// dot is never a checkpoint id (validPathSegment): it is neither
	// served nor listed.
	cachedirStagingDirName = ".cachedir-staging"
)

// cachedirStagingStale is the age past which a staging directory that no
// fetch of this agent owns is removed. A variable for tests.
var cachedirStagingStale = time.Hour

// cachedirGenerationParam names the file request's generation of a
// cachedir capture (cachedirGeneration): the one the fetch's manifest
// response named. A peer whose capture is another generation refuses the
// request with 409, and the fetch is abandoned.
const cachedirGenerationParam = "generation"

// cachedirGeneration is the identity of the cachedir capture in dir: the
// digest of its manifest's bytes. A manifest names its capture's time and
// node, so two captures of one id are two generations even when their
// files have the same sizes. Every change to a capture removes or replaces
// its manifest first, and replaces files by rename, never in place: a file
// opened while the generation is the same before and after the open is of
// that generation.
//
// The digest is kept per capture directory with the manifest file's
// identity (device, inode, size, change and modification times): a
// recapture replaces the manifest by rename, so a file served after it
// is checked against the new one, and serving a file costs a stat, not a
// read of the manifest.
func cachedirGeneration(dir string) (string, error) {
	p := filepath.Join(dir, cachedirManifestFile)
	before, err := manifestIdentity(p)
	if err != nil {
		return "", err
	}
	if v, ok := cachedirGenerations.Load(dir); ok && v.(cachedirGen).id == before {
		return v.(cachedirGen).gen, nil
	}
	b, err := readManifestFile(p)
	if err != nil {
		return "", err
	}
	// Namespace cold captures carry a 128-bit manifest digest in the
	// immutable id. Use that width on the wire and in the ready marker,
	// always computed from the bytes (a directory can be misnamed).
	var gen string
	if _, _, _, cold := webhook.ParseNSColdCaptureID(filepath.Base(dir)); cold {
		gen = nsColdGen(b)
	} else {
		sum := sha256.Sum256(b)
		gen = hex.EncodeToString(sum[:])
	}
	// Kept only if what was read is the file the identity is of.
	if after, err := manifestIdentity(p); err == nil && after == before {
		cachedirGenerations.Store(dir, cachedirGen{id: before, gen: gen})
	} else {
		cachedirGenerations.Delete(dir)
	}
	return gen, nil
}

// cachedirGenerations holds, by capture directory, the generation of the
// manifest file of an identity.
var cachedirGenerations sync.Map // dir -> cachedirGen

type cachedirGen struct {
	id  manifestID
	gen string
}

// manifestID is a file's identity and last change.
type manifestID struct {
	dev, ino     uint64
	size         int64
	ctime, mtime int64
}

func manifestIdentity(p string) (manifestID, error) {
	var st syscall.Stat_t
	if err := syscall.Stat(p, &st); err != nil {
		return manifestID{}, &fs.PathError{Op: "stat", Path: p, Err: err}
	}
	return manifestID{dev: uint64(st.Dev), ino: st.Ino, size: st.Size, ctime: st.Ctim.Nano(), mtime: st.Mtim.Nano()}, nil //nolint:unconvert // Dev's type differs by architecture
}

// readManifestFile reads a capture's manifest; tests count it.
var readManifestFile = os.ReadFile

// cachedirDirLocks holds, by capture id, the lock of the capture's
// directory and ready marker.
var cachedirDirLocks sync.Map // capture id -> *sync.Mutex

func lockCachedirDir(id string) func() {
	m, _ := cachedirDirLocks.LoadOrStore(id, &sync.Mutex{})
	mu := m.(*sync.Mutex)
	mu.Lock()
	return mu.Unlock
}

// cachedirStagingOwned holds the staging directories a fetch of this
// agent owns now; the sweep leaves them.
var cachedirStagingOwned sync.Map // path -> struct{}

// publishCachedirLocked marks generation gen of capture id ready on this
// node, once its directory holds every file its manifest lists, at its
// size (completeCachedirCapture). gen is the generation the caller wrote
// or installed and checked, carried from that act: a directory that holds
// another (an installer replaced it since) is refused and its marker left
// as it is, and a directory that is not whole loses its marker. The
// caller holds lockCachedirDir(id).
func (a *Agent) publishCachedirLocked(id, gen string) error {
	held, err := cachedirGeneration(filepath.Join(a.config.CheckpointDir, id))
	if err != nil {
		if werr := a.withdrawCachedirReady(id); werr != nil {
			return errors.Join(err, werr)
		}
		return fmt.Errorf("capture %s has no generation; not marking it ready: %w", id, err)
	}
	if held != gen {
		return fmt.Errorf("capture %s holds generation %s, not %s; not marking it ready", id, held, gen)
	}
	if err := completeCachedirCapture(filepath.Join(a.config.CheckpointDir, id)); err != nil {
		if werr := a.withdrawCachedirReady(id); werr != nil {
			return errors.Join(fmt.Errorf("capture %s is not whole: %w", id, err), werr)
		}
		return fmt.Errorf("capture %s is not whole; not marking it ready: %w", id, err)
	}
	dir := a.cachedirReadyDir(id)
	marker := filepath.Join(dir, webhook.FallbackReadyFile)
	// The marker holds the generation it marks: the seed installs only the
	// generation its pod was admitted with (nvsnap-helper seed
	// --generation). One already there of this generation stays as it is:
	// a seeding pod takes a marker written again for another capture.
	if held, err := readCachedirMarker(marker); err == nil && held == gen {
		return nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "."+webhook.FallbackReadyFile+".")
	if err != nil {
		return err
	}
	_, werr := tmp.WriteString(gen)
	if cerr := tmp.Close(); werr == nil {
		werr = cerr
	}
	if werr == nil {
		werr = os.Chmod(tmp.Name(), 0o644)
	}
	if werr == nil {
		werr = os.Rename(tmp.Name(), marker)
	}
	if werr != nil {
		_ = os.Remove(tmp.Name())
	}
	return werr
}

// readCachedirMarker is the generation a ready marker marks; a marker
// larger than a generation is none.
func readCachedirMarker(marker string) (string, error) {
	b, err := os.ReadFile(marker) //nolint:gosec // the agent's own checkpoint directory
	if err != nil {
		return "", err
	}
	if len(b) > 2*sha256.Size {
		return "", fmt.Errorf("%s is not a generation", marker)
	}
	return string(b), nil
}

// captureCachedir writes the cachedir at src as capture id
// (writeCachedirCaptureLocked) and marks it ready, as one actor: under
// the capture's directory lock. A capture that is not whole when it
// would be marked is removed: it is the writer's own.
func (a *Agent) captureCachedir(src, at, id string, safe func() error) (cachedirManifest, error) {
	defer lockCachedirDir(id)()
	man, err := a.writeCachedirCaptureLocked(src, at, id, nil, safe)
	if err != nil {
		return man, err
	}
	if err := a.publishCachedirLocked(id, man.Gen); err != nil {
		dropCachedirContent(filepath.Join(a.config.CheckpointDir, id))
		return cachedirManifest{}, err
	}
	return man, nil
}

// dropCachedirContent removes what a writer or an installer puts in a
// capture's directory: the manifest first (it makes the directory a
// capture), then the tree. The directory stays: a pod on this node may
// mount it. The caller holds the capture's directory lock and has
// withdrawn its ready marker.
func dropCachedirContent(dir string) {
	_ = os.Remove(filepath.Join(dir, cachedirManifestFile))
	_ = os.Remove(filepath.Join(dir, "."+cachedirManifestFile+".tmp"))
	_ = os.RemoveAll(filepath.Join(dir, webhook.FallbackCaptureTree))
}

// checkHeldCachedir checks a capture already in the directory. Cold
// namespace captures bind file contents and access rights to the digest
// in the id. They never go through the v1 manifest decoder.
func checkHeldCachedir(dir string) error {
	if _, _, gen, cold := webhook.ParseNSColdCaptureID(filepath.Base(dir)); cold {
		return verifyNSColdCapture(dir, gen)
	}
	_, err := validCachedirCapture(dir)
	return err
}

// publishHeldCachedir publishes capture id from what this node holds, if
// it holds it whole; done reports that it does. A ready marker of a
// capture that is not whole is withdrawn, and nothing else is changed:
// what is in the directory is left for the installer or the reaper.
//
// A capture this node holds whole by its manifest's account but that
// fails the check (a file the manifest lists is not as listed, or the
// manifest names what a capture may not hold) is unusable here and
// everywhere it is served from: its rank is released for a recapture
// (invalidateCachedirCapture), once the lock is let go.
//
// A capture of another generation than want (the one the rank record
// named when read) is decided on the record read again under the lock
// (recorded), as installStagedCachedir does: if it now names the
// generation held, that is published; if it names another, the marker is
// withdrawn and the recorded generation fetched in its place (none if it
// names no complete generation); if it cannot be read, the marker is left
// as it is. A writer that recorded and
// marked a new generation after want was read keeps its marker.
func (a *Agent) publishHeldCachedir(id, want string, recorded func() (string, error)) (done bool, err error) {
	dir := filepath.Join(a.config.CheckpointDir, id)
	var invalid error
	var invalidGen string
	defer func() {
		if invalid != nil {
			a.invalidateCachedirCapture(id, invalidGen, invalid)
		}
	}()
	defer lockCachedirDir(id)()
	if err := checkHeldCachedir(dir); err != nil {
		if _, serr := os.Stat(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); serr == nil {
			a.log.WithError(err).WithField("capture", id).Warn("cachedir: withdrawing the ready marker of a capture this node holds that is not whole; fetching it again")
		}
		// The generation judged, read under the lock: a capture installed
		// once the lock is let go is not released for this one.
		if gen, gerr := cachedirGeneration(dir); gerr == nil {
			invalid, invalidGen = err, gen
		}
		return false, a.withdrawCachedirReady(id)
	}
	gen, gerr := cachedirGeneration(dir)
	if gerr != nil {
		return false, a.withdrawCachedirReady(id)
	}
	if gen != want {
		now, rerr := recorded()
		cachedirHeldRecordRead(id)
		switch {
		case errors.Is(rerr, errNoRecordedGeneration) || rerr == nil && now != gen:
			return false, a.withdrawCachedirReady(id)
		case rerr != nil:
			return false, fmt.Errorf("capture %s: the record cannot be read again: %w", id, rerr)
		}
	}
	return true, a.publishCachedirLocked(id, gen)
}

// withdrawCachedirMarkerOf withdraws capture id's ready marker if it
// still marks generation gen, under the capture's directory lock.
func (a *Agent) withdrawCachedirMarkerOf(id, gen string) error {
	defer lockCachedirDir(id)()
	if held, err := readCachedirMarker(filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err != nil || held != gen {
		return nil
	}
	return a.withdrawCachedirReady(id)
}

// errNoRecordedGeneration: the rank record of a capture names no complete
// generation of it, so nothing of it may be fetched or marked ready.
var errNoRecordedGeneration = errors.New("the rank record names no complete generation of the capture")

// recordedCachedirGeneration is the generation of capture id its rank
// record names complete: the only one a fetch of it may bring. For a
// namespace cold capture, admission has already pinned the generation in
// the id. A later recapture of that rank has a different name.
func (a *Agent) recordedCachedirGeneration(ctx context.Context, id string) (string, error) {
	if _, _, gen, cold := webhook.ParseNSColdCaptureID(id); cold {
		return gen, nil
	}
	if a.recordedGen != nil {
		return a.recordedGen(ctx, id)
	}
	key, ordinal, ok := parseFallbackCaptureID(id)
	if !ok {
		return "", fmt.Errorf("%s is not a cachedir capture id", id)
	}
	if a.kubeClient == nil {
		return "", errors.New("no API client to read the rank record")
	}
	rec, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, cachedirRecordName(key), metav1.GetOptions{})
	if err != nil {
		return "", err
	}
	n := strconv.Itoa(ordinal)
	gen := rec.Data["gen."+n]
	if rec.Data["rank."+n] != cachedirComplete || rec.Data["format."+n] != cachedirFormat || gen == "" {
		return "", errNoRecordedGeneration
	}
	return gen, nil
}

// cachedirGenKey carries, in a fetch's context, the generation of the
// cachedir capture it may bring (fetchFromPeer).
type cachedirGenKey struct{}

// wantedCachedirGeneration is the generation ctx's fetch may bring; "" for
// none named.
func wantedCachedirGeneration(ctx context.Context) string {
	g, _ := ctx.Value(cachedirGenKey{}).(string)
	return g
}

// ensureCachedirLocal brings capture id to this node and marks it ready:
// at once when this node holds it whole; otherwise fetched into a staging
// directory of its own and installed (installStagedCachedir). A fetch
// that fails removes its staging directory and nothing else.
//
// Only the generation the rank record names is brought or marked ready
// (recordedCachedirGeneration): every peer is asked for it and refuses
// another, and what is fetched is checked to be of it before it is
// installed. A capture with no recorded generation is not fetched.
//
// When the record names no generation (the rank is being captured again),
// no generation this node holds may be marked: the marker goes, unless a
// writer marked another generation since the record was read. An error
// reading the record leaves the marker as it is: the marker is not what
// gates a seed, the generation each pod was admitted with is.
func (a *Agent) ensureCachedirLocal(ctx context.Context, id string) error {
	marker := filepath.Join(a.cachedirReadyDir(id), webhook.FallbackReadyFile)
	held, _ := readCachedirMarker(marker)
	want, err := a.recordedCachedirGeneration(ctx, id)
	if errors.Is(err, errNoRecordedGeneration) && held != "" {
		if werr := a.withdrawCachedirMarkerOf(id, held); werr != nil {
			err = errors.Join(err, werr)
		}
	}
	if err != nil {
		return fmt.Errorf("capture %s is not fetched: %w", id, err)
	}
	ctx = context.WithValue(ctx, cachedirGenKey{}, want)
	if key, ordinal, gen, cold := webhook.ParseNSColdCaptureID(id); cold {
		defer lockNSColdRank(key, ordinal)()
		if a.railsFetchStillRunning(ctx, id) {
			return fmt.Errorf("capture %s: %w", id, errRailsFetchRunning)
		}
		// A peer may serve the right manifest and wrong bytes of the
		// same size. Check its staged copy before choosing that peer.
		ctx = withFetchCheck(ctx, func(dir string) error { return verifyNSColdCapture(dir, gen) })
	}
	// One fetch of a capture at a time: the next finds it here.
	defer lockLocalFetch(id)()
	recorded := func() (string, error) { return a.recordedCachedirGeneration(ctx, id) }
	if done, err := a.publishHeldCachedir(id, want, recorded); done || err != nil {
		if done && err == nil && a.config.CatalogURL != "" {
			// As EnsureLocal's same-node hit: the catalog may have
			// forgotten this node since an agent restart.
			_ = a.registerAsPeer(ctx, id)
		}
		return err
	}
	a.sweepCachedirStaging(time.Now())
	stagingRoot := filepath.Join(a.config.CheckpointDir, cachedirStagingDirName)
	if err := os.MkdirAll(stagingRoot, 0o755); err != nil {
		return err
	}
	stage, err := os.MkdirTemp(stagingRoot, id+".")
	if err != nil {
		return err
	}
	cachedirStagingOwned.Store(stage, struct{}{})
	defer func() {
		_ = os.RemoveAll(stage)
		forgetCachedirDir(stage)
		cachedirStagingOwned.Delete(stage)
	}()
	if err := a.ensureLocalIn(ctx, stage, id, false); err != nil {
		return err
	}
	// Installed only if the record, read again under the writer's lock,
	// still names what was downloaded (installStagedCachedir).
	if err := a.installStagedCachedir(id, filepath.Join(stage, id), want, recorded); err != nil {
		return err
	}
	// A source only once the capture is published here.
	if a.config.CatalogURL != "" {
		if err := a.registerAsPeer(ctx, id); err != nil {
			a.log.WithError(err).WithField("capture", id).Warn("cachedir: cannot advertise this node as the capture's source")
		}
	}
	return nil
}

// installStagedCachedir moves the capture staged at staged into capture
// id's directory and marks it ready, under the capture's directory lock.
// A capture the directory already holds whole (a writer, or another fetch,
// came first) is kept and the staged one dropped. The staged capture is
// checked before anything in the directory changes, and the directory
// again before it is marked (publishCachedirLocked).
//
// The install is decided under the lock, which the writer holds while it
// writes, on the record as read there (recorded): it goes on only when the
// record still names want, the generation downloaded. A download of a
// generation the record no longer names (released, and recaptured on this
// node meanwhile) changes nothing: a complete generation the record names
// is never replaced by one it does not name. A directory holding another
// generation, not named, is replaced; a staged capture of another than
// want is refused.
func (a *Agent) installStagedCachedir(id, staged, want string, recorded func() (string, error)) error {
	var invalid error
	var invalidGen string
	defer func() {
		if invalid != nil {
			a.invalidateCachedirCapture(id, invalidGen, invalid)
		}
	}()
	defer lockCachedirDir(id)()
	now, err := recorded()
	cachedirInstallRecordRead(id)
	if err != nil {
		return fmt.Errorf("capture %s is not installed: %w", id, err)
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	// The directory already holds, whole, what the record names (a writer
	// or another fetch came first): kept, and the download dropped.
	if err := checkHeldCachedir(dir); err == nil {
		if gen, gerr := cachedirGeneration(dir); gerr == nil && gen == now {
			return a.publishCachedirLocked(id, now)
		}
	}
	if now != want {
		return fmt.Errorf("capture %s is not installed: the record names generation %s, the download is of %s", id, now, want)
	}
	if gen, err := cachedirGeneration(staged); err != nil || gen != want {
		return fmt.Errorf("the fetched capture is of generation %q, the record names %q (%v)", gen, want, err)
	}
	if err := completeCachedirCapture(staged); err != nil {
		if gen, gerr := cachedirGeneration(staged); gerr == nil {
			// Fetched whole by its manifest's account and still not
			// usable: released for a recapture, once the lock is let go.
			invalid, invalidGen = err, gen
		}
		return fmt.Errorf("the fetched capture is not whole: %w", err)
	}
	// What the directory holds is not whole and not marked; under the
	// lock no writer is in it.
	if err := a.withdrawCachedirReady(id); err != nil {
		return err
	}
	dropCachedirContent(dir)
	removeRailsEntries(dir)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	if err := os.Rename(filepath.Join(staged, webhook.FallbackCaptureTree), filepath.Join(dir, webhook.FallbackCaptureTree)); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err // a capture of no files and no directories has no tree
	}
	// The manifest last: it makes the directory a capture.
	if err := os.Rename(filepath.Join(staged, cachedirManifestFile), filepath.Join(dir, cachedirManifestFile)); err != nil {
		dropCachedirContent(dir)
		return err
	}
	if err := a.publishCachedirLocked(id, want); err != nil {
		dropCachedirContent(dir)
		return err
	}
	return nil
}

// sweepCachedirStaging removes the staging directories no fetch of this
// agent owns that are older than cachedirStagingStale: those of an agent
// that stopped mid-fetch.
func (a *Agent) sweepCachedirStaging(now time.Time) {
	root := filepath.Join(a.config.CheckpointDir, cachedirStagingDirName)
	ents, err := os.ReadDir(root)
	if err != nil {
		return
	}
	for _, e := range ents {
		p := filepath.Join(root, e.Name())
		if _, owned := cachedirStagingOwned.Load(p); owned {
			continue
		}
		if info, err := e.Info(); err != nil || now.Sub(info.ModTime()) < cachedirStagingStale {
			continue
		}
		if err := os.RemoveAll(p); err != nil {
			a.log.WithError(err).WithField("staging", p).Warn("cachedir: cannot remove an abandoned fetch's staging directory")
		}
		forgetCachedirDir(p)
	}
}

// beforeCachedirRetireRemove runs in retireCachedirCapture between the
// withdrawal of the marker and the removal of the capture; tests set it.
var beforeCachedirRetireRemove = func(string) {}

// afterCachedirListed, afterCachedirFileOpened and
// afterCachedirServesRead run in a peer's handlers after a cachedir
// capture's listing walk, a file's open, or the read of the manifest the
// serving rule comes from: tests recapture there.
var (
	afterCachedirListed     = func(string) {}
	afterCachedirFileOpened = func(string) {}
	afterCachedirServesRead = func(string) {}
)

// retireCachedirCapture removes capture id from this node, under the
// capture's directory lock: its ready marker first (a marker never names
// a capture that is gone), then its directory and its ready directory.
// still is asked again under the lock (a writer may have replaced the
// capture since it was judged); false keeps it. A marker that cannot be
// withdrawn keeps the capture.
func (a *Agent) retireCachedirCapture(id string, still func() bool) (bool, error) {
	if !strings.HasPrefix(id, webhook.FallbackCapturePrefix) {
		return false, fmt.Errorf("%s is not a cachedir capture", id)
	}
	defer lockCachedirDir(id)()
	if still != nil && !still() {
		return false, nil
	}
	if err := a.withdrawCachedirReady(id); err != nil {
		return false, err
	}
	beforeCachedirRetireRemove(id)
	dir := filepath.Join(a.config.CheckpointDir, id)
	if err := os.RemoveAll(dir); err != nil {
		return false, err
	}
	forgetCachedirDir(dir)
	return true, os.RemoveAll(a.cachedirReadyDir(id))
}

// forgetCachedirDir drops what the process keeps by directory
// (cachedirGenerations, cachedirServeSets) of dir and of every directory
// under it, once dir is removed: a staging directory's name is never used
// again, so an entry kept for it would only grow the maps.
func forgetCachedirDir(dir string) {
	for _, m := range []*sync.Map{&cachedirGenerations, &cachedirServeSets} {
		m.Range(func(k, _ any) bool {
			if p, ok := k.(string); ok && (p == dir || strings.HasPrefix(p, dir+string(filepath.Separator))) {
				m.Delete(k)
			}
			return true
		})
	}
}

// cachedirInstallRecordRead runs right after the record read that decides
// an install, under the capture's directory lock; a test acts there.
var cachedirInstallRecordRead = func(string) {}

// cachedirHeldRecordRead runs right after publishHeldCachedir reads the
// record again under the lock; tests set it.
var cachedirHeldRecordRead = func(string) {}
