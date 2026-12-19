// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// The cold namespace cachedir (webhook FallbackNSCold, webhook/nscold.go):
// the agent's capture, fetch and reap of the compile caches of GPU pods
// namespace capture admitted cold. Separate from v1's cachedir fallback
// (criu_fallback.go), whose records, names and code it never touches.
//
//   - I1: a capture copies every file the source engine's identity could
//     read, and records the metadata the seed judges the target's access
//     from (fsaccess); nothing is replicated.
//   - I3: a capture is named by its content: cachedir-ns-<key>-<rank>-<gen>,
//     gen the first 32 hex digits of its manifest's sha256. It is built
//     aside and renamed into place, marked ready only once whole, never
//     written after.
//   - I4: the record (nvsnap-nscold-<key>) names a rank's capture only while
//     its capturing node holds it: each reap releases, by compare-and-swap
//     on the generation, a rank whose files are gone or whose node is gone.
//   - I5: a capture is published only from a quiet source that did not
//     change from the listing before the copy to the listing after it.
//
// Every refusal ends in a cold start: nothing is published, the rank is
// released, and the pods that would have been seeded compile.

import (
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
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/sirupsen/logrus"
	"golang.org/x/sys/unix"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/util/retry"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/cachedirlayout"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/fsaccess"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	// nsColdRecordPrefix names a configuration's cold namespace record:
	// per rank, its state (rank.<n>), capturing node, claim, start, and once
	// complete its generation, bytes and source.
	nsColdRecordPrefix = "nvsnap-nscold-"
	// nsColdOversize is a rank whose capture would pass nsColdMaxBytes:
	// not tried again while the record stays.
	nsColdOversize = "oversize"
	// nsColdTmpPrefix starts a capture being built in the checkpoint
	// directory; a dot name, which nothing serves.
	nsColdTmpPrefix = ".cachedir-ns-tmp-"
	// nsColdManifestVersion is the manifest's format.
	nsColdManifestVersion = 1
)

var (
	// nsColdMaxBytes bounds what one rank's capture may hold. Fixed, not a
	// setting: 16 GiB is a placeholder until the gate measures real
	// compile-cache sizes.
	nsColdMaxBytes int64 = 16 << 30
	// cachedirBeforeCopy, when set, is called with each file's path just
	// before it is copied. For tests.
	cachedirBeforeCopy func(rel string)
	// cachedirFetch brings a capture to this node; a variable for tests.
	cachedirFetch = func(ctx context.Context, a *Agent, id string) error { return a.EnsureLocal(ctx, id) }
	// nsColdEngineIdentity is the identity the pod's GPU container runs
	// as; a variable for tests.
	nsColdEngineIdentity = (*Agent).nsColdEngine
)

var (
	errNSColdLogin    = errors.New("unresolved or nonstandard login path in the cold namespace cachedir")
	errNSColdChanged  = errors.New("the cold namespace cachedir changed while it was copied")
	errNSColdOversize = errors.New("the cold namespace cachedir is larger than a capture may be")
)

func nsColdRecordName(key string) string { return nsColdRecordPrefix + key }

// nsColdAllows reports whether a capture holds rel, a slash path relative
// to the volume: anything in a webhook.NSColdSubtrees subtree and, when
// dir, a directory on the way to one (the root included).
func nsColdAllows(rel string, dir bool) bool {
	rel = path.Clean(rel)
	if cachedirlayout.CredentialFile(rel) {
		return false
	}
	if rel == "." {
		return dir
	}
	for _, p := range webhook.NSColdSubtrees() {
		if rel == p || strings.HasPrefix(rel, p+"/") || (dir && strings.HasPrefix(p, rel+"/")) {
			return true
		}
	}
	return false
}

// nsColdSubtreeOf is the subtree rel lies in; "" for none.
func nsColdSubtreeOf(rel string) string {
	for _, p := range webhook.NSColdSubtrees() {
		if rel == p || strings.HasPrefix(rel, p+"/") {
			return p
		}
	}
	return ""
}

// nsColdRankLocks serializes, per rank, what publishes, marks or deletes
// a rank's captures on this node.
var nsColdRankLocks sync.Map

func lockNSColdRank(key string, ordinal int) func() {
	mu, _ := nsColdRankLocks.LoadOrStore(key+"/"+strconv.Itoa(ordinal), &sync.Mutex{})
	mu.(*sync.Mutex).Lock()
	return mu.(*sync.Mutex).Unlock
}

// nsColdRankInfo is what a record says of one rank.
type nsColdRankInfo struct {
	state, node, gen string
	bytes            int64
	started          time.Time
	source           *webhook.NSColdSource
}

func rankOf(d map[string]string, n string) nsColdRankInfo {
	r := nsColdRankInfo{state: d["rank."+n], node: d["node."+n], gen: d["gen."+n]}
	r.bytes, _ = strconv.ParseInt(d["bytes."+n], 10, 64)
	r.started, _ = time.Parse(time.RFC3339, d["startedAt."+n])
	if s := d["source."+n]; s != "" {
		var src webhook.NSColdSource
		if json.Unmarshal([]byte(s), &src) == nil {
			r.source = &src
		}
	}
	return r
}

// clearRank removes rank n from d.
func clearRank(d map[string]string, n string) {
	for _, f := range []string{"rank.", "node.", "claim.", "startedAt.", "gen.", "bytes.", "source."} {
		delete(d, f+n)
	}
}

// nsColdRank reads rank ordinal of key's record.
func (a *Agent) nsColdRank(ctx context.Context, key string, ordinal int) (nsColdRankInfo, error) {
	rec, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, nsColdRecordName(key), metav1.GetOptions{})
	if err != nil {
		return nsColdRankInfo{}, err
	}
	return rankOf(rec.Data, strconv.Itoa(ordinal)), nil
}

// cachedirSeedFor is the webhook's seed lookup for a GPU pod namespace
// capture admitted cold (webhook.Mutator.CachedirSeed): the complete
// capture of the pod's rank, its bytes and its source. ok is false when
// the namespace's scope cannot be read (the pod stays plain); a record
// that cannot be read gives no capture (the pod starts cold).
func (a *Agent) cachedirSeedFor(ctx context.Context, ns, uri string, ordinal int) (webhook.CachedirSeed, bool) {
	scope, err := a.criuGroupScope(ctx, ns)
	if err != nil {
		a.log.WithError(err).WithField("namespace", ns).Warn("CRIU fallback: cannot read the namespace's scope; the cold pod gets no cachedir")
		return webhook.CachedirSeed{}, false
	}
	key := criuGroupKeyDriver(uri, scope, a.keyDriver(ctx))
	r, err := a.nsColdRank(ctx, key, ordinal)
	if err != nil && !apierrors.IsNotFound(err) {
		a.log.WithError(err).WithField("criuGroup", key).Warn("CRIU fallback: cannot read the cold namespace record; the pod is not seeded")
	}
	id := webhook.NSColdCaptureID(key, ordinal, r.gen)
	if _, _, _, ok := webhook.ParseNSColdCaptureID(id); r.state != cachedirComplete || !ok || r.bytes > nsColdMaxBytes || r.source == nil {
		return webhook.CachedirSeed{}, true
	}
	if !a.admissionOwnerCurrent(ctx, ns) {
		return webhook.CachedirSeed{}, true
	}
	return webhook.CachedirSeed{Capture: id, Bytes: r.bytes, Source: r.source}, true
}

// claimNSColdRank makes this node the capturer of rank ordinal of key: it
// creates the record, or takes a rank nobody holds or whose capture went
// stale, by compare-and-swap. It returns the claim token, or the
// empty string when another writer holds it or it is complete or oversize.
func (c *criuAutoRestorer) claimNSColdRank(ctx context.Context, key string, ordinal int, now time.Time) (string, error) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	n := strconv.Itoa(ordinal)
	// A later capture on this node can take over a stalled writer.
	token := rand.Text()
	claim := func(d map[string]string) {
		clearRank(d, n)
		d["claim."+n] = token
		d["rank."+n], d["node."+n], d["startedAt."+n] = cachedirCapturing, c.a.config.NodeName, now.UTC().Format(time.RFC3339)
	}
	d := map[string]string{}
	claim(d)
	_, err := cms.Create(ctx, &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: nsColdRecordName(key), Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}},
		Data:       d,
	}, metav1.CreateOptions{})
	if err == nil {
		return token, nil
	}
	if !apierrors.IsAlreadyExists(err) {
		return "", err
	}
	rec, err := cms.Get(ctx, nsColdRecordName(key), metav1.GetOptions{})
	if err != nil {
		return "", err
	}
	if rec.Data == nil {
		rec.Data = map[string]string{}
	}
	switch r := rankOf(rec.Data, n); r.state {
	case cachedirComplete, nsColdOversize:
		return "", nil
	case cachedirCapturing:
		if !r.started.IsZero() && now.Sub(r.started) < cachedirCaptureStale {
			return "", nil
		}
	}
	claim(rec.Data)
	if _, err := cms.Update(ctx, rec, metav1.UpdateOptions{}); err != nil {
		if apierrors.IsConflict(err) {
			return "", nil
		}
		return "", err
	}
	return token, nil
}

// endNSColdRank ends this claim on rank ordinal: complete with
// its generation, bytes and source; oversize; or, with end "", released
// for another pod to capture. A rank taken over is left alone, and so
// reported (false).
func (c *criuAutoRestorer) endNSColdRank(ctx context.Context, key string, ordinal int, token, end, gen string, bytes int64, src *webhook.NSColdSource) (bool, error) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	n := strconv.Itoa(ordinal)
	ours := false
	err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
		ours = false
		rec, err := cms.Get(ctx, nsColdRecordName(key), metav1.GetOptions{})
		if err != nil {
			return err
		}
		if rec.Data["rank."+n] != cachedirCapturing || rec.Data["node."+n] != c.a.config.NodeName || token == "" || rec.Data["claim."+n] != token {
			return nil // taken over
		}
		ours = true
		switch end {
		case "":
			clearRank(rec.Data, n)
		default:
			delete(rec.Data, "claim."+n)
			rec.Data["rank."+n], rec.Data["bytes."+n] = end, strconv.FormatInt(bytes, 10)
			if gen != "" {
				rec.Data["gen."+n] = gen
			}
			if src != nil {
				b, err := json.Marshal(src)
				if err != nil {
					return err
				}
				rec.Data["source."+n] = string(b)
			}
		}
		_, err = cms.Update(ctx, rec, metav1.UpdateOptions{})
		return err
	})
	return ours, err
}

// releaseNSColdRank releases rank ordinal of key if it is still the
// complete capture of generation gen (a compare-and-swap: a rank captured
// again since is left alone). It reports whether it released it.
func (a *Agent) releaseNSColdRank(ctx context.Context, key string, ordinal int, gen string) (bool, error) {
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	n := strconv.Itoa(ordinal)
	released := false
	err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
		released = false
		rec, err := cms.Get(ctx, nsColdRecordName(key), metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			return nil
		}
		if err != nil {
			return err
		}
		if rec.Data["rank."+n] != cachedirComplete || rec.Data["gen."+n] != gen {
			return nil
		}
		clearRank(rec.Data, n)
		if _, err := cms.Update(ctx, rec, metav1.UpdateOptions{}); err != nil {
			return err
		}
		released = true
		return nil
	})
	return released, err
}

// nsColdSource is the host path, in the agent's view, of a pod's cold
// namespace emptyDir.
func nsColdSource(pod *corev1.Pod) (string, error) {
	for i := range pod.Spec.Volumes {
		v := &pod.Spec.Volumes[i]
		if v.Name != webhook.NSColdVolumeName {
			continue
		}
		if v.EmptyDir == nil {
			return "", fmt.Errorf("volume %s is not an emptyDir", v.Name)
		}
		return filepath.Join(cachedirPodsRoot, string(pod.UID), "volumes", "kubernetes.io~empty-dir", v.Name), nil
	}
	return "", fmt.Errorf("the pod has no %s volume", webhook.NSColdVolumeName)
}

// gpuContainerIndex is the index of the pod's GPU container; 0 for none.
func gpuContainerIndex(pod *corev1.Pod) int {
	name := gpuContainer(pod)
	for i, c := range pod.Spec.Containers {
		if c.Name == name {
			return i
		}
	}
	return 0
}

// nsColdEngine is the identity the processes of the pod's GPU container
// run as, read from /proc: one identity for them all, or an error (an
// entrypoint that runs its engine as another user than itself, say).
func (a *Agent) nsColdEngine(ctx context.Context, pod *corev1.Pod) (webhook.NSColdEngine, error) {
	if a.runtime == nil {
		return webhook.NSColdEngine{}, errors.New("no container runtime")
	}
	container := gpuContainer(pod)
	info, err := a.runtime.FindContainerByPod(ctx, pod.Namespace, pod.Name, container)
	if err != nil {
		return webhook.NSColdEngine{}, err
	}
	if info == nil || info.PID == 0 {
		return webhook.NSColdEngine{}, fmt.Errorf("container %s not found", container)
	}
	procBase := hostProcBase()
	cg, err := containerCgroupOf(procBase, int(info.PID))
	if err != nil {
		return webhook.NSColdEngine{}, err
	}
	pids, err := cgroupPIDs(filepath.Join(cgroupRoot(), cg))
	if err != nil {
		return webhook.NSColdEngine{}, err
	}
	var id *webhook.NSColdEngine
	for _, pid := range pids {
		e, err := procIdentity(filepath.Join(procBase, strconv.Itoa(pid), "status"))
		if errors.Is(err, fs.ErrNotExist) {
			continue // exited
		}
		if err != nil {
			return webhook.NSColdEngine{}, err
		}
		if id == nil {
			id = &e
		} else if id.UID != e.UID || id.GID != e.GID || id.Privileged != e.Privileged || !slices.Equal(id.Groups, e.Groups) {
			return webhook.NSColdEngine{}, errors.New("the container's processes run as more than one identity")
		}
	}
	if id == nil {
		return webhook.NSColdEngine{}, errors.New("the container has no process")
	}
	return *id, nil
}

// procIdentity is the filesystem identity a /proc/<pid>/status names:
// fsuid, fsgid, groups, and whether CapEff reads past permissions.
func procIdentity(status string) (webhook.NSColdEngine, error) {
	b, err := os.ReadFile(status) //nolint:gosec // a /proc path
	if err != nil {
		return webhook.NSColdEngine{}, err
	}
	var e webhook.NSColdEngine
	seen := 0
	for _, line := range strings.Split(string(b), "\n") {
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		f := strings.Fields(v)
		switch k {
		case "Uid", "Gid":
			if len(f) != 4 {
				return e, fmt.Errorf("%s: %q", status, line)
			}
			n, err := strconv.Atoi(f[3])
			if err != nil {
				return e, err
			}
			if k == "Uid" {
				e.UID = n
			} else {
				e.GID = n
			}
			seen++
		case "Groups":
			for _, g := range f {
				n, err := strconv.Atoi(g)
				if err != nil {
					return e, err
				}
				e.Groups = append(e.Groups, n)
			}
			slices.Sort(e.Groups)
		case "CapEff":
			if len(f) != 1 {
				return e, fmt.Errorf("%s: %q", status, line)
			}
			caps, err := strconv.ParseUint(f[0], 16, 64)
			if err != nil {
				return e, err
			}
			const dacOverride, dacReadSearch = 1 << 1, 1 << 2
			e.Privileged = caps&(dacOverride|dacReadSearch) != 0
			seen++
		}
	}
	if seen != 3 {
		return e, fmt.Errorf("%s: no Uid, Gid or CapEff", status)
	}
	return e, nil
}

// nsColdItem is one listed entry of a source, with what changes when the
// entry does.
type nsColdItem struct {
	e                 fsaccess.Entry
	dev, ino, nlink   uint64
	ctimeNs, mtimeNs  int64
	searchable, ofDir bool
}

// nsColdListing is a source's allowlisted entries by path.
type nsColdListing map[string]nsColdItem

// listNSCold lists the allowlisted entries under src (I5): each with its
// metadata and ACL. A missing root is an error.
func listNSCold(ctx context.Context, src string) (nsColdListing, error) {
	// Scan aliases before and after the copy, including locations
	// omitted from the listing. A login path can name a stored file
	// via a symlink or a second hard link.
	root, err := os.OpenRoot(src)
	if err != nil {
		return nil, err
	}
	defer func() { _ = root.Close() }()
	if linkErr := cachedirlayout.CheckCredentialLinks(ctx, root); linkErr != nil {
		return nil, linkErr
	}
	out := nsColdListing{}
	err = filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			if p == src {
				return err
			}
			return nil // unreadable: not listed, so not copied
		}
		rel, err := filepath.Rel(src, p)
		if err != nil {
			return err
		}
		rel = filepath.ToSlash(rel)
		if !nsColdAllows(rel, d.IsDir()) {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		var st unix.Stat_t
		if err := unix.Lstat(p, &st); err != nil {
			return nil
		}
		it := nsColdItem{e: fsaccess.Entry{Path: rel, Mode: st.Mode & 0o7777, UID: int(st.Uid), GID: int(st.Gid), Size: st.Size},
			dev: st.Dev, ino: st.Ino, nlink: uint64(st.Nlink), ctimeNs: st.Ctim.Nano(), mtimeNs: st.Mtim.Nano()} //nolint:unconvert // Nlink is uint32 on some arches
		switch st.Mode & unix.S_IFMT {
		case unix.S_IFDIR:
			it.e.Type = fsaccess.TypeDir
		case unix.S_IFREG:
			it.e.Type = fsaccess.TypeFile
		case unix.S_IFLNK:
			it.e.Type = fsaccess.TypeLink
			t, err := os.Readlink(p)
			if err != nil {
				return nil
			}
			it.e.Target = t
		default:
			return nil // devices, sockets, fifos: nothing an engine reads back
		}
		if it.e.Type != fsaccess.TypeLink {
			acl, err := readAccessACL(p)
			if err != nil {
				return err
			}
			it.e.ACL = acl
		}
		out[rel] = it
		return nil
	})
	return out, err
}

// readAccessACL is p's access ACL, nil for none.
func readAccessACL(p string) ([]fsaccess.ACLEntry, error) {
	buf := make([]byte, 4096)
	n, err := unix.Lgetxattr(p, fsaccess.ACLXattr, buf)
	if errors.Is(err, unix.ENODATA) || errors.Is(err, unix.EOPNOTSUPP) || errors.Is(err, unix.ENOTSUP) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("the ACL of %s: %w", p, err)
	}
	return fsaccess.ParseACL(buf[:n])
}

// quiet reports a listing none of whose entries changed after since.
func (l nsColdListing) quiet(since time.Time) bool {
	for _, it := range l {
		if it.ctimeNs > since.UnixNano() {
			return false
		}
	}
	return true
}

// same reports two listings of the same entries, none changed.
func (l nsColdListing) same(o nsColdListing) bool {
	if len(l) != len(o) {
		return false
	}
	for p, it := range l {
		x, ok := o[p]
		if !ok || x.dev != it.dev || x.ino != it.ino || x.nlink != it.nlink || x.ctimeNs != it.ctimeNs || x.mtimeNs != it.mtimeNs ||
			x.e.Type != it.e.Type || x.e.Mode != it.e.Mode || x.e.UID != it.e.UID || x.e.GID != it.e.GID || x.e.Size != it.e.Size ||
			x.e.Target != it.e.Target || !slices.Equal(x.e.ACL, it.e.ACL) {
			return false
		}
	}
	return true
}

// chain is the directories from the root down to rel's parent; ok is
// false when one is not listed.
func (l nsColdListing) chain(rel string) ([]fsaccess.Entry, bool) {
	var dirs []string
	for d := path.Dir(rel); ; d = path.Dir(d) {
		dirs = append(dirs, d)
		if d == "." {
			break
		}
	}
	out := make([]fsaccess.Entry, 0, len(dirs))
	for i := len(dirs) - 1; i >= 0; i-- {
		it, ok := l[dirs[i]]
		if !ok || it.e.Type != fsaccess.TypeDir {
			return nil, false
		}
		out = append(out, it.e)
	}
	return out, true
}

// nsColdPlan is what a capture copies from a listing for the source
// identity s (I1): every file s could read, the links within their own
// subtree s could reach, and the directories on their way. skipped counts
// what is left out.
func (l nsColdListing) plan(s fsaccess.Principal) (entries []fsaccess.Entry, bytes int64, skipped int) {
	keep := map[string]bool{}
	paths := make([]string, 0, len(l))
	for p := range l {
		paths = append(paths, p)
	}
	slices.Sort(paths)
	for _, p := range paths {
		it := l[p]
		if it.e.Type == fsaccess.TypeDir {
			continue
		}
		chain, ok := l.chain(p)
		if !ok {
			skipped++
			continue
		}
		switch it.e.Type {
		case fsaccess.TypeFile:
			if it.nlink != 1 || !fsaccess.Readable(chain, it.e, s) {
				skipped++
				continue
			}
			bytes += it.e.Size
		case fsaccess.TypeLink:
			t := it.e.Target
			sub := nsColdSubtreeOf(p)
			resolved := path.Join(path.Dir(p), t)
			if path.IsAbs(t) || sub == "" || nsColdSubtreeOf(resolved) != sub || cachedirlayout.CredentialFile(resolved) || !fsaccess.Searchable(chain[:len(chain)-1], chain[len(chain)-1], s) {
				skipped++
				continue
			}
		}
		keep[p] = true
		for d := path.Dir(p); ; d = path.Dir(d) {
			keep[d] = true
			if d == "." {
				break
			}
		}
	}
	for _, p := range paths {
		if keep[p] {
			entries = append(entries, l[p].e)
		}
	}
	return entries, bytes, skipped
}

// nsColdManifest is a capture's manifest, beside its tree. Its sha256
// names the capture (gen).
type nsColdManifest struct {
	Version int                  `json:"version"`
	Source  webhook.NSColdSource `json:"source"`
	// Roots are the subtrees the seed places one by one, whole or not at
	// all (webhook.NSColdSubtrees).
	Roots   []string         `json:"roots"`
	Entries []fsaccess.Entry `json:"entries"`
	Bytes   int64            `json:"bytes"`
	Node    string           `json:"node"`
	At      time.Time        `json:"capturedAt"`
}

// nsColdGen is the generation of manifest bytes b.
func nsColdGen(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])[:32]
}

// openNoLinks opens rel under dir for reading, without blocking, with no
// symbolic link anywhere in rel and nothing outside dir.
func openNoLinks(dir, rel string) (*os.File, error) {
	d, err := unix.Open(dir, unix.O_PATH|unix.O_DIRECTORY|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	defer func() { _ = unix.Close(d) }()
	fd, err := unix.Openat2(d, rel, &unix.OpenHow{
		Flags:   unix.O_RDONLY | unix.O_NONBLOCK | unix.O_NOCTTY | unix.O_CLOEXEC,
		Resolve: unix.RESOLVE_BENEATH | unix.RESOLVE_NO_SYMLINKS | unix.RESOLVE_NO_MAGICLINKS,
	})
	if err != nil {
		return nil, fmt.Errorf("open %s without links: %w", rel, err)
	}
	return os.NewFile(uintptr(fd), filepath.Join(dir, rel)), nil
}

// copyNSColdFile copies the listed file it under src to dst, and returns
// its sha256. The file opened must be the one listed (I5): same inode,
// size and change time.
func copyNSColdFile(src string, it nsColdItem, dst string) (string, error) {
	in, err := openNoLinks(src, it.e.Path)
	if err != nil {
		return "", errors.Join(errNSColdChanged, err)
	}
	defer func() { _ = in.Close() }()
	var st unix.Stat_t
	if err := unix.Fstat(int(in.Fd()), &st); err != nil { //nolint:gosec // a file descriptor
		return "", err
	}
	if st.Nlink != 1 || st.Dev != it.dev || st.Ino != it.ino || st.Size != it.e.Size || st.Ctim.Nano() != it.ctimeNs {
		return "", errNSColdChanged
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return "", err
	}
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644) //nolint:gosec // under the capture's temp dir
	if err != nil {
		return "", err
	}
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(out, h), io.LimitReader(in, it.e.Size+1))
	if cerr := out.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return "", err
	}
	if n != it.e.Size {
		return "", errNSColdChanged
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// captureNSColdRank captures the cold namespace cachedir of the pod's
// rank (I1, I3, I5). again reports a capture that may succeed on a later
// event: the source was changing.
func (c *criuAutoRestorer) captureNSColdRank(ctx context.Context, pod *corev1.Pod) (again bool, err error) {
	defer metrics.Active("checkpoint")()
	key, ordinal, err := c.a.podFallbackKey(ctx, pod)
	if err != nil {
		return false, err
	}
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "criuGroup": key, "rank": ordinal})
	r, err := c.a.nsColdRank(ctx, key, ordinal)
	if err != nil && !apierrors.IsNotFound(err) {
		return false, err
	}
	if r.state == cachedirComplete || r.state == nsColdOversize {
		return false, nil
	}
	src, err := nsColdSource(pod)
	if err != nil {
		return false, err
	}
	select {
	case <-time.After(cachedirWarmup):
	case <-ctx.Done():
		return false, ctx.Err()
	}
	engine, err := nsColdEngineIdentity(c.a, ctx, pod)
	if err != nil {
		log.WithError(err).Warn("CRIU fallback: cannot tell the identity the engine runs as; not capturing its cold namespace cachedir")
		metrics.CountNSColdCaptureSkip("engine-unknown")
		return false, err
	}
	// Apply the ordinary launcher, process and symlink checks to this
	// dedicated emptyDir. Keep the real volume name for mount discovery.
	checkPod := pod.DeepCopy()
	for _, cs := range [][]corev1.Container{checkPod.Spec.InitContainers, checkPod.Spec.Containers} {
		for i := range cs {
			for j := range cs[i].VolumeMounts {
				vm := &cs[i].VolumeMounts[j]
				if vm.Name == webhook.NSColdVolumeName {
					vm.Name = webhook.CacheDirVolumeName
				}
			}
		}
	}
	check := func() error {
		denied, checkErr := c.a.volumeDenials(ctx, checkPod, webhook.NSColdVolumeName)
		if checkErr != nil {
			return checkErr
		}
		for _, d := range denied {
			// Standard login files are already omitted from the plan.
			if !cachedirlayout.CredentialFile(d.Path) {
				return errNSColdLogin
			}
		}
		return nil
	}
	if err = check(); errors.Is(err, errNSColdLogin) {
		log.Warn(errNSColdLogin)
		return false, nil
	} else if err != nil {
		return true, err
	}
	// Quiet first: nothing changed within cachedirSettle (I5).
	var before nsColdListing
	for i := 0; ; i++ {
		if before, err = listNSCold(ctx, src); err != nil {
			return !errors.Is(err, cachedirlayout.ErrCredentialAlias), err
		}
		if before.quiet(time.Now().Add(-cachedirSettle)) {
			break
		}
		if i == 2 {
			log.Info("CRIU fallback: the cold namespace cachedir is still changing; capturing on a later event")
			metrics.CountNSColdCaptureSkip("still-changing")
			return true, nil
		}
		select {
		case <-time.After(cachedirSettle):
		case <-ctx.Done():
			return false, ctx.Err()
		}
	}
	s := fsaccess.Principal{UID: engine.UID, Groups: append([]int{engine.GID}, engine.Groups...), Privileged: engine.Privileged}
	entries, size, skipped := before.plan(s)
	token, err := c.claimNSColdRank(ctx, key, ordinal, time.Now())
	if err != nil || token == "" {
		return false, err
	}
	bg := context.WithoutCancel(ctx)
	release := func() {
		if _, releaseErr := c.endNSColdRank(bg, key, ordinal, token, "", "", 0, nil); releaseErr != nil {
			log.WithError(releaseErr).Warn("CRIU fallback: cannot release the rank")
		}
	}
	if size > nsColdMaxBytes {
		log.WithFields(logrus.Fields{"bytes": size, "max": nsColdMaxBytes}).Warn("CRIU fallback: the cold namespace cachedir is larger than a capture may be; not capturing the rank")
		metrics.CountNSColdCaptureSkip("oversize")
		_, endErr := c.endNSColdRank(bg, key, ordinal, token, nsColdOversize, "", size, nil)
		return false, errors.Join(errNSColdOversize, endErr)
	}
	defer lockNSColdRank(key, ordinal)()
	start := time.Now()
	id, man, err := c.a.publishNSCold(ctx, src, key, ordinal, before, entries, webhook.NSColdSource{
		Spec: webhook.NSColdSpecOf(pod, gpuContainerIndex(pod)), Engine: engine}, check)
	switch {
	case errors.Is(err, errNSColdLogin):
		release()
		log.Warn(errNSColdLogin)
		return false, nil
	case errors.Is(err, errCachedirRetry):
		release()
		return true, err
	case errors.Is(err, errNSColdChanged):
		release()
		log.Info("CRIU fallback: the cold namespace cachedir changed while it was copied; nothing published, capturing on a later event")
		metrics.CountNSColdCaptureSkip("source-changed")
		return true, nil
	case err != nil:
		c.observeCachedirCapture(ctx, pod, 0, err, time.Since(start), log)
		release()
		return false, err
	case id == "":
		release()
		log.Info("CRIU fallback: the cold namespace cachedir has no compile cache yet; capturing on a later pod")
		metrics.CountNSColdCaptureSkip("empty")
		return false, nil
	}
	if c.a.config.CatalogURL != "" {
		rctx, cancel := context.WithTimeout(bg, 30*time.Second)
		if _, err := c.a.registerCheckpointInCatalog(rctx, id, pod.Namespace, pod.Name, gpuContainer(pod), "", man.Bytes, time.Since(start).Seconds(), false, CatalogInfo{}); err != nil {
			log.WithError(err).Warn("CRIU fallback: cannot register the capture; other nodes cannot fetch it")
		} else if err := c.a.registerAsPeer(rctx, id); err != nil {
			log.WithError(err).Warn("CRIU fallback: cannot advertise this node as the capture's source")
		}
		cancel()
	}
	if ours, err := c.endNSColdRank(bg, key, ordinal, token, cachedirComplete, nsColdGenOf(id), man.Bytes, &man.Source); err != nil || !ours {
		// Taken over: the capture is named by no record and is swept.
		return false, errors.Join(err, errors.New("the rank was taken over before the capture was recorded"))
	}
	log.WithFields(logrus.Fields{"capture": id, "bytes": man.Bytes, "skipped": skipped, "elapsed": time.Since(start).Round(time.Millisecond)}).
		Info("CRIU fallback: captured the rank's cold namespace cachedir")
	c.observeCachedirCapture(ctx, pod, man.Bytes, nil, time.Since(start), log)
	return false, nil
}

// nsColdGenOf is the generation a capture's name carries.
func nsColdGenOf(id string) string {
	_, _, gen, _ := webhook.ParseNSColdCaptureID(id)
	return gen
}

// publishNSCold copies the planned entries of src into a temporary
// directory, lists src again, and only when nothing changed (I5) writes
// the manifest, renames the directory to its content name (I3) and marks
// it ready. It returns the capture's name, "" when there is no file to
// capture. errNSColdChanged: nothing published.
func (a *Agent) publishNSCold(ctx context.Context, src, key string, ordinal int, before nsColdListing, entries []fsaccess.Entry, source webhook.NSColdSource, check func() error) (string, nsColdManifest, error) {
	rnd := make([]byte, 8)
	if _, err := rand.Read(rnd); err != nil {
		return "", nsColdManifest{}, err
	}
	tmp := filepath.Join(a.config.CheckpointDir, nsColdTmpPrefix+hex.EncodeToString(rnd))
	published := false
	defer func() {
		if !published {
			_ = os.RemoveAll(tmp)
		}
	}()
	tree := filepath.Join(tmp, webhook.FallbackCaptureTree)
	if err := os.MkdirAll(tree, 0o755); err != nil {
		return "", nsColdManifest{}, err
	}
	man := nsColdManifest{Version: nsColdManifestVersion, Source: source, Roots: webhook.NSColdSubtrees(), Node: a.config.NodeName, At: time.Now().UTC()}
	files := 0
	for _, e := range entries {
		dst := filepath.Join(tree, filepath.FromSlash(e.Path))
		switch e.Type {
		case fsaccess.TypeDir:
			if err := os.MkdirAll(dst, 0o755); err != nil {
				return "", man, err
			}
		case fsaccess.TypeFile:
			if cachedirBeforeCopy != nil {
				cachedirBeforeCopy(e.Path)
			}
			sum, err := copyNSColdFile(src, before[e.Path], dst)
			if err != nil {
				return "", man, err
			}
			e.Sha256 = sum
			man.Bytes += e.Size
			files++
		}
		man.Entries = append(man.Entries, e)
	}
	after, err := listNSCold(ctx, src)
	if err != nil || !before.same(after) {
		return "", man, errors.Join(errNSColdChanged, err)
	}
	if files == 0 {
		return "", man, nil
	}
	// A launcher or child may have changed credentials while we copied.
	// A denial here must discard the private copy before it becomes ready.
	if checkErr := check(); checkErr != nil {
		return "", man, checkErr
	}
	b, err := json.Marshal(man)
	if err != nil {
		return "", man, err
	}
	if err := os.WriteFile(filepath.Join(tmp, cachedirManifestFile), b, 0o644); err != nil { //nolint:gosec // served to peers
		return "", man, err
	}
	gen := nsColdGen(b)
	id := webhook.NSColdCaptureID(key, ordinal, gen)
	defer lockCachedirDir(id)()
	final := filepath.Join(a.config.CheckpointDir, id)
	if err := os.Rename(tmp, final); err != nil {
		// The same content under the same name is already here.
		if verr := verifyNSColdCapture(final, nsColdGenOf(id)); verr != nil {
			return "", man, errors.Join(err, verr)
		}
	} else {
		published = true
	}
	return id, man, a.publishCachedirLocked(id, gen)
}

// verifyNSColdCapture checks capture dir against generation gen (I3): its
// manifest hashes to gen, names nothing outside the compile caches, and
// every file it lists is in the tree with its sha256; no file it does not
// list is. Directories a fetch does not carry are made.
func verifyNSColdCapture(dir, gen string) error {
	b, err := os.ReadFile(filepath.Join(dir, cachedirManifestFile)) //nolint:gosec // a capture directory
	if err != nil {
		return err
	}
	if nsColdGen(b) != gen {
		return fmt.Errorf("the manifest is not generation %s", gen)
	}
	var man nsColdManifest
	if err := json.Unmarshal(b, &man); err != nil {
		return err
	}
	tree := filepath.Join(dir, webhook.FallbackCaptureTree)
	files := map[string]bool{}
	for _, e := range man.Entries {
		if !nsColdAllows(e.Path, e.Type == fsaccess.TypeDir) {
			return fmt.Errorf("the capture names %q, outside the compile caches", e.Path)
		}
		p := tree
		if path.Clean(e.Path) != "." {
			if p, err = joinWithinRoot(tree, e.Path); err != nil {
				return err
			}
		}
		switch e.Type {
		case fsaccess.TypeDir:
			if err := os.MkdirAll(p, 0o755); err != nil {
				return err
			}
		case fsaccess.TypeFile:
			files[e.Path] = true
			if sum, err := fileSha256(p); err != nil || sum != e.Sha256 {
				return errors.Join(fmt.Errorf("%s does not match the capture's sha256", e.Path), err)
			}
		case fsaccess.TypeLink:
		default:
			return fmt.Errorf("%s: type %q", e.Path, e.Type)
		}
	}
	return filepath.WalkDir(tree, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(tree, p)
		if err != nil {
			return err
		}
		if !d.Type().IsRegular() || !files[filepath.ToSlash(rel)] {
			return fmt.Errorf("the capture's tree holds %q, which its manifest does not list", rel)
		}
		return nil
	})
}

// fileSha256 is p's content's sha256, hex; p is opened without following
// a link.
func fileSha256(p string) (string, error) {
	f, err := os.OpenFile(p, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0) //nolint:gosec // under a capture
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	if st, err := f.Stat(); err != nil || !st.Mode().IsRegular() {
		return "", errors.Join(errors.New("not a regular file"), err)
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// considerNSColdFetch brings the capture a cold namespace pod is seeded
// from to this node, verified, and marks it ready. The pod may name only a
// capture of its own rank.
func (c *criuAutoRestorer) considerNSColdFetch(ctx context.Context, pod *corev1.Pod) {
	id := pod.Annotations[webhook.FallbackCaptureAnnotation]
	if id == "" {
		return
	}
	if _, done := c.attempted.LoadOrStore("cachedir-fetch/"+string(pod.UID), struct{}{}); done {
		return
	}
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "capture": id})
	key, ordinal, err := c.a.podFallbackKey(ctx, pod)
	k, n, gen, ok := webhook.ParseNSColdCaptureID(id)
	if err != nil || !ok || k != key || n != ordinal {
		log.WithError(err).Warn("CRIU fallback: the pod names a capture that is not its own rank's; not fetching it")
		return
	}
	if _, err := os.Stat(filepath.Join(c.a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err == nil {
		return
	}
	go func() {
		start := time.Now()
		if err := c.a.readyNSColdCapture(ctx, key, ordinal, id, gen); err != nil {
			log.WithError(err).Warn("CRIU fallback: cannot bring the capture to this node; the pod starts without it")
			return
		}
		log.WithField("elapsed", time.Since(start).Round(time.Millisecond)).Info("CRIU fallback: the capture is on this node")
	}()
}

// readyNSColdCapture fetches only the admitted generation. EnsureLocal
// verifies each peer's staged copy, then installs and marks it under
// the same directory lock as a local writer (cachedir_fetch.go).
func (a *Agent) readyNSColdCapture(ctx context.Context, key string, ordinal int, id, gen string) error {
	if k, n, g, ok := webhook.ParseNSColdCaptureID(id); !ok || k != key || n != ordinal || g != gen {
		return fmt.Errorf("capture %s is not the admitted namespace cold generation", id)
	}
	return cachedirFetch(ctx, a, id)
}

// reapNSCold is the reaper's pass over the cold namespace captures (I4):
//   - a complete rank whose capture this node made and no longer holds, or
//     whose capturing node is gone, is released (compare-and-swap on its
//     generation), so the next pod captures it again;
//   - a record whose newest capture started idleRecordAge ago is retired;
//   - a capture no record names and no pod here is seeded from is removed
//     once older than checkpointRetireAge, its marker first; so are
//     leftover temporary directories and orphan markers;
//   - while the disk is short, captures no pod here is seeded from are
//     freed: fetched copies first, then this node's own, released first.
func (a *Agent) reapNSCold(ctx context.Context, pods []corev1.Pod, now time.Time) {
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	records, err := cms.List(ctx, metav1.ListOptions{LabelSelector: "app.kubernetes.io/managed-by=nvsnap"})
	if err != nil {
		a.log.WithError(err).Warn("cold namespace cachedir: cannot list the records; reaping nothing this pass")
		return
	}
	gone := map[string]bool{}
	nodeGone := func(name string) bool {
		if v, ok := gone[name]; ok {
			return v
		}
		_, err := a.kubeClient.CoreV1().Nodes().Get(ctx, name, metav1.GetOptions{})
		gone[name] = apierrors.IsNotFound(err)
		return gone[name]
	}
	named := map[string]bool{}
	own := map[string]bool{}
	for i := range records.Items {
		r := &records.Items[i]
		key, ok := strings.CutPrefix(r.Name, nsColdRecordPrefix)
		if !ok {
			continue
		}
		var newest time.Time
		for k := range r.Data {
			n, ok := strings.CutPrefix(k, "rank.")
			if !ok {
				continue
			}
			ordinal, err := strconv.Atoi(n)
			if err != nil {
				continue
			}
			rk := rankOf(r.Data, n)
			if rk.started.After(newest) {
				newest = rk.started
			}
			if rk.state != cachedirComplete {
				continue
			}
			id := webhook.NSColdCaptureID(key, ordinal, rk.gen)
			why := ""
			switch {
			case rk.node == a.config.NodeName:
				if _, serr := os.Stat(filepath.Join(a.config.CheckpointDir, id)); errors.Is(serr, fs.ErrNotExist) {
					why = "files-lost"
				}
				own[id] = true
			case rk.node != "" && nodeGone(rk.node):
				why = "node-gone"
			}
			if why != "" {
				if released, err := a.releaseNSColdRank(ctx, key, ordinal, rk.gen); err != nil {
					a.log.WithError(err).WithField("capture", id).Warn("cold namespace cachedir: cannot release a rank whose capture is gone")
				} else if released {
					metrics.CountNSColdRankRelease(why)
					a.log.WithFields(logrus.Fields{"capture": id, "node": rk.node, "reason": why}).Info("cold namespace cachedir: released a rank whose capture is gone; the next pod captures it again")
					continue
				}
			}
			named[id] = true
		}
		if !newest.IsZero() && now.Sub(newest) > idleRecordAge {
			rv := r.ResourceVersion
			if err := cms.Delete(ctx, r.Name, metav1.DeleteOptions{Preconditions: &metav1.Preconditions{ResourceVersion: &rv}}); err == nil || apierrors.IsNotFound(err) {
				a.log.WithField("record", r.Name).Info("cold namespace cachedir: retired an idle record")
			}
		}
	}
	inUse := map[string]bool{}
	for i := range pods {
		if id := pods[i].Annotations[webhook.FallbackCaptureAnnotation]; id != "" && pods[i].DeletionTimestamp == nil {
			inUse[id] = true
		}
	}
	remove := func(id string) {
		key, ordinal, _, ok := webhook.ParseNSColdCaptureID(id)
		if !ok {
			return
		}
		defer lockNSColdRank(key, ordinal)()
		// Retire under the writer's lock and forget the generation's
		// digest and served file list along with the directory.
		if _, retireErr := a.retireCachedirCapture(id, nil); retireErr != nil {
			a.log.WithError(retireErr).WithField("capture", id).Warn("cold namespace cachedir: cannot remove the capture")
			return
		}
		a.log.WithField("capture", id).Info("cold namespace cachedir: removed a capture")
	}
	ents, err := os.ReadDir(a.config.CheckpointDir)
	if err != nil {
		return
	}
	note, short := a.currentDiskNote(now)
	short = short && note.want > 0
	var mine []string
	for _, e := range ents {
		name := e.Name()
		info, err := e.Info()
		if err != nil || !e.IsDir() {
			continue
		}
		old := now.Sub(info.ModTime()) > checkpointRetireAge
		switch {
		case strings.HasPrefix(name, nsColdTmpPrefix):
			if old {
				_ = os.RemoveAll(filepath.Join(a.config.CheckpointDir, name))
			}
		case strings.HasPrefix(name, webhook.NSColdCapturePrefix):
			switch {
			case inUse[name]:
			case !named[name] && old:
				remove(name)
			case short && !own[name]:
				remove(name) // a fetched copy: the source keeps its own
			case short:
				mine = append(mine, name)
			}
		}
	}
	for _, id := range mine {
		key, ordinal, gen, _ := webhook.ParseNSColdCaptureID(id)
		released, err := a.releaseNSColdRank(ctx, key, ordinal, gen)
		if err != nil {
			a.log.WithError(err).WithField("capture", id).Warn("cold namespace cachedir: cannot release the rank; keeping its capture")
			continue
		}
		if released {
			metrics.CountNSColdRankRelease("disk")
		}
		remove(id)
	}
	// Markers whose capture is gone.
	if ready, err := os.ReadDir(filepath.Join(a.config.CheckpointDir, webhook.FallbackReadySubdir)); err == nil {
		for _, e := range ready {
			id := e.Name()
			if !strings.HasPrefix(id, webhook.NSColdCapturePrefix) || inUse[id] {
				continue
			}
			key, ordinal, _, ok := webhook.ParseNSColdCaptureID(id)
			if !ok {
				continue
			}
			unlock := lockNSColdRank(key, ordinal)
			if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, id)); errors.Is(err, fs.ErrNotExist) {
				_ = os.RemoveAll(a.cachedirReadyDir(id))
			}
			unlock()
		}
	}
}
