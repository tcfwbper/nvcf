// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Hostile class tests of the #4140 redesign
// (~/nvsnap-state/design/4140-cachedir-redesign-2026-12-11.md). One per
// failure class, each written to fail on 2d436a21e:
//
//   K1 TestNSColdNeverWidensRead, TestNSColdTargetNeverGainsRead
//   K3 TestNSColdNameIsOneContent
//   K4 TestNSColdRankFollowsItsFiles
//   K5 TestNSColdNeverPublishesAChangingSource
//
// (K2 is TestNSColdAdmissionTouchesNothingOfTheWorkload in the webhook.)
// The assertions are the invariants; how a capture is seeded for a target
// identity (seedFor) is the plumbing the redesign changes.

import (
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"

	"context"
	"encoding/binary"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	"golang.org/x/sys/unix"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// principal is a reader: a uid and its groups.
type principal struct {
	name string
	uid  int
	gids []int
}

// POSIX ACL xattr tags (linux/posix_acl_xattr.h).
const (
	aclUserObj  = 0x01
	aclUser     = 0x02
	aclGroupObj = 0x04
	aclGroup    = 0x08
	aclMask     = 0x10
	aclOther    = 0x20
)

type aclEntry struct {
	tag, perm uint16
	id        uint32
}

// readACL returns p's access ACL, nil when it has none.
func readACL(t *testing.T, p string) []aclEntry {
	t.Helper()
	buf := make([]byte, 1024)
	n, err := unix.Lgetxattr(p, "system.posix_acl_access", buf)
	if errors.Is(err, unix.ENODATA) || errors.Is(err, unix.EOPNOTSUPP) {
		return nil
	}
	if err != nil {
		t.Fatalf("read the ACL of %s: %v", p, err)
	}
	var out []aclEntry
	for b := buf[4:n]; len(b) >= 8; b = b[8:] {
		out = append(out, aclEntry{binary.LittleEndian.Uint16(b), binary.LittleEndian.Uint16(b[2:]), binary.LittleEndian.Uint32(b[4:])})
	}
	return out
}

// setACL gives p an access ACL: its mode's owner, group and other entries,
// the named entries, and a mask of the group class.
func setACL(t *testing.T, p string, named ...aclEntry) {
	t.Helper()
	fi, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	m := uint16(fi.Mode().Perm())
	entries := []aclEntry{{tag: aclUserObj, perm: m >> 6 & 7, id: 0xffffffff}}
	mask := m >> 3 & 7
	for _, e := range named {
		if e.tag == aclUser {
			entries = append(entries, e)
			mask |= e.perm
		}
	}
	entries = append(entries, aclEntry{tag: aclGroupObj, perm: m >> 3 & 7, id: 0xffffffff})
	for _, e := range named {
		if e.tag == aclGroup {
			entries = append(entries, e)
			mask |= e.perm
		}
	}
	entries = append(entries, aclEntry{tag: aclMask, perm: mask, id: 0xffffffff}, aclEntry{tag: aclOther, perm: m & 7, id: 0xffffffff})
	b := []byte{2, 0, 0, 0}
	for _, e := range entries {
		b = binary.LittleEndian.AppendUint16(b, e.tag)
		b = binary.LittleEndian.AppendUint16(b, e.perm)
		b = binary.LittleEndian.AppendUint32(b, e.id)
	}
	if err := unix.Setxattr(p, "system.posix_acl_access", b, 0); err != nil {
		if errors.Is(err, unix.EOPNOTSUPP) {
			t.Skipf("no POSIX ACLs on %s; run with TMPDIR on ext4 or xfs", p)
		}
		t.Fatal(err)
	}
}

// may reports whether who has every bit of want (4 read, 1 search) on p,
// by the kernel's rule: owner, then named users, then the group class
// (owning group and named groups, masked), then other.
func may(t *testing.T, p string, who principal, want uint16) bool {
	t.Helper()
	var st syscall.Stat_t
	if err := syscall.Lstat(p, &st); err != nil {
		t.Fatal(err)
	}
	mode := uint16(st.Mode & 0o777)
	if who.uid == int(st.Uid) {
		return mode>>6&want == want
	}
	acl := readACL(t, p)
	inGroup := func(g uint32) bool { return slices.Contains(who.gids, int(g)) }
	if acl == nil {
		if inGroup(st.Gid) {
			return mode>>3&want == want
		}
		return mode&want == want
	}
	mask, other := uint16(7), uint16(0)
	for _, e := range acl {
		switch e.tag {
		case aclMask:
			mask = e.perm
		case aclOther:
			other = e.perm
		}
	}
	for _, e := range acl {
		if e.tag == aclUser && int(e.id) == who.uid {
			return e.perm&mask&want == want
		}
	}
	matched := false
	for _, e := range acl {
		if (e.tag == aclGroupObj && inGroup(st.Gid)) || (e.tag == aclGroup && inGroup(e.id)) {
			matched = true
			if e.perm&mask&want == want {
				return true
			}
		}
	}
	if matched {
		return false
	}
	return other&want == want
}

// canRead reports whether who can read root/rel: search on root and every
// directory on the way, read on rel.
func canRead(t *testing.T, root, rel string, who principal) bool {
	t.Helper()
	if _, err := os.Lstat(filepath.Join(root, rel)); err != nil {
		return false
	}
	dir := root
	if !may(t, dir, who, 1) {
		return false
	}
	parts := strings.Split(filepath.ToSlash(rel), "/")
	for _, part := range parts[:len(parts)-1] {
		dir = filepath.Join(dir, part)
		if !may(t, dir, who, 1) {
			return false
		}
	}
	return may(t, filepath.Join(root, rel), who, 4)
}

// seedFor captures pod's cachedir on a's node and seeds it into a fresh
// directory as the webhook seeds a pod whose engine runs as target, with
// the real helper; it returns the seeded directory.
//
// The seed is given the target's identity (--strict --uid --gid
// --groups); the copy's group is the target's last group.
func seedFor(t *testing.T, a *Agent, pod *corev1.Pod, target principal) string {
	t.Helper()
	ctx := context.Background()
	if again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, pod); err != nil || again {
		t.Fatalf("capture: %v again %v", err, again)
	}
	seed, ok := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0)
	if !ok || seed.Capture == "" {
		t.Fatalf("no capture to seed from: %+v %v", seed, ok)
	}
	_, _, gen, _ := webhook.ParseNSColdCaptureID(seed.Capture)
	dst := filepath.Join(t.TempDir(), "cachedir")
	// An emptyDir's root is open to every user of the pod.
	if err := os.Mkdir(dst, 0o777); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dst, 0o777); err != nil {
		t.Fatal(err)
	}
	groups := make([]string, len(target.gids))
	for i, g := range target.gids {
		groups[i] = strconv.Itoa(g)
	}
	marker := filepath.Join(a.cachedirReadyDir(seed.Capture), webhook.FallbackReadyFile)
	capture := filepath.Join(a.config.CheckpointDir, seed.Capture)
	out, err := exec.CommandContext(ctx, helperBin(t), "seed", "--from", filepath.Join(capture, webhook.FallbackCaptureTree), //nolint:gosec // runs the helper under test
		"--to", dst, "--label", "test", "--index", ".nvsnap-seeded", "--marker", marker, "--deadline", "5",
		"--links", filepath.Join(capture, webhook.FallbackManifestFile), "--strict", "--gen", gen,
		"--uid", strconv.Itoa(target.uid), "--gid", strconv.Itoa(target.gids[len(target.gids)-1]), "--groups", strings.Join(groups, ",")).CombinedOutput()
	if err != nil {
		t.Fatalf("seed: %v\n%s", err, out)
	}
	t.Logf("seed: %s", out)
	return dst
}

// self is the test's own identity, the source engine's.
func self() principal {
	gids, _ := os.Getgroups()
	return principal{"source engine", os.Getuid(), append(gids, os.Getgid())}
}

// accessTree is a cold namespace pod's compile cache with files of every
// readability: plain, private to the engine, behind a private directory,
// and with ACLs that deny a named user and a named group what the mode
// bits alone would give them. It returns the pod and its cachedir.
func accessTree(t *testing.T, pods, uid string, denyUser, denyGroup int) (*corev1.Pod, string) {
	t.Helper()
	pod, vol := stampedPod(t, pods, uid, webhook.FallbackNSCold, map[string]string{
		"cache/torchinductor/plain.bin":         "plain",
		"cache/torchinductor/private.bin":       "private",
		"cache/torchinductor/acl-user.bin":      "acl-user",
		"cache/torchinductor/acl-group.bin":     "acl-group",
		"cache/torchinductor/hidden/inner.bin":  "inner",
		"cache/.triton/cache/kernel/k.cubin":    "cubin",
		"cache/.triton/cache/kernel/group.json": "{}",
	})
	ti := filepath.Join(vol, "cache", "torchinductor")
	for rel, mode := range map[string]os.FileMode{"private.bin": 0o600, "hidden": 0o700} {
		if err := os.Chmod(filepath.Join(ti, rel), mode); err != nil {
			t.Fatal(err)
		}
	}
	setACL(t, filepath.Join(ti, "acl-user.bin"), aclEntry{tag: aclUser, perm: 0, id: uint32(denyUser)})    //nolint:gosec // test ids
	setACL(t, filepath.Join(ti, "acl-group.bin"), aclEntry{tag: aclGroup, perm: 0, id: uint32(denyGroup)}) //nolint:gosec // test ids
	return pod, vol
}

// K1 (12th pass P2, ACL): nobody can read a seeded file they could not
// read in the source pod, whatever the ACLs, private modes or private
// directories there; and what the engine itself could read arrives
// (coverage for a target with the source's identity).
func TestNSColdNeverWidensRead(t *testing.T) {
	const deniedUser, deniedGroup = 4242, 4343
	a, _ := fallbackAgent(t)
	pods := fastCapture(t, 1<<20)
	pod, vol := accessTree(t, pods, "uid-k1", deniedUser, deniedGroup)
	src := self()
	dst := seedFor(t, a, pod, src)

	readers := []principal{
		src,
		{"named user the ACL denies", deniedUser, []int{deniedUser}},
		{"member of the group the ACL denies", 5151, []int{deniedGroup}},
		{"nobody", 65534, []int{65534}},
	}
	var seeded []string
	_ = filepath.WalkDir(dst, func(p string, d os.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			rel, _ := filepath.Rel(dst, p)
			if rel != ".nvsnap-seeded" {
				seeded = append(seeded, rel)
			}
		}
		return nil
	})
	if len(seeded) == 0 {
		t.Fatal("nothing was seeded")
	}
	for _, rel := range seeded {
		for _, who := range readers {
			if canRead(t, dst, rel, who) && !canRead(t, vol, rel, who) {
				t.Errorf("%s can read the seeded %s, which it could not read in the source pod", who.name, rel)
			}
		}
	}
	for _, rel := range []string{"cache/torchinductor/plain.bin", "cache/torchinductor/private.bin", "cache/torchinductor/hidden/inner.bin",
		"cache/.triton/cache/kernel/k.cubin"} {
		if !canRead(t, dst, rel, src) {
			t.Errorf("%s, which the engine could read, did not reach the seeded engine", rel)
		}
	}
}

// K1, target identity: a pod whose engine runs as another uid (its
// runAsUser) is never given read of a file that uid could not read in
// the source pod. A skipped file only compiles cold.
func TestNSColdTargetNeverGainsRead(t *testing.T) {
	const targetUID = 4242
	a, _ := fallbackAgent(t)
	pods := fastCapture(t, 1<<20)
	pod, vol := accessTree(t, pods, "uid-k1t", targetUID, 4343)
	target := principal{"target engine (runAsUser 4242)", targetUID, []int{targetUID}}
	dst := seedFor(t, a, pod, target)
	_ = filepath.WalkDir(vol, func(p string, d os.DirEntry, err error) error {
		if err != nil || !d.Type().IsRegular() {
			return nil
		}
		rel, _ := filepath.Rel(vol, p)
		if !canRead(t, vol, rel, target) && canRead(t, dst, rel, target) {
			t.Errorf("the target engine can read the seeded %s, which it could not read in the source pod", rel)
		}
		return nil
	})
}

// manifestBytes is capture id's manifest on a's node.
func manifestBytes(t *testing.T, a *Agent, id string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(a.config.CheckpointDir, id, webhook.FallbackManifestFile))
	if err != nil {
		t.Fatalf("manifest of %s: %v", id, err)
	}
	return string(b)
}

// K3: a capture name is one content forever, and a v1 pod never shares a
// name with a cold namespace capture.
func TestNSColdNameIsOneContent(t *testing.T) {
	// The PR's stated limit: a v1 pod of a rank whose cold namespace
	// capture completed is offered that capture (compile caches only).
	t.Run("v1 and cold namespace captures never share a name", func(t *testing.T) {
		a, _ := fallbackAgent(t)
		c := &criuAutoRestorer{a: a}
		ctx := context.Background()
		pods := fastCapture(t, 1<<20)
		pod, _ := stampedPod(t, pods, "uid-k3a", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/a.py": "cold"})
		if again, err := c.captureFallbackRank(ctx, pod); err != nil || again {
			t.Fatalf("capture: %v again %v", err, again)
		}
		cold, _ := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0)
		if cold.Capture == "" {
			t.Fatal("no cold namespace capture")
		}
		// The configuration then gets a v1 reason.
		c.recordRefusal(ctx, fnKey(t, a), fnScope(t, a), 0, []string{"cache://cfg"}, 1, ready(enginePod(0)), "fn-uid", report.Msg("preflight: engine-0: MPTCP"), logrus.NewEntry(logrus.New()))
		fb, ok := a.criuFallbackFor(ctx, "fn", "cache://cfg", 0, "")
		if !ok || fb.Reason == "" {
			t.Fatalf("no v1 fallback: %+v %v", fb, ok)
		}
		if fb.Capture != "" && fb.Capture == cold.Capture {
			t.Errorf("a v1 pod is offered the cold namespace capture %s", fb.Capture)
		}
	})
	// A rank captured again (its record retired, a new pod captures)
	// publishes under a new name: a name already offered never changes
	// content under a seed, a fetch or a delete.
	t.Run("a recapture never reuses a name", func(t *testing.T) {
		a, _ := fallbackAgent(t)
		c := &criuAutoRestorer{a: a}
		ctx := context.Background()
		pods := fastCapture(t, 1<<20)
		p1, _ := stampedPod(t, pods, "uid-k3b1", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/k.py": "generation-1"})
		if again, err := c.captureFallbackRank(ctx, p1); err != nil || again {
			t.Fatalf("capture 1: %v again %v", err, again)
		}
		s1, _ := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0)
		if s1.Capture == "" {
			t.Fatal("no first capture")
		}
		m1 := manifestBytes(t, a, s1.Capture)
		// The record retires (7 days): every cachedir record goes.
		cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
		list, err := cms.List(ctx, metav1.ListOptions{})
		if err != nil {
			t.Fatal(err)
		}
		for _, r := range list.Items {
			if strings.HasPrefix(r.Name, "nvsnap-") && !strings.HasPrefix(r.Name, criuGroupConfigMapPrefix) {
				if err := cms.Delete(ctx, r.Name, metav1.DeleteOptions{}); err != nil {
					t.Fatal(err)
				}
			}
		}
		p2, _ := stampedPod(t, pods, "uid-k3b2", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/k.py": "generation-2"})
		if again, err := c.captureFallbackRank(ctx, p2); err != nil || again {
			t.Fatalf("capture 2: %v again %v", err, again)
		}
		s2, _ := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0)
		if s2.Capture == "" {
			t.Fatal("no second capture")
		}
		if m2 := manifestBytes(t, a, s2.Capture); s1.Capture == s2.Capture && m1 != m2 {
			t.Errorf("the name %s held two contents:\n%s\n%s", s1.Capture, m1, m2)
		}
	})
}

// K4 (10th pass P2, 12th pass P2): the record offers a rank's capture only
// while its capturing node holds it. One reaper pass after the files are
// lost (a crash, a disk, an out-of-band delete) or the node is gone, the
// rank is no longer offered and the next pod captures it again.
func TestNSColdRankFollowsItsFiles(t *testing.T) {
	ctx := context.Background()
	offered := func(t *testing.T, a *Agent) string {
		t.Helper()
		s, ok := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0)
		if !ok {
			t.Fatal("scope unreadable")
		}
		return s.Capture
	}
	recaptures := func(t *testing.T, a *Agent, pods string) {
		t.Helper()
		p, _ := stampedPod(t, pods, "uid-k4-next", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/k.py": "next"})
		if _, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, p); err != nil {
			t.Fatalf("recapture: %v", err)
		}
		id := offered(t, a)
		if id == "" {
			t.Fatal("the next pod could not capture the rank again")
		}
		if _, err := os.Stat(filepath.Join(a.config.CheckpointDir, id)); err != nil {
			t.Errorf("the rank offers %s, which its node does not hold: %v", id, err)
		}
	}
	t.Run("files lost on the capturing node", func(t *testing.T) {
		a, _ := fallbackAgent(t)
		pods := fastCapture(t, 1<<20)
		p, _ := stampedPod(t, pods, "uid-k4", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/k.py": "k"})
		if again, err := (&criuAutoRestorer{a: a}).captureFallbackRank(ctx, p); err != nil || again {
			t.Fatalf("capture: %v again %v", err, again)
		}
		id := offered(t, a)
		if id == "" {
			t.Fatal("nothing captured")
		}
		if err := os.RemoveAll(filepath.Join(a.config.CheckpointDir, id)); err != nil {
			t.Fatal(err)
		}
		a.reapCheckpoints(ctx, nil, time.Now())
		if id := offered(t, a); id != "" {
			t.Fatalf("one reaper pass after its files were lost, the rank still offers %s", id)
		}
		recaptures(t, a, pods)
	})
	t.Run("capturing node gone", func(t *testing.T) {
		a, cs := fallbackAgent(t)
		if _, err := cs.CoreV1().Nodes().Create(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: a.config.NodeName}}, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		gone := bundleAgent(t)
		gone.kubeClient, gone.config.NodeName, gone.log = cs, "n-gone", a.log
		pods := fastCapture(t, 1<<20)
		p, _ := stampedPod(t, pods, "uid-k4g", webhook.FallbackNSCold, map[string]string{"cache/torchinductor/k.py": "k"})
		if again, err := (&criuAutoRestorer{a: gone}).captureFallbackRank(ctx, p); err != nil || again {
			t.Fatalf("capture on the node that goes: %v again %v", err, again)
		}
		if offered(t, a) == "" {
			t.Fatal("nothing captured")
		}
		// n-gone has no Node object: it left the cluster with its files.
		a.reapCheckpoints(ctx, nil, time.Now())
		if id := offered(t, a); id != "" {
			t.Fatalf("one reaper pass after its node left, the rank still offers %s", id)
		}
		recaptures(t, a, pods)
	})
}

// K5 (12th pass P1): a source that changes while it is copied is never
// published; the rank stays open and the next capture of an unchanged
// tree publishes.
func TestNSColdNeverPublishesAChangingSource(t *testing.T) {
	tree := map[string]string{
		"cache/torchinductor/a/index":  "A-index",
		"cache/torchinductor/a/kernel": "A-kernel",
		"cache/torchinductor/b/index":  "B-index",
		"cache/torchinductor/b/kernel": "B-kernel",
	}
	for name, change := range map[string]func(t *testing.T, vol string){
		// renameat2(RENAME_EXCHANGE) of two directories: A's index, B's kernel.
		"directory exchange": func(t *testing.T, vol string) {
			ti := filepath.Join(vol, "cache", "torchinductor")
			if err := unix.Renameat2(unix.AT_FDCWD, filepath.Join(ti, "a"), unix.AT_FDCWD, filepath.Join(ti, "b"), unix.RENAME_EXCHANGE); err != nil {
				t.Error(err)
			}
		},
		// Same sizes, new content, both files of a pair.
		"in-place rewrite": func(t *testing.T, vol string) {
			for rel, body := range map[string]string{"cache/torchinductor/a/index": "C-index", "cache/torchinductor/a/kernel": "C-kernel"} {
				if err := os.WriteFile(filepath.Join(vol, rel), []byte(body), 0o644); err != nil {
					t.Error(err)
				}
			}
		},
		// Metadata of a file already copied.
		"chmod": func(t *testing.T, vol string) {
			if err := os.Chmod(filepath.Join(vol, "cache/torchinductor/a/index"), 0o600); err != nil {
				t.Error(err)
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			a, _ := fallbackAgent(t)
			c := &criuAutoRestorer{a: a}
			ctx := context.Background()
			pods := fastCapture(t, 1<<20)
			pod, vol := stampedPod(t, pods, "uid-k5", webhook.FallbackNSCold, tree)
			hook := cachedirBeforeCopy
			t.Cleanup(func() { cachedirBeforeCopy = hook })
			changed := false
			cachedirBeforeCopy = func(rel string) {
				// After a/index is copied, before a/kernel is.
				if rel == "cache/torchinductor/a/kernel" && !changed {
					changed = true
					change(t, vol)
				}
			}
			if _, err := c.captureFallbackRank(ctx, pod); err != nil {
				t.Logf("capture: %v", err)
			}
			if !changed {
				t.Fatal("the hook never ran: the capture did not copy a/kernel")
			}
			if s, _ := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0); s.Capture != "" {
				t.Fatalf("a source that changed during the copy was published as %s", s.Capture)
			}
			// The fallback still works: the next capture of the (now still)
			// tree publishes.
			cachedirBeforeCopy = hook
			if _, err := c.captureFallbackRank(ctx, pod); err != nil {
				t.Fatalf("capture again: %v", err)
			}
			if s, _ := a.cachedirSeedFor(ctx, "fn", "cache://cfg", 0); s.Capture == "" {
				t.Error("the rank was left closed: the next capture of an unchanged tree published nothing")
			}
		})
	}
}
