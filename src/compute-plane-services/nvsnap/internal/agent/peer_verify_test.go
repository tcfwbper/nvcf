// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
)

func peerDaemonSet(ns string) *appsv1.DaemonSet {
	return &appsv1.DaemonSet{ObjectMeta: metav1.ObjectMeta{Name: "nvsnap-agent", Namespace: ns, UID: "owner"}}
}

func readyPeer(ds *appsv1.DaemonSet, node, ip string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "agent-" + node, Namespace: ds.Namespace,
			Labels:          map[string]string{"app": "nvsnap-agent"},
			OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(ds, appsv1.SchemeGroupVersion.WithKind("DaemonSet"))}},
		Spec: corev1.PodSpec{NodeName: node},
		Status: corev1.PodStatus{Phase: corev1.PodRunning, PodIP: ip,
			Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}},
	}
}

// The agent sends its token to every peer it fetches from, so a catalog
// peer is used only while its URL is still the agent on its node.
func TestFetchCheckpointSourcesDropsPeersThatAreNotTheNodesAgent(t *testing.T) {
	catalogURL, _ := fakeCatalog(t, []map[string]string{
		{"node_name": "node-A", "agent_url": "http://10.0.0.1:8081"},    // node address
		{"node_name": "node-B", "agent_url": "http://10.1.0.7:8081"},    // agent pod on node-B
		{"node_name": "node-A", "agent_url": "http://203.0.113.9:8081"}, // elsewhere
		{"node_name": "node-A", "agent_url": "http://10.0.0.1:9999"},    // another port
		{"node_name": "node-B", "agent_url": "http://10.0.0.1:8081"},    // node-A's address
		{"node_name": "node-Z", "agent_url": "http://10.0.0.1:8081"},    // no such node
	})
	a, _ := receiverAgent(t, catalogURL)
	a.peerURLCheck = nil
	a.config.AdvertiseIP = "10.0.0.3"
	ds := peerDaemonSet(a.agentNamespace())
	a.kubeClient = fake.NewSimpleClientset(ds, readyPeer(ds, "node-A", "10.0.0.1"), readyPeer(ds, "node-B", "10.1.0.7"),
		&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-A"},
			Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: "10.0.0.1"}}}},
		&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-B"},
			Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: "10.0.0.2"}}}},
	)

	got, err := a.fetchCheckpointSources(t.Context(), "ckpt")
	if err != nil {
		t.Fatal(err)
	}
	want := []peerInfo{{"node-A", "http://10.0.0.1:8081"}, {"node-B", "http://10.1.0.7:8081"}}
	if len(got.Peers) != len(want) || got.Peers[0] != want[0] || got.Peers[1] != want[1] {
		t.Fatalf("peers = %+v, want %+v", got.Peers, want)
	}
}

// The agent's shared client exists only when rootfs capture is on, but
// any agent with a catalog fetches from peers. Without rootfs capture the
// peer check builds its own client rather than dropping every peer.
func TestFetchCheckpointSourcesVerifiesPeersWithoutRootfsCapture(t *testing.T) {
	catalogURL, _ := fakeCatalog(t, []map[string]string{
		{"node_name": "node-A", "agent_url": "http://10.0.0.1:8081"},    // node address
		{"node_name": "node-A", "agent_url": "http://203.0.113.9:8081"}, // elsewhere
	})
	kube := fake.NewSimpleClientset(
		&corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-A"},
			Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: "10.0.0.1"}}}},
	)
	prev := buildKubeClient
	buildKubeClient = func() (kubernetes.Interface, error) { return kube, nil }
	defer func() { buildKubeClient = prev }()
	a, _ := receiverAgent(t, catalogURL)
	a.peerURLCheck = nil
	a.kubeClient = nil // --rootfs-capture off: startRootfsCapture built none

	got, err := a.fetchCheckpointSources(t.Context(), "ckpt")
	if err != nil {
		t.Fatal(err)
	}
	want := peerInfo{"node-A", "http://10.0.0.1:8081"}
	if len(got.Peers) != 1 || got.Peers[0] != want {
		t.Fatalf("peers = %+v, want [%+v]", got.Peers, want)
	}
}

// With no client at all the check still fails closed (invariant 5).
func TestFetchCheckpointSourcesDropsPeersWithoutAnyClient(t *testing.T) {
	catalogURL, _ := fakeCatalog(t, []map[string]string{
		{"node_name": "node-A", "agent_url": "http://10.0.0.1:8081"},
	})
	prev := buildKubeClient
	buildKubeClient = func() (kubernetes.Interface, error) { return nil, errors.New("not in a cluster") }
	defer func() { buildKubeClient = prev }()
	a, _ := receiverAgent(t, catalogURL)
	a.peerURLCheck = nil

	got, err := a.fetchCheckpointSources(t.Context(), "ckpt")
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Peers) != 0 {
		t.Fatalf("peers = %+v, want none", got.Peers)
	}
}

func TestPeerRouteUsesOwnedReadyPod(t *testing.T) {
	for _, tc := range []struct{ ip, want string }{
		{"192.0.2.37", "http://192.0.2.37:9090"},
		{"2001:db8::7", "http://[2001:db8::7]:9090"},
	} {
		a := &Agent{config: Config{ListenAddr: ":9090", NodeIP: "10.0.1.1", AdvertiseIP: "192.0.2.8"}}
		ns := a.agentNamespace()
		ds := peerDaemonSet(ns)
		p := readyPeer(ds, "remote", tc.ip)
		a.kubeClient = fake.NewSimpleClientset(ds, p, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "remote"}, Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: "10.0.1.2"}}}})
		if got, err := a.peerAgentURL(t.Context(), "remote"); err != nil || got != tc.want {
			t.Errorf("got %q %v want %q", got, err, tc.want)
		}
		if why := a.peerURLMismatch(t.Context(), "remote", "http://10.0.1.2:9090"); why == "" {
			t.Error("accepted node address")
		}
		a.config.AdvertiseIP = tc.ip
		if got := a.selfAgentURL(); got != tc.want {
			t.Errorf("advertises %q want %q", got, tc.want)
		}
		if err := a.kubeClient.CoreV1().Pods(ns).Delete(t.Context(), p.Name, metav1.DeleteOptions{}); err != nil {
			t.Fatal(err)
		}
		if got, err := a.peerAgentURL(t.Context(), "remote"); err == nil {
			t.Errorf("routed to %q with no agent", got)
		}
	}
}

func TestAuthenticatedCaptureAndOverlayNeverFollowRedirects(t *testing.T) {
	const token = "synthetic"
	hash := strings.Repeat("a", 64)
	log := logrus.New()
	SetOutboundToken(token)
	t.Cleanup(func() { SetOutboundToken("") })
	var leaked atomic.Int32
	decoy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { leaked.Add(1) }))
	defer decoy.Close()
	for _, redirect := range []string{"", "manifest", "file", "overlay"} {
		t.Run("redirect-"+redirect, func(t *testing.T) {
			cm := peerCaptureCM(t, (&Agent{}).agentNamespace(), hash)
			raw := cm.Data[checkpointstore.CMDataKey]
			h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				action := filepath.Base(r.URL.Path)
				if action == redirect {
					http.Redirect(w, r, decoy.URL, http.StatusTemporaryRedirect)
					return
				}
				switch action {
				case "manifest":
					_, _ = fmt.Fprintf(w, `{"files":[{"path":"manifest.json","size":%d},{"path":"tree/model","size":4}]}`, len(raw))
				case "file":
					if r.URL.Query().Get("path") == "manifest.json" {
						_, _ = io.WriteString(w, raw)
						return
					}
					_, _ = io.WriteString(w, "data")
				case "overlay":
					_, _ = io.WriteString(w, `{"mountpoint":"/merged"}`)
				default:
					http.NotFound(w, r)
				}
			})
			srv := httptest.NewServer(tokenGuard(AuthRequired, token, log, nil)(h))
			defer srv.Close()
			ip, port, err := net.SplitHostPort(srv.Listener.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			a := &Agent{log: log, config: Config{NodeName: "source", ListenAddr: ":" + port, AuthToken: token, AuthMode: AuthRequired}}
			ns := a.agentNamespace()
			a.config.RootfsCapture.CMNamespace = ns
			a.config.RootfsCapture.CacheDir = t.TempDir()
			ds := peerDaemonSet(ns)
			a.kubeClient = fake.NewSimpleClientset(ds, readyPeer(ds, "remote", ip), &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "remote"}, Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: ip}}}},
				cm, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "source"}})
			err = a.EnsureCaptureLocal(t.Context(), hash)
			if redirect == "manifest" || redirect == "file" {
				if err == nil {
					t.Error("capture succeeded after redirect")
				}
			} else if err != nil {
				t.Error(err)
			} else if b, e := os.ReadFile(filepath.Join(a.config.RootfsCapture.CacheDir, hash, "tree", "model")); e != nil || string(b) != "data" {
				t.Errorf("capture contents %q %v", b, e)
			}
			mount, err := a.prepareOverlayViaPeer("remote", "ns_test", hash, checkpointstore.VolumeMeta{Name: "data", MountPath: "/mnt"})
			if redirect == "overlay" {
				if err == nil {
					t.Error("overlay succeeded after redirect")
				}
			} else if err != nil || mount != "/merged" {
				t.Errorf("overlay %q %v", mount, err)
			}
			if leaked.Load() != 0 {
				t.Fatal("followed peer redirect")
			}
		})
	}
}

func TestRetireCaptureRequiresInactiveMatchingGeneration(t *testing.T) {
	const ns = "nvsnap-system"
	hash := strings.Repeat("a", 64)
	root := t.TempDir()
	a := &Agent{config: Config{NodeName: "worker", RootfsCapture: RootfsCaptureConfig{CacheDir: root, CMNamespace: ns}}, log: quietLog()}
	k := fake.NewSimpleClientset()
	a.kubeClient = k
	b, err := buildAgentBackend(a.config.RootfsCapture, k, a)
	if err != nil {
		t.Fatal(err)
	}
	m, err := b.Put(t.Context(), hash, nil, checkpointstore.Manifest{CaptureMethod: "rootfs", CapturedOnNodes: []string{"worker"}})
	if err != nil {
		t.Fatal(err)
	}
	router := a.newRouter()
	t.Cleanup(func() { SetOutboundToken("") })
	retire := func(uid string, want int) {
		t.Helper()
		r := httptest.NewRequestWithContext(t.Context(), "DELETE", "/v1/captures/"+hash, http.NoBody)
		r.Header.Set("X-Nvsnap-Manifest-UID", uid)
		r.Header.Set("X-Nvsnap-Manifest-Version", "7")
		w := httptest.NewRecorder()
		router.ServeHTTP(w, r)
		if w.Code != want {
			t.Fatalf("retire status %d, want %d", w.Code, want)
		}
	}
	cms := k.CoreV1().ConfigMaps(ns)
	cm, err := cms.Get(t.Context(), checkpointstore.CMNameFor(hash), metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	cm.UID = "capture"
	cm.ResourceVersion = "7"
	if _, err = cms.Update(t.Context(), cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	retire("capture", 409)
	cm.Annotations["nvsnap.io/retiring"] = "true"
	if _, err = cms.Update(t.Context(), cm, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	retire("stale", 409)
	pods := k.CoreV1().Pods("tenant")
	p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "holder", Annotations: map[string]string{"nvsnap.io/restore-from": hash}}, Spec: corev1.PodSpec{NodeName: "worker"}}
	if _, err = pods.Create(t.Context(), p, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	retire("capture", 409)
	if err = pods.Delete(t.Context(), p.Name, metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, err = os.Stat(filepath.Join(root, hash, "tree")); err != nil {
		t.Fatal(err)
	}
	retire("capture", 204)
	retire("capture", 204)
	if _, err = os.Stat(filepath.Join(root, hash)); !os.IsNotExist(err) {
		t.Fatal("surviving capture")
	}
	m.CapturedAt = m.CapturedAt.Add(time.Hour)
	data, _ := json.Marshal(m)
	if err = os.Mkdir(filepath.Join(root, hash), 0o700); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(root, hash, "manifest.json"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	retire("capture", 409)
}

func TestCacheRankCallsVerifyAgentOwnership(t *testing.T) {
	const token = "synthetic"
	a := &Agent{config: Config{NodeName: "local", ListenAddr: ":9191", AuthToken: token, AuthMode: AuthRequired}}
	ns := a.agentNamespace()
	ds := peerDaemonSet(ns)
	p := readyPeer(ds, "remote", "2001:db8::7")
	p.Labels["app.kubernetes.io/name"] = "nvsnap-agent"
	p.OwnerReferences[0].UID = "retired"
	a.kubeClient = fake.NewSimpleClientset(ds, p)
	c := &ModelVolumeController{peerURL: a.peerAgentURL, Kube: a.kubeClient, Cache: &modelvolume.Provisioner{Cfg: modelvolume.Config{Namespace: ns}}}
	r := rankSource{ordinal: 1, pod: &corev1.Pod{Spec: corev1.PodSpec{NodeName: "remote"}}}
	client := peerHTTPClient
	rt := &recordingRT{}
	peerHTTPClient = &http.Client{Transport: &authTransport{base: rt}}
	SetOutboundToken(token)
	t.Cleanup(func() { peerHTTPClient = client; SetOutboundToken("") })
	for _, ready := range []bool{false, true} {
		if ready {
			p.OwnerReferences[0].UID = ds.UID
			if _, err := a.kubeClient.CoreV1().Pods(ns).Update(t.Context(), p, metav1.UpdateOptions{}); err != nil {
				t.Fatal(err)
			}
		}
		for _, stat := range []bool{true, false} {
			rt.got = nil
			if stat {
				_, _ = c.rankSizeHTTP(t.Context(), "uri", r)
			} else {
				_ = c.fetchRankHTTP(t.Context(), "uri", r, t.TempDir())
			}
			if !ready {
				if rt.got != nil {
					t.Error("request sent to an unowned agent")
				}
				continue
			}
			if rt.got == nil || rt.got.URL.Host != "[2001:db8::7]:9191" || rt.got.Header.Get(authHeader) != "Bearer "+token || (rt.got.URL.Query().Get("stat") == "1") != stat {
				t.Errorf("missing credential or wrong rank endpoint (stat=%t)", stat)
			}
		}
	}
}

func peerCaptureCM(t *testing.T, ns, hash string) *corev1.ConfigMap {
	t.Helper()
	m := checkpointstore.Manifest{Hash: hash, CaptureMethod: "rootfs", CapturedAt: time.Unix(11, 0).UTC(), CapturedOnNodes: []string{"remote"}}
	raw, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: checkpointstore.CMNameFor(hash), Namespace: ns, UID: "capture-a", ResourceVersion: "5",
			Annotations: map[string]string{checkpointstore.CMAnnotationHash: hash}},
		Data: map[string]string{checkpointstore.CMDataKey: string(raw)},
	}
}

func TestEnsureCaptureLocalGeneration(t *testing.T) {
	const ns = "nvsnap-system"
	hash := strings.Repeat("a", 64)
	for _, tc := range []string{"hit-gone", "hit-retiring", "hit-stale", "hit-valid", "pull-stale", "pull-valid", "pull-replaced", "pull-retiring", "pull-unknown-node"} {
		t.Run(tc, func(t *testing.T) {
			ctx := t.Context()
			cm := peerCaptureCM(t, ns, hash)
			if tc == "hit-retiring" {
				cm.Annotations[checkpointstore.CMRetiring] = "true"
			}
			node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "receiver"}}
			if tc == "pull-unknown-node" {
				node.Name = "another"
			}
			k := fake.NewSimpleClientset(cm, node)
			cms := k.CoreV1().ConfigMaps(ns)
			raw := cm.Data[checkpointstore.CMDataKey]
			if strings.HasSuffix(tc, "-stale") {
				raw = strings.Replace(raw, "00:00:11", "00:00:12", 1)
			}
			root := t.TempDir()
			localDir := filepath.Join(root, hash)
			a := &Agent{log: quietLog(), kubeClient: k, config: Config{NodeName: "receiver", RootfsCapture: RootfsCaptureConfig{CacheDir: root, CMNamespace: ns}}}
			if strings.HasPrefix(tc, "hit") {
				mustWrite(t, filepath.Join(localDir, "manifest.json"), raw)
				mustWrite(t, filepath.Join(localDir, "tree", "model"), "data")
				if tc == "hit-gone" {
					if err := cms.Delete(ctx, cm.Name, metav1.DeleteOptions{}); err != nil {
						t.Fatal(err)
					}
				}
			} else {
				s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if strings.HasSuffix(r.URL.Path, "/manifest") {
						_, _ = fmt.Fprintf(w, `{"files":[{"path":"manifest.json","size":%d},{"path":"tree/model","size":4}]}`, len(raw))
						return
					}
					if r.URL.Query().Get("path") == "manifest.json" {
						_, _ = io.WriteString(w, raw)
						return
					}
					if tc == "pull-replaced" || tc == "pull-retiring" {
						other := cm.DeepCopy()
						if tc == "pull-replaced" {
							other.UID = "capture-b"
						} else {
							other.Annotations[checkpointstore.CMRetiring] = "true"
						}
						if _, err := cms.Update(ctx, other, metav1.UpdateOptions{}); err != nil {
							t.Error(err)
						}
					}
					_, _ = io.WriteString(w, "data")
				}))
				defer s.Close()
				ip, port, err := net.SplitHostPort(s.Listener.Addr().String())
				if err != nil {
					t.Fatal(err)
				}
				a.config.ListenAddr = ":" + port
				if _, err = k.CoreV1().Nodes().Create(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "remote"}, Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: ip}}}}, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
			}
			err := a.EnsureCaptureLocal(ctx, hash)
			if !strings.HasSuffix(tc, "-valid") {
				if err == nil {
					t.Fatal("unverified capture accepted")
				}
				if strings.HasPrefix(tc, "pull") {
					if _, e := os.Stat(localDir); !os.IsNotExist(e) {
						t.Fatalf("published rejected generation: %v", e)
					}
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if err = a.EnsureCaptureLocal(ctx, hash); err != nil {
				t.Fatal(err)
			}
			registered, err := cms.Get(ctx, cm.Name, metav1.GetOptions{})
			if err != nil || registered.Annotations[checkpointstore.CMPeerNodes] != "receiver" || registered.Data[checkpointstore.CMDataKey] != raw {
				t.Fatalf("peer holder not recorded independently of placement: %v %v", registered, err)
			}
		})
	}
}

// A competing holder update may win while this node is registering its
// copy. Retry without losing that node or changing admission placement.
func TestPeerHolderConflictAndRetirement(t *testing.T) {
	const ns = "system"
	hash := strings.Repeat("c", 64)
	ctx := t.Context()
	cm := peerCaptureCM(t, ns, hash)
	k := fake.NewSimpleClientset(cm, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "receiver"}})
	conflict := true
	k.PrependReactor("update", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
		if !conflict {
			return false, nil, nil
		}
		conflict = false
		prior := cm.DeepCopy()
		prior.ResourceVersion = "6"
		prior.Annotations[checkpointstore.CMPeerNodes] = "other"
		if err := k.Tracker().Update(action.GetResource(), prior, ns); err != nil {
			return true, nil, err
		}
		return true, nil, apierrors.NewConflict(action.GetResource().GroupResource(), cm.Name, errors.New("concurrent registration"))
	})
	root := t.TempDir()
	a := &Agent{log: quietLog(), kubeClient: k, config: Config{NodeName: "receiver", RootfsCapture: RootfsCaptureConfig{CacheDir: root, CMNamespace: ns}}}
	local, err := checkpointstore.NewLocal(root)
	if err != nil {
		t.Fatal(err)
	}
	a.localCaptures = local
	dir := filepath.Join(root, hash)
	mustWrite(t, filepath.Join(dir, "tree", "data"), "x")
	raw := cm.Data[checkpointstore.CMDataKey]
	mustWrite(t, filepath.Join(dir, "manifest.json"), raw)
	if err = a.EnsureCaptureLocal(ctx, hash); err != nil {
		t.Fatal(err)
	}
	cms := k.CoreV1().ConfigMaps(ns)
	got, err := cms.Get(ctx, cm.Name, metav1.GetOptions{})
	if err != nil || got.Annotations[checkpointstore.CMPeerNodes] != "other,receiver" || got.Data[checkpointstore.CMDataKey] != raw {
		t.Fatalf("peer registration lost on conflict: %v %v", got, err)
	}
	got.Annotations[checkpointstore.CMRetiring] = "true"
	if got, err = cms.Update(ctx, got, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	r := httptest.NewRequestWithContext(ctx, http.MethodDelete, "/v1/captures/"+hash, http.NoBody)
	r.Header.Set("X-Nvsnap-Manifest-UID", string(got.UID))
	r.Header.Set("X-Nvsnap-Manifest-Version", got.ResourceVersion)
	w := httptest.NewRecorder()
	a.newRouter().ServeHTTP(w, r)
	t.Cleanup(func() { SetOutboundToken("") })
	if _, err = os.Stat(dir); w.Code != http.StatusNoContent || !os.IsNotExist(err) {
		t.Fatalf("peer copy not retired: %d %v", w.Code, err)
	}
}

// A node that rejoins after retirement may still hold the old generation,
// or it may already have fetched a newer capture of the same workload.
func TestReapDeferredRetirement(t *testing.T) {
	const node = "receiver"
	hash := strings.Repeat("e", 64)
	for _, tc := range []struct {
		name                 string
		keepTree, keepTicket bool
	}{
		{"rejoin", false, false},
		{"gone", false, false},
		{"same generation", true, true},
		{"registered peer", true, true},
		{"reimported elsewhere", false, false},
		{"default namespace", true, true},
		{"still retiring", true, true},
		{"registry unavailable", true, true},
		{"invalid manifest", true, true},
		{"recaptured elsewhere", false, false},
		{"new local generation", true, false},
		{"concurrent import", true, false},
		{"retry cleanup", false, false},
		{"in use", true, true},
		{"fetch in progress", true, true},
		{"other node", true, true},
		{"unversioned", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, root := t.Context(), t.TempDir()
			ns := "capture-system"
			if tc.name == "default namespace" {
				ns = "nvsnap-system"
			}
			local, err := checkpointstore.NewLocal(root)
			if err != nil {
				t.Fatal(err)
			}
			cm := peerCaptureCM(t, ns, hash)
			raw := cm.Data[checkpointstore.CMDataKey]
			var m checkpointstore.Manifest
			if err := json.Unmarshal([]byte(raw), &m); err != nil {
				t.Fatal(err)
			}
			ticket := checkpointstore.DeferredRetirement(ns, node, hash, m.CapturedAt)
			ticket.UID, ticket.ResourceVersion = "ticket", "3"
			k := fake.NewSimpleClientset()
			a := &Agent{log: quietLog(), kubeClient: k, localCaptures: local, config: Config{
				NodeName: node, CheckpointDir: t.TempDir(), RootfsCapture: RootfsCaptureConfig{CacheDir: root, CMNamespace: ns},
			}}
			cms := k.CoreV1().ConfigMaps(ns)
			dir := filepath.Join(root, hash)
			writeCapture := func() {
				mustWrite(t, filepath.Join(dir, "manifest.json"), raw)
				mustWrite(t, filepath.Join(dir, "tree", "data"), "intact")
			}
			register := func() {
				t.Helper()
				data, err := json.Marshal(m)
				if err != nil {
					t.Fatal(err)
				}
				cm.Data[checkpointstore.CMDataKey] = string(data)
				if _, err := cms.Create(ctx, cm, metav1.CreateOptions{}); err != nil {
					t.Fatal(err)
				}
			}
			switch tc.name {
			case "concurrent import":
				// A replica can arrive with the original capture timestamp
				// after the registry lookup has already missed.
				k.PrependReactor("get", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
					if action.(k8stesting.GetAction).GetName() != cm.Name {
						return false, nil, nil
					}
					cm.Annotations[checkpointstore.CMPeerNodes] = node
					writeCapture()
					if err := k.Tracker().Create(action.GetResource(), cm, ns); err != nil {
						t.Fatal(err)
					}
					return true, nil, apierrors.NewNotFound(action.GetResource().GroupResource(), cm.Name)
				})
			case "recaptured elsewhere", "new local generation":
				m.CapturedAt = m.CapturedAt.Add(time.Nanosecond)
				if tc.name == "new local generation" {
					m.CapturedOnNodes = []string{node}
				}
				register()
				if tc.name == "new local generation" {
					raw = cm.Data[checkpointstore.CMDataKey]
				}
			case "still retiring":
				cm.Annotations[checkpointstore.CMRetiring] = "true"
				register()
			case "invalid manifest":
				m.Hash = ""
				register()
			case "registered peer":
				cm.Annotations[checkpointstore.CMPeerNodes] = "other," + node
				register()
			case "reimported elsewhere":
				register()
			case "default namespace":
				a.config.RootfsCapture.CMNamespace = ""
				fallthrough
			case "same generation":
				m.CapturedOnNodes = []string{node}
				register()
			case "registry unavailable":
				k.PrependReactor("get", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
					return action.(k8stesting.GetAction).GetName() == cm.Name, nil, errors.New("unavailable")
				})
			case "in use":
				_, err := k.CoreV1().Pods("ns").Create(ctx, &corev1.Pod{
					ObjectMeta: metav1.ObjectMeta{Name: "consumer", Annotations: map[string]string{"nvsnap.io/hash": hash}},
					Spec:       corev1.PodSpec{NodeName: node},
				}, metav1.CreateOptions{})
				if err != nil {
					t.Fatal(err)
				}
			case "fetch in progress":
				a.captureFetchMu.RLock()
				defer a.captureFetchMu.RUnlock()
			case "other node":
				a.config.NodeName = "other"
			case "unversioned":
				ticket.ResourceVersion = ""
			}
			if _, err := cms.Create(ctx, ticket, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			if tc.name != "gone" && tc.name != "concurrent import" {
				writeCapture()
			}
			retry := tc.name == "retry cleanup"
			k.PrependReactor("delete", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
				del := action.(k8stesting.DeleteAction)
				pre := del.GetDeleteOptions().Preconditions
				if del.GetName() != ticket.Name || pre == nil || pre.UID == nil || *pre.UID != ticket.UID ||
					pre.ResourceVersion == nil || *pre.ResourceVersion != ticket.ResourceVersion {
					t.Error("unfenced ticket deletion")
				}
				if retry {
					retry = false
					return true, nil, errors.New("temporary delete failure")
				}
				return false, nil, nil
			})
			a.reapNode(ctx, time.Now())
			if tc.name == "retry cleanup" {
				if _, err := os.Lstat(dir); !os.IsNotExist(err) {
					t.Fatalf("expected removal before ticket cleanup: %v", err)
				}
				a.reapNode(ctx, time.Now())
			}
			if tc.keepTree {
				if b, err := os.ReadFile(filepath.Join(dir, "tree", "data")); err != nil || string(b) != "intact" {
					t.Fatalf("capture changed: %q, %v", b, err)
				}
			} else if _, err := os.Lstat(dir); !os.IsNotExist(err) {
				t.Fatalf("old capture not removed: %v", err)
			}
			if _, err := cms.Get(ctx, ticket.Name, metav1.GetOptions{}); (tc.keepTicket && err != nil) || (!tc.keepTicket && !apierrors.IsNotFound(err)) {
				t.Fatalf("want ticket retained = %v, get error = %v", tc.keepTicket, err)
			}
		})
	}
}

func TestPeerManifestExcludesLocalPublicationMarker(t *testing.T) {
	a := &Agent{}
	a.config.RootfsCapture.CacheDir = t.TempDir()
	hash := strings.Repeat("1", 64)
	root := filepath.Join(a.config.RootfsCapture.CacheDir, hash)
	if err := os.MkdirAll(filepath.Join(root, "tree"), 0o700); err != nil {
		t.Fatal(err)
	}
	for _, rel := range []string{"manifest.json", ".publication-pending", "tree/.publication-pending"} {
		if err := os.WriteFile(filepath.Join(root, rel), nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	raw := peerCaptureCM(t, "system", hash).Data[checkpointstore.CMDataKey]
	mustWrite(t, filepath.Join(root, "manifest.json"), raw)
	code, body := peerAt(a.captureManifestHandler, map[string]string{"hash": hash}, "")
	var m peerManifest
	if code != http.StatusOK || json.Unmarshal([]byte(body), &m) != nil || m.Generation != time.Unix(11, 0).UTC().Format(time.RFC3339Nano) ||
		len(m.Files) != 2 || m.Files[0].Path != "manifest.json" || m.Files[1].Path != "tree/.publication-pending" {
		t.Fatalf("local marker cannot be part of a peer transfer: %d %s", code, body)
	}
}

// A node can return with its old hostPath after the hash was retired and
// captured elsewhere. A failed refresh must never damage a previous copy.
func TestRefreshStalePeerCapture(t *testing.T) {
	const ns = "system"
	hash := strings.Repeat("d", 64)
	for _, tc := range []string{"replace", "same function", "other tenant", "unknown owner", "reused namespace", "rootfs excludes", "stale listing", "failed registration", "pending", "mounted", "listing failed", "short transfer", "missing file", "retiring", "registry unavailable", "different hash", "newer", "local changed"} {
		t.Run(tc, func(t *testing.T) {
			root, ctx := t.TempDir(), t.Context()
			dir := filepath.Join(root, hash)
			current := checkpointstore.Manifest{Hash: hash, CaptureMethod: "rootfs", CapturedAt: time.Unix(11, 0).UTC(),
				TotalSizeBytes: 4, FileCount: 1, CapturedOnNodes: []string{"remote"}}
			owner := checkpointstore.FilesystemScope{Namespace: "new-ns", UID: "new-uid", Function: "function-v1"}
			current.SourcePodMeta = map[string]string{}
			owner.Stamp(current.SourcePodMeta)
			if tc == "rootfs excludes" {
				// The capture totals can count a /tmp file excluded during the copy.
				current.FileCount++
				current.TotalSizeBytes += 17
			}
			cm := peerCaptureCM(t, ns, hash)
			data, err := json.Marshal(current)
			if err != nil {
				t.Fatal(err)
			}
			cm.Data[checkpointstore.CMDataKey] = string(data)
			old := current
			old.CapturedAt = old.CapturedAt.Add(-time.Hour)
			switch tc {
			case "other tenant":
				owner.Namespace, owner.UID, owner.Tenant = "old-ns", "old-uid", "other"
			case "same function":
				owner.Namespace, owner.UID = "old-ns", "old-uid"
			case "reused namespace":
				owner.UID = "old-uid"
			}
			old.SourcePodMeta = map[string]string{}
			if tc != "unknown owner" {
				owner.Stamp(old.SourcePodMeta)
			}
			if tc == "newer" {
				old.CapturedAt = current.CapturedAt.Add(time.Hour)
			}
			if tc == "different hash" {
				old.Hash = strings.Repeat("a", 64)
			}
			before, err := json.Marshal(old)
			if err != nil {
				t.Fatal(err)
			}
			manifest := filepath.Join(dir, "manifest.json")
			model := filepath.Join(dir, "tree", "model")
			mustWrite(t, manifest, string(before))
			mustWrite(t, model, "last")
			k := fake.NewSimpleClientset(cm, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "receiver"}})
			a := &Agent{log: quietLog(), kubeClient: k, config: Config{NodeName: "receiver", RootfsCapture: RootfsCaptureConfig{CacheDir: root, CMNamespace: ns}}}
			a.localCaptures, err = checkpointstore.NewLocal(root)
			if err != nil {
				t.Fatal(err)
			}
			var fetched atomic.Bool
			s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if strings.HasSuffix(r.URL.Path, "/manifest") {
					generation := current.CapturedAt
					if tc == "stale listing" {
						generation = old.CapturedAt
					}
					count := 2
					if tc == "missing file" {
						count++
					}
					_, _ = fmt.Fprintf(w, `{"generation":%q,"total_size":%d,"file_count":%d,"files":[{"path":"manifest.json","size":%d},{"path":"tree/model","size":4}]}`, generation.Format(time.RFC3339Nano), len(data)+4, count, len(data))
					return
				}
				if r.URL.Query().Get("path") == "manifest.json" {
					_, _ = w.Write(data)
					return
				}
				if contents, e := os.ReadFile(model); e != nil || string(contents) != "last" {
					t.Errorf("removed previous copy before download: %s %v", contents, e)
				}
				fetched.Store(true)
				switch tc {
				case "failed registration":
					k.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
						if contents, e := os.ReadFile(model); e != nil || string(contents) != "next" {
							t.Errorf("registered before exchanging the stale copy: %q %v", contents, e)
						}
						return true, nil, apierrors.NewServiceUnavailable("retry")
					})
				case "pending":
					if e := os.WriteFile(filepath.Join(dir, checkpointstore.PendingPublicationFile), nil, 0o600); e != nil {
						t.Error(e)
					}
				case "mounted":
					p := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "active"}, Spec: corev1.PodSpec{NodeName: "receiver", Volumes: []corev1.Volume{{VolumeSource: corev1.VolumeSource{HostPath: &corev1.HostPathVolumeSource{Path: filepath.Dir(model)}}}}}}
					if _, e := k.CoreV1().Pods("app").Create(ctx, p, metav1.CreateOptions{}); e != nil {
						t.Error(e)
					}
				case "registry unavailable", "listing failed":
					verb, resource := "get", "configmaps"
					if tc == "listing failed" {
						verb, resource = "list", "pods"
					}
					k.PrependReactor(verb, resource, func(k8stesting.Action) (bool, runtime.Object, error) {
						return true, nil, apierrors.NewServiceUnavailable("retry")
					})
				case "short transfer":
					_, _ = io.WriteString(w, "bad")
					return
				case "retiring":
					update := cm.DeepCopy()
					update.Annotations[checkpointstore.CMRetiring] = "true"
					if _, e := k.CoreV1().ConfigMaps(ns).Update(ctx, update, metav1.UpdateOptions{}); e != nil {
						t.Error(e)
					}
				case "local changed":
					if e := os.WriteFile(manifest, []byte("{}"), 0o600); e != nil {
						t.Error(e)
					}
				}
				_, _ = io.WriteString(w, "next")
			}))
			defer s.Close()
			ip, port, err := net.SplitHostPort(s.Listener.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			a.config.ListenAddr = ":" + port
			remote := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "remote"}, Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: ip}}}}
			if _, err = k.CoreV1().Nodes().Create(ctx, remote, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			err = a.EnsureCaptureLocal(ctx, hash)
			switch tc {
			case "different hash", "newer", "missing file", "stale listing", "unknown owner", "other tenant", "reused namespace":
				if fetched.Load() {
					t.Fatal("fetched tree files without establishing a valid replacement")
				}
			default:
				if !fetched.Load() {
					t.Fatalf("never tried to refresh old generation: %v", err)
				}
			}
			want := "last"
			if tc == "replace" || tc == "rootfs excludes" || tc == "same function" {
				if err != nil {
					t.Fatal(err)
				}
				want = "next"
				if err = a.EnsureCaptureLocal(ctx, hash); err != nil {
					t.Fatal(err)
				}
			} else if err == nil {
				t.Fatal("unverified refresh succeeded")
			}
			if contents, e := os.ReadFile(model); e != nil || string(contents) != want {
				t.Fatalf("local bytes = %q, %v, want %q", contents, e, want)
			}
			if stages, _ := filepath.Glob(dir + ".tmp.*"); len(stages) > 0 {
				t.Fatalf("left stages %v", stages)
			}
		})
	}
}
