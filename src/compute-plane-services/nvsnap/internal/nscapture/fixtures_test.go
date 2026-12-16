// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"fmt"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
)

// Fixtures: the pods each controller shape we run creates, as the
// controllers name and label them. Names with random suffixes and
// template hashes differ between deploys; slots must not.

var t0 = time.Date(2026, 12, 6, 10, 0, 0, 0, time.UTC)

type podOpt func(*corev1.Pod)

func newPod(ns, name string, opts ...podOpt) *corev1.Pod {
	p := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: name, UID: types.UID(ns + "/" + name),
			Labels: map[string]string{}, Annotations: map[string]string{}, CreationTimestamp: metav1.NewTime(t0)},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "registry.example/engine:1.0",
			Args: []string{"--serve"}, Env: []corev1.EnvVar{{Name: "MODEL", Value: "m"}}}}},
	}
	for _, o := range opts {
		o(p)
	}
	return p
}

func ownedBy(apiVersion, kind, name string) podOpt {
	return func(p *corev1.Pod) {
		yes := true
		p.OwnerReferences = []metav1.OwnerReference{{APIVersion: apiVersion, Kind: kind, Name: name, UID: types.UID(kind + "/" + name), Controller: &yes}}
	}
}

func label(k, v string) podOpt { return func(p *corev1.Pod) { p.Labels[k] = v } }

func gpu(n int64) podOpt {
	return func(p *corev1.Pod) {
		p.Spec.Containers[0].Resources.Limits = corev1.ResourceList{GPUResource: *resource.NewQuantity(n, resource.DecimalSI)}
	}
}

func image(img string) podOpt { return func(p *corev1.Pod) { p.Spec.Containers[0].Image = img } }

func created(at time.Time) podOpt {
	return func(p *corev1.Pod) { p.CreationTimestamp = metav1.NewTime(at) }
}

// stamped gives the pod its admission fingerprint, as the webhook does.
func stamped() podOpt {
	return func(p *corev1.Pod) { p.Annotations[FingerprintAnnotation] = Fingerprint(&p.Spec, p.Namespace) }
}

// warmSince makes the pod Running with every container started and ready
// since at; ready also sets its Ready condition (no hold).
func warmSince(at time.Time, ready bool) podOpt {
	return func(p *corev1.Pod) {
		yes := true
		p.Status.Phase = corev1.PodRunning
		p.Status.PodIP = "10.0." + fmt.Sprint(len(p.Name)) + "." + fmt.Sprint(int(p.Name[len(p.Name)-1]))
		p.Status.ContainerStatuses = nil
		for _, c := range p.Spec.Containers {
			p.Status.ContainerStatuses = append(p.Status.ContainerStatuses, corev1.ContainerStatus{Name: c.Name, Started: &yes, Ready: true,
				State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(at)}}})
		}
		p.Status.Conditions = []corev1.PodCondition{{Type: corev1.ContainersReady, Status: corev1.ConditionTrue, LastTransitionTime: metav1.NewTime(at)}}
		if ready {
			p.Status.Conditions = append(p.Status.Conditions, corev1.PodCondition{Type: corev1.PodReady, Status: corev1.ConditionTrue, LastTransitionTime: metav1.NewTime(at)})
		}
	}
}

func ip(addr string) podOpt { return func(p *corev1.Pod) { p.Status.PodIP = addr } }

// shape is one controller shape's namespace: its pods (every member
// stamped and warm) and its Services.
type shape struct {
	name string
	pods func(ns, salt string) []corev1.Pod
	// slots is how many members, and how many with an index.
	members, indexed int
}

func deref(ps ...*corev1.Pod) []corev1.Pod {
	out := make([]corev1.Pod, len(ps))
	for i, p := range ps {
		out[i] = *p
	}
	return out
}

// etcd is the namespace's etcd: a one-pod StatefulSet, created with the
// rest.
func etcd(ns string) *corev1.Pod {
	return newPod(ns, "etcd-0", ownedBy("apps/v1", "StatefulSet", "etcd"), label("app", "etcd"),
		label("apps.kubernetes.io/pod-index", "0"), label("statefulset.kubernetes.io/pod-name", "etcd-0"),
		label("controller-revision-hash", "etcd-7b9c"), image("registry.example/etcd:3.5"), stamped(), warmSince(t0.Add(10*time.Second), true))
}

// shapes: salt stands for what differs between two deploys of one
// function version: random name suffixes and template hashes.
var shapes = []shape{
	{name: "StatefulSet", members: 3, indexed: 3, pods: func(ns, salt string) []corev1.Pod {
		w := func(i int) *corev1.Pod {
			return newPod(ns, fmt.Sprintf("worker-%d", i), ownedBy("apps/v1", "StatefulSet", "worker"), gpu(8), label("app", "worker"),
				label("apps.kubernetes.io/pod-index", fmt.Sprint(i)), label("statefulset.kubernetes.io/pod-name", fmt.Sprintf("worker-%d", i)),
				label("controller-revision-hash", "worker-"+salt), stamped(), warmSince(t0.Add(5*time.Minute), true))
		}
		return deref(w(0), w(1), etcd(ns))
	}},
	{name: "Grove", members: 4, indexed: 4, pods: func(ns, salt string) []corev1.Pod {
		// Grove pods end in a random suffix; the index is a label.
		p := func(clique, suffix string, idx int, g int64) *corev1.Pod {
			opts := []podOpt{ownedBy("grove.io/v1alpha1", "PodClique", "dsv-0-"+clique), label("app", clique),
				label("grove.io/podclique-pod-index", fmt.Sprint(idx)), label("grove.io/podclique", "dsv-0-"+clique)}
			if g > 0 {
				opts = append(opts, gpu(g))
			}
			opts = append(opts, stamped(), warmSince(t0.Add(4*time.Minute), true))
			return newPod(ns, "dsv-0-"+clique+"-"+suffix+salt, opts...)
		}
		return deref(p("frontend", "x7k2", 0, 0), p("prefill", "b4n9", 0, 4), p("decode", "q2w8", 0, 8), p("decode", "z5c1", 1, 8))
	}},
	{name: "Deployment", members: 4, indexed: 1, pods: func(ns, salt string) []corev1.Pod {
		// A Deployment's ReplicaSet name ends in the template hash; its
		// pods have no index and are one pool.
		rs := "frontend-" + "5d8f" + salt
		p := func(suffix string, g int64) *corev1.Pod {
			opts := []podOpt{ownedBy("apps/v1", "ReplicaSet", rs), label("pod-template-hash", "5d8f"+salt), label("app", "frontend")}
			if g > 0 {
				opts = append(opts, gpu(g))
			}
			return newPod(ns, rs+"-"+suffix, append(opts, stamped(), warmSince(t0.Add(3*time.Minute), true))...)
		}
		eng := func(suffix string) *corev1.Pod {
			return newPod(ns, "engine-77aa"+salt+"-"+suffix, ownedBy("apps/v1", "ReplicaSet", "engine-77aa"+salt), label("pod-template-hash", "77aa"+salt),
				label("app", "engine"), gpu(8), image("registry.example/engine:1.0"), stamped(), warmSince(t0.Add(6*time.Minute), true))
		}
		return deref(p("abcde"+salt, 0), p("fghij"+salt, 0), eng("k1"+salt), etcd(ns))
	}},
	{name: "LeaderWorkerSet", members: 3, indexed: 3, pods: func(ns, salt string) []corev1.Pod {
		// LWS: the leader's StatefulSet is named after the LWS, each
		// group's workers' after the LWS and the group index.
		leader := newPod(ns, "lws-0", ownedBy("apps/v1", "StatefulSet", "lws"), gpu(8), label("leaderworkerset.sigs.k8s.io/worker-index", "0"),
			label("apps.kubernetes.io/pod-index", "0"), label("controller-revision-hash", "lws-"+salt), stamped(), warmSince(t0.Add(7*time.Minute), true))
		w := newPod(ns, "lws-0-1", ownedBy("apps/v1", "StatefulSet", "lws-0"), gpu(8), label("leaderworkerset.sigs.k8s.io/worker-index", "1"),
			label("apps.kubernetes.io/pod-index", "1"), label("controller-revision-hash", "lws-0-"+salt), stamped(), warmSince(t0.Add(7*time.Minute), true))
		return deref(leader, w, etcd(ns))
	}},
}

// platformPods are the NVCA pods in every function namespace.
func platformPods(ns string) []corev1.Pod {
	utils := newPod(ns, "utils", warmSince(t0, true))
	smb := newPod(ns, "nvcf-smb-server", warmSince(t0, true))
	infra := newPod(ns, "metrics-shipper-abcde", warmSince(t0, true))
	infra.Annotations["nvca.nvcf.nvidia.io/nvca-infra-object"] = "true"
	return deref(utils, smb, infra)
}

var fnLabels = map[string]string{"function-version-id": "fv-123"}

// withWorker adds the NVCF worker sidecar (container llm-worker with
// INSTANCE_ID) to the pod, after its own containers.
func withWorker() podOpt {
	return func(p *corev1.Pod) {
		p.Spec.Containers = append(p.Spec.Containers, corev1.Container{Name: "llm-worker", Image: "registry.example/worker:1",
			Env: []corev1.EnvVar{{Name: "INSTANCE_ID", Value: "i"}}})
	}
}
