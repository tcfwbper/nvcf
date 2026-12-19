// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package agentendpoint resolves and checks the destination of agent requests.
package agentendpoint

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/url"
	"strconv"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/client-go/kubernetes"
)

// Resolver uses the agent DaemonSet's ready pods, including under
// hostNetwork, where the pod IP is the host IP. Legacy node-only
// deployments without a configured agent namespace can opt into NodeIPs.
type Resolver struct {
	Client    kubernetes.Interface
	Namespace string
	Port      int
	NodeIPs   bool
}

// BaseURL returns the unique ready agent address on node.
func (r Resolver) BaseURL(ctx context.Context, node string) (string, error) {
	if node == "" {
		return "", errors.New("missing agent node")
	}
	routes, err := r.URLs(ctx, node)
	if err != nil {
		return "", err
	}
	if routes[node] == "" {
		return "", fmt.Errorf("no unique ready agent on node %s", node)
	}
	return routes[node], nil
}

// URLs lists every agent when node is empty. Querying just one node
// limits the pod list to that node even on very large clusters.
func (r Resolver) URLs(ctx context.Context, node string) (map[string]string, error) {
	if r.Client == nil || r.Port < 1 || r.Port > 65535 {
		return nil, errors.New("agent discovery needs a Kubernetes client and a valid port")
	}
	out := make(map[string]string)
	add := func(name, address string) {
		ip := net.ParseIP(address)
		if name == "" || ip == nil || ip.IsUnspecified() || ip.IsMulticast() {
			return
		}
		base := "http://" + net.JoinHostPort(ip.String(), strconv.Itoa(r.Port))
		if old, seen := out[name]; seen && old != base {
			out[name] = "" // ambiguous during a surge rollout
			return
		}
		out[name] = base
	}
	if r.NodeIPs {
		nodes := r.Client.CoreV1().Nodes()
		var items []corev1.Node
		if node != "" {
			n, err := nodes.Get(ctx, node, metav1.GetOptions{})
			if err != nil {
				return nil, err
			}
			items = []corev1.Node{*n}
		} else {
			// Only GPU nodes host an agent in standalone deployments.
			list, err := nodes.List(ctx, metav1.ListOptions{LabelSelector: "nvidia.com/gpu.present=true"})
			if err != nil {
				return nil, err
			}
			items = list.Items
		}
		for i := range items {
			for _, a := range items[i].Status.Addresses {
				if a.Type == corev1.NodeInternalIP {
					add(items[i].Name, a.Address)
					break
				}
			}
		}
		return out, nil
	}
	if r.Namespace == "" {
		return nil, errors.New("missing agent namespace")
	}
	ds, err := r.Client.AppsV1().DaemonSets(r.Namespace).Get(ctx, "nvsnap-agent", metav1.GetOptions{})
	if err != nil {
		return nil, fmt.Errorf("look up agent DaemonSet: %w", err)
	}
	if ds.DeletionTimestamp != nil || ds.UID == "" {
		return nil, errors.New("agent DaemonSet is absent or terminating")
	}
	opts := metav1.ListOptions{LabelSelector: "app=nvsnap-agent"}
	if node != "" {
		opts.FieldSelector = fields.OneTermEqualSelector("spec.nodeName", node).String()
	}
	pods, err := r.Client.CoreV1().Pods(r.Namespace).List(ctx, opts)
	if err != nil {
		return nil, fmt.Errorf("list agent pods: %w", err)
	}
	for i := range pods.Items {
		p := &pods.Items[i]
		if (node != "" && p.Spec.NodeName != node) || p.Namespace != r.Namespace || p.DeletionTimestamp != nil || p.Status.Phase != corev1.PodRunning {
			continue
		}
		owner := metav1.GetControllerOf(p)
		if owner == nil || owner.APIVersion != "apps/v1" || owner.Kind != "DaemonSet" || owner.Name != ds.Name || owner.UID != ds.UID {
			continue
		}
		for _, c := range p.Status.Conditions {
			if c.Type == corev1.PodReady && c.Status == corev1.ConditionTrue {
				add(p.Spec.NodeName, p.Status.PodIP)
				break
			}
		}
	}
	return out, nil
}

// Mismatch checks a catalog address again before credentials go to it.
func (r Resolver) Mismatch(ctx context.Context, node, raw string) string {
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || (u.EscapedPath() != "" && u.EscapedPath() != "/") {
		return "not a plain HTTP(S) URL"
	}
	ip := net.ParseIP(u.Hostname())
	if ip == nil || u.Port() != strconv.Itoa(r.Port) {
		return "not an agent IP and port"
	}
	base, err := r.BaseURL(ctx, node)
	if err != nil {
		return err.Error()
	}
	if "http://"+net.JoinHostPort(ip.String(), u.Port()) != base {
		return "not the agent on the registered node"
	}
	return ""
}
