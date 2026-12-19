// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"net"
	"strconv"

	"k8s.io/client-go/kubernetes"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/agentendpoint"
)

// This agent sends the shared agent token to every peer it fetches from.
// The catalog's peer list is only as good as the moment each URL was
// registered: a node's address or its agent pod changes, and a URL that
// was right then may now reach something else. Each peer is checked
// against the cluster before use.

// verifiedPeers returns the peers whose URL is, now, the agent on the
// node they are listed for. Others are dropped and logged.
func (a *Agent) verifiedPeers(ctx context.Context, peers []peerInfo) []peerInfo {
	out := peers[:0:0]
	check := a.peerURLMismatch
	if a.peerURLCheck != nil {
		check = a.peerURLCheck
	}
	for _, p := range peers {
		if why := check(ctx, p.NodeName, p.AgentURL); why != "" {
			a.log.WithField("peer_node", p.NodeName).WithField("reason", why).Warn("catalog peer is not the agent on its node; not fetching from it")
			continue
		}
		out = append(out, p)
	}
	return out
}

// peerVerifyClient returns the client that checks catalog peers. The
// agent's shared client exists only with --rootfs-capture, but any agent
// with a catalog fetches from peers, so without it the check builds its
// own. Nil when none can be built: every peer is then refused.
func (a *Agent) peerVerifyClient() kubernetes.Interface {
	if a.kubeClient != nil {
		return a.kubeClient
	}
	a.peerKubeOnce.Do(func() {
		kube, err := buildKubeClient()
		if err != nil {
			a.log.WithError(err).Warn("no Kubernetes client to verify catalog peers; peer fetch is off")
			return
		}
		a.peerKube = kube
	})
	return a.peerKube
}

func (a *Agent) peerPort() int {
	if a.config.ListenAddr == "" {
		return 8081
	}
	_, port, err := net.SplitHostPort(a.config.ListenAddr)
	if err != nil {
		return 0
	}
	n, _ := strconv.Atoi(port)
	return n
}

func (a *Agent) peerResolver() agentendpoint.Resolver {
	return agentendpoint.Resolver{
		Client: a.peerVerifyClient(), Namespace: a.agentNamespace(), Port: a.peerPort(),
		NodeIPs: a.config.AdvertiseIP == "" && a.config.AuthToken == "",
	}
}

// peerURLMismatch checks catalog entries against the same routes used
// by direct calls, including after an agent pod replacement.
func (a *Agent) peerURLMismatch(ctx context.Context, nodeName, agentURL string) string {
	return a.peerResolver().Mismatch(ctx, nodeName, agentURL)
}
