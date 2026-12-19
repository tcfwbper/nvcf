// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package server

import (
	"context"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/agentendpoint"
)

func (s *Server) agentResolver() agentendpoint.Resolver {
	return agentendpoint.Resolver{
		Client: s.kubeClient, Namespace: s.agentNamespace(), Port: s.config.AgentPort,
		NodeIPs: s.config.AgentNamespace == "" && s.config.AgentToken == "",
	}
}

func (s *Server) agentBaseURL(ctx context.Context, nodeName string) (string, error) {
	return s.agentResolver().BaseURL(ctx, nodeName)
}

func (s *Server) agentBaseURLs(ctx context.Context) (map[string]string, error) {
	return s.agentResolver().URLs(ctx, "")
}

func (s *Server) peerURLMismatch(ctx context.Context, nodeName, agentURL string) string {
	return s.agentResolver().Mismatch(ctx, nodeName, agentURL)
}

// agentNamespace is the namespace the agent DaemonSet runs in: the
// configured one, else the namespace the agent writes its manifests to.
func (s *Server) agentNamespace() string {
	if s.config.AgentNamespace != "" {
		return s.config.AgentNamespace
	}
	if s.config.ManifestNamespace != "" {
		return s.config.ManifestNamespace
	}
	return "nvsnap-system"
}
