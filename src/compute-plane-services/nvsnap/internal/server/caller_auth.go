// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package server

import (
	"crypto/subtle"
	"fmt"
	"net/http"
	"strings"
)

// CallerTokenRequired is whether the server asks its callers for the agent
// token (Config.RequireCallerToken), from the agents' auth mode (the
// chart's NVSNAP_AGENT_AUTH_MODE) and the agent token. It fails closed: a
// mode other than exactly disabled, permissive or required is refused,
// and so is no mode beside a token (the agents' mode is then unknown), and
// required without a token.
func CallerTokenRequired(mode, token string) (bool, error) {
	switch mode {
	case "required":
		if token == "" {
			return false, fmt.Errorf("agent auth mode required needs the agent token")
		}
		return true, nil
	case "disabled", "permissive":
		return false, nil
	case "":
		if token != "" {
			return false, fmt.Errorf("an agent token is set but the agent auth mode is not: set it to disabled, permissive or required")
		}
		return false, nil
	}
	return false, fmt.Errorf("agent auth mode %q is not one of disabled, permissive, required", mode)
}

// requireAgentToken guards a route that reads checkpoint bytes from an
// agent, or makes an agent checkpoint or restore, on the caller's behalf.
// The server calls the agent with the shared agent token
// (agentAuthTransport), so without this any caller that can reach the
// server gets what the token gets, though the agent itself refuses that
// caller. When the agents require the token (RequireCallerToken) the
// caller presents it too, as a bearer token; otherwise the agents serve
// anyone and the route is left as it was.
func (s *Server) requireAgentToken(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !s.config.RequireCallerToken {
			h(w, r)
			return
		}
		// Required without a token to check against: nobody is let
		// through (CallerTokenRequired refuses that configuration; this
		// covers a Config built some other way).
		scheme, token, ok := strings.Cut(r.Header.Get("Authorization"), " ")
		if !ok || s.config.AgentToken == "" || !strings.EqualFold(scheme, "Bearer") ||
			subtle.ConstantTimeCompare([]byte(token), []byte(s.config.AgentToken)) != 1 {
			w.Header().Set("WWW-Authenticate", `Bearer realm="nvsnap"`)
			s.writeError(w, http.StatusUnauthorized, "this route uses the agents' credential: present the agent token as a bearer token")
			return
		}
		h(w, r)
	}
}
