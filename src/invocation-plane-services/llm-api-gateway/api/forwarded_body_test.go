/*
SPDX-FileCopyrightText: Copyright (c) NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package api

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	echo "github.com/labstack/echo/v4"
	"github.com/rs/zerolog"
	zlog "github.com/rs/zerolog/log"
	"github.com/stretchr/testify/require"

	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/config"
)

// These tests run requests through the registered routes and a real
// StargateProvider against a fake upstream, as passthrough_test.go does, and
// check the bytes and size of the body the gateway forwards after it
// re-encodes the client's JSON.

const (
	forwardedMessagesUpstream   = `{"id":"msg_1","type":"message","role":"assistant","model":"company-name/model-name","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`
	forwardedEmbeddingsUpstream = `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.5]}],"model":"company-name/model-name","usage":{"prompt_tokens":1,"total_tokens":1}}`
	forwardedResponsesUpstream  = "event: response.completed\n" +
		`data: {"type":"response.completed","sequence_number":0,"response":{"id":"resp_1","object":"response","status":"completed","created_at":1,"model":"company-name/model-name","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}` +
		"\n\n"
	// openAI413 is the body of the 413 the gateway already returns when a
	// request body is over its inbound limit.
	openAI413 = `{"error":{"message":"Request Entity Too Large","type":"invalid_request_error","param":null,"code":null}}`
)

// Client values and the routed model the gateway writes into the body keep
// <, > and & as sent.
func TestForwardedBodiesKeepHTMLCharacters(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name         string
		path         string
		contentType  string
		upstreamBody string
		clientBody   string
	}{
		{
			name:         "chat",
			path:         "/v1/chat/completions",
			contentType:  "text/event-stream",
			upstreamBody: passthroughChatUpstreamSSE,
			clientBody:   `{"model":"fn-alpha/company-name/a<b>&c","messages":[{"role":"user","content":"<b>a & b</b>"}],"stream":false}`,
		},
		{
			name:         "chat stream options member",
			path:         "/v1/chat/completions",
			contentType:  "text/event-stream",
			upstreamBody: passthroughChatUpstreamSSE,
			clientBody:   `{"model":"fn-alpha/company-name/a<b>&c","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"tag":"<b>a & b</b>"}}`,
		},
		{
			name:         "messages",
			path:         "/v1/messages",
			contentType:  echo.MIMEApplicationJSON,
			upstreamBody: forwardedMessagesUpstream,
			clientBody:   `{"model":"fn-alpha/company-name/a<b>&c","max_tokens":16,"messages":[{"role":"user","content":"<b>a & b</b>"}]}`,
		},
		{
			name:         "responses",
			path:         "/v1/responses",
			contentType:  "text/event-stream",
			upstreamBody: forwardedResponsesUpstream,
			clientBody:   `{"model":"fn-alpha/company-name/a<b>&c","input":"<b>a & b</b>"}`,
		},
		{
			name:         "embeddings",
			path:         "/v1/embeddings",
			contentType:  echo.MIMEApplicationJSON,
			upstreamBody: forwardedEmbeddingsUpstream,
			clientBody:   `{"model":"fn-alpha/company-name/a<b>&c","input":["<b>a & b</b>"]}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			upstream := newPassthroughUpstream(t, tt.contentType, tt.upstreamBody)
			e := newPassthroughAPI(t, upstream.server.URL)

			rec := servePassthroughRequest(t, e, tt.path, tt.clientBody)
			require.Len(t, upstream.requests, 1, "not forwarded: status %d: %s", rec.Code, rec.Body.String())
			forwarded := string(<-upstream.requests)
			require.Contains(t, forwarded, `"<b>a & b</b>"`)
			require.Contains(t, forwarded, `"model":"company-name/a<b>&c"`, "the routed model the gateway writes")
			for _, escape := range []string{`\u003c`, `\u003e`, `\u0026`} {
				require.NotContains(t, forwarded, escape)
			}
		})
	}
}

// u2028Member returns a top-level member whose name is n U+2028 characters,
// 3 bytes each. The gateway decodes top-level member names, and Go writes
// U+2028 in a decoded name as a 6-byte escape, so the member grows by 3n bytes
// when the gateway re-encodes the body.
func u2028Member(n int) string {
	return `,"` + strings.Repeat("\u2028", n) + `":1`
}

// duplicateModelMembers returns n top-level "model" members with a 1-character
// value. The decision routes replace every top-level model value with the
// routed model, so each member grows by the routed model's length minus one.
func duplicateModelMembers(n int) string {
	return strings.Repeat(`"model":"a",`, n)
}

// want413Body is the body of the gateway's own 413 on path.
func want413Body(t *testing.T, path, requestID string) string {
	t.Helper()

	switch path {
	case messagesEndpointPath:
		return `{"type":"error","error":{"type":"request_too_large","message":"Request Entity Too Large"},"request_id":"` + requestID + `"}`
	case decisionsEndpointPath:
		return openAIErrorJSON(t, "invalid_request_error", "Request Entity Too Large", "request_too_large")
	case systemOneEndpointPath:
		return systemOneErrorJSON(t, "request_too_large", "Request Entity Too Large", requestID)
	default:
		return openAI413
	}
}

// overOutboundLimitRequest is a request whose body is under a 2 MiB inbound
// limit and grows past the 3 MiB outbound limit when the gateway re-encodes it.
type overOutboundLimitRequest struct {
	name         string
	path         string
	contentType  string
	upstreamBody string
	clientBody   string
}

// overOutboundLimitRequests returns one such request per route that re-encodes
// or rewrites the client's JSON.
func overOutboundLimitRequests() []overOutboundLimitRequest {
	// With a 2 MiB inbound limit the outbound limit is 3 MiB. 600,000 U+2028
	// characters make a body of about 1.8 MB that re-encodes to about 3.6 MB.
	// The decision routes keep the client's bytes apart from model values, so
	// their bodies grow through 120,000 duplicate model members instead: about
	// 1.4 MB in and 4 MB out.
	member := u2028Member(600_000)
	decisionBody := `{` + duplicateModelMembers(120_000) + `"model":"fn-alpha/company/decision-model","input":"hi","questions":[{"type":"predicate","name":"escalate"}]}`
	return []overOutboundLimitRequest{
		{
			name:         "chat",
			path:         "/v1/chat/completions",
			contentType:  "text/event-stream",
			upstreamBody: passthroughChatUpstreamSSE,
			clientBody:   `{"model":"fn-alpha/company-name/model-name","messages":[{"role":"user","content":"hi"}],"stream":false` + member + `}`,
		},
		{
			name:         "chat stream",
			path:         "/v1/chat/completions",
			contentType:  "text/event-stream",
			upstreamBody: passthroughChatUpstreamSSE,
			clientBody:   `{"model":"fn-alpha/company-name/model-name","messages":[{"role":"user","content":"hi"}],"stream":true` + member + `}`,
		},
		{
			name:         "messages",
			path:         "/v1/messages",
			contentType:  echo.MIMEApplicationJSON,
			upstreamBody: forwardedMessagesUpstream,
			clientBody:   `{"model":"fn-alpha/company-name/model-name","max_tokens":16,"messages":[{"role":"user","content":"hi"}]` + member + `}`,
		},
		{
			name:         "responses",
			path:         "/v1/responses",
			contentType:  "text/event-stream",
			upstreamBody: forwardedResponsesUpstream,
			clientBody:   `{"model":"fn-alpha/company-name/model-name","input":"hi"` + member + `}`,
		},
		{
			name:         "embeddings",
			path:         "/v1/embeddings",
			contentType:  echo.MIMEApplicationJSON,
			upstreamBody: forwardedEmbeddingsUpstream,
			clientBody:   `{"model":"fn-alpha/company-name/model-name","input":["hi"]` + member + `}`,
		},
		{
			name:         "decisions",
			path:         decisionsEndpointPath,
			contentType:  echo.MIMEApplicationJSON,
			upstreamBody: `{}`,
			clientBody:   decisionBody,
		},
		{
			name:         "system one",
			path:         systemOneEndpointPath,
			contentType:  echo.MIMEApplicationJSON,
			upstreamBody: `{}`,
			clientBody:   decisionBody,
		},
	}
}

func TestForwardedBodyOverOutboundLimitGets413InRouteFormat(t *testing.T) {
	t.Parallel()

	for _, tt := range overOutboundLimitRequests() {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			upstream := newPassthroughUpstream(t, tt.contentType, tt.upstreamBody)
			cfg := config.Default()
			cfg.Server.MaxRequestBodyBytes = 2 << 20
			e := newPassthroughAPIWithConfig(t, upstream.server.URL, cfg)

			rec := servePassthroughRequest(t, e, tt.path, tt.clientBody)
			require.Equal(t, http.StatusRequestEntityTooLarge, rec.Code, rec.Body.String())
			require.Empty(t, upstream.requests, "the body was forwarded")
			requestID := rec.Header().Get(HeaderRequestID)
			require.NotEmpty(t, requestID)
			require.JSONEq(t, want413Body(t, tt.path, requestID), rec.Body.String())
		})
	}
}

// Clients get the same 413 for the inbound and outbound limits, so the
// completion log says when the outbound limit refused the body, at info so it
// shows with debug logs off. Not parallel: it replaces the global logger.
func TestOutboundLimitRefusalIsLoggedWithItsLimit(t *testing.T) {
	var logs bytes.Buffer
	oldLogger := zlog.Logger
	zlog.Logger = zerolog.New(&logs)
	t.Cleanup(func() { zlog.Logger = oldLogger })

	serve := func(t *testing.T, path, contentType, upstreamBody, clientBody string) string {
		t.Helper()
		logs.Reset()
		upstream := newPassthroughUpstream(t, contentType, upstreamBody)
		cfg := config.Default()
		cfg.Server.MaxRequestBodyBytes = 2 << 20
		e := newPassthroughAPIWithConfig(t, upstream.server.URL, cfg)

		rec := servePassthroughRequest(t, e, path, clientBody)
		require.Equal(t, http.StatusRequestEntityTooLarge, rec.Code, rec.Body.String())
		for _, line := range strings.Split(logs.String(), "\n") {
			if strings.Contains(line, `"message":"completed http request"`) {
				require.Contains(t, line, `"status":413`)
				return line
			}
		}
		require.FailNow(t, "no completion log", logs.String())
		return ""
	}

	for _, tt := range overOutboundLimitRequests() {
		t.Run(tt.name, func(t *testing.T) {
			line := serve(t, tt.path, tt.contentType, tt.upstreamBody, tt.clientBody)
			require.Contains(t, line, `"level":"info"`)
			require.Contains(t, line, `"body_limit":"outbound"`)
		})
	}

	t.Run("inbound limit", func(t *testing.T) {
		clientBody := `{"model":"fn-alpha/company-name/model-name","messages":[{"role":"user","content":"` + strings.Repeat("a", 2<<20) + `"}]}`
		line := serve(t, "/v1/chat/completions", "text/event-stream", passthroughChatUpstreamSSE, clientBody)
		require.NotContains(t, line, "body_limit")
	})
}

func TestOutboundLimitFollowsInboundLimit(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name                string
		maxRequestBodyBytes int64
		u2028s              int
		// When forwardedAtMost is set, the forwarded body must be larger than
		// forwardedOver and at most forwardedAtMost bytes.
		forwardedOver, forwardedAtMost int
	}{
		// About 1.2 MB in and 2.4 MB out: over the 2 MiB inbound limit, so
		// only the margin lets it through, and within 2 MiB + 1 MiB.
		{name: "growth within the margin", maxRequestBodyBytes: 2 << 20, u2028s: 400_000, forwardedOver: 2 << 20, forwardedAtMost: 3 << 20},
		// About 1.8 MB in and 3.6 MB out.
		{name: "no inbound limit keeps no outbound limit", maxRequestBodyBytes: 0, u2028s: 600_000},
		{name: "a higher inbound limit raises the outbound limit", maxRequestBodyBytes: 8 << 20, u2028s: 600_000},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			upstream := newPassthroughUpstream(t, "text/event-stream", passthroughChatUpstreamSSE)
			cfg := config.Default()
			cfg.Server.MaxRequestBodyBytes = tt.maxRequestBodyBytes
			e := newPassthroughAPIWithConfig(t, upstream.server.URL, cfg)

			clientBody := `{"model":"fn-alpha/company-name/model-name","messages":[{"role":"user","content":"hi"}],"stream":false` + u2028Member(tt.u2028s) + `}`
			rec := servePassthroughRequest(t, e, "/v1/chat/completions", clientBody)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.Len(t, upstream.requests, 1)
			forwarded := len(<-upstream.requests)
			require.Greater(t, forwarded, len(clientBody), "the fixture must grow when re-encoded")
			if tt.forwardedAtMost > 0 {
				require.Greater(t, forwarded, tt.forwardedOver, "the forwarded body must be over the inbound limit")
				require.LessOrEqual(t, forwarded, tt.forwardedAtMost, "the forwarded body must be within the outbound limit")
			}
		})
	}
}

// The gateway refuses a body over its outbound limit before sending it, so the
// backend cannot generate output for it. The output-token reservation is given
// back, as it is when the backend rejects a request, even when the client has
// already gone away.
func TestBodyRefusedBeforeSendingReleasesOutputReservation(t *testing.T) {
	t.Parallel()

	member := u2028Member(600_000)
	tests := []struct {
		name       string
		path       string
		clientBody string
	}{
		{
			name:       "messages",
			path:       "/v1/messages",
			clientBody: `{"model":"fn-alpha/company-name/model-name","max_tokens":64,"messages":[{"role":"user","content":"hi"}]` + member + `}`,
		},
		{
			name:       "responses",
			path:       "/v1/responses",
			clientBody: `{"model":"fn-alpha/company-name/model-name","max_output_tokens":64,"input":"hi"` + member + `}`,
		},
	}

	for _, tt := range tests {
		for _, clientGone := range []bool{false, true} {
			name := tt.name
			if clientGone {
				name += " after the client went away"
			}
			t.Run(name, func(t *testing.T) {
				t.Parallel()

				var forwarded atomic.Int32
				backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					forwarded.Add(1)
					w.WriteHeader(http.StatusInternalServerError)
				}))
				t.Cleanup(backend.Close)
				cfg := config.Default()
				cfg.Server.MaxRequestBodyBytes = 2 << 20
				limiter := &recordingRateLimiter{}
				e, _ := messagesTestAPI(t, backend.URL, cfg, limiter, nil)

				req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(tt.clientBody))
				req.Header.Set(echo.HeaderContentType, echo.MIMEApplicationJSON)
				req.Header.Set(echo.HeaderAuthorization, "Bearer caller-token")
				if clientGone {
					ctx, cancel := context.WithCancel(req.Context())
					cancel()
					req = req.WithContext(ctx)
				}
				rec := httptest.NewRecorder()
				e.ServeHTTP(rec, req)

				require.Equal(t, http.StatusRequestEntityTooLarge, rec.Code, rec.Body.String())
				require.Zero(t, forwarded.Load(), "the body was forwarded")
				var consumed []rateLimitCall
				for _, call := range limiter.Calls() {
					if call.mustConsume {
						consumed = append(consumed, call)
					}
				}
				require.Len(t, consumed, 2, "want a reservation and its release, got %+v", consumed)
				require.EqualValues(t, -64, consumed[1].tokensRequested, "the output reservation is released")
				require.NoError(t, consumed[1].contextErr, "the release must not run on the client's cancelled context")
			})
		}
	}
}
