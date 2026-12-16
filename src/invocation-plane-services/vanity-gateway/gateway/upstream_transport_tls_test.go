/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

package gateway

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestUpstreamTransportDialsHTTPS covers HTTPS upstreams, which the transport
// dials itself: the server is verified against the configured roots by the
// name in the URL, the transport speaks HTTP/1.1 even when the server offers
// HTTP/2, and a canceled request does not wait for a stalled handshake.
func TestUpstreamTransportDialsHTTPS(t *testing.T) {
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, r.Proto)
	}))
	server.EnableHTTP2 = true
	server.StartTLS()
	t.Cleanup(server.Close)
	roots := x509.NewCertPool()
	roots.AddCert(server.Certificate())

	get := func(t *testing.T, ctx context.Context, transport *upstreamTransport, url string) (*http.Response, error) {
		t.Helper()
		t.Cleanup(transport.CloseIdleConnections)
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		require.NoError(t, err)
		return transport.RoundTrip(req)
	}

	t.Run("verifies the server and speaks HTTP/1.1", func(t *testing.T) {
		transport := newUpstreamTransport()
		transport.TLSClientConfig = &tls.Config{RootCAs: roots, NextProtos: []string{"h2", "http/1.1"}}
		resp, err := get(t, context.Background(), transport, server.URL)
		require.NoError(t, err)
		defer resp.Body.Close()
		got, err := io.ReadAll(resp.Body)
		require.NoError(t, err)
		assert.Equal(t, "HTTP/1.1", string(got))
		require.NotNil(t, resp.TLS, "the transport ran the handshake")
		assert.Equal(t, []string{"h2", "http/1.1"}, transport.TLSClientConfig.NextProtos, "the configured protocols are left unchanged")
	})

	t.Run("rejects an unknown authority", func(t *testing.T) {
		_, err := get(t, context.Background(), newUpstreamTransport(), server.URL)
		var verifyErr *tls.CertificateVerificationError
		require.ErrorAs(t, err, &verifyErr)
	})

	t.Run("returns when canceled during a stalled handshake", func(t *testing.T) {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		accepted := make(chan net.Conn, 1)
		go func() {
			defer close(accepted)
			if conn, err := ln.Accept(); err == nil {
				accepted <- conn
			}
		}()
		// stopServer closes the listener and any accepted connection and
		// waits for the accept goroutine. It also runs at cleanup, so a
		// failed assertion does not leave them open.
		stopServer := sync.OnceFunc(func() {
			_ = ln.Close()
			for conn := range accepted {
				_ = conn.Close()
			}
		})
		t.Cleanup(stopServer)
		handshakeStarted := make(chan struct{}, 1)
		handshakeDone := make(chan error, 1)
		ctx := httptrace.WithClientTrace(context.Background(), &httptrace.ClientTrace{
			TLSHandshakeStart: func() {
				select {
				case handshakeStarted <- struct{}{}:
				default:
				}
			},
			TLSHandshakeDone: func(_ tls.ConnectionState, err error) { handshakeDone <- err },
		})
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		transport := newUpstreamTransport()
		t.Cleanup(transport.CloseIdleConnections)
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, "https://"+ln.Addr().String(), nil)
		require.NoError(t, err)
		result := make(chan error, 1)
		go func() {
			resp, err := transport.RoundTrip(req)
			if resp != nil {
				_ = resp.Body.Close()
			}
			result <- err
		}()
		select {
		case <-handshakeStarted:
		case <-time.After(5 * time.Second):
			t.Fatal("the handshake had not started 5 seconds after the request")
		}
		cancel()
		select {
		case err := <-result:
			require.ErrorIs(t, err, context.Canceled)
		case <-time.After(time.Second):
			t.Fatal("the request had not returned a second after it was canceled")
		}

		// The transport keeps the dial going for later requests. End the
		// stalled handshake from the server side and wait for it.
		stopServer()
		select {
		case err := <-handshakeDone:
			require.Error(t, err)
		case <-time.After(5 * time.Second):
			t.Fatal("the handshake had not ended 5 seconds after the server closed")
		}
	})
}
