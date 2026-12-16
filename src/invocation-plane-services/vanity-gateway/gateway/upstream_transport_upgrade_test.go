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
	"ai-api-gateway-service/middleware"
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// upgrade asks rt to switch a connection to url to a raw stream.
func upgrade(t *testing.T, rt http.RoundTripper, url string) io.ReadWriteCloser {
	t.Helper()
	req, err := http.NewRequest(http.MethodGet, url, nil)
	require.NoError(t, err)
	req.Header.Set("Connection", "Upgrade")
	req.Header.Set("Upgrade", "test")
	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	require.Equal(t, http.StatusSwitchingProtocols, resp.StatusCode)
	tunnel, ok := resp.Body.(io.ReadWriteCloser)
	require.True(t, ok)
	t.Cleanup(func() { _ = tunnel.Close() })
	return tunnel
}

// TestUpstreamTransportHalfClosesUpgradedConnection covers an upgraded
// connection whose client half-closes: the upstream must see the end of the
// stream and still be able to reply, as with the plain connection.
func TestUpstreamTransportHalfClosesUpgradedConnection(t *testing.T) {
	upstream := startResetUpstream(t, resetAnswer{})
	transport := newUpstreamTransport()
	t.Cleanup(transport.CloseIdleConnections)
	tunnel := upgrade(t, transport, upstream.url("/upgrade"))

	_, err := io.WriteString(tunnel, "hello")
	require.NoError(t, err)
	halfCloser, ok := tunnel.(interface{ CloseWrite() error })
	require.True(t, ok)
	require.NoError(t, halfCloser.CloseWrite())

	reply, err := io.ReadAll(tunnel)
	require.NoError(t, err)
	assert.Equal(t, "got hello", string(reply))
}

// writeUntilError writes to w until a write fails and sends that error.
func writeUntilError(w io.Writer) <-chan error {
	done := make(chan error, 1)
	go func() {
		buf := make([]byte, 64<<10)
		for {
			if _, err := w.Write(buf); err != nil {
				done <- err
				return
			}
		}
	}()
	return done
}

func requireWriteEnded(t *testing.T, written <-chan error, after string) {
	t.Helper()
	select {
	case err := <-written:
		require.Error(t, err)
	case <-time.After(time.Second):
		t.Fatalf("the write was still held a second after %s", after)
	}
}

// TestUpstreamTransportEndsUpgradedWriteAfterReset covers an upgraded stream
// the upstream resets while the client is writing. The failed write is held
// until the client's reader has got what the upstream sent before the reset
// and reached the end, or until the client closes the stream.
func TestUpstreamTransportEndsUpgradedWriteAfterReset(t *testing.T) {
	skipWithoutSocketState(t)
	start := func(t *testing.T) (io.ReadWriteCloser, <-chan error) {
		t.Helper()
		upstream := startResetUpstream(t, resetAnswer{waitAcked: true})
		transport := newUpstreamTransport()
		t.Cleanup(transport.CloseIdleConnections)
		held := signalHolds(transport)
		tunnel := upgrade(t, transport, upstream.url("/upgrade-reset"))
		written := writeUntilError(tunnel)
		requireHeld(t, held, written)
		acked, ackErrs := upstream.answersAcked()
		require.Empty(t, ackErrs, "the upstream must reset only after the client acknowledged its bye")
		require.Equal(t, 1, acked)
		return tunnel, written
	}

	t.Run("reader reaches the end", func(t *testing.T) {
		tunnel, written := start(t)
		got, _ := io.ReadAll(tunnel)
		assert.Equal(t, "bye", string(got))
		requireWriteEnded(t, written, "the read ended")
	})
	t.Run("client closes without reading", func(t *testing.T) {
		tunnel, written := start(t)
		require.NoError(t, tunnel.Close())
		requireWriteEnded(t, written, "the client closed the stream")
	})
}

// startGatewayProxy serves the gateway's reverse proxy over the traced
// transport in front of upstream. It returns the proxy's URL and the errors
// the proxy answers with.
func startGatewayProxy(t *testing.T, upstream *resetUpstream, transport http.RoundTripper) (string, <-chan error) {
	t.Helper()
	proxy := newGatewayReverseProxy(middleware.TracedRoundTripper(transport))
	proxyErrs := make(chan error, 16)
	answer := proxy.ErrorHandler
	proxy.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
		select {
		case proxyErrs <- err:
		default:
		}
		answer(w, r, err)
	}
	gateway := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.URL.Scheme = "http"
		r.URL.Host = upstream.ln.Addr().String()
		proxy.ServeHTTP(w, r)
	}))
	t.Cleanup(gateway.Close)
	return gateway.URL, proxyErrs
}

// readAll reads r to its end and sends what it got.
func readAll(r io.Reader) <-chan string {
	read := make(chan string, 1)
	go func() {
		got, _ := io.ReadAll(r)
		read <- string(got)
	}()
	return read
}

// gatedConn is an upstream connection whose reads, once armed, hand over what
// they got only after open is closed.
type gatedConn struct {
	*resetHoldConn
	armed *atomic.Bool
	open  <-chan struct{}
}

func (c *gatedConn) Read(p []byte) (int, error) {
	n, err := c.resetHoldConn.Read(p)
	if c.armed.Load() {
		<-c.open
	}
	return n, err
}

// gateReads makes the plain connections transport dials hand over what they
// read only after the returned open is called. Call signalHolds first: it
// needs the dialed *resetHoldConn.
func gateReads(transport *upstreamTransport) (open func()) {
	var armed atomic.Bool
	armed.Store(true)
	gate := make(chan struct{})
	dial := transport.DialContext
	transport.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		conn, err := dial(ctx, network, addr)
		if hold, ok := conn.(*resetHoldConn); ok {
			return &gatedConn{resetHoldConn: hold, armed: &armed, open: gate}, err
		}
		return conn, err
	}
	return sync.OnceFunc(func() { close(gate) })
}

// TestGatewayProxyEndsUpgradedStreamAfterReset covers an upgraded stream
// through the gateway's reverse proxy and traced transport that the upstream
// resets once its last bytes have reached the proxy, while the client is
// writing. The proxy ends the stream at the first error from either side, so
// the client gets those bytes only if the write's reset waits for the proxy's
// read. The stream must still end.
func TestGatewayProxyEndsUpgradedStreamAfterReset(t *testing.T) {
	skipWithoutSocketState(t)
	client := &http.Transport{}
	t.Cleanup(client.CloseIdleConnections)

	t.Run("proxy reads on its own", func(t *testing.T) {
		// In some tries the proxy's read ends before any write fails. Every
		// try must get the bytes.
		const tries = 20
		upstream := startResetUpstream(t, resetAnswer{waitAcked: true})
		transport := newUpstreamTransport()
		t.Cleanup(transport.CloseIdleConnections)
		gatewayURL, _ := startGatewayProxy(t, upstream, transport)

		outcomes := map[string]int{}
		for range tries {
			tunnel := upgrade(t, client, gatewayURL+"/upgrade-reset")
			written := writeUntilError(tunnel)
			select {
			case got := <-readAll(tunnel):
				outcomes[fmt.Sprintf("got %q", got)]++
			case <-time.After(5 * time.Second):
				t.Fatal("the stream had not ended 5 seconds after the upstream reset it")
			}
			require.NoError(t, tunnel.Close())
			requireWriteEnded(t, written, "the client closed the stream")
		}
		acked, ackErrs := upstream.answersAcked()
		require.Empty(t, ackErrs, "the upstream must reset only after the proxy acknowledged its bye")
		require.Equal(t, tries, acked)
		assert.Equal(t, map[string]int{`got "bye"`: tries}, outcomes)
	})

	t.Run("proxy reads the bytes after the write fails", func(t *testing.T) {
		upstream := startResetUpstream(t, resetAnswer{waitAcked: true})
		transport := newUpstreamTransport()
		t.Cleanup(transport.CloseIdleConnections)
		held := signalHolds(transport)
		var armed atomic.Bool
		gate := make(chan struct{})
		openGate := sync.OnceFunc(func() { close(gate) })
		t.Cleanup(openGate)
		dial := transport.DialContext
		transport.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
			conn, err := dial(ctx, network, addr)
			if hold, ok := conn.(*resetHoldConn); ok {
				return &gatedConn{resetHoldConn: hold, armed: &armed, open: gate}, err
			}
			return conn, err
		}

		gatewayURL, _ := startGatewayProxy(t, upstream, transport)
		tunnel := upgrade(t, client, gatewayURL+"/upgrade-reset")
		// The upstream sends its bytes only after the client starts writing.
		armed.Store(true)
		written := writeUntilError(tunnel)
		read := readAll(tunnel)
		requireHeld(t, held, read)
		openGate()
		select {
		case got := <-read:
			assert.Equal(t, "bye", got)
		case <-time.After(5 * time.Second):
			t.Fatal("the stream had not ended 5 seconds after the proxy could read")
		}
		require.NoError(t, tunnel.Close())
		requireWriteEnded(t, written, "the client closed the stream")
		acked, ackErrs := upstream.answersAcked()
		require.Empty(t, ackErrs, "the upstream must reset only after the proxy acknowledged its bye")
		require.Equal(t, 1, acked)
	})
}

// watchedConn is a gated upstream connection that sends each error its writes
// return on failed.
type watchedConn struct {
	*gatedConn
	failed chan<- error
}

func (c *watchedConn) Write(p []byte) (int, error) {
	n, err := c.gatedConn.Write(p)
	c.report(err)
	return n, err
}

// ReadFrom keeps the connection's own ReadFrom, which the transport uses for
// most of a Content-Length upload.
func (c *watchedConn) ReadFrom(r io.Reader) (int64, error) {
	n, err := c.gatedConn.ReadFrom(r)
	c.report(err)
	return n, err
}

func (c *watchedConn) report(err error) {
	if err == nil {
		return
	}
	select {
	case c.failed <- err:
	default:
	}
}

// TestGatewayProxyEndsUploadAfterRejectedUpgrade covers an upstream that,
// while the client is still uploading, switches to a protocol the client did
// not ask for and then resets. The proxy rejects the switch and leaves the
// upgraded connection open, so the upload's held write must end once the
// request has ended.
func TestGatewayProxyEndsUploadAfterRejectedUpgrade(t *testing.T) {
	skipWithoutSocketState(t)
	upstream := startResetUpstream(t, resetAnswer{waitAcked: true})
	transport := newUpstreamTransport()
	t.Cleanup(transport.CloseIdleConnections)
	held := signalHolds(transport)
	// The proxy reads the 101 only after the upload's write is held.
	var armed atomic.Bool
	armed.Store(true)
	gate := make(chan struct{})
	written := make(chan error, 1)
	// Close the upstream connection at the end even if the proxy leaves it
	// open, so a failing run does not leave its write held.
	var dialed atomic.Pointer[resetHoldConn]
	t.Cleanup(func() {
		if hold := dialed.Load(); hold != nil {
			_ = hold.Close()
		}
	})
	dial := transport.DialContext
	transport.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		conn, err := dial(ctx, network, addr)
		if hold, ok := conn.(*resetHoldConn); ok {
			dialed.Store(hold)
			return &watchedConn{gatedConn: &gatedConn{resetHoldConn: hold, armed: &armed, open: gate}, failed: written}, err
		}
		return conn, err
	}
	gatewayURL, proxyErrs := startGatewayProxy(t, upstream, transport)
	openGate := sync.OnceFunc(func() { close(gate) })
	t.Cleanup(openGate)

	ctx, cancel := context.WithCancel(context.Background())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, gatewayURL+"/upgrade-other", &fillReader{n: resetUploadSize})
	require.NoError(t, err)
	req.ContentLength = resetUploadSize
	req.Header.Set("Connection", "Upgrade")
	req.Header.Set("Upgrade", "test")
	client := &http.Transport{}
	sent := make(chan struct{})
	go func() {
		defer close(sent)
		if resp, err := client.RoundTrip(req); err == nil {
			_ = resp.Body.Close()
		}
	}()
	t.Cleanup(func() {
		cancel()
		<-sent
		client.CloseIdleConnections()
	})

	requireHeld(t, held, written)
	openGate()
	select {
	case err := <-proxyErrs:
		require.ErrorContains(t, err, "switch protocol")
	case <-time.After(5 * time.Second):
		t.Fatal("the proxy had not answered 5 seconds after it could read the 101")
	}
	requireWriteEnded(t, written, "the proxy rejected the switch")
	acked, ackErrs := upstream.answersAcked()
	require.Empty(t, ackErrs, "the upstream must reset only after the proxy acknowledged its 101")
	require.Equal(t, 1, acked)
}
