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
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	otelmetric "go.opentelemetry.io/otel/metric"
	metricnoop "go.opentelemetry.io/otel/metric/noop"
)

// newUpstreamTransport returns the transport for every upstream the gateway
// calls: the NVCF API, the LLM Gateway and the control plane.
//
// Plain TCP connections are wrapped in resetHoldConn, so an answer the
// upstream sent before resetting an upload reaches the caller. HTTPS
// connections come from dialUpstreamTLS and are not wrapped. Review both
// before giving this transport a proxy or HTTP/2.
func newUpstreamTransport() *upstreamTransport {
	dialer := &net.Dialer{Timeout: 5 * time.Second}
	transport := &http.Transport{
		IdleConnTimeout:     30 * time.Second,
		MaxIdleConnsPerHost: 64,
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			conn, err := dialer.DialContext(ctx, network, addr)
			if tcp, ok := conn.(*net.TCPConn); ok && err == nil {
				return newResetHoldConn(tcp), nil
			}
			return conn, err
		},
	}
	transport.DialTLSContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		return dialUpstreamTLS(ctx, dialer, transport.TLSClientConfig, network, addr)
	}
	return &upstreamTransport{Transport: transport}
}

// upstreamTransport is the transport newUpstreamTransport returns.
type upstreamTransport struct {
	*http.Transport
}

// RoundTrip closes the connection of a 101 response once its request ends. A
// 101 hands the connection to the caller, and the reverse proxy leaves it
// open when it rejects the switch. A write held on that connection would then
// never be released. The reverse proxy closes an accepted switch when the
// request ends as well.
func (t *upstreamTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := t.Transport.RoundTrip(req)
	if err == nil && resp.StatusCode == http.StatusSwitchingProtocols {
		body := resp.Body
		context.AfterFunc(req.Context(), func() { _ = body.Close() })
	}
	return resp, err
}

// dialUpstreamTLS dials an HTTPS upstream without the reset wrapper. The
// server name comes from addr unless the config sets one, and no ALPN protocol
// is offered, since this transport speaks only HTTP/1.1. The transport runs
// the handshake; TLSHandshakeTimeout does not apply on this path and is unset.
func dialUpstreamTLS(ctx context.Context, dialer *net.Dialer, base *tls.Config, network, addr string) (net.Conn, error) {
	conn, err := dialer.DialContext(ctx, network, addr)
	if err != nil {
		return nil, err
	}
	config := base.Clone()
	if config == nil {
		config = &tls.Config{}
	}
	if config.ServerName == "" {
		host, _, err := net.SplitHostPort(addr)
		if err != nil {
			_ = conn.Close()
			return nil, err
		}
		config.ServerName = host
	}
	config.NextProtos = nil
	return tls.Client(conn, config), nil
}

// resetHoldConn is a TCP connection to an upstream. When an upstream answers
// before it has read the whole upload and then resets the connection, Go's
// client returns the upload's write error and drops the answer that already
// arrived (golang/go#11745, fixed for Go 1.28 by commit 8f1f39f799f5).
// resetHoldConn returns that write error only after the read side has ended
// or the transport has closed the connection, so the transport reads the
// answer first.
//
// It holds only ECONNRESET and EPIPE, and only when the kernel reports the
// socket closed. Nothing more can arrive then, so no read waits for new data:
// each returns what is queued and then the end. The hold ends when the
// connection's reader gets that end or its owner closes the connection (the
// transport does on cancel, and upstreamTransport does when the request of a
// 101 ends), not on a timer. Every other write error is returned at once.
//
// Remove it once the gateway builds with Go 1.28 or later.
type resetHoldConn struct {
	net.Conn
	tcp *net.TCPConn

	readEnded chan struct{}
	readOnce  sync.Once
	closed    chan struct{}
	closeOnce sync.Once
	// firstEnd records which came first, the reader getting the end or the
	// owner closing the connection. Each claims it before it signals, so a
	// released hold sees the winner, and a read that fails because of the
	// close cannot claim it.
	firstEnd atomic.Int32

	// holding, when set, is called as a write starts to hold its error.
	// Tests use it to act while the hold is in place.
	holding func()
	// metrics are the instruments set up when the connection was made, so
	// each hold starts and ends on the same ones.
	metrics *heldWriteMetrics
}

func newResetHoldConn(tcp *net.TCPConn) *resetHoldConn {
	return &resetHoldConn{
		Conn:      tcp,
		tcp:       tcp,
		readEnded: make(chan struct{}),
		closed:    make(chan struct{}),
		metrics:   heldWriteMetricsRef.Load(),
	}
}

// A held write is counted when its hold ends, by what came first: read_end
// when the connection's reader got the end of what the upstream sent, close
// when the connection was closed before that.
const (
	heldWritesMetricName       = "nvcf_vanity_gateway_upstream_held_writes"
	heldWritesActiveMetricName = "nvcf_vanity_gateway_upstream_held_writes_active"
	heldWriteReasonLabel       = "reason"
	heldWriteReasonReadEnd     = "read_end"
	heldWriteReasonClose       = "close"
)

// Values of resetHoldConn.firstEnd.
const (
	endedByRead int32 = iota + 1
	endedByClose
)

type heldWriteMetrics struct {
	ended  otelmetric.Int64Counter
	active otelmetric.Int64UpDownCounter
}

var heldWriteMetricsRef atomic.Pointer[heldWriteMetrics]

func init() {
	heldWriteMetricsRef.Store(&heldWriteMetrics{ended: metricnoop.Int64Counter{}, active: metricnoop.Int64UpDownCounter{}})
}

func setupHeldWriteMetrics() error {
	meter := otel.GetMeterProvider().Meter(shadowMetricsScope)
	ended, err := meter.Int64Counter(heldWritesMetricName,
		otelmetric.WithDescription("Writes to an upstream connection whose reset error was held, by what came first: "+
			"read_end when the gateway read to the end of what the upstream sent, close when it closed the connection before that."))
	if err != nil {
		return fmt.Errorf("create held upstream writes counter: %w", err)
	}
	active, err := meter.Int64UpDownCounter(heldWritesActiveMetricName,
		otelmetric.WithDescription("Writes to an upstream connection whose reset error is held now."))
	if err != nil {
		return fmt.Errorf("create active held upstream writes gauge: %w", err)
	}
	for _, reason := range []string{heldWriteReasonReadEnd, heldWriteReasonClose} {
		ended.Add(context.Background(), 0, otelmetric.WithAttributes(attribute.String(heldWriteReasonLabel, reason)))
	}
	active.Add(context.Background(), 0)
	heldWriteMetricsRef.Store(&heldWriteMetrics{ended: ended, active: active})
	return nil
}

func (c *resetHoldConn) Read(p []byte) (int, error) {
	n, err := c.Conn.Read(p)
	if err != nil {
		c.firstEnd.CompareAndSwap(0, endedByRead)
		c.readOnce.Do(func() { close(c.readEnded) })
	}
	return n, err
}

func (c *resetHoldConn) Write(p []byte) (int, error) {
	n, err := c.Conn.Write(p)
	c.holdReset(err)
	return n, err
}

// ReadFrom keeps the upload on the TCP connection's own ReadFrom, so errors
// read as they do without the wrapper. An error from reading the request body
// is returned at once.
func (c *resetHoldConn) ReadFrom(r io.Reader) (int64, error) {
	body := &bodyErrorReader{r: r}
	n, err := c.tcp.ReadFrom(body)
	if body.err == nil {
		c.holdReset(err)
	}
	return n, err
}

func (c *resetHoldConn) Close() error {
	c.firstEnd.CompareAndSwap(0, endedByClose)
	c.closeOnce.Do(func() { close(c.closed) })
	return c.Conn.Close()
}

// CloseWrite half-closes the connection, which a proxied upgrade uses to pass
// on its client's end of stream.
func (c *resetHoldConn) CloseWrite() error { return c.tcp.CloseWrite() }

// holdReset waits, when err is a reset on a socket the kernel reports closed,
// until the read side has ended or the connection is closed.
func (c *resetHoldConn) holdReset(err error) {
	if !errors.Is(err, syscall.ECONNRESET) && !errors.Is(err, syscall.EPIPE) {
		return
	}
	if closed, checkErr := tcpSocketClosed(c.tcp); checkErr != nil || !closed {
		return
	}
	ctx := context.Background()
	c.metrics.active.Add(ctx, 1)
	if c.holding != nil {
		c.holding()
	}
	select {
	case <-c.readEnded:
	case <-c.closed:
	}
	reason := heldWriteReasonClose
	if c.firstEnd.Load() == endedByRead {
		reason = heldWriteReasonReadEnd
	}
	c.metrics.active.Add(ctx, -1)
	c.metrics.ended.Add(ctx, 1, otelmetric.WithAttributes(attribute.String(heldWriteReasonLabel, reason)))
}

// bodyErrorReader records an error from reading the request body, so ReadFrom
// can tell it from an error writing to the upstream.
type bodyErrorReader struct {
	r   io.Reader
	err error
}

func (b *bodyErrorReader) Read(p []byte) (int, error) {
	n, err := b.r.Read(p)
	if err != nil && !errors.Is(err, io.EOF) {
		b.err = err
	}
	return n, err
}
