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
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"runtime"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	otelprom "go.opentelemetry.io/otel/exporters/prometheus"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
)

// trackedBody is a request body that reports when the transport closes it,
// which the transport does once it has finished with the upload.
type trackedBody struct {
	io.Reader
	closed chan struct{}
	once   sync.Once
}

func newTrackedBody(r io.Reader) *trackedBody {
	return &trackedBody{Reader: r, closed: make(chan struct{})}
}

func (b *trackedBody) Close() error {
	b.once.Do(func() { close(b.closed) })
	return nil
}

func (b *trackedBody) requireClosed(t *testing.T) {
	t.Helper()
	select {
	case <-b.closed:
	case <-time.After(time.Second):
		t.Fatal("the transport had not finished with the request body a second later")
	}
}

// failingReader yields its fill, then blocks until fail is closed and returns
// err, as the body of a client that goes away mid-upload. blocked, when set,
// is closed once the fill is used up.
type failingReader struct {
	fill    fillReader
	blocked chan struct{}
	fail    chan struct{}
	err     error
	once    sync.Once
}

func (r *failingReader) Read(p []byte) (int, error) {
	if r.fill.n > 0 {
		return r.fill.Read(p)
	}
	if r.blocked != nil {
		r.once.Do(func() { close(r.blocked) })
	}
	<-r.fail
	return 0, r.err
}

// clientReset is the error a request body returns when its client resets the
// connection.
var clientReset = &net.OpError{Op: "read", Net: "tcp", Err: os.NewSyscallError("read", syscall.ECONNRESET)}

type roundTripResult struct {
	resp *http.Response
	err  error
}

// uploadRun is an upload started by upload.
type uploadRun struct {
	result <-chan roundTripResult
	// held receives each time a write on the upload's connection starts to
	// hold its error.
	held <-chan struct{}
	// conn receives the connection the transport dialed.
	conn <-chan *resetHoldConn
}

// upload starts a Content-Length upload of body to url on a new transport.
func upload(t *testing.T, ctx context.Context, url string, body io.ReadCloser) uploadRun {
	t.Helper()
	transport := newUpstreamTransport()
	t.Cleanup(transport.CloseIdleConnections)
	held := signalHolds(transport)
	dialed := make(chan *resetHoldConn, 1)
	dial := transport.DialContext
	transport.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		conn, err := dial(ctx, network, addr)
		if hold, ok := conn.(*resetHoldConn); ok {
			select {
			case dialed <- hold:
			default:
			}
		}
		return conn, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, body)
	require.NoError(t, err)
	req.ContentLength = resetUploadSize
	result := make(chan roundTripResult, 1)
	go func() {
		resp, err := transport.RoundTrip(req)
		result <- roundTripResult{resp, err}
	}()
	return uploadRun{result: result, held: held, conn: dialed}
}

func requireResult(t *testing.T, result <-chan roundTripResult) roundTripResult {
	t.Helper()
	select {
	case r := <-result:
		return r
	case <-time.After(5 * time.Second):
		t.Fatal("no round trip result")
		return roundTripResult{}
	}
}

// waitForReset waits until the kernel reports the dialed connection closed by
// the upstream's reset.
func waitForReset(t *testing.T, dialed <-chan *resetHoldConn) {
	t.Helper()
	var conn *resetHoldConn
	select {
	case conn = <-dialed:
	case <-time.After(5 * time.Second):
		t.Fatal("the transport dialed no connection")
	}
	require.Eventually(t, func() bool {
		closed, err := tcpSocketClosed(conn.tcp)
		return err == nil && closed
	}, 5*time.Second, time.Millisecond)
}

// TestUpstreamTransportFinishesUploadAfterEarlyAnswer covers how an upload
// ends once the upstream has answered and reset it. The upload's failed write
// is held until the caller reads the answer, closes it unread, cancels, or
// hits its deadline; then the transport must finish with the request body. A
// read error from the request body itself, as when the gateway's own client
// goes away, is never held.
func TestUpstreamTransportFinishesUploadAfterEarlyAnswer(t *testing.T) {
	skipWithoutSocketState(t)
	answer := resetAnswer{status: http.StatusRequestEntityTooLarge, body: backendTooLargeJSON, waitAcked: true}

	for _, connClose := range []bool{true, false} {
		t.Run(fmt.Sprintf("caller reads the answer/connection close %t", connClose), func(t *testing.T) {
			answer := answer
			answer.connClose = connClose
			upstream := startResetUpstream(t, answer)
			body := newTrackedBody(&fillReader{n: resetUploadSize})
			run := upload(t, context.Background(), upstream.url("/upload"), body)

			r := requireResult(t, run.result)
			require.NoError(t, r.err)
			requireHeld(t, run.held, body.closed)
			got, err := io.ReadAll(r.resp.Body)
			require.NoError(t, err)
			assert.Equal(t, backendTooLargeJSON, string(got))
			require.NoError(t, r.resp.Body.Close())
			body.requireClosed(t)
		})
	}

	t.Run("caller closes the answer unread", func(t *testing.T) {
		upstream := startResetUpstream(t, answer)
		body := newTrackedBody(&fillReader{n: resetUploadSize})
		run := upload(t, context.Background(), upstream.url("/upload"), body)

		r := requireResult(t, run.result)
		require.NoError(t, r.err)
		requireHeld(t, run.held, body.closed)
		require.NoError(t, r.resp.Body.Close())
		body.requireClosed(t)
	})

	t.Run("caller cancels", func(t *testing.T) {
		upstream := startResetUpstream(t, answer)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		body := newTrackedBody(&fillReader{n: resetUploadSize})
		run := upload(t, ctx, upstream.url("/upload"), body)

		r := requireResult(t, run.result)
		require.NoError(t, r.err)
		defer r.resp.Body.Close()
		requireHeld(t, run.held, body.closed)
		cancel()
		body.requireClosed(t)
	})

	t.Run("caller's deadline passes", func(t *testing.T) {
		upstream := startResetUpstream(t, answer)
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		body := newTrackedBody(&fillReader{n: resetUploadSize})
		run := upload(t, ctx, upstream.url("/upload"), body)

		r := requireResult(t, run.result)
		require.NoError(t, r.err)
		defer r.resp.Body.Close()
		requireHeld(t, run.held, body.closed)
		<-ctx.Done()
		body.requireClosed(t)
	})

	t.Run("client goes away", func(t *testing.T) {
		gate := make(chan struct{})
		answer := answer
		answer.connClose = true
		answer.resetGate = gate
		upstream := startResetUpstream(t, answer)
		// Enough for the upstream to answer and leave some unread.
		source := &failingReader{fill: fillReader{n: resetUpstreamRead + 1<<10}, blocked: make(chan struct{}), fail: make(chan struct{}), err: clientReset}
		// Cleanup fails the body too, so a failed assertion does not leave the
		// upload waiting on it.
		failSource := sync.OnceFunc(func() { close(source.fail) })
		t.Cleanup(failSource)
		body := newTrackedBody(source)
		run := upload(t, context.Background(), upstream.url("/upload"), body)

		r := requireResult(t, run.result)
		require.NoError(t, r.err)
		defer r.resp.Body.Close()
		// The transport asks for more only after its last write returned, so
		// no write is under way when the upstream resets.
		select {
		case <-source.blocked:
		case <-time.After(5 * time.Second):
			t.Fatal("the transport had not written the whole fill")
		}
		close(gate)
		waitForReset(t, run.conn)
		failSource()
		body.requireClosed(t)
		select {
		case <-run.held:
			t.Fatal("the request body's read error was held")
		default:
		}
	})
}

// TestUpstreamTransportEndsUploadBeforeAnswer covers an upstream that has not
// answered: a cancel, a deadline or the client going away ends the round trip
// at once with that error.
func TestUpstreamTransportEndsUploadBeforeAnswer(t *testing.T) {
	stalled := resetAnswer{stall: true}

	t.Run("caller cancels", func(t *testing.T) {
		upstream := startResetUpstream(t, stalled)
		ctx, cancel := context.WithCancel(context.Background())
		body := newTrackedBody(&fillReader{n: resetUploadSize})
		run := upload(t, ctx, upstream.url("/upload"), body)
		require.Eventually(t, func() bool { return upstream.accepted.Load() == 1 }, 5*time.Second, time.Millisecond)
		cancel()

		r := requireResult(t, run.result)
		require.ErrorIs(t, r.err, context.Canceled)
		body.requireClosed(t)
	})

	t.Run("caller's deadline passes", func(t *testing.T) {
		upstream := startResetUpstream(t, stalled)
		ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
		defer cancel()
		body := newTrackedBody(&fillReader{n: resetUploadSize})
		run := upload(t, ctx, upstream.url("/upload"), body)

		r := requireResult(t, run.result)
		require.ErrorIs(t, r.err, context.DeadlineExceeded)
		body.requireClosed(t)
	})

	t.Run("client goes away", func(t *testing.T) {
		upstream := startResetUpstream(t, stalled)
		source := &failingReader{fill: fillReader{n: 2 * resetUpstreamRead}, fail: make(chan struct{}), err: clientReset}
		close(source.fail)
		body := newTrackedBody(source)
		run := upload(t, context.Background(), upstream.url("/upload"), body)

		r := requireResult(t, run.result)
		require.ErrorIs(t, r.err, syscall.ECONNRESET)
		body.requireClosed(t)
	})
}

// TestUpstreamTransportReturnsWriteErrorOnOpenSocketAtOnce covers a write
// error on a connection the kernel still has open, here a write after a
// half-close: it must come back at once, not wait for the read side.
func TestUpstreamTransportReturnsWriteErrorOnOpenSocketAtOnce(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = ln.Close() })
	accepted := make(chan net.Conn, 1)
	go func() {
		if conn, err := ln.Accept(); err == nil {
			accepted <- conn
		}
	}()

	conn, err := newUpstreamTransport().DialContext(context.Background(), "tcp", ln.Addr().String())
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })
	peer := <-accepted
	t.Cleanup(func() { _ = peer.Close() })

	halfCloser, ok := conn.(interface{ CloseWrite() error })
	require.True(t, ok)
	require.NoError(t, halfCloser.CloseWrite())
	written := make(chan error, 1)
	go func() {
		_, err := conn.Write([]byte("x"))
		written <- err
	}()
	select {
	case err := <-written:
		// Windows reports WSAESHUTDOWN here, which Go does not map to EPIPE.
		if runtime.GOOS == "linux" || runtime.GOOS == "darwin" {
			require.ErrorIs(t, err, syscall.EPIPE)
		} else {
			require.Error(t, err)
		}
	case <-time.After(time.Second):
		t.Fatal("a write error on an open connection was held")
	}
}

// TestUpstreamTransportReusesConnectionsAroundReset covers keep-alive: plain
// requests and complete uploads share one connection, and a connection the
// upstream reset is replaced, not reused.
func TestUpstreamTransportReusesConnectionsAroundReset(t *testing.T) {
	skipWithoutSocketState(t)
	upstream := startResetUpstream(t, resetAnswer{status: http.StatusRequestEntityTooLarge, body: backendTooLargeJSON})
	transport := newUpstreamTransport()
	t.Cleanup(transport.CloseIdleConnections)
	client := &http.Client{Transport: transport}
	ok := func() {
		t.Helper()
		for _, body := range []io.Reader{nil, bytes.NewReader(make([]byte, 1<<20))} {
			method := http.MethodGet
			if body != nil {
				method = http.MethodPost
			}
			req, err := http.NewRequest(method, upstream.url("/ok"), body)
			require.NoError(t, err)
			resp, err := client.Do(req)
			require.NoError(t, err)
			got, err := io.ReadAll(resp.Body)
			require.NoError(t, resp.Body.Close())
			require.NoError(t, err)
			require.Equal(t, "ok", string(got))
		}
	}

	ok()
	ok()
	assert.EqualValues(t, 1, upstream.accepted.Load(), "keep-alive requests share one connection")
	assert.Equal(t, relayed, earlyAnswerOutcome(t, client, http.MethodPost, upstream.url("/upload"), false, backendTooLargeJSON))
	ok()
	ok()
	assert.EqualValues(t, 2, upstream.accepted.Load(), "the reset connection is replaced once")
}

// installHeldWriteMetrics points the held write metrics at reader. Connections
// made after it count on reader.
func installHeldWriteMetrics(t *testing.T, reader sdkmetric.Reader) {
	t.Helper()
	provider := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	previousProvider := otel.GetMeterProvider()
	previousMetrics := heldWriteMetricsRef.Load()
	otel.SetMeterProvider(provider)
	t.Cleanup(func() {
		heldWriteMetricsRef.Store(previousMetrics)
		otel.SetMeterProvider(previousProvider)
		require.NoError(t, provider.Shutdown(context.Background()))
	})
	require.NoError(t, setupHeldWriteMetrics())
}

// heldWriteCounts reads the held write counter by reason, and the number of
// writes held now under "active".
func heldWriteCounts(t *testing.T, reader *sdkmetric.ManualReader) map[string]int64 {
	t.Helper()
	var resourceMetrics metricdata.ResourceMetrics
	require.NoError(t, reader.Collect(context.Background(), &resourceMetrics))
	counts := map[string]int64{}
	for _, scopeMetrics := range resourceMetrics.ScopeMetrics {
		for _, metric := range scopeMetrics.Metrics {
			sum, ok := metric.Data.(metricdata.Sum[int64])
			if !ok {
				continue
			}
			switch metric.Name {
			case heldWritesMetricName:
				for _, point := range sum.DataPoints {
					reason, ok := point.Attributes.Value(heldWriteReasonLabel)
					require.True(t, ok)
					counts[reason.AsString()] = point.Value
				}
			case heldWritesActiveMetricName:
				require.Len(t, sum.DataPoints, 1)
				counts["active"] = sum.DataPoints[0].Value
			}
		}
	}
	return counts
}

func TestHeldWriteMetricsExistAtZeroBeforeAnyHold(t *testing.T) {
	reader := sdkmetric.NewManualReader()
	installHeldWriteMetrics(t, reader)

	require.Equal(t, map[string]int64{heldWriteReasonReadEnd: 0, heldWriteReasonClose: 0, "active": 0}, heldWriteCounts(t, reader))
}

func TestHeldWriteMetricsPrometheusExposition(t *testing.T) {
	registry := prometheus.NewRegistry()
	exporter, err := otelprom.New(otelprom.WithRegisterer(registry))
	require.NoError(t, err)
	installHeldWriteMetrics(t, exporter)

	families, err := registry.Gather()
	require.NoError(t, err)
	byName := map[string]float64{}
	for _, family := range families {
		if family.GetName() == "target_info" {
			continue
		}
		for _, metric := range family.Metric {
			switch {
			case metric.Counter != nil:
				reason := ""
				for _, label := range metric.Label {
					if label.GetName() == heldWriteReasonLabel {
						reason = label.GetValue()
					}
				}
				byName[family.GetName()+"/"+reason] = metric.Counter.GetValue()
			case metric.Gauge != nil:
				byName[family.GetName()] = metric.Gauge.GetValue()
			}
		}
	}
	require.Equal(t, map[string]float64{
		"nvcf_vanity_gateway_upstream_held_writes_total/read_end": 0,
		"nvcf_vanity_gateway_upstream_held_writes_total/close":    0,
		"nvcf_vanity_gateway_upstream_held_writes_active":         0,
	}, byName)
}

// dialResetByPeer returns a connection whose peer has reset it.
func dialResetByPeer(t *testing.T) *resetHoldConn {
	t.Helper()
	ln, err := net.ListenTCP("tcp", &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1)})
	require.NoError(t, err)
	defer ln.Close()
	tcp, err := net.DialTCP("tcp", nil, ln.Addr().(*net.TCPAddr))
	require.NoError(t, err)
	peer, err := ln.AcceptTCP()
	require.NoError(t, err)
	require.NoError(t, peer.SetLinger(0))
	require.NoError(t, peer.Close())
	conn := newResetHoldConn(tcp)
	t.Cleanup(func() { _ = conn.Close() })
	return conn
}

// readToEnd reads conn until a read fails, and checks it got the end and not
// its deadline.
func readToEnd(t *testing.T, conn net.Conn) {
	t.Helper()
	require.NoError(t, conn.SetReadDeadline(time.Now().Add(5*time.Second)))
	buf := make([]byte, 1024)
	for {
		if _, err := conn.Read(buf); err != nil {
			var netErr net.Error
			require.False(t, errors.As(err, &netErr) && netErr.Timeout(), "the read hit its deadline: %v", err)
			return
		}
	}
}

// TestResetHoldConnCountsHeldWrites checks that a held write shows in the
// gauge while it is held and is counted by how its hold ended.
func TestResetHoldConnCountsHeldWrites(t *testing.T) {
	skipWithoutSocketState(t)
	for _, tc := range []struct {
		name      string
		readFirst bool
		// inHold runs inside the hold, before it waits for its release.
		inHold  func(conn *resetHoldConn) error
		release func(t *testing.T, conn *resetHoldConn)
		reason  string
	}{
		{
			name:    "the reader gets the end",
			release: func(t *testing.T, conn *resetHoldConn) { readToEnd(t, conn) },
			reason:  heldWriteReasonReadEnd,
		},
		{
			name:    "the owner closes the connection",
			release: func(t *testing.T, conn *resetHoldConn) { require.NoError(t, conn.Close()) },
			reason:  heldWriteReasonClose,
		},
		{
			name:      "the reader got the end before the write failed",
			readFirst: true,
			reason:    heldWriteReasonReadEnd,
		},
		{
			name: "a read fails after the owner closed the connection",
			inHold: func(conn *resetHoldConn) error {
				if err := conn.Close(); err != nil {
					return err
				}
				if _, err := conn.Read(make([]byte, 1)); !errors.Is(err, net.ErrClosed) {
					return fmt.Errorf("the read after close returned %v", err)
				}
				return nil
			},
			reason: heldWriteReasonClose,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reader := sdkmetric.NewManualReader()
			installHeldWriteMetrics(t, reader)
			conn := dialResetByPeer(t)
			held := make(chan struct{}, 1)
			inHold := make(chan error, 1)
			conn.holding = func() {
				if tc.inHold != nil {
					inHold <- tc.inHold(conn)
				}
				select {
				case held <- struct{}{}:
				default:
				}
			}
			if tc.readFirst {
				readToEnd(t, conn)
			}

			written := writeUntilError(conn)
			if tc.release != nil {
				requireHeld(t, held, written)
				require.Equal(t, map[string]int64{heldWriteReasonReadEnd: 0, heldWriteReasonClose: 0, "active": 1}, heldWriteCounts(t, reader))
				tc.release(t, conn)
			}
			select {
			case err := <-written:
				require.True(t, errors.Is(err, syscall.ECONNRESET) || errors.Is(err, syscall.EPIPE), "the write failed with %v", err)
			case <-time.After(5 * time.Second):
				t.Fatal("the write did not return")
			}
			if tc.inHold != nil {
				// The hook runs before the write returns, so its result is
				// already here if the write was held.
				select {
				case err := <-inHold:
					require.NoError(t, err)
				default:
					t.Fatal("the write returned without being held")
				}
			}

			want := map[string]int64{heldWriteReasonReadEnd: 0, heldWriteReasonClose: 0, "active": 0}
			want[tc.reason] = 1
			require.Equal(t, want, heldWriteCounts(t, reader))
		})
	}
}
