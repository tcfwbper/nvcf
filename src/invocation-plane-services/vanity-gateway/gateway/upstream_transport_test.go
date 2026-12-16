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
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/net/http2"
	"golang.org/x/net/http2/h2c"
)

// backendTooLargeJSON is a 413 body as an OpenAI-compatible backend returns
// it for a request body over its own limit.
const backendTooLargeJSON = `{"error":{"code":"413","message":"request body is too large","type":"invalid_request_error"}}` + "\n"

const (
	// resetUpstreamRead is how much of an upload the reset upstream reads
	// before it answers.
	resetUpstreamRead = 64 << 10
	// resetUploadSize is larger than the loopback socket buffers, so the
	// client is still writing when the upstream resets the connection.
	resetUploadSize = 32 << 20
	// relayed is the outcome of a request whose early answer arrived whole.
	relayed = "413 relayed"
)

type resetAnswer struct {
	status        int // 0 resets without answering
	body          string
	connClose     bool   // send Connection: close, as the invocation service does
	waitAcked     bool   // reset only after the client acknowledged the whole answer
	informational string // a raw 1xx answer sent before the final one
	stall         bool   // neither answer nor reset until the upstream is closed
	// resetGate, when set, holds the reset after the answer until it is
	// closed.
	resetGate <-chan struct{}
}

// resetUpstream is a raw HTTP/1.1 upstream. For any path but /ok it reads the
// start of the request body, writes its answer and resets the connection with
// the rest of the upload unread, while the client is still writing. The
// invocation service does this when its worker stops pulling a body it will
// not accept: on Linux, closing a socket with unread data resets it. The
// upstream resets with SetLinger(0), so the reset comes at once on every OS
// and even when the unread data has not arrived yet. /ok is read in full and
// answered 200 on a connection that stays open.
type resetUpstream struct {
	answer   resetAnswer
	ln       net.Listener
	wg       sync.WaitGroup
	accepted atomic.Int64
	closed   atomic.Int64 // connections the upstream has closed
	closing  chan struct{}

	mu        sync.Mutex
	conns     []net.Conn
	done      bool
	acked     int
	ackErrs   []error
	resetErrs []error
}

func startResetUpstream(t *testing.T, answer resetAnswer) *resetUpstream {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	u := &resetUpstream{answer: answer, ln: ln, closing: make(chan struct{})}
	u.wg.Add(1)
	go u.acceptLoop()
	t.Cleanup(func() {
		u.close()
		u.mu.Lock()
		defer u.mu.Unlock()
		assert.Empty(t, u.resetErrs, "the upstream could not set up its resets")
	})
	return u
}

func (u *resetUpstream) url(path string) string { return "http://" + u.ln.Addr().String() + path }

func (u *resetUpstream) acceptLoop() {
	defer u.wg.Done()
	for {
		conn, err := u.ln.Accept()
		if err != nil {
			return
		}
		u.accepted.Add(1)
		u.mu.Lock()
		if u.done {
			u.mu.Unlock()
			_ = conn.Close()
			return
		}
		u.conns = append(u.conns, conn)
		u.wg.Add(1)
		u.mu.Unlock()
		go func() {
			defer u.wg.Done()
			u.serve(conn.(*net.TCPConn))
			_ = conn.Close()
			u.closed.Add(1)
		}()
	}
}

func (u *resetUpstream) serve(conn *net.TCPConn) {
	br := bufio.NewReader(conn)
	for {
		req, err := http.ReadRequest(br)
		if err != nil {
			return
		}
		switch req.URL.Path {
		case "/ok":
			if _, err := io.Copy(io.Discard, req.Body); err != nil {
				return
			}
			if _, err := io.WriteString(conn, "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"); err != nil {
				return
			}
			continue
		case "/upgrade":
			// Echo what the client sends once it half-closes.
			if _, err := io.WriteString(conn, switchingProtocols); err != nil {
				return
			}
			if got, err := io.ReadAll(br); err == nil {
				_, _ = io.WriteString(conn, "got "+string(got))
			}
			return
		case "/upgrade-reset":
			// Read the start of the stream, say bye, and reset the rest.
			if _, err := io.WriteString(conn, switchingProtocols); err != nil {
				return
			}
			_, _ = io.CopyN(io.Discard, br, resetUpstreamRead)
			_, err := io.WriteString(conn, "bye")
			if err == nil && u.answer.waitAcked {
				err = waitAcked(conn)
			}
			u.recordAck(err)
			u.reset(conn)
			return
		case "/upgrade-other":
			// Switch to a protocol the client did not ask for while it is
			// still uploading, and reset the rest of the upload.
			_, _ = io.CopyN(io.Discard, req.Body, resetUpstreamRead)
			_, err := io.WriteString(conn, otherProtocol)
			if err == nil && u.answer.waitAcked {
				err = waitAcked(conn)
			}
			u.recordAck(err)
			u.reset(conn)
			return
		}
		_, _ = io.CopyN(io.Discard, req.Body, resetUpstreamRead)
		if u.answer.stall {
			<-u.closing
			return
		}
		if u.answer.status != 0 {
			u.recordAck(u.writeAnswer(conn, req.Method))
		}
		if u.answer.resetGate != nil {
			select {
			case <-u.answer.resetGate:
			case <-u.closing:
			}
		}
		u.reset(conn)
		return
	}
}

const switchingProtocols = "HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: test\r\n\r\n"

// otherProtocol switches to a protocol the tests never ask for.
const otherProtocol = "HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: other\r\n\r\n"

// reset makes the coming close of conn send a reset at once. A connection the
// test has already closed needs no reset.
func (u *resetUpstream) reset(conn *net.TCPConn) {
	if err := conn.SetLinger(0); err != nil && !errors.Is(err, net.ErrClosed) {
		u.mu.Lock()
		u.resetErrs = append(u.resetErrs, err)
		u.mu.Unlock()
	}
}

func (u *resetUpstream) writeAnswer(conn *net.TCPConn, method string) error {
	head := u.answer.informational + fmt.Sprintf("HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n",
		u.answer.status, http.StatusText(u.answer.status), len(u.answer.body))
	if u.answer.connClose {
		head += "Connection: close\r\n"
	}
	body := u.answer.body
	if method == http.MethodHead {
		body = ""
	}
	if _, err := io.WriteString(conn, head+"\r\n"+body); err != nil {
		return err
	}
	if u.answer.waitAcked {
		return waitAcked(conn)
	}
	return nil
}

func (u *resetUpstream) recordAck(err error) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if err != nil {
		u.ackErrs = append(u.ackErrs, err)
		return
	}
	u.acked++
}

// answersAcked returns how many answers were written (and, with waitAcked,
// acknowledged by the client) and the failures.
func (u *resetUpstream) answersAcked() (int, []error) {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.acked, append([]error(nil), u.ackErrs...)
}

func (u *resetUpstream) close() {
	_ = u.ln.Close()
	u.mu.Lock()
	if !u.done {
		close(u.closing)
	}
	u.done = true
	for _, c := range u.conns {
		_ = c.Close()
	}
	u.mu.Unlock()
	u.wg.Wait()
}

// waitAcked waits until the peer has acknowledged every byte written on conn.
func waitAcked(conn *net.TCPConn) error {
	deadline := time.Now().Add(5 * time.Second)
	for {
		n, err := unackedBytes(conn)
		if err != nil {
			return err
		}
		if n == 0 {
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("%d answer bytes still unacknowledged", n)
		}
		time.Sleep(time.Millisecond)
	}
}

// fillReader yields n bytes of 'a' without holding them in memory.
type fillReader struct{ n int64 }

func (r *fillReader) Read(p []byte) (int, error) {
	if r.n <= 0 {
		return 0, io.EOF
	}
	if int64(len(p)) > r.n {
		p = p[:r.n]
	}
	for i := range p {
		p[i] = 'a'
	}
	r.n -= int64(len(p))
	return len(p), nil
}

// uploadRequest is an upload of resetUploadSize bytes, with a Content-Length
// or chunked.
func uploadRequest(t *testing.T, method, url string, chunked bool) *http.Request {
	t.Helper()
	req, err := http.NewRequest(method, url, io.NopCloser(&fillReader{n: resetUploadSize}))
	require.NoError(t, err)
	req.ContentLength = resetUploadSize
	if chunked {
		req.ContentLength = -1
	}
	return req
}

// describeErr names an error by its cause, without the addresses.
func describeErr(err error) string {
	switch {
	case errors.Is(err, syscall.EPIPE):
		return "error: broken pipe"
	case errors.Is(err, syscall.ECONNRESET):
		return "error: connection reset"
	case errors.Is(err, net.ErrClosed):
		return "error: use of closed connection"
	}
	return "error: " + err.Error()
}

// skipWithoutSocketState skips where the transport does not read the
// kernel's TCP state, so it never holds a write error there.
func skipWithoutSocketState(t *testing.T) {
	t.Helper()
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" {
		t.Skip("the transport holds reset errors only where it reads the kernel's TCP state")
	}
}

// signalHolds makes the plain connections transport dials send on the
// returned channel each time a write starts to hold its error.
func signalHolds(transport *upstreamTransport) <-chan struct{} {
	held := make(chan struct{}, 16)
	dial := transport.DialContext
	transport.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		conn, err := dial(ctx, network, addr)
		if hold, ok := conn.(*resetHoldConn); ok {
			hold.holding = func() {
				select {
				case held <- struct{}{}:
				default:
				}
			}
		}
		return conn, err
	}
	return held
}

// requireHeld waits until a write enters the hold, then checks that the write
// path has not returned 50 ms later (released receives when it returns). The
// test then acts while the write is held.
func requireHeld[T any](t *testing.T, held <-chan struct{}, released <-chan T) {
	t.Helper()
	select {
	case <-held:
	case <-time.After(5 * time.Second):
		t.Fatal("no write started to hold its error")
	}
	select {
	case <-released:
		t.Fatal("the hold ended before its release event")
	case <-time.After(50 * time.Millisecond):
	}
}

// earlyAnswerOutcome sends one upload and says whether the 413 arrived whole.
func earlyAnswerOutcome(t *testing.T, client *http.Client, method, url string, chunked bool, want string) string {
	t.Helper()
	resp, err := client.Do(uploadRequest(t, method, url, chunked))
	if err != nil {
		t.Logf("upload failed: %v", err)
		return describeErr(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	switch {
	case err != nil:
		t.Logf("answer cut: %v", err)
		return fmt.Sprintf("413 cut after %d bytes, %s", len(body), describeErr(err))
	case resp.StatusCode != http.StatusRequestEntityTooLarge || string(body) != want:
		return fmt.Sprintf("status %d, %d body bytes", resp.StatusCode, len(body))
	}
	return relayed
}

// forEachEarlyAnswer runs test for each early answer the relay tests send:
// four shapes of a 413, with and without Connection: close, to a
// Content-Length and to a chunked upload.
func forEachEarlyAnswer(t *testing.T, test func(t *testing.T, answer resetAnswer, method string, chunked bool, want string)) {
	t.Helper()
	earlyHints := "HTTP/1.1 103 Early Hints\r\nLink: </style.css>; rel=preload\r\n\r\n"
	shapes := []struct {
		name          string
		method        string
		body          string
		informational string
		want          string
	}{
		{name: "94-byte answer", method: http.MethodPost, body: backendTooLargeJSON, want: backendTooLargeJSON},
		{name: "empty answer", method: http.MethodPost},
		{name: "103 then the answer", method: http.MethodPost, body: backendTooLargeJSON, informational: earlyHints, want: backendTooLargeJSON},
		{name: "answer to HEAD", method: http.MethodHead, body: backendTooLargeJSON},
	}
	for _, shape := range shapes {
		for _, connClose := range []bool{true, false} {
			for _, chunked := range []bool{false, true} {
				name := fmt.Sprintf("%s/connection close %t/chunked upload %t", shape.name, connClose, chunked)
				t.Run(name, func(t *testing.T) {
					answer := resetAnswer{
						status:        http.StatusRequestEntityTooLarge,
						body:          shape.body,
						connClose:     connClose,
						informational: shape.informational,
					}
					test(t, answer, shape.method, chunked, shape.want)
				})
			}
		}
	}
}

// heldAnswerOutcome sends one upload on a new transport whose reads hand over
// the upstream's answer only once the upload's write has started to hold its
// error, and says whether the 413 arrived whole. Go's client returns the
// write error and drops the answer in that order (golang/go#11745). If no
// write is held within 5 seconds, the reads go on, and a 413 that then
// arrives fails the test: that try did not force the order.
func heldAnswerOutcome(t *testing.T, method, url string, chunked bool, want string) string {
	t.Helper()
	transport := newUpstreamTransport()
	t.Cleanup(transport.CloseIdleConnections)
	held := signalHolds(transport)
	openGate := gateReads(transport)
	t.Cleanup(openGate)
	var heldFirst bool
	stop := make(chan struct{})
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		select {
		case <-held:
			heldFirst = true
		case <-stop:
		case <-time.After(5 * time.Second):
		}
		openGate()
	}()
	outcome := earlyAnswerOutcome(t, &http.Client{Transport: transport}, method, url, chunked, want)
	close(stop)
	<-finished
	// A 413 is read only after the gate opens, so heldFirst says whether a
	// write was held before it.
	if outcome == relayed && !heldFirst {
		t.Fatal("the 413 was read before the upload's write was held, so this try did not force the order that loses it")
	}
	return outcome
}

// TestUpstreamTransportRelaysEarlyAnswerAfterReset covers an upstream that
// answers before it has read the upload and then resets the connection: the
// answer must reach the caller instead of the upload's write error. The
// upstream resets once the client has acknowledged the answer, and the
// transport reads the answer only after the upload's write has failed.
func TestUpstreamTransportRelaysEarlyAnswerAfterReset(t *testing.T) {
	skipWithoutSocketState(t)
	const tries = 5
	forEachEarlyAnswer(t, func(t *testing.T, answer resetAnswer, method string, chunked bool, want string) {
		answer.waitAcked = true
		upstream := startResetUpstream(t, answer)
		outcomes := map[string]int{}
		for range tries {
			outcomes[heldAnswerOutcome(t, method, upstream.url("/upload"), chunked, want)]++
		}
		acked, ackErrs := upstream.answersAcked()
		require.Empty(t, ackErrs, "the upstream must reset only after the client acknowledged its answer")
		require.Equal(t, tries, acked)
		assert.Equal(t, map[string]int{relayed: tries}, outcomes)
	})
}

// TestUpstreamTransportEndsUploadsUnderImmediateReset is a stress test of the
// race itself. The upstream resets right after its answer, without waiting
// for an acknowledgment, so the reset can discard an answer that has not
// reached the client yet. Every upload must still end promptly, with the
// answer or an error and never with another answer. The outcomes are logged.
func TestUpstreamTransportEndsUploadsUnderImmediateReset(t *testing.T) {
	skipWithoutSocketState(t)
	const tries = 20
	forEachEarlyAnswer(t, func(t *testing.T, answer resetAnswer, method string, chunked bool, want string) {
		upstream := startResetUpstream(t, answer)
		transport := newUpstreamTransport()
		t.Cleanup(transport.CloseIdleConnections)
		held := signalHolds(transport)
		client := &http.Client{Transport: transport, Timeout: 10 * time.Second}

		outcomes := map[string]int{}
		var slowest time.Duration
		for range tries {
			for len(held) > 0 {
				<-held
			}
			start := time.Now()
			outcome := earlyAnswerOutcome(t, client, method, upstream.url("/upload"), chunked, want)
			slowest = max(slowest, time.Since(start))
			if outcome != relayed {
				outcome += fmt.Sprintf(", write held %t", len(held) > 0)
			}
			outcomes[outcome]++
		}
		acked, ackErrs := upstream.answersAcked()
		t.Logf("outcomes %v, slowest %s, upstream wrote %d answers, errors %v", outcomes, slowest, acked, ackErrs)
		assert.Less(t, slowest, 5*time.Second, "an upload was left waiting")
		for outcome := range outcomes {
			assert.False(t, strings.HasPrefix(outcome, "status "), "the client got another answer: %s", outcome)
		}
	})
}

// TestUpstreamTransportRelaysWholeAnswerToSlowReader covers an answer larger
// than the transport's read buffer that has fully reached the client before
// the reset, read slowly by the caller: no byte may be lost. Go's client
// closes the connection when the write fails, which cuts such an answer.
func TestUpstreamTransportRelaysWholeAnswerToSlowReader(t *testing.T) {
	skipWithoutSocketState(t)
	const tries = 5
	answer := strings.Repeat("x", 48<<10)
	for _, connClose := range []bool{true, false} {
		t.Run(fmt.Sprintf("connection close %t", connClose), func(t *testing.T) {
			upstream := startResetUpstream(t, resetAnswer{status: http.StatusRequestEntityTooLarge, body: answer, connClose: connClose, waitAcked: true})
			transport := newUpstreamTransport()
			t.Cleanup(transport.CloseIdleConnections)
			held := signalHolds(transport)
			client := &http.Client{Transport: transport}

			outcomes := map[string]int{}
			for range tries {
				outcomes[slowReadOutcome(t, client, held, upstream.url("/upload"), answer)]++
			}
			acked, ackErrs := upstream.answersAcked()
			require.Empty(t, ackErrs, "the upstream must reset only after the client acknowledged the whole answer")
			require.Equal(t, tries, acked)
			assert.Equal(t, map[string]int{relayed: tries}, outcomes)
		})
	}
}

// slowReadOutcome sends one upload and waits until its write is held. It then
// reads the answer 4 KiB at a time, pausing longer after the first read, and
// checks that the write stays held while the answer is read. While a write is
// held the socket is closed, so no read waits for data; pauses can only fall
// between reads.
func slowReadOutcome(t *testing.T, client *http.Client, held <-chan struct{}, url, want string) string {
	t.Helper()
	upload := newTrackedBody(&fillReader{n: resetUploadSize})
	req, err := http.NewRequest(http.MethodPost, url, upload)
	require.NoError(t, err)
	req.ContentLength = resetUploadSize
	resp, err := client.Do(req)
	if err != nil {
		return describeErr(err)
	}
	defer resp.Body.Close()
	requireHeld(t, held, upload.closed)
	var got []byte
	buf := make([]byte, 4<<10)
	for pause := 200 * time.Millisecond; ; pause = 10 * time.Millisecond {
		n, err := resp.Body.Read(buf)
		got = append(got, buf[:n]...)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return fmt.Sprintf("413 cut after %d bytes, %s", len(got), describeErr(err))
		}
		select {
		case <-upload.closed:
			return fmt.Sprintf("write released after %d answer bytes", len(got))
		case <-time.After(pause):
		}
	}
	if resp.StatusCode != http.StatusRequestEntityTooLarge || string(got) != want {
		return fmt.Sprintf("status %d, %d body bytes", resp.StatusCode, len(got))
	}
	return relayed
}

// TestUpstreamTransportReturnsResetWithoutAnswerAtOnce covers an upstream
// that resets the upload without answering: the error comes back at once, so
// the gateway still answers 502 quickly. Which error wins (the write's reset,
// the read's reset, or the write on the connection the reader closed) varies
// today as well.
func TestUpstreamTransportReturnsResetWithoutAnswerAtOnce(t *testing.T) {
	const tries = 10
	for _, chunked := range []bool{false, true} {
		t.Run(fmt.Sprintf("chunked upload %t", chunked), func(t *testing.T) {
			upstream := startResetUpstream(t, resetAnswer{})
			transport := newUpstreamTransport()
			t.Cleanup(transport.CloseIdleConnections)
			errs := map[string]int{}
			var slowest time.Duration
			for range tries {
				start := time.Now()
				resp, err := transport.RoundTrip(uploadRequest(t, http.MethodPost, upstream.url("/upload"), chunked))
				slowest = max(slowest, time.Since(start))
				if resp != nil {
					_ = resp.Body.Close()
				}
				require.Error(t, err)
				errs[describeErr(err)]++
			}
			assert.Less(t, slowest, time.Second)
			t.Logf("errors %v, slowest %s", errs, slowest)
		})
	}
}

// largeBodySize is 25 MiB + 1 byte: over the default buffered limit and under
// the streamed limit these tests set.
const largeBodySize = 25<<20 + 1

// modelFirstDecision is a decisions body of exactly size bytes with model
// first, so the gateway finds it in the prefix and streams the rest.
func modelFirstDecision(size int64) io.Reader {
	head := `{"model":"` + decisionModel + `","questions":"`
	tail := `"}`
	return io.MultiReader(strings.NewReader(head), &fillReader{n: size - int64(len(head)+len(tail))}, strings.NewReader(tail))
}

// TestDecisionRoutesRelayEarlyUpstreamAnswerAfterUploadReset covers the
// production router: a model-first decisions body of 25 MiB + 1 byte is
// streamed to an upstream that answers 413 at its own limit and resets the
// upload once the gateway has acknowledged the answer. The caller must get
// the upstream's 413 unchanged, not 502. The router builds its own transport,
// so the gateway reads the answer in its own time: on Linux the answer and
// the reset still race here, while on macOS the gateway reads the answer
// first. TestUpstreamTransportRelaysEarlyAnswerAfterReset forces the order
// that loses the answer.
func TestDecisionRoutesRelayEarlyUpstreamAnswerAfterUploadReset(t *testing.T) {
	skipWithoutSocketState(t)
	const tries = 10
	for _, path := range []string{decisionsPath, systemOnePath} {
		t.Run(path, func(t *testing.T) {
			upstream := startResetUpstream(t, resetAnswer{status: http.StatusRequestEntityTooLarge, body: backendTooLargeJSON, connClose: true, waitAcked: true})
			streamed := int64(64 << 20)
			mux, err := buildChiMux(decisionMappings(true, true, nil), Config{
				NvcfApiEndpoint:              upstream.url(""),
				PrivateModelNameRegexPattern: "^$",
				MaxStreamedRequestSizeBytes:  &streamed,
			})
			require.NoError(t, err)
			gateway := httptest.NewServer(h2c.NewHandler(mux, &http2.Server{}))
			t.Cleanup(gateway.Close)
			client := idleTestClient("h2c")
			t.Cleanup(client.CloseIdleConnections)

			outcomes := map[string]int{}
			for range tries {
				req, err := http.NewRequest(http.MethodPost, gateway.URL+path, modelFirstDecision(largeBodySize))
				require.NoError(t, err)
				req.ContentLength = largeBodySize
				req.Host = openAIHost
				req.Header.Set(contentTypeHeader, contentTypeApplicationJSON)
				outcomes[gatewayOutcome(client, req)]++
			}
			// The gateway can relay an answer before the upstream has seen it
			// acknowledged, so wait until the upstream is done with each try.
			require.Eventually(t, func() bool { return upstream.closed.Load() == tries }, 5*time.Second, time.Millisecond)
			acked, ackErrs := upstream.answersAcked()
			require.Empty(t, ackErrs, "the upstream must reset only after the gateway acknowledged its answer")
			require.Equal(t, tries, acked)
			assert.Equal(t, map[string]int{relayed: tries}, outcomes)
		})
	}
}

// gatewayOutcome sends req and says whether the upstream's 413 came back
// unchanged and marked as the upstream's status.
func gatewayOutcome(client *http.Client, req *http.Request) string {
	resp, err := client.Do(req)
	if err != nil {
		return describeErr(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Sprintf("status %d, body %s", resp.StatusCode, describeErr(err))
	}
	source := resp.Header.Get(middleware.ErrorSourceHeader)
	if resp.StatusCode != http.StatusRequestEntityTooLarge || source != string(middleware.GatewayProxyOutcomeUpstreamStatus) || string(body) != backendTooLargeJSON {
		return fmt.Sprintf("status %d, %s %q", resp.StatusCode, middleware.ErrorSourceHeader, source)
	}
	return relayed
}
