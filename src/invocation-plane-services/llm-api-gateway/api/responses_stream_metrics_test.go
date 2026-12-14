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
	"context"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"time"

	echo "github.com/labstack/echo/v4"
	"go.opentelemetry.io/otel"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"

	"github.com/dsx-ai-factory/nvcf/src/invocation-plane-services/llm-gateway/config"
)

func TestCreateResponseStream_FirstOutputEvent_RecordsStreamHistograms(t *testing.T) {
	const created = "event: response.created\n" +
		`data: {"type":"response.created","sequence_number":0,"response":{"id":"resp_1","object":"response","status":"in_progress","created_at":1,"model":"company-name/model-name","output":[]}}` + "\n\n"
	const textDelta = "event: response.output_text.delta\n" +
		`data: {"type":"response.output_text.delta","sequence_number":1,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"hi"}` + "\n\n"
	const completed = "event: response.completed\n" +
		`data: {"type":"response.completed","sequence_number":2,"response":{"id":"resp_1","object":"response","status":"completed","created_at":1,"model":"company-name/model-name","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}` + "\n\n"
	const failed = "event: response.failed\n" +
		`data: {"type":"response.failed","sequence_number":2,"response":{"id":"resp_1","object":"response","status":"failed","created_at":1,"model":"company-name/model-name","output":[],"error":{"code":"server_error","message":"boom"}}}` + "\n\n"

	tests := []struct {
		name           string
		body           string
		wantStatus     string
		wantFirstToken bool
	}{
		{name: "text first", body: created + textDelta + completed, wantStatus: "success", wantFirstToken: true},
		{
			name: "reasoning first",
			body: created + "event: response.reasoning_summary_text.delta\n" +
				`data: {"type":"response.reasoning_summary_text.delta","sequence_number":1,"item_id":"rs_1","output_index":0,"summary_index":0,"delta":"think"}` + "\n\n" +
				completed,
			wantStatus:     "success",
			wantFirstToken: true,
		},
		{
			name: "function call first",
			body: created + "event: response.function_call_arguments.delta\n" +
				`data: {"type":"response.function_call_arguments.delta","sequence_number":1,"item_id":"fc_1","output_index":0,"delta":"{\"a\""}` + "\n\n" +
				completed,
			wantStatus:     "success",
			wantFirstToken: true,
		},
		// A stream with no output event has no first token.
		{name: "no output", body: created + completed, wantStatus: "success", wantFirstToken: false},
		{name: "response failed", body: created + textDelta + failed, wantStatus: "error", wantFirstToken: true},
		{name: "no terminal event", body: created + textDelta, wantStatus: "error", wantFirstToken: true},
		// The client never receives a delta cut off at the end of the stream.
		{name: "cut-off first delta", body: created + strings.TrimSuffix(textDelta, "\n\n"), wantStatus: "error", wantFirstToken: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reader := sdkmetric.NewManualReader()
			meterProvider := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
			previous := otel.GetMeterProvider()
			otel.SetMeterProvider(meterProvider)
			t.Cleanup(func() {
				otel.SetMeterProvider(previous)
				_ = meterProvider.Shutdown(context.Background())
			})

			handlers := NewHandlers(config.Default(), &stubResponsesProvider{
				proxyHeader: http.Header{echo.HeaderContentType: []string{"text/event-stream"}},
				proxyBody:   tt.body,
			}, nil)
			e := echo.New()
			e.Use(NewContextMiddleware(config.Default()))
			handlers.AsResponsesHandlers().RegisterRoutes(e.Group(""))
			req := httptest.NewRequest(http.MethodPost, "/v1/responses",
				strings.NewReader(`{"model":"fn-chat/company-name/model-name","input":"hello","stream":true}`))
			req.Header.Set(echo.HeaderContentType, echo.MIMEApplicationJSON)
			rec := httptest.NewRecorder()
			e.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d: %s", rec.Code, rec.Body.String())
			}

			metrics := collectMetrics(t, reader)
			assertMetricHasAttributes(t, metrics, "llm_api_gateway_stream_duration_seconds",
				map[string]string{"endpoint": "/v1/responses", "status": tt.wantStatus, "function_id": "fn-chat"})
			firstToken := map[string]string{"endpoint": "/v1/responses", "function_id": "fn-chat"}
			if tt.wantFirstToken {
				assertMetricHasAttributes(t, metrics, "llm_api_gateway_stream_first_token_seconds", firstToken)
				return
			}
			for _, metric := range metrics {
				if metric.Name == "llm_api_gateway_stream_first_token_seconds" &&
					metricDataHasAttributes(metric.Data, firstToken) {
					t.Fatalf("first token recorded for a stream with no relayed output event: %#v", metric.Data)
				}
			}
		})
	}
}

func TestCreateResponse_NonStream_RecordsNoStreamHistograms(t *testing.T) {
	reader := sdkmetric.NewManualReader()
	meterProvider := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	previous := otel.GetMeterProvider()
	otel.SetMeterProvider(meterProvider)
	t.Cleanup(func() {
		otel.SetMeterProvider(previous)
		_ = meterProvider.Shutdown(context.Background())
	})

	handlers := NewHandlers(config.Default(), &stubResponsesProvider{}, nil)
	e := echo.New()
	e.Use(NewContextMiddleware(config.Default()))
	handlers.AsResponsesHandlers().RegisterRoutes(e.Group(""))
	req := httptest.NewRequest(http.MethodPost, "/v1/responses",
		strings.NewReader(`{"model":"fn-chat/company-name/model-name","input":"hello"}`))
	req.Header.Set(echo.HeaderContentType, echo.MIMEApplicationJSON)
	rec := httptest.NewRecorder()
	e.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", rec.Code, rec.Body.String())
	}

	for _, metric := range collectMetrics(t, reader) {
		switch metric.Name {
		case "llm_api_gateway_stream_first_token_seconds", "llm_api_gateway_stream_duration_seconds":
			t.Fatalf("non-stream request recorded %s: %#v", metric.Name, metric.Data)
		}
	}
}

func TestRecordNativeResponsesStreamTimes_FirstTokenIsTimeToFirstOutput(t *testing.T) {
	reader := sdkmetric.NewManualReader()
	meterProvider := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	previous := otel.GetMeterProvider()
	otel.SetMeterProvider(meterProvider)
	t.Cleanup(func() {
		otel.SetMeterProvider(previous)
		_ = meterProvider.Shutdown(context.Background())
	})

	handlers := NewHandlers(config.Default(), &stubResponsesProvider{}, nil).AsResponsesHandlers()
	c := NewGatewayContext(echo.New().NewContext(
		httptest.NewRequest(http.MethodPost, "/v1/responses", nil), httptest.NewRecorder()))
	start := time.Now().Add(-time.Second)
	stream := nativeResponsesStream{
		terminal:    &nativeResponsesTerminal{},
		firstOutput: start.Add(250 * time.Millisecond),
	}

	handlers.recordNativeResponsesStreamTimes(c, start, stream, nil)

	sums := map[string]float64{}
	for _, metric := range collectMetrics(t, reader) {
		histogram, ok := metric.Data.(metricdata.Histogram[float64])
		if !ok || len(histogram.DataPoints) != 1 || histogram.DataPoints[0].Count != 1 {
			continue
		}
		sums[metric.Name] = histogram.DataPoints[0].Sum
	}
	if got := sums["llm_api_gateway_stream_first_token_seconds"]; got != 0.25 {
		t.Fatalf("first token = %v s, want 0.25 s (sums %v)", got, sums)
	}
	if got := sums["llm_api_gateway_stream_duration_seconds"]; got < 1 {
		t.Fatalf("stream duration = %v s, want at least 1 s (sums %v)", got, sums)
	}
}

// flushTimingWriter records when Flush starts and returns only after the clock
// has moved, so a time read after the relay is later than flushStarted.
type flushTimingWriter struct {
	strings.Builder
	flushStarted time.Time
}

func (w *flushTimingWriter) Flush() {
	if !w.flushStarted.IsZero() {
		return
	}
	w.flushStarted = time.Now()
	for !time.Now().After(w.flushStarted) {
		runtime.Gosched()
	}
}

func TestConsumeNativeResponsesSSE_FirstOutputIsReadBeforeClientFlush(t *testing.T) {
	upstream := "event: response.output_text.delta\n" +
		`data: {"type":"response.output_text.delta","sequence_number":1,"delta":"Hi"}` + "\n\n"
	writer := &flushTimingWriter{}

	stream, err := consumeNativeResponsesSSE(strings.NewReader(upstream), writer)
	if err != nil {
		t.Fatalf("consumeNativeResponsesSSE() error = %v", err)
	}
	if writer.flushStarted.IsZero() || stream.firstOutput.IsZero() {
		t.Fatalf("flushStarted = %v, firstOutput = %v; want both set", writer.flushStarted, stream.firstOutput)
	}
	if stream.firstOutput.After(writer.flushStarted) {
		t.Fatalf("firstOutput %v is after the client flush started at %v", stream.firstOutput, writer.flushStarted)
	}
}
