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

// Package tracing wires OpenTelemetry into NvSnap binaries.
//
// Default is no-op: if OTEL_EXPORTER_OTLP_ENDPOINT is unset, Init
// returns a working tracer provider that drops all spans. Production
// gets zero impact unless the operator opts in by setting the env var
// (or the Helm chart wires it for them).
//
// When enabled, spans are exported via OTLP/gRPC to the configured
// collector (typically Jaeger's collector deployed in the same
// cluster).
package tracing

import (
	"context"
	"fmt"
	"os"
	"slices"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/redact"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracegrpc"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.26.0"
	"go.opentelemetry.io/otel/trace"
)

// TracerName is the instrumentation scope name used by NvSnap spans.
// Pass to otel.Tracer() so spans show up under a consistent name in
// the Jaeger UI.
const TracerName = "nvsnap"

// Init configures the global tracer provider. Returns a shutdown
// function the caller must invoke before exit to flush buffered
// spans. shutdown is always safe to call (no-op when tracing was
// never enabled).
//
// serviceName flows through to resource attributes so Jaeger groups
// spans per binary (nvsnap-agent, nvsnap-server, …).
func Init(ctx context.Context, serviceName string) (shutdown func(context.Context) error, err error) {
	endpoint := os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
	if endpoint == "" {
		// No-op shutdown. The default global tracer provider already
		// drops all spans, so we don't need to install our own.
		return func(context.Context) error { return nil }, nil
	}

	res, err := resource.New(ctx,
		resource.WithAttributes(
			semconv.ServiceName(serviceName),
			semconv.ServiceVersion(os.Getenv("NVSNAP_VERSION")),
		),
		resource.WithFromEnv(),
		resource.WithProcess(),
		resource.WithHost(),
	)
	if err != nil {
		return nil, fmt.Errorf("build OTel resource: %w", err)
	}

	// OTLP/gRPC. WithInsecure because the collector is in-cluster — no
	// public exposure. TLS would need cert plumbing that buys nothing
	// here.
	exporter, err := otlptrace.New(ctx,
		otlptracegrpc.NewClient(
			otlptracegrpc.WithEndpoint(endpoint),
			otlptracegrpc.WithInsecure(),
		),
	)
	if err != nil {
		return nil, fmt.Errorf("create OTLP exporter: %w", err)
	}

	tp := newProvider(exporter, res)
	otel.SetTracerProvider(tp)
	otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(
		propagation.TraceContext{},
		propagation.Baggage{},
	))

	return tp.Shutdown, nil
}

// newProvider is the tracer provider that exports to exporter, every span
// redacted (redactingExporter).
func newProvider(exporter sdktrace.SpanExporter, res *resource.Resource) *sdktrace.TracerProvider {
	return sdktrace.NewTracerProvider(
		sdktrace.WithBatcher(redactingExporter{exporter},
			sdktrace.WithBatchTimeout(5*time.Second),
		),
		// Its attributes (OTEL_RESOURCE_ATTRIBUTES among them) are
		// exported with every span: redacted too.
		sdktrace.WithResource(resource.NewWithAttributes(res.SchemaURL(), redactAttributes(res.Attributes())...)),
		// AlwaysSample for now — checkpoint/restore are infrequent
		// enough that we want every trace. Move to ParentBased +
		// TraceIDRatio if span volume becomes a concern.
		sdktrace.WithSampler(sdktrace.AlwaysSample()),
	)
}

// Tracer returns the named NvSnap tracer. Use this everywhere a span is
// started so the instrumentation-scope name stays consistent.
func Tracer() trace.Tracer {
	return otel.Tracer(TracerName)
}

// ContextFromEnv reads a W3C traceparent from the OTEL_TRACE_PARENT env
// var and returns a context carrying that parent. When the env var is
// unset (or malformed) the original context is returned unchanged — the
// caller's spans become independent roots.
//
// Used to bridge the agent → restore-pod process boundary: the
// agent stamps `OTEL_TRACE_PARENT=<traceparent>` into the placeholder
// pod's env, the restored side extracts it on startup so its spans
// nest under the agent's `restore.full` span.
func ContextFromEnv(ctx context.Context) context.Context {
	tp := os.Getenv("OTEL_TRACE_PARENT")
	if tp == "" {
		return ctx
	}
	prop := propagation.TraceContext{}
	carrier := propagation.MapCarrier{"traceparent": tp}
	if ts := os.Getenv("OTEL_TRACE_STATE"); ts != "" {
		carrier["tracestate"] = ts
	}
	return prop.Extract(ctx, carrier)
}

// InjectTraceparent serializes the active span's context to W3C
// traceparent + tracestate strings suitable for injection into env
// vars. Returns empty strings when there's no active span. Pair with
// ContextFromEnv on the receiving side.
func InjectTraceparent(ctx context.Context) (traceparent, tracestate string) {
	prop := propagation.TraceContext{}
	carrier := propagation.MapCarrier{}
	prop.Inject(ctx, carrier)
	return carrier["traceparent"], carrier["tracestate"]
}

// redactingExporter exports spans redacted (internal/redact): their
// names, status, attributes, events (names and attributes) and links'
// attributes; an attribute keyed by a secret's name is replaced whole. span.RecordError and
// SetStatus(codes.Error, err.Error()) put an error's text there, which can
// name a signed URL or a token; redacting at export covers every span.
type redactingExporter struct{ sdktrace.SpanExporter }

func (e redactingExporter) ExportSpans(ctx context.Context, spans []sdktrace.ReadOnlySpan) error {
	out := make([]sdktrace.ReadOnlySpan, len(spans))
	for i, s := range spans {
		out[i] = redactedSpan{s}
	}
	return e.SpanExporter.ExportSpans(ctx, out)
}

// redactedSpan is a span whose text is redacted as it is read.
type redactedSpan struct{ sdktrace.ReadOnlySpan }

func (s redactedSpan) Status() sdktrace.Status {
	st := s.ReadOnlySpan.Status()
	st.Description = redact.String(st.Description)
	return st
}

func (s redactedSpan) Name() string { return redact.String(s.ReadOnlySpan.Name()) }

func (s redactedSpan) Attributes() []attribute.KeyValue {
	return redactAttributes(s.ReadOnlySpan.Attributes())
}

func (s redactedSpan) Events() []sdktrace.Event {
	events := slices.Clone(s.ReadOnlySpan.Events())
	for i := range events {
		events[i].Name = redact.String(events[i].Name)
		events[i].Attributes = redactAttributes(events[i].Attributes)
	}
	return events
}

func (s redactedSpan) Links() []sdktrace.Link {
	links := slices.Clone(s.ReadOnlySpan.Links())
	for i := range links {
		links[i].Attributes = redactAttributes(links[i].Attributes)
	}
	return links
}

// redactAttributes is kvs with their keys, string and string-slice values
// redacted.
func redactAttributes(kvs []attribute.KeyValue) []attribute.KeyValue {
	out := make([]attribute.KeyValue, len(kvs))
	for i, kv := range kvs {
		key := string(kv.Key)
		kv.Key = attribute.Key(redact.String(key))
		if redact.SecretName(key) {
			kv.Value = attribute.StringValue(redact.Mark)
			out[i] = kv
			continue
		}
		switch kv.Value.Type() {
		case attribute.STRING:
			kv.Value = attribute.StringValue(redact.String(kv.Value.AsString()))
		case attribute.STRINGSLICE:
			kv.Value = attribute.StringSliceValue(redact.StringSlice(kv.Value.AsStringSlice()))
		}
		out[i] = kv
	}
	return out
}
