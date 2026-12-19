// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package tracing

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/sdk/resource"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
)

// A span leaves the agent redacted: its status, its error events (an
// error's text, as span.RecordError and SetStatus(err.Error()) put it)
// and its string attributes. A signed URL in an error is cut to its path.
func TestProviderRedactsSpans(t *testing.T) {
	exp := tracetest.NewInMemoryExporter()
	res := resource.NewSchemaless(attribute.String("service.name", "nvsnap-agent"), attribute.String("deploy.url", "https://h/r?sig="+strings.Join([]string{"RESSIG", "synth0123"}, "")))
	tp := newProvider(exp, res)
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = tp.Shutdown(ctx)
	})
	secret := "https://h/b.tar?sig=" + strings.Join([]string{"SPANSIG", "synth0123"}, "")
	_, span := tp.Tracer(TracerName).Start(context.Background(), "fetch")
	err := errors.New("fetch " + secret)
	span.RecordError(err)
	span.SetStatus(codes.Error, err.Error())
	span.SetAttributes(attribute.String("url", secret), attribute.StringSlice("urls", []string{"ok", secret}), attribute.Int("n", 3))
	span.End()
	if err := tp.ForceFlush(context.Background()); err != nil {
		t.Fatal(err)
	}
	spans := exp.GetSpans()
	if len(spans) != 1 {
		t.Fatalf("%d spans exported, want 1", len(spans))
	}
	out := fmt.Sprintf("%+v %v", spans[0], spans[0].Resource.Attributes())
	if strings.Contains(out, "SPANSIG") || strings.Contains(out, "RESSIG") || !strings.Contains(out, "nvsnap-agent") {
		t.Errorf("a span left with a secret: %s", out)
	}
	if !strings.Contains(spans[0].Status.Description, "https://h/b.tar?[REDACTED]") || len(spans[0].Events) != 1 {
		t.Errorf("the span lost its status or its error: %s", out)
	}
}

// Every text a span exports is redacted: its name, its events' names, its
// links' attributes, an attribute keyed by a secret's name, besides its
// status, attributes and errors.
func TestProviderRedactsEverySpanText(t *testing.T) {
	exp := tracetest.NewInMemoryExporter()
	tp := newProvider(exp, resource.Empty())
	t.Cleanup(func() { _ = tp.Shutdown(context.Background()) })
	tr := tp.Tracer("p")
	_, other := tr.Start(context.Background(), "other")
	_, s := tr.Start(context.Background(), "span hf_QzNameAAAAAAAAAAAAAAAAAAAA password=QzSpanName9",
		trace.WithLinks(trace.Link{SpanContext: other.SpanContext(), Attributes: []attribute.KeyValue{attribute.String("u", "https://u:QzLinkPw9@h/")}}))
	s.SetAttributes(attribute.String("hf_token", "QzKeyedVal9"), attribute.String("url", "https://u:QzAttrPw9@h/"))
	s.SetAttributes(attribute.String("cmd", "tool --auth-type Basic --password QzBasic9"),
		attribute.String("env", "DB_PASSWORD=&QzEnv9"), attribute.String("HF_TOKEN=;QzKey9", "dynamic-key"),
		attribute.StringSlice("args", []string{" --token\t", "QzArg9"}))
	s.SetAttributes(attribute.String("json", `{"name":"API_KEY","value":"QzNamed9"}`))
	s.RecordError(errors.New("request failed: X-API-Key: first,QzTail9"))
	s.AddEvent("event password=QzEventName9")
	s.RecordError(errors.New("exec failed: tool --scheme Bearer --token QzBearer9"))
	s.RecordError(errors.New("dial https://u:QzErrPw9@h/"))
	s.SetStatus(codes.Error, "DB_PASSWORD=Ab;cdQzStatus9")
	s.End()
	other.End()
	if err := tp.ForceFlush(context.Background()); err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	for _, sp := range exp.GetSpans() {
		fmt.Fprintf(&b, "%s %v %s\n", sp.Name, sp.Attributes, sp.Status.Description)
		for _, e := range sp.Events {
			fmt.Fprintf(&b, "%s %v\n", e.Name, e.Attributes)
		}
		for _, l := range sp.Links {
			fmt.Fprintf(&b, "%v\n", l.Attributes)
		}
	}
	for _, secret := range []string{"QzNameAAAA", "QzSpanName9", "QzLinkPw9", "QzKeyedVal9", "QzAttrPw9", "QzEventName9", "QzErrPw9", "QzStatus9", "QzBasic9", "QzEnv9", "QzArg9", "QzBearer9", "QzKey9", "QzNamed9", "QzTail9"} {
		if strings.Contains(b.String(), secret) {
			t.Errorf("a span exports %s:\n%s", secret, b.String())
		}
	}
}

func TestProviderRedactsArgv(t *testing.T) {
	exp := tracetest.NewInMemoryExporter()
	tp := newProvider(exp, resource.Empty())
	t.Cleanup(func() { _ = tp.Shutdown(context.Background()) })
	_, s := tp.Tracer("p").Start(context.Background(), "diagnostic")
	args := []string{"--password", "QzValue1", "--token=x QzValue2", "--user", "alice", "--api-key=", "QzValue3"}
	s.SetAttributes(attribute.StringSlice("args", args))
	s.End()
	if err := tp.ForceFlush(context.Background()); err != nil {
		t.Fatal(err)
	}
	spans := exp.GetSpans()
	if len(spans) != 1 || len(spans[0].Attributes) != 1 {
		t.Fatalf("unexpected spans: %+v", spans)
	}
	got := spans[0].Attributes[0].Value.AsStringSlice()
	if strings.Join(got, "|") != "--password|[REDACTED]|--token=[REDACTED]|--user|alice|--api-key=[REDACTED]|[REDACTED]" {
		t.Errorf("span arguments %+v", got)
	}
}

func TestProviderMasksQuotedJSONErrors(t *testing.T) {
	exp := tracetest.NewInMemoryExporter()
	tp := newProvider(exp, resource.Empty())
	t.Cleanup(func() { _ = tp.Shutdown(context.Background()) })
	_, span := tp.Tracer(TracerName).Start(context.Background(), "upload")
	body := `{"user":"me","password":"QzPrivate42","state":"denied"}`
	err := fmt.Errorf("response %q", body)
	span.RecordError(err)
	span.SetStatus(codes.Error, err.Error())
	span.SetAttributes(attribute.String("body", fmt.Sprintf("%q", err.Error())))
	span.End()
	if err := tp.ForceFlush(context.Background()); err != nil {
		t.Fatal(err)
	}
	spans := exp.GetSpans()
	if len(spans) != 1 || len(spans[0].Events) != 1 {
		t.Fatal("expected a span with one error event")
	}
	for _, out := range []string{spans[0].Status.Description, fmt.Sprint(spans[0].Attributes), fmt.Sprint(spans[0].Events[0].Attributes)} {
		if strings.Contains(out, "QzPrivate42") || !strings.Contains(out, "[REDACTED]") || !strings.Contains(out, "denied") {
			t.Errorf("exported unexpected response %q", out)
		}
	}
}
