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

package audit

import (
	"io"
	"os"
	"time"

	"github.com/google/uuid"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
)

type AuditLevel zapcore.Level

func (l AuditLevel) String() string                   { return "audit" }
func (l AuditLevel) CapitalString() string            { return "AUDIT" }
func (l AuditLevel) MarshalText() ([]byte, error)     { return []byte(l.String()), nil }
func (l *AuditLevel) UnmarshalText(text []byte) error { return nil }
func (l *AuditLevel) Set(s string) error              { return l.UnmarshalText([]byte(s)) }
func (l *AuditLevel) Get() interface{}                { return *l }
func (l AuditLevel) Enabled(_ zapcore.Level) bool     { return true }

const auditLevel AuditLevel = AuditLevel(zapcore.FatalLevel + 1)

func AuditLevelEncoder(lvl zapcore.Level, enc zapcore.PrimitiveArrayEncoder) {
	enc.AppendString(auditLevel.CapitalString())
}

type logAuditor struct {
	logger *zap.Logger
}

// NewLogAuditor returns an auditor that writes one JSON line per event to stdout.
// It generates missing event IDs and timestamps. Callers supply redacted fields.
func NewLogAuditor() Auditor {
	return newLogAuditor(os.Stdout)
}

func newLogAuditor(w io.Writer) Auditor {
	cfg := zap.NewProductionEncoderConfig()
	cfg.EncodeLevel = AuditLevelEncoder
	cfg.EncodeTime = func(t time.Time, enc zapcore.PrimitiveArrayEncoder) {
		zapcore.ISO8601TimeEncoder(t.UTC(), enc)
	}
	logSyncer := zapcore.Lock(zapcore.AddSync(w))
	core := zapcore.NewCore(zapcore.NewJSONEncoder(cfg), logSyncer, zapcore.InfoLevel)
	return &logAuditor{logger: zap.New(core)}
}

func (l *logAuditor) RecordEvent(payload *AuditPayload) {
	l.logger.Info("[AUDIT] AuditEvent", zap.Any("payload", payload.forLog()))
}

func (p *AuditPayload) forLog() *AuditPayload {
	if p == nil {
		return nil
	}
	event := *p
	if event.ID == "" {
		event.ID = uuid.NewString()
	}
	if event.Timestamp.IsZero() {
		event.Timestamp = time.Now()
	}
	event.Timestamp = event.Timestamp.UTC()
	return &event
}
