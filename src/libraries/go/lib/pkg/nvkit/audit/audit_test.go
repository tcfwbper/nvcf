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
	"bytes"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

func TestNewNoopAuditor(t *testing.T) {
	auditor := NewNoopAuditor()
	assert.NotNil(t, auditor)
	auditor.RecordEvent(&AuditPayload{
		Timestamp: time.Now(),
		Operation: "test-op",
		Summary:   "test summary",
	})
}

func TestNewLogAuditor(t *testing.T) {
	assert.NotNil(t, NewLogAuditor())
}

func TestLogAuditorOmitsUnsetFields(t *testing.T) {
	var out bytes.Buffer
	newLogAuditor(&out).RecordEvent(&AuditPayload{Operation: "create"})

	event := decodeAuditPayload(t, out.Bytes())
	assert.Equal(t, "create", event["operation"])
	assert.NotEmpty(t, event["id"])
	assert.NotContains(t, event, "nspectId")
	assert.NotContains(t, event, "result")
}

func TestAuditLevel_String(t *testing.T) {
	assert.Equal(t, "audit", auditLevel.String())
	assert.Equal(t, "AUDIT", auditLevel.CapitalString())
}

func TestAuditLevel_MarshalText(t *testing.T) {
	data, err := auditLevel.MarshalText()
	require.NoError(t, err)
	assert.Equal(t, "audit", string(data))
}

func TestAuditLevel_UnmarshalText(t *testing.T) {
	var l AuditLevel
	err := (&l).UnmarshalText([]byte("audit"))
	assert.NoError(t, err)
	assert.Equal(t, "audit", l.String())
}

func TestAuditLevel_SetAndGet(t *testing.T) {
	var l AuditLevel
	err := (&l).Set("audit")
	assert.NoError(t, err)
	// Get() returns the level value; verify its string representation equals the set string.
	assert.Equal(t, "audit", l.String())
	assert.Equal(t, l, l.Get().(AuditLevel))
}

func TestAuditLevel_EnabledAtLevel0(t *testing.T) {
	// zapcore.DebugLevel == 0; AuditLevel.Enabled always returns true regardless of the level.
	const level0 = 0
	assert.True(t, auditLevel.Enabled(level0))
}

func TestNoopAuditor_RecordEventNil(t *testing.T) {
	auditor := &NoopAuditor{}
	auditor.RecordEvent(&AuditPayload{})
}

func TestLogAuditorRecordEvent(t *testing.T) {
	var out bytes.Buffer
	payload := AuditPayload{
		Timestamp:     time.Date(2026, 1, 2, 3, 4, 5, 0, time.FixedZone("MST", -7*60*60)),
		ID:            "event-2",
		ParentAuditID: "event-1",
		NSpectID:      "service-1",
		MachineID:     "host-1",
		Type:          "admin",
		Operation:     "update",
		ActorID:       "admin-1",
		SubjectID:     "user-2",
		ObjectID:      "resource-3",
		Result:        "success",
		Summary:       "updated \"resource\"\ncompleted",
	}
	original := payload
	newLogAuditor(&out).RecordEvent(&payload)
	assert.Equal(t, original, payload)
	assert.Subset(t, decodeAuditPayload(t, out.Bytes()), map[string]any{
		"timestamp":     "2026-01-02T10:04:05Z",
		"id":            "event-2",
		"parentAuditId": "event-1",
		"nspectId":      "service-1",
		"machineId":     "host-1",
		"type":          "admin",
		"operation":     "update",
		"actorId":       "admin-1",
		"subjectId":     "user-2",
		"objectId":      "resource-3",
		"result":        "success",
		"summary":       payload.Summary,
	})
}

func decodeAuditPayload(t *testing.T, out []byte) map[string]any {
	t.Helper()
	require.Equal(t, 1, bytes.Count(out, []byte("\n")))
	var entry struct {
		Level   string         `json:"level"`
		Time    time.Time      `json:"ts"`
		Message string         `json:"msg"`
		Payload map[string]any `json:"payload"`
	}
	require.NoError(t, json.Unmarshal(out, &entry))
	assert.Equal(t, "AUDIT", entry.Level)
	assert.False(t, entry.Time.IsZero())
	assert.Equal(t, time.UTC, entry.Time.Location())
	assert.Equal(t, "[AUDIT] AuditEvent", entry.Message)
	return entry.Payload
}

func TestLogAuditorGeneratesDistinctEventIDs(t *testing.T) {
	var out bytes.Buffer
	auditor := newLogAuditor(&out)
	payload := AuditPayload{Operation: "authenticate", Result: "failure"}
	original := payload
	const count = 200
	start := time.Now()
	for range count {
		auditor.RecordEvent(&payload)
	}
	end := time.Now()
	assert.Equal(t, original, payload)
	require.Equal(t, count, bytes.Count(out.Bytes(), []byte("\n")))
	ids := make(map[string]bool)
	for line := range strings.Lines(out.String()) {
		var entry AuditLog
		require.NoError(t, json.Unmarshal([]byte(line), &entry))
		event := entry.Payload
		require.NoError(t, uuid.Validate(event.ID))
		assert.False(t, ids[event.ID], "reused audit ID %s", event.ID)
		ids[event.ID] = true
		assert.WithinRange(t, event.Timestamp, start, end)
		assert.Equal(t, time.UTC, event.Timestamp.Location())
		assert.Empty(t, event.ActorID)
		assert.Empty(t, event.MachineID)
		assert.Equal(t, "failure", event.Result)
	}
}

func TestAuditLevelEncoder(t *testing.T) {
	// AuditLevelEncoder encodes levels as the audit level string.
	// Verify via the level encoder set on the logAuditor's zap config.
	enc := &testPrimitiveEncoder{}
	AuditLevelEncoder(zapcore.InfoLevel, enc)
	assert.Equal(t, []string{"AUDIT"}, enc.strings)
}

// testPrimitiveEncoder is a minimal zapcore.PrimitiveArrayEncoder for tests.
type testPrimitiveEncoder struct {
	strings []string
}

func (e *testPrimitiveEncoder) AppendBool(_ bool)             {}
func (e *testPrimitiveEncoder) AppendByteString(_ []byte)     {}
func (e *testPrimitiveEncoder) AppendComplex128(_ complex128) {}
func (e *testPrimitiveEncoder) AppendComplex64(_ complex64)   {}
func (e *testPrimitiveEncoder) AppendFloat64(_ float64)       {}
func (e *testPrimitiveEncoder) AppendFloat32(_ float32)       {}
func (e *testPrimitiveEncoder) AppendInt(_ int)               {}
func (e *testPrimitiveEncoder) AppendInt64(_ int64)           {}
func (e *testPrimitiveEncoder) AppendInt32(_ int32)           {}
func (e *testPrimitiveEncoder) AppendInt16(_ int16)           {}
func (e *testPrimitiveEncoder) AppendInt8(_ int8)             {}
func (e *testPrimitiveEncoder) AppendString(s string)         { e.strings = append(e.strings, s) }
func (e *testPrimitiveEncoder) AppendUint(_ uint)             {}
func (e *testPrimitiveEncoder) AppendUint64(_ uint64)         {}
func (e *testPrimitiveEncoder) AppendUint32(_ uint32)         {}
func (e *testPrimitiveEncoder) AppendUint16(_ uint16)         {}
func (e *testPrimitiveEncoder) AppendUint8(_ uint8)           {}
func (e *testPrimitiveEncoder) AppendUintptr(_ uintptr)       {}
