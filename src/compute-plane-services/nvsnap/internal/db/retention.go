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

package db

import (
	"context"
	"database/sql"
	"fmt"
	"time"
)

// CreateRetentionPolicy inserts a new retention policy.
func (d *DB) CreateRetentionPolicy(p *RetentionPolicy) error {
	now := time.Now().UTC().Format(time.RFC3339)
	result, err := d.w.Exec(`INSERT INTO retention_policies
		(name, namespace, workload_type, max_count, max_age_hours, max_total_bytes, enabled, created_at, updated_at)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		p.Name, p.Namespace, p.WorkloadType, p.MaxCount, p.MaxAgeHours, p.MaxTotalBytes,
		boolToInt(p.Enabled), now, now,
	)
	if err != nil {
		return err
	}
	id, _ := result.LastInsertId()
	p.ID = id
	return nil
}

// UpdateRetentionPolicy updates an existing retention policy.
func (d *DB) UpdateRetentionPolicy(p *RetentionPolicy) error {
	now := time.Now().UTC().Format(time.RFC3339)
	_, err := d.w.Exec(`UPDATE retention_policies
		SET namespace = ?, workload_type = ?, max_count = ?, max_age_hours = ?,
		    max_total_bytes = ?, enabled = ?, updated_at = ?
		WHERE id = ?`,
		p.Namespace, p.WorkloadType, p.MaxCount, p.MaxAgeHours, p.MaxTotalBytes,
		boolToInt(p.Enabled), now, p.ID,
	)
	return err
}

// GetRetentionPolicy returns a single retention policy by ID.
func (d *DB) GetRetentionPolicy(id int64) (*RetentionPolicy, error) {
	row := d.db.QueryRow(`SELECT id, name, namespace, workload_type,
		max_count, max_age_hours, max_total_bytes, enabled, created_at, updated_at
		FROM retention_policies WHERE id = ?`, id)
	return scanRetentionPolicy(row)
}

// ListRetentionPolicies returns all retention policies.
func (d *DB) ListRetentionPolicies() ([]RetentionPolicy, error) {
	rows, err := d.db.Query(`SELECT id, name, namespace, workload_type,
		max_count, max_age_hours, max_total_bytes, enabled, created_at, updated_at
		FROM retention_policies ORDER BY name`)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()

	var result []RetentionPolicy
	for rows.Next() {
		var p RetentionPolicy
		var enabled int
		var createdAt, updatedAt string
		if err := rows.Scan(&p.ID, &p.Name, &p.Namespace, &p.WorkloadType,
			&p.MaxCount, &p.MaxAgeHours, &p.MaxTotalBytes, &enabled, &createdAt, &updatedAt); err != nil {
			return nil, err
		}
		p.Enabled = enabled != 0
		p.CreatedAt, _ = parseTime(createdAt)
		p.UpdatedAt, _ = parseTime(updatedAt)
		result = append(result, p)
	}
	return result, rows.Err()
}

// DeleteRetentionPolicy removes a retention policy by ID.
func (d *DB) DeleteRetentionPolicy(id int64) error {
	_, err := d.w.Exec("DELETE FROM retention_policies WHERE id = ?", id)
	return err
}

// FindExpiredCheckpoints returns checkpoint IDs that violate the given policy.
func (d *DB) FindExpiredCheckpoints(p *RetentionPolicy) ([]Checkpoint, error) {
	if p.MaxAgeHours <= 0 && p.MaxCount <= 0 && p.MaxTotalBytes <= 0 {
		return nil, nil
	}
	// Preview and enforcement share one ordered snapshot. The id breaks
	// ties for rows captured in the same second. Deduplication below
	// compares parsed timestamps (including sub-second precision).
	rows, err := d.db.QueryContext(context.Background(), "SELECT "+checkpointColumns+`
 FROM checkpoints WHERE status='Completed'
 AND (?='*' OR namespace=?) AND (?='*' OR workload_type=?)
 ORDER BY id DESC`, p.Namespace, p.Namespace, p.WorkloadType, p.WorkloadType)
	if err != nil {
		return nil, err
	}
	defer func() { _ = rows.Close() }()
	var candidates []Checkpoint
	for rows.Next() {
		c, err := scanCheckpointRow(rows)
		if err != nil {
			return nil, err
		}
		candidates = append(candidates, *c)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	var expired []Checkpoint
	now := time.Now().UTC()
	remaining := p.MaxTotalBytes
	ordered := DedupeCheckpointsByHash(candidates)
	for i := range ordered {
		c := &ordered[i]
		// Keep the newest prefix which fits every bound. Subtract
		// instead of adding sizes so an overflow cannot bypass a limit.
		tooOld := p.MaxAgeHours > 0 && now.Sub(c.CreatedAt).Hours() > float64(p.MaxAgeHours)
		overCount := p.MaxCount > 0 && i >= p.MaxCount
		overBytes := p.MaxTotalBytes > 0 && (remaining < 0 || c.CheckpointSize > remaining)
		if tooOld || overCount || overBytes {
			expired = append(expired, *c)
			if overBytes {
				remaining = -1
			}
			continue
		}
		if p.MaxTotalBytes > 0 && c.CheckpointSize > 0 {
			remaining -= c.CheckpointSize
		}
	}
	return expired, nil
}

func scanRetentionPolicy(row *sql.Row) (*RetentionPolicy, error) {
	var p RetentionPolicy
	var enabled int
	var createdAt, updatedAt string
	err := row.Scan(&p.ID, &p.Name, &p.Namespace, &p.WorkloadType,
		&p.MaxCount, &p.MaxAgeHours, &p.MaxTotalBytes, &enabled, &createdAt, &updatedAt)
	if err != nil {
		if err == sql.ErrNoRows {
			return nil, fmt.Errorf("retention policy not found")
		}
		return nil, err
	}
	p.Enabled = enabled != 0
	p.CreatedAt, _ = parseTime(createdAt)
	p.UpdatedAt, _ = parseTime(updatedAt)
	return &p, nil
}
