// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package webhook

import (
	"fmt"
	"os"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
)

// TestMain reads metrics as soon as they are observed: no first-sight hold
// (first_sight.go), which first_sight_test.go tests on its own.
func TestMain(m *testing.M) {
	metrics.SetFirstSightHold(0)
	// Two admission patches that set one key to different values are a
	// bug: fail the test that makes them.
	metaConflict = func(path, first, second string) {
		panic(fmt.Sprintf("admission patches set %s to %q and then %q", path, first, second))
	}
	os.Exit(m.Run())
}
