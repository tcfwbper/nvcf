/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/

package agent

import (
	"net/http"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/report"
)

// cacheRankHandler streams a ready rank of a cache set from this node to
// the agent collecting the set.
func (a *Agent) cacheRankHandler(w http.ResponseWriter, r *http.Request) {
	if a.mvc == nil {
		fail(w, http.StatusServiceUnavailable, codeUnavailable, report.Msg("model volume controller not running"))
		return
	}
	a.mvc.ServeRank(w, r)
}
