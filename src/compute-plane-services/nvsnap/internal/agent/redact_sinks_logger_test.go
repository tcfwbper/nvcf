// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"io"

	"github.com/sirupsen/logrus"
)

// sinkLogger is the agent's logger as New builds it, writing to w.
func sinkLogger(w io.Writer) *logrus.Logger {
	l := newAgentLogger()
	l.SetOutput(w)
	return l
}
