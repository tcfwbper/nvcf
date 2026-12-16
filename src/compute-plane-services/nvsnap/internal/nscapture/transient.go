// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nscapture

import (
	"context"
	"errors"
	"io"
	"net"
	"syscall"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
)

// ErrTransient marks an error its maker knows may pass (a deadline of one
// call, not of the caller's context): TransientAPIError reports it.
var ErrTransient = errors.New("may pass")

// TransientAPIError reports whether err is a Kubernetes API call failing
// for a reason that may pass: throttled (429), the server unavailable,
// timing out or failing internally (5xx), or the connection timing out or
// reset. A refusal (not found, forbidden, invalid, a conflict) is not,
// nor is a context that ended: the caller decides on those. An error
// wrapping ErrTransient is.
func TransientAPIError(err error) bool {
	if errors.Is(err, ErrTransient) {
		return true
	}
	if err == nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	if apierrors.IsTooManyRequests(err) || apierrors.IsServerTimeout(err) || apierrors.IsTimeout(err) ||
		apierrors.IsServiceUnavailable(err) || apierrors.IsInternalError(err) || apierrors.IsUnexpectedServerError(err) {
		return true
	}
	if errors.Is(err, syscall.ECONNRESET) || errors.Is(err, syscall.ECONNREFUSED) || errors.Is(err, io.ErrUnexpectedEOF) {
		return true
	}
	var ne net.Error
	return errors.As(err, &ne) && ne.Timeout()
}
