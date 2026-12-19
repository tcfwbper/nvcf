// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::time::Duration;

use tokio::time::Instant;

/// Logs at warn when `$warn` is true, and at info otherwise.
macro_rules! warn_or_info {
    ($warn:expr, $($fields:tt)*) => {
        if $warn {
            tracing::warn!($($fields)*);
        } else {
            tracing::info!($($fields)*);
        }
    };
}

mod client;
mod discovery;
mod grpc_endpoint;
mod reverse_tunnel;
mod router_stream;
mod state;
#[cfg(test)]
mod tests;
mod topology;
mod types;
mod urls;

pub use client::InferenceServerRegistrationClient;
pub use types::{ClientError, InferenceServerRegistrationConfig};

use urls::normalize_addr;

const REVERSE_TUNNEL_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
// Bounds the TCP connect of registration and discovery gRPC channels.
const GRPC_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Default bound on the wait to open a Stargate discovery watch or to receive
/// its next snapshot. Routers send a snapshot every 5 to 6 s by default, so
/// this tolerates about two missed heartbeats.
pub const DEFAULT_WATCH_IDLE_TIMEOUT: Duration = Duration::from_secs(15);
/// Default bound on the wait to open a registration stream, or for its router
/// to ack an update, before Pylon reconnects the stream. A router acks each
/// update it applies, after it waits up to its reverse tunnel connect timeout
/// (10 s by default) for the tunnel and up to 30 s for an RTT probe, so this
/// leaves room above that.
pub const DEFAULT_REGISTRATION_ACK_TIMEOUT: Duration = Duration::from_secs(60);
// Routers keep sending requests until they see the registration close, so a
// stopping reverse tunnel keeps accepting streams this long after the close.
const REVERSE_TUNNEL_ACCEPT_WINDOW: Duration = Duration::from_secs(2);
// A relay in front of the router acknowledges response bytes before it passes
// them on and drops them when the tunnel closes, so a drained tunnel stays open
// this long after its last request.
pub(crate) const REVERSE_TUNNEL_CLOSE_LINGER: Duration = Duration::from_secs(1);
// Bounds the wait for routers to get the close of the tunnels a timed-out
// drain leaves open. With the close linger before it, closing takes up to 2 s
// and runs alongside Pylon's other shutdown steps, inside the 5 s Pylon needs
// after the drain.
const TUNNEL_CLOSE_FLUSH_TIMEOUT: Duration = Duration::from_secs(1);
/// Default bound on the wait for in-flight requests when Pylon shuts down.
/// Pylon needs up to 5 s more to stop, so the worker pod termination grace
/// period must be at least this bound plus 5 s, which is longer than the
/// Kubernetes default of 30 s.
pub const DEFAULT_SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(90);

// Routers publish themselves in discovery while they warm up, so Pylon can
// dial a new router a moment before it accepts. A router's connect failures
// log at info until it has been failing this long.
const CONNECT_FAILURE_WARN_AFTER: Duration = Duration::from_secs(10);

/// When the current run of failed connects to one router started.
#[derive(Debug, Default)]
struct ConnectFailures {
    since: Option<Instant>,
}

impl ConnectFailures {
    /// Records a failed connect. Returns whether it should log as a warning:
    /// the router has been failing for at least `CONNECT_FAILURE_WARN_AFTER`.
    fn failed(&mut self) -> bool {
        let since = *self.since.get_or_insert_with(Instant::now);
        since.elapsed() >= CONNECT_FAILURE_WARN_AFTER
    }

    fn connected(&mut self) {
        self.since = None;
    }
}

/// A timeout too large to represent as an instant waits without a bound.
fn deadline_after(timeout: Option<Duration>) -> Option<Instant> {
    timeout.and_then(|timeout| Instant::now().checked_add(timeout))
}

/// Returns `None` when the deadline passes before the future completes.
async fn within_deadline<T>(
    deadline: Option<Instant>,
    future: impl Future<Output = T>,
) -> Option<T> {
    match deadline {
        Some(deadline) => tokio::time::timeout_at(deadline, future).await.ok(),
        None => Some(future.await),
    }
}
