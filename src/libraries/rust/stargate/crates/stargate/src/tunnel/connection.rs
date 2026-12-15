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

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::{Result, ensure};
use tokio::sync::watch;

use crate::metrics::StargateMetrics;
use crate::routing_state::{RegistrationGeneration, StargateState};

use super::body::OpenStreamingRequest;
use super::http3::Http3ConnectionHandle;
use super::raw_quic::RawQuicConnectionHandle;
use super::request::OpenTunnelRequest;
use super::webtransport::WebTransportConnectionHandle;

#[derive(Clone)]
pub(super) enum TunnelConnection {
    RawQuic(RawQuicConnectionHandle),
    Http3(Http3ConnectionHandle),
    WebTransport(WebTransportConnectionHandle),
}

pub(crate) struct RegistrationConnections {
    state: watch::Sender<ConnectionState>,
}

#[derive(Debug)]
enum ConnectionState {
    Disconnected,
    Connected(TunnelConnectionSet),
    ReverseInstalling,
    ReverseReplacing(TunnelConnectionSet),
    Retired,
}

pub(super) struct ReverseConnectionInstall {
    registration: Arc<RegistrationGeneration>,
    stale_id: Option<usize>,
    committed: bool,
}

/// Follows one registration's tunnel state from its registration session.
pub(super) struct ConnectionLossWatch {
    state: watch::Receiver<ConnectionState>,
}

impl ConnectionLossWatch {
    /// Resolves while no healthy tunnel is installed. Cancel safe.
    pub(super) async fn lost(&mut self) {
        loop {
            if !self.state.borrow_and_update().is_healthy() {
                return;
            }
            if self.state.changed().await.is_err() {
                // The sender outlives every session; never spin if it does not.
                std::future::pending::<()>().await;
            }
        }
    }
}

impl TunnelConnection {
    pub(super) fn is_healthy(&self) -> bool {
        match self {
            Self::RawQuic(handle) => handle.is_healthy(),
            Self::Http3(handle) => handle.is_healthy(),
            Self::WebTransport(handle) => handle.is_healthy(),
        }
    }

    fn stable_id(&self) -> usize {
        match self {
            Self::RawQuic(handle) => handle.stable_id(),
            Self::Http3(handle) => handle.stable_id(),
            Self::WebTransport(handle) => handle.stable_id(),
        }
    }

    pub(super) async fn open_streaming_request(
        self,
        request: OpenTunnelRequest<'_>,
    ) -> Result<OpenStreamingRequest> {
        match self {
            Self::RawQuic(handle) => handle.open_streaming_request(request).await,
            Self::Http3(handle) => handle.open_streaming_request(request).await,
            Self::WebTransport(handle) => handle.open_streaming_request(request).await,
        }
    }
}

impl RegistrationConnections {
    pub(crate) fn new() -> Self {
        let (state, _) = watch::channel(ConnectionState::Disconnected);
        Self { state }
    }

    pub(super) fn retire(&self) -> bool {
        self.set_if_active(ConnectionState::Retired)
    }

    pub(super) fn is_active(&self) -> bool {
        !matches!(&*self.state.borrow(), ConnectionState::Retired)
    }

    pub(super) fn connection_set(&self) -> Option<TunnelConnectionSet> {
        self.state.borrow().connections().cloned()
    }

    pub(super) fn has_healthy_connection(&self) -> bool {
        self.connection_set().is_some_and(|set| set.is_healthy())
    }

    pub(super) fn watch_loss(&self) -> ConnectionLossWatch {
        ConnectionLossWatch {
            state: self.state.subscribe(),
        }
    }

    pub(super) fn needs_replenishment(&self) -> bool {
        let state = self.state.borrow();
        !matches!(&*state, ConnectionState::Retired)
            && state
                .connections()
                .is_none_or(TunnelConnectionSet::needs_replenishment)
    }

    pub(super) fn install_direct(&self, connections: TunnelConnectionSet) -> bool {
        self.set_if_active(ConnectionState::Connected(connections))
    }

    fn set_if_active(&self, next: ConnectionState) -> bool {
        self.state.send_if_modified(move |state| {
            if matches!(state, ConnectionState::Retired) {
                false
            } else {
                *state = next;
                true
            }
        })
    }

    fn begin_reverse_install(&self) -> bool {
        self.state.send_if_modified(|state| {
            let next = match state {
                ConnectionState::Disconnected => ConnectionState::ReverseInstalling,
                ConnectionState::Connected(connections) => {
                    ConnectionState::ReverseReplacing(connections.clone())
                }
                ConnectionState::ReverseInstalling
                | ConnectionState::ReverseReplacing(_)
                | ConnectionState::Retired => return false,
            };
            *state = next;
            true
        })
    }

    fn finish_reverse_install(
        &self,
        connection: TunnelConnection,
        supports_tunnel_probe: bool,
        stale_id: Option<usize>,
    ) -> bool {
        self.state.send_if_modified(move |state| {
            if !connection.is_healthy() {
                return false;
            }
            match &*state {
                ConnectionState::ReverseInstalling => {}
                ConnectionState::ReverseReplacing(previous)
                    if !previous.is_healthy()
                        || stale_id.is_some_and(|id| previous.contains_stable_id(id)) => {}
                ConnectionState::Disconnected
                | ConnectionState::Connected(_)
                | ConnectionState::ReverseReplacing(_)
                | ConnectionState::Retired => return false,
            }
            *state = ConnectionState::Connected(TunnelConnectionSet::reverse(
                connection,
                supports_tunnel_probe,
            ));
            true
        })
    }

    pub(super) async fn wait_until_removed(&self, stable_id: usize) {
        let mut state = self.state.subscribe();
        // The sender belongs to self, so it cannot close during this wait.
        let _ = state
            .wait_for(|current| {
                current
                    .connections()
                    .is_none_or(|set| !set.contains_stable_id(stable_id))
            })
            .await;
    }

    pub(super) fn remove_connection(&self, stable_id: usize) -> bool {
        self.state.send_if_modified(|state| {
            let next = match state {
                ConnectionState::Connected(connections)
                    if connections.contains_stable_id(stable_id) =>
                {
                    ConnectionState::Disconnected
                }
                ConnectionState::ReverseReplacing(previous)
                    if previous.contains_stable_id(stable_id) =>
                {
                    ConnectionState::ReverseInstalling
                }
                ConnectionState::Disconnected
                | ConnectionState::Connected(_)
                | ConnectionState::ReverseInstalling
                | ConnectionState::ReverseReplacing(_)
                | ConnectionState::Retired => return false,
            };
            *state = next;
            true
        })
    }

    pub(super) async fn wait_for_healthy(&self, timeout: Duration) -> bool {
        let mut state = self.state.subscribe();
        tokio::time::timeout(timeout, async {
            loop {
                {
                    let current = state.borrow_and_update();
                    match &*current {
                        ConnectionState::Retired => return false,
                        current if current.is_healthy() => return true,
                        _ => {}
                    }
                }
                if state.changed().await.is_err() {
                    return false;
                }
            }
        })
        .await
        .unwrap_or(false)
    }

    fn cancel_reverse_install(&self) {
        self.state.send_if_modified(|state| {
            let next = match &*state {
                ConnectionState::ReverseInstalling => ConnectionState::Disconnected,
                ConnectionState::ReverseReplacing(previous) => {
                    ConnectionState::Connected(previous.clone())
                }
                ConnectionState::Disconnected
                | ConnectionState::Connected(_)
                | ConnectionState::Retired => return false,
            };
            *state = next;
            true
        });
    }
}

impl ConnectionState {
    fn connections(&self) -> Option<&TunnelConnectionSet> {
        match self {
            Self::Connected(connections) | Self::ReverseReplacing(connections) => Some(connections),
            Self::Disconnected | Self::ReverseInstalling | Self::Retired => None,
        }
    }

    fn is_healthy(&self) -> bool {
        self.connections()
            .is_some_and(TunnelConnectionSet::is_healthy)
    }
}

impl fmt::Debug for RegistrationConnections {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RegistrationConnections")
            .field("state", &*self.state.borrow())
            .finish()
    }
}

impl RegistrationGeneration {
    pub(super) async fn begin_reverse_connection_install(
        self: &Arc<Self>,
    ) -> Option<ReverseConnectionInstall> {
        let connections = self.tunnel_connections();
        if !connections.begin_reverse_install() {
            return None;
        }
        // Reserve before awaiting the probe. Cancellation restores the old tunnel.
        let mut install = ReverseConnectionInstall {
            registration: Arc::clone(self),
            stale_id: None,
            committed: false,
        };
        if let Some(set) = connections.connection_set()
            && let Some(old) = set.choose_healthy()
        {
            if super::reverse::probe_headers_timed_out(old.clone(), self, set.supports_tunnel_probe)
                .await
            {
                install.stale_id = Some(old.stable_id());
            } else if old.is_healthy() {
                return None;
            }
        }
        connections.is_active().then_some(install)
    }
}

impl ReverseConnectionInstall {
    pub(super) fn is_current(&self, state: &StargateState) -> bool {
        self.registration.tunnel_connections().is_active()
            && state
                .reverse_tunnel_registration(self.registration.inference_server_id())
                .is_some_and(|current| Arc::ptr_eq(&current, &self.registration))
    }

    pub(super) fn replaces_open_tunnel(&self) -> bool {
        self.stale_id.is_some()
    }

    pub(super) fn finish(
        mut self,
        state: &StargateState,
        connection: TunnelConnection,
        supports_tunnel_probe: bool,
        metrics: &StargateMetrics,
    ) -> bool {
        self.committed = state.commit_reverse_install(&self.registration, || {
            self.registration
                .tunnel_connections()
                .finish_reverse_install(connection, supports_tunnel_probe, self.stale_id)
        });
        if self.committed
            && let Some(stable_id) = self.stale_id
        {
            metrics.reverse_tunnel_replacements_total().inc();
            tracing::warn!(
                inference_server_id = %self.registration.inference_server_id(),
                cluster_id = %self.registration.cluster_id(),
                stable_id,
                "replaced reverse tunnel after probe header timeout"
            );
        }
        self.committed
    }
}

impl Drop for ReverseConnectionInstall {
    fn drop(&mut self) {
        // A new installer can reserve the replacement as soon as commit returns.
        if !self.committed {
            self.registration
                .tunnel_connections()
                .cancel_reverse_install();
        }
    }
}

#[derive(Clone)]
pub(super) struct TunnelConnectionSet {
    inner: Arc<TunnelConnectionSetInner>,
    // A reverse set contains exactly one tunnel. Its peer can change on every install.
    supports_tunnel_probe: bool,
}

struct TunnelConnectionSetInner {
    connections: Vec<TunnelConnection>,
    cursor: AtomicUsize,
}

impl fmt::Debug for TunnelConnectionSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TunnelConnectionSet")
            .field("connection_count", &self.inner.connections.len())
            .field("healthy", &self.is_healthy())
            .finish()
    }
}

impl TunnelConnectionSet {
    pub(super) fn new(connections: Vec<TunnelConnection>) -> Result<Self> {
        ensure!(!connections.is_empty(), "tunnel connection set is empty");
        Ok(Self {
            supports_tunnel_probe: false,
            inner: Arc::new(TunnelConnectionSetInner {
                connections,
                cursor: AtomicUsize::new(0),
            }),
        })
    }

    pub(super) fn reverse(connection: TunnelConnection, supports_tunnel_probe: bool) -> Self {
        let mut set = Self::new(vec![connection]).expect("single tunnel connection is nonempty");
        set.supports_tunnel_probe = supports_tunnel_probe;
        set
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.inner.connections.len()
    }

    #[cfg(test)]
    pub(super) fn connection(&self, index: usize) -> &TunnelConnection {
        &self.inner.connections[index]
    }

    pub(super) fn is_healthy(&self) -> bool {
        self.inner
            .connections
            .iter()
            .any(TunnelConnection::is_healthy)
    }

    pub(super) fn needs_replenishment(&self) -> bool {
        self.inner
            .connections
            .iter()
            .any(|connection| !connection.is_healthy())
    }

    pub(super) fn choose_healthy(&self) -> Option<TunnelConnection> {
        let len = self.inner.connections.len();
        // The cursor only spreads load across equivalent live connections, so
        // relaxed ordering is enough; the health check below owns correctness.
        let start = self.inner.cursor.fetch_add(1, Ordering::Relaxed) % len;
        (0..len)
            .map(|offset| &self.inner.connections[(start + offset) % len])
            .find(|connection| connection.is_healthy())
            .cloned()
    }

    pub(super) fn contains_stable_id(&self, stable_id: usize) -> bool {
        self.inner
            .connections
            .iter()
            .any(|connection| connection.stable_id() == stable_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_install_begin_and_cancel_publish_state_changes() {
        let connections = RegistrationConnections::new();
        let mut updates = connections.state.subscribe();
        assert_eq!(
            format!("{connections:?}"),
            "RegistrationConnections { state: Disconnected }"
        );

        assert!(connections.begin_reverse_install());
        assert!(
            updates.has_changed().expect("update sender should remain"),
            "reverse install acquisition must publish its lifecycle transition"
        );
        updates.borrow_and_update();

        connections.cancel_reverse_install();
        assert!(
            updates.has_changed().expect("update sender should remain"),
            "reverse install cancellation must publish its lifecycle transition"
        );
    }
}
