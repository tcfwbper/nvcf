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

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Method};
use quinn::{Connection, ConnectionError, Endpoint, EndpointConfig};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use tracing::{Instrument, Span, debug, info, info_span, warn};
use tracing_opentelemetry::OpenTelemetrySpanExt;

use stargate_forwarding::{self as forwarding, ForwardingResolver, PeerResolution};
use stargate_protocol::TunnelTransportProtocol;
use stargate_protocol::tunnel_contract::{HEADER_TUNNEL_PROBE, TUNNEL_PROBE_PATH};

use crate::routing_state::{RegistrationGeneration, StargateState};
use crate::telemetry::inject_trace_context;
use stargate_runtime::CriticalTaskGroup;

use super::connection::{ReverseConnectionInstall, TunnelConnection};
use super::direct::health_request_headers;
use super::endpoint::{build_client_config, build_server_config};
use super::http3::build_h3_client_connection;
use super::raw_quic::RawQuicConnectionHandle;
use super::request::OpenTunnelRequest;
use super::{QuicHttpProxy, ResponseHeaderTimeout};
use crate::metrics::StargateMetrics;

mod handshake;
mod webtransport;

use self::handshake::handle_reverse_handshake;
use self::webtransport::handle_reverse_webtransport_connect;

const REVERSE_PROBE_PHASE_TIMEOUT: Duration = Duration::from_millis(200);

#[tracing::instrument(name = "stargate.reverse_tunnel_probe", skip_all, fields(
    inference_server_id = %registration.inference_server_id(),
    nvcf.cluster.id = %registration.cluster_id(),
    probe_path = tracing::field::Empty,
    error = tracing::field::Empty,
    otel.status_code = tracing::field::Empty,
))]
pub(super) async fn probe_headers_timed_out(
    old: TunnelConnection,
    registration: &RegistrationGeneration,
    supports_tunnel_probe: bool,
) -> bool {
    if let Err(error) = probe_reverse_tunnel(
        old,
        registration.inference_server_id(),
        supports_tunnel_probe,
    )
    .await
    {
        Span::current()
            .record("error", true)
            .record("otel.status_code", "ERROR");
        debug!(error = %error, "reverse tunnel probe failed");
        return error.is::<ResponseHeaderTimeout>();
    }
    false
}

async fn probe_reverse_tunnel(
    old: TunnelConnection,
    server_id: &str,
    supports_tunnel_probe: bool,
) -> Result<()> {
    let (path, mut headers) = if supports_tunnel_probe {
        let mut headers = HeaderMap::new();
        headers.insert(HEADER_TUNNEL_PROBE, HeaderValue::from_static("1"));
        (TUNNEL_PROBE_PATH, headers)
    } else {
        ("/health", health_request_headers(server_id)?)
    };
    Span::current().record("probe_path", path);
    debug!(probe_path = path, "probing installed reverse tunnel");
    inject_trace_context(&mut headers, &Span::current().context());
    let request = OpenTunnelRequest::new(Method::GET, path, headers, REVERSE_PROBE_PHASE_TIMEOUT);
    // A healthy connection can be out of stream credit. Only start the
    // response deadline once we have sent the request headers.
    let mut probe = tokio::time::timeout(
        REVERSE_PROBE_PHASE_TIMEOUT,
        old.open_streaming_request(request),
    )
    .await
    .context("reverse tunnel probe setup timed out")??;
    probe.response_header_timeout = REVERSE_PROBE_PHASE_TIMEOUT;
    probe.send_body_and_recv_response(Body::empty()).await?;
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) enum ReverseConnectionCleanupKind {
    Tunnel,
    WebTransport,
}

pub(super) fn spawn_reverse_connection_cleanup(
    task_tracker: &TaskTracker,
    registration: Arc<RegistrationGeneration>,
    connection: Connection,
    kind: ReverseConnectionCleanupKind,
    metrics: &StargateMetrics,
) {
    let closes = metrics.reverse_tunnel_closes_total();
    let inference_server_id = registration.inference_server_id().to_string();
    let closed_id = connection.stable_id();
    let (cleanup_span, closed_message) = match kind {
        ReverseConnectionCleanupKind::Tunnel => (
            info_span!(
                "reverse_tunnel_connection_cleanup",
                inference_server_id = %inference_server_id,
                stable_id = closed_id,
            ),
            "reverse tunnel connection closed, removed from pool",
        ),
        ReverseConnectionCleanupKind::WebTransport => (
            info_span!(
                "reverse_webtransport_connection_cleanup",
                inference_server_id = %inference_server_id,
                stable_id = closed_id,
            ),
            "reverse WebTransport connection closed, removed from pool",
        ),
    };
    task_tracker.spawn(
        async move {
            let reason = tokio::select! {
                reason = connection.closed() => reason,
                // Release this reference on replacement. Quinn closes raw QUIC
                // when the last in-flight stream releases its own reference.
                () = registration.tunnel_connections().wait_until_removed(closed_id) => return,
            };
            if registration
                .tunnel_connections()
                .remove_connection(closed_id)
            {
                // Count only closes by the peer or by timeout: shutdown and an h3 close
                // after a peer protocol error report LocallyClosed.
                if !matches!(reason, ConnectionError::LocallyClosed) {
                    closes.inc();
                }
                warn!(inference_server_id = %inference_server_id, reason = %reason, "{closed_message}");
            }
        }
        .instrument(cleanup_span),
    );
}

impl QuicHttpProxy {
    pub async fn await_reverse_connection(
        &self,
        registration: Arc<RegistrationGeneration>,
        timeout: Duration,
    ) -> bool {
        registration
            .tunnel_connections()
            .wait_for_healthy(timeout)
            .await
    }

    async fn prepare_reverse_connection(
        &self,
        registration: &Arc<RegistrationGeneration>,
        connection: Connection,
    ) -> Result<Option<(ReverseConnectionInstall, TunnelConnection)>> {
        let Some(install) = registration.begin_reverse_connection_install().await else {
            return Ok(None);
        };

        let candidate = match self.config.tunnel_protocol {
            TunnelTransportProtocol::RawQuic => Ok(TunnelConnection::RawQuic(
                RawQuicConnectionHandle::new(connection),
            )),
            TunnelTransportProtocol::Http3 => tokio::time::timeout(
                self.config.connect_timeout,
                build_h3_client_connection(connection),
            )
            .await
            .context("reverse HTTP/3 setup timed out")
            .and_then(|result| result.map(TunnelConnection::Http3)),
            TunnelTransportProtocol::WebTransport => Err(anyhow!(
                "reverse WebTransport connections are established by CONNECT handshake"
            )),
        }?;
        Ok(Some((install, candidate)))
    }

    pub async fn start_reverse_listener(
        self: &Arc<Self>,
        state: Arc<StargateState>,
        tasks: CriticalTaskGroup,
        close_tunnels: CancellationToken,
        forwarding: Option<Arc<dyn ForwardingResolver>>,
        socket: std::net::UdpSocket,
        metrics: Arc<StargateMetrics>,
    ) -> Result<SocketAddr> {
        // Serve the identity the reloader validated and owns. Reading the
        // mounted files a second time here could pick up a different generation,
        // which would leave the reloader treating the served identity as already
        // current and never installing the replacement.
        let initial_identity = self
            .config
            .server_identity_reloader
            .as_ref()
            .map_or(&self.config.server_tls_identity, |reloader| {
                reloader.current_identity()
            });
        let server_config = build_server_config(
            initial_identity,
            self.config.tunnel_protocol,
            self.config.reverse_tunnel_liveness,
        )?;
        socket
            .set_nonblocking(true)
            .context("set reverse listener socket to non-blocking")?;
        let endpoint = Endpoint::new(
            EndpointConfig::default(),
            Some(server_config),
            socket,
            quinn::default_runtime().context("no async runtime for quinn endpoint")?,
        )
        .context("create reverse listener from pre-bound socket")?;
        let bound_addr = endpoint
            .local_addr()
            .context("reverse listener local addr")?;

        let relay_endpoints = Arc::new(
            forwarding::build_relay_endpoints(
                forwarding::RelayEndpointConfig::default(),
                build_client_config(
                    self.config.tls_cert_pem.as_deref(),
                    self.config.quic_insecure,
                    self.config.tunnel_protocol,
                )?,
            )
            .context("build relay endpoints")?,
        );

        let dispatch_metrics = metrics.clone();
        if let Some(reloader) = self.config.server_identity_reloader.clone() {
            let status = metrics.tls_identity();
            status.set_validity(reloader.current_validity());
            metrics.refresh_tls_certificate_expiry();
            let tunnel_protocol = self.config.tunnel_protocol;
            let liveness = self.config.reverse_tunnel_liveness;
            let reload = stargate_tls::ServerIdentityReloadTask {
                component: "stargate-reverse-listener",
                reloader,
                endpoint: endpoint.clone(),
                build_server_config: Box::new(move |identity| {
                    build_server_config(identity, tunnel_protocol, liveness)
                }),
                poll_interval: self.config.tls_reload_interval,
                status,
            };
            tasks.spawn_critical("reverse tunnel TLS reload", move |stop| async move {
                reload
                    .run(stop, move |outcome| {
                        metrics.tls_reloads_total(outcome).inc();
                        metrics.refresh_tls_certificate_expiry();
                    })
                    .await
            });
        }

        let dispatch = ReverseDispatchContext {
            proxy: self.clone(),
            state,
            forwarding,
            relay_endpoints,
            listen_port: bound_addr.port(),
            task_tracker: tasks.task_tracker(),
            metrics: dispatch_metrics,
            stop: tasks.shutdown_signal(),
        };
        let listener_tasks = dispatch.task_tracker.clone();
        let listener_span = info_span!("reverse_tunnel_listener", addr = %bound_addr);
        tasks.spawn_critical("reverse tunnel listener", move |stop| {
            async move {
                let stopped_by_shutdown = loop {
                    tokio::select! {
                        biased;
                        _ = stop.cancelled() => break true,
                        incoming = endpoint.accept() => {
                            let Some(incoming) = incoming else { break false };
                            let dispatch = dispatch.clone();
                            let connection_span = info_span!("reverse_tunnel_connection", port = dispatch.listen_port);
                            listener_tasks.spawn(async move {
                                if let Err(e) = dispatch_incoming(incoming, dispatch).await {
                                    warn!(error = %e, "reverse tunnel connection failed");
                                }
                            }.instrument(connection_span));
                        }
                    }
                };
                if stopped_by_shutdown && !close_tunnels.is_cancelled() {
                    // Keep the endpoint's server config installed while draining:
                    // quinn-proto 0.11.15 panics if a previously spawned dispatch task
                    // accepts a pending Incoming after set_server_config(None). Refuse
                    // every new Incoming explicitly until tunnels can close.
                    info!(
                        active_connections = endpoint.open_connections(),
                        "reverse tunnel listener stopped accepting new connections; draining active tunnels"
                    );
                    #[cfg(test)]
                    if let Some(checkpoint) = dispatch.proxy.incoming_checkpoint.get() {
                        checkpoint.draining.notify_one();
                    }
                    loop {
                        tokio::select! {
                            biased;
                            _ = close_tunnels.cancelled() => break,
                            incoming = endpoint.accept() => {
                                let Some(incoming) = incoming else { break };
                                incoming.refuse();
                            }
                        }
                    }
                }
                endpoint.close(0u32.into(), b"shutdown");
                Ok(())
            }
            .instrument(listener_span)
        });

        info!(addr = %bound_addr, "reverse tunnel listener started");
        Ok(bound_addr)
    }
}

#[derive(Clone)]
struct ReverseDispatchContext {
    proxy: Arc<QuicHttpProxy>,
    state: Arc<StargateState>,
    forwarding: Option<Arc<dyn ForwardingResolver>>,
    relay_endpoints: Arc<forwarding::RelayEndpoints>,
    listen_port: u16,
    task_tracker: TaskTracker,
    metrics: Arc<StargateMetrics>,
    stop: CancellationToken,
}

#[cfg(test)]
pub(super) struct IncomingCheckpoint {
    pub(super) peer: SocketAddr,
    pub(super) paused: tokio::sync::Notify,
    pub(super) draining: tokio::sync::Notify,
}

async fn dispatch_incoming(
    incoming: quinn::Incoming,
    dispatch: ReverseDispatchContext,
) -> Result<()> {
    if dispatch.stop.is_cancelled() {
        incoming.refuse();
        return Ok(());
    }
    #[cfg(test)]
    if let Some(checkpoint) = dispatch.proxy.incoming_checkpoint.get()
        && incoming.remote_address() == checkpoint.peer
    {
        checkpoint.paused.notify_one();
        checkpoint.draining.notified().await;
    }
    let connection = incoming.await.context("accept reverse connection")?;

    if let Some(fwd) = dispatch.forwarding.as_deref()
        && let Some(sni) = connection
            .handshake_data()
            .and_then(|data| data.downcast::<quinn::crypto::rustls::HandshakeData>().ok())
            .and_then(|hd| hd.server_name)
    {
        match fwd.resolve_peer(&sni, dispatch.listen_port) {
            PeerResolution::Peer(peer) => {
                info!(
                    peer = %peer.dial_addr,
                    server_name = %peer.server_name,
                    sni = %sni,
                    "relaying QUIC connection to peer"
                );
                return forwarding::forward_quic_connection(
                    connection,
                    &peer,
                    &dispatch.relay_endpoints,
                    dispatch.proxy.config.connect_timeout,
                )
                .await;
            }
            PeerResolution::Local | PeerResolution::NotPeer => {}
        }
    }

    match dispatch.proxy.config.tunnel_protocol {
        TunnelTransportProtocol::WebTransport => {
            handle_reverse_webtransport_connect(
                connection,
                &dispatch.proxy,
                &dispatch.state,
                &dispatch.task_tracker,
                &dispatch.metrics,
            )
            .await
        }
        TunnelTransportProtocol::RawQuic | TunnelTransportProtocol::Http3 => {
            handle_reverse_handshake(
                connection,
                &dispatch.proxy,
                &dispatch.state,
                &dispatch.task_tracker,
                &dispatch.metrics,
            )
            .await
        }
    }
}
