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

use crate::upstream_health::UpstreamHealthPaths;

mod calibration;
mod lifecycle;
mod upstream;

pub(crate) use calibration::{run_calibration, warm_up_for_calibration};
pub(crate) use lifecycle::run_bringup_task;
pub use upstream::BringupError;
pub(crate) use upstream::{check_readiness_gate, check_upstream_health};

const DEFAULT_ACTIVE_CANARY_INTERVAL: Duration = Duration::from_secs(5);
const DEFAULT_CANARY_TIMEOUT: Duration = Duration::from_secs(5);
const DEFAULT_CANARY_MAX_GENERATION_THRESHOLD: u32 = 16;
const DEFAULT_CALIBRATION_REQUESTS: usize = 5;
const DEFAULT_CALIBRATION_PROMPT_UNITS: usize = 4096;
const DEFAULT_CALIBRATION_MAX_CONCURRENCY: usize = 4;
const DEFAULT_CALIBRATION_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_CALIBRATION_WARMUP_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone)]
pub struct BringupConfig {
    pub enabled: bool,
    pub active_canary_interval: Duration,
    pub canary_timeout: Duration,
    pub canary_max_generation_threshold: u32,
}

#[derive(Debug, Clone)]
pub struct CalibrationConfig {
    pub health_timeout: Duration,
    pub calibration_requests: usize,
    pub calibration_prompt_units: usize,
    pub calibration_max_concurrency: usize,
    pub calibration_timeout: Duration,
    /// Total time for the unmeasured warm-up rounds sent before a model's ramp,
    /// so a slow first request on a new engine does not end the first step.
    pub warmup_timeout: Duration,
    /// Makes calibration best effort: a 429, 503, or 529 ends the ramp, input
    /// counts come from response usage, and a model whose calibration fails
    /// starts at this rate.
    pub fallback_input_tps: Option<f64>,
}

impl Default for BringupConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            active_canary_interval: DEFAULT_ACTIVE_CANARY_INTERVAL,
            canary_timeout: DEFAULT_CANARY_TIMEOUT,
            canary_max_generation_threshold: DEFAULT_CANARY_MAX_GENERATION_THRESHOLD,
        }
    }
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            health_timeout: DEFAULT_CANARY_TIMEOUT,
            calibration_requests: DEFAULT_CALIBRATION_REQUESTS,
            calibration_prompt_units: DEFAULT_CALIBRATION_PROMPT_UNITS,
            calibration_max_concurrency: DEFAULT_CALIBRATION_MAX_CONCURRENCY,
            calibration_timeout: DEFAULT_CALIBRATION_TIMEOUT,
            warmup_timeout: DEFAULT_CALIBRATION_WARMUP_TIMEOUT,
            fallback_input_tps: None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BringupTaskConfig {
    pub upstream_http_base_url: String,
    pub generation: crate::runtime_state::ModelGeneration,
    pub config: BringupConfig,
    pub health_paths: UpstreamHealthPaths,
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::{calibration::*, lifecycle::*, upstream::*};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};

    use axum::Json;
    use axum::Router;
    use axum::extract::State;
    use axum::http::HeaderMap;
    use axum::response::IntoResponse;
    use axum::routing::{get, post};
    use reqwest::StatusCode;
    use serde_json::Value;
    use stargate_proto::pb::InferenceServerStatus;
    use stargate_protocol::tunnel_contract::HEADER_REQUEST_ID;
    use tokio::net::TcpListener;
    use tokio::sync::{Barrier, Mutex, Notify};
    use tokio_util::sync::CancellationToken;
    use uuid::Uuid;

    use crate::runtime_state::PylonRuntimeState;
    use crate::test_support::TestHttpServer;
    use crate::upstream_health::{ReadinessGate, UpstreamHealthPaths};
    use crate::{StatsCollectorConfig, StatsCollectorHandle, start_stats_collector};

    async fn wait_for_bringup_ready(runtime_state: &PylonRuntimeState, expected: bool) {
        tokio::time::timeout(Duration::from_secs(2), async {
            let mut poll = tokio::time::interval(Duration::from_millis(1));
            loop {
                poll.tick().await;
                if runtime_state.model_bringup_ready("test-model") == Some(expected) {
                    return;
                }
            }
        })
        .await
        .expect("bringup task should publish expected state");
    }

    async fn wait_for_bringup_notification(notification: &Notify, expected_event: &str) {
        if tokio::time::timeout(Duration::from_secs(2), notification.notified())
            .await
            .is_err()
        {
            panic!("bringup task should {expected_event}");
        }
    }

    fn test_runtime_state() -> PylonRuntimeState {
        PylonRuntimeState::new(InferenceServerStatus::Active, &["test-model".into()])
    }

    fn test_generation() -> crate::runtime_state::ModelGeneration {
        crate::runtime_state::ModelGeneration::new("test-model", 0)
    }

    async fn send_observed_completion(
        upstream_http_base_url: &str,
    ) -> (
        Result<ChatCompletionResponse, BringupError>,
        Vec<crate::RequestObservationState>,
    ) {
        let (runtime_state, observations) = PylonRuntimeState::observed(
            InferenceServerStatus::Active,
            &["test-model".to_string()],
            8,
            None,
        );
        let result = send_completion_request(
            &reqwest::Client::new(),
            upstream_http_base_url,
            Some(Duration::from_secs(1)),
            &serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 1,
                "stream": false,
            }),
            crate::generated_request_id::GeneratedRequestKind::Calibration,
            &test_generation(),
            Some(&runtime_state),
            false,
        )
        .await;
        let states = observations
            .try_iter()
            .map(|event| event.into_observation().state)
            .collect();
        (result, states)
    }

    fn test_stats_collector() -> (PylonRuntimeState, StatsCollectorHandle) {
        let config = StatsCollectorConfig {
            duration_floor: Duration::ZERO,
            ..StatsCollectorConfig::default()
        };
        let (runtime_state, observations) = PylonRuntimeState::observed(
            InferenceServerStatus::Active,
            &["test-model".to_string()],
            config.observation_channel_capacity,
            None,
        );
        let collector = start_stats_collector(config, observations, runtime_state.clone());
        (runtime_state, collector)
    }

    fn test_task_config(
        upstream_http_base_url: String,
        config: BringupConfig,
    ) -> BringupTaskConfig {
        BringupTaskConfig {
            upstream_http_base_url,
            generation: crate::runtime_state::ModelGeneration::new("test-model", 0),
            config,
            health_paths: UpstreamHealthPaths::default(),
        }
    }

    #[tokio::test]
    async fn health_check_falls_back_to_the_openai_ready_path() {
        let server =
            TestHttpServer::spawn(Router::new().route("/v1/health/ready", get(|| async { "ok" })))
                .await;
        let paths = UpstreamHealthPaths::default();

        assert!(
            check_upstream_health(
                &reqwest::Client::new(),
                server.as_str(),
                Duration::from_secs(1),
                &paths,
            )
            .await
        );
        assert_eq!(paths.resolved_path().as_deref(), Some("/v1/health/ready"));

        server.shutdown().await;
    }

    #[tokio::test]
    async fn calibration_execute_failure_is_recorded_as_failed_after_submission() {
        let (result, states) = send_observed_completion("http://127.0.0.1:0").await;

        assert!(matches!(result, Err(BringupError::Http(_))));
        assert_eq!(
            states,
            [
                crate::RequestObservationState::UpstreamConnecting,
                crate::RequestObservationState::InputProcessing,
                crate::RequestObservationState::Failed,
            ]
        );
    }

    #[tokio::test]
    async fn calibration_non_success_response_is_recorded_as_failed() {
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": {"message": "backend failed"}})),
                )
            }),
        ))
        .await;

        let (result, states) = send_observed_completion(server.as_str()).await;

        assert!(matches!(result, Err(BringupError::Api { .. })));
        assert_eq!(
            states,
            [
                crate::RequestObservationState::UpstreamConnecting,
                crate::RequestObservationState::InputProcessing,
                crate::RequestObservationState::InputProcessing,
                crate::RequestObservationState::Failed,
            ]
        );
        server.shutdown().await;
    }

    #[tokio::test]
    async fn calibration_invalid_response_is_recorded_as_failed() {
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(|| async { (StatusCode::OK, "not-json") }),
        ))
        .await;

        let (result, states) = send_observed_completion(server.as_str()).await;

        assert!(matches!(result, Err(BringupError::InvalidResponse(_))));
        assert_eq!(
            states,
            [
                crate::RequestObservationState::UpstreamConnecting,
                crate::RequestObservationState::InputProcessing,
                crate::RequestObservationState::InputProcessing,
                crate::RequestObservationState::Failed,
            ]
        );
        server.shutdown().await;
    }

    #[tokio::test]
    async fn health_check_reuses_the_resolved_path() {
        let health_requests = Arc::new(AtomicUsize::new(0));
        let ready_requests = Arc::new(AtomicUsize::new(0));
        let server_health_requests = health_requests.clone();
        let server_ready_requests = ready_requests.clone();
        let server = TestHttpServer::spawn(
            Router::new()
                .route(
                    "/health",
                    get(move || {
                        let requests = server_health_requests.clone();
                        async move {
                            requests.fetch_add(1, Ordering::SeqCst);
                            axum::http::StatusCode::NOT_FOUND
                        }
                    }),
                )
                .route(
                    "/v1/health/ready",
                    get(move || {
                        let requests = server_ready_requests.clone();
                        async move {
                            requests.fetch_add(1, Ordering::SeqCst);
                            "ok"
                        }
                    }),
                ),
        )
        .await;
        let client = reqwest::Client::new();
        let paths = UpstreamHealthPaths::default();

        for _ in 0..2 {
            assert!(
                check_upstream_health(&client, server.as_str(), Duration::from_secs(1), &paths)
                    .await
            );
        }

        assert_eq!(health_requests.load(Ordering::SeqCst), 1);
        assert_eq!(ready_requests.load(Ordering::SeqCst), 2);

        server.shutdown().await;
    }

    #[tokio::test]
    async fn readiness_gate_passes_only_on_the_expected_status() {
        // Every upstream also answers `/health`, which the lenient probe accepts.
        for (label, path, served, expected, want, want_failure) in [
            (
                "declared check not ready",
                "/ready",
                503,
                200,
                false,
                Some("HTTP 503 Service Unavailable"),
            ),
            ("declared check ready", "/ready", 200, 200, true, None),
            (
                "declared path not served",
                "/ready",
                404,
                200,
                false,
                Some("HTTP 404 Not Found"),
            ),
            (
                "declared check unauthorized",
                "/ready",
                401,
                200,
                false,
                Some("HTTP 401 Unauthorized"),
            ),
            (
                "2xx other than the expected status",
                "/ready",
                204,
                200,
                false,
                Some("HTTP 204 No Content"),
            ),
            ("custom expected status", "/ready", 204, 204, true, None),
            (
                "default check not served",
                "/v2/health/ready",
                404,
                200,
                true,
                None,
            ),
            (
                "default check unauthorized",
                "/v2/health/ready",
                401,
                200,
                true,
                None,
            ),
            (
                "default check forbidden",
                "/v2/health/ready",
                403,
                200,
                true,
                None,
            ),
            (
                "default check method not allowed",
                "/v2/health/ready",
                405,
                200,
                true,
                None,
            ),
            (
                "default check not ready",
                "/v2/health/ready",
                503,
                200,
                false,
                Some("HTTP 503 Service Unavailable"),
            ),
            (
                "default check bad request",
                "/v2/health/ready",
                400,
                200,
                false,
                Some("HTTP 400 Bad Request"),
            ),
            (
                "default check rate limited",
                "/v2/health/ready",
                429,
                200,
                false,
                Some("HTTP 429 Too Many Requests"),
            ),
        ] {
            let status = StatusCode::from_u16(served).expect(label);
            let server = TestHttpServer::spawn(
                Router::new()
                    .route("/health", get(|| async { "ok" }))
                    .route(path, get(move || async move { status })),
            )
            .await;
            let gate = ReadinessGate::new(server.as_str(), path, None, expected).expect(label);

            assert_eq!(
                check_readiness_gate(
                    &reqwest::Client::new(),
                    server.as_str(),
                    Duration::from_secs(1),
                    &gate,
                    &UpstreamHealthPaths::default(),
                )
                .await,
                want,
                "{label}"
            );
            assert_eq!(gate.last_failure().as_deref(), want_failure, "{label}");
            server.shutdown().await;
        }
    }

    #[tokio::test]
    async fn readiness_gate_probes_with_the_declared_timeout() {
        // The check answers after 300 ms; the caller's own timeout is 100 ms.
        for (label, declared_timeout, want) in [
            ("no declared timeout", None, false),
            ("declared timeout", Some(Duration::from_secs(2)), true),
        ] {
            let server = TestHttpServer::spawn(Router::new().route(
                "/ready",
                get(|| async {
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    "ok"
                }),
            ))
            .await;
            let mut gate = ReadinessGate::new(server.as_str(), "/ready", None, 200).expect(label);
            if let Some(timeout) = declared_timeout {
                gate = gate.with_timeout(timeout);
            }

            assert_eq!(
                check_readiness_gate(
                    &reqwest::Client::new(),
                    server.as_str(),
                    Duration::from_millis(100),
                    &gate,
                    &UpstreamHealthPaths::default(),
                )
                .await,
                want,
                "{label}"
            );
            server.shutdown().await;
        }
    }

    #[tokio::test]
    async fn readiness_gate_fails_when_the_declared_port_is_closed() {
        let server =
            TestHttpServer::spawn(Router::new().route("/health", get(|| async { "ok" }))).await;
        let gate =
            ReadinessGate::new(server.as_str(), "/ready", Some(1), 200).expect("gate should build");

        assert!(
            !check_readiness_gate(
                &reqwest::Client::new(),
                server.as_str(),
                Duration::from_secs(1),
                &gate,
                &UpstreamHealthPaths::default(),
            )
            .await
        );
        assert_eq!(gate.last_failure().as_deref(), Some("connection failed"));
        server.shutdown().await;
    }

    #[tokio::test]
    async fn health_check_fails_when_no_candidate_path_is_served() {
        let server =
            TestHttpServer::spawn(Router::new().route("/v1/models", get(|| async { "ok" }))).await;
        let paths = UpstreamHealthPaths::default();

        assert!(
            !check_upstream_health(
                &reqwest::Client::new(),
                server.as_str(),
                Duration::from_secs(1),
                &paths,
            )
            .await
        );
        assert_eq!(paths.resolved_path(), None);

        server.shutdown().await;
    }

    #[tokio::test]
    async fn health_check_prefers_a_configured_path() {
        let server =
            TestHttpServer::spawn(Router::new().route("/ping", get(|| async { "ok" }))).await;
        let paths = UpstreamHealthPaths::new(["ping"]);

        assert!(
            check_upstream_health(
                &reqwest::Client::new(),
                server.as_str(),
                Duration::from_secs(1),
                &paths,
            )
            .await
        );
        assert_eq!(paths.resolved_path().as_deref(), Some("/ping"));

        server.shutdown().await;
    }

    #[tokio::test]
    async fn health_check_falls_back_to_the_defaults_when_a_configured_path_is_wrong() {
        let server =
            TestHttpServer::spawn(Router::new().route("/v1/health/ready", get(|| async { "ok" })))
                .await;
        let paths = UpstreamHealthPaths::new(["/typo"]);

        assert!(
            check_upstream_health(
                &reqwest::Client::new(),
                server.as_str(),
                Duration::from_secs(1),
                &paths,
            )
            .await
        );
        assert_eq!(paths.resolved_path().as_deref(), Some("/v1/health/ready"));

        server.shutdown().await;
    }

    #[test]
    fn probe_path_is_the_first_candidate_until_a_probe_resolves() {
        let paths = UpstreamHealthPaths::default();

        assert_eq!(paths.probe_path(), "/health");
    }

    #[test]
    fn detects_prompt_too_long_errors() {
        assert!(is_prompt_too_long(
            StatusCode::BAD_REQUEST,
            &Some("Prompt too long for model context length".to_string())
        ));
        assert!(!is_prompt_too_long(
            StatusCode::INTERNAL_SERVER_ERROR,
            &Some("prompt too long".to_string())
        ));
    }

    #[tokio::test]
    async fn wait_or_stop_returns_when_cancelled() {
        let stop = CancellationToken::new();
        stop.cancel();

        assert!(wait_or_stop(&stop, Duration::from_secs(60)).await);
    }

    #[tokio::test]
    async fn canary_request_accepts_generation_above_max_tokens() {
        let base_url = spawn_test_server(TestServerState {
            completion_tokens: 8,
            ..TestServerState::default()
        })
        .await;

        send_canary_request(
            &reqwest::Client::new(),
            &base_url,
            &test_generation(),
            Duration::from_secs(1),
            7,
        )
        .await
        .expect("a backend that ignores max_tokens still serves");
    }

    #[tokio::test]
    async fn canary_request_accepts_generation_at_max_tokens() {
        let base_url = spawn_test_server(TestServerState {
            completion_tokens: 7,
            ..TestServerState::default()
        })
        .await;

        send_canary_request(
            &reqwest::Client::new(),
            &base_url,
            &test_generation(),
            Duration::from_secs(1),
            7,
        )
        .await
        .expect("generation at max_tokens should be accepted");
    }

    #[tokio::test]
    async fn canary_request_accepts_case_insensitive_event_stream_content_type() {
        let base_url = spawn_test_server(TestServerState {
            event_stream_content_type: Some("Text/Event-Stream; charset=utf-8".to_string()),
            ..TestServerState::default()
        })
        .await;

        send_canary_request(
            &reqwest::Client::new(),
            &base_url,
            &test_generation(),
            Duration::from_secs(1),
            7,
        )
        .await
        .expect("a parameterized SSE content type should be accepted");
    }

    #[tokio::test]
    async fn canary_error_without_json_message_does_not_echo_body() {
        let base_url = spawn_test_server(TestServerState {
            error_body: Some("sensitive upstream response".to_string()),
            ..TestServerState::default()
        })
        .await;

        let error = send_canary_request(
            &reqwest::Client::new(),
            &base_url,
            &test_generation(),
            Duration::from_secs(1),
            7,
        )
        .await
        .expect_err("unsuccessful canary response should fail");
        let BringupError::Api { message, .. } = error else {
            panic!("expected an API error");
        };
        assert!(!message.contains("sensitive upstream response"));
        assert!(message.contains("without a JSON error message"));
    }

    #[tokio::test]
    async fn canary_error_body_is_bounded() {
        let error_body = "sensitive upstream response ".repeat(8_000);
        let base_url = spawn_test_server(TestServerState {
            error_body: Some(error_body),
            ..TestServerState::default()
        })
        .await;

        let error = send_canary_request(
            &reqwest::Client::new(),
            &base_url,
            &test_generation(),
            Duration::from_secs(1),
            7,
        )
        .await
        .expect_err("oversized canary error response should fail");
        let BringupError::Api { message, .. } = error else {
            panic!("expected an API error");
        };
        assert!(!message.contains("sensitive upstream response"));
        assert!(message.contains("exceeding 65536 bytes"));
    }

    #[tokio::test]
    async fn pylon_generated_request_ids_include_kind_uuid_and_monotonic_counter() {
        let request_ids = Arc::new(Mutex::new(Vec::new()));
        let base_url = spawn_test_server(TestServerState {
            request_ids: Some(request_ids.clone()),
            ..TestServerState::default()
        })
        .await;
        let client = reqwest::Client::new();

        send_canary_request(
            &client,
            &base_url,
            &test_generation(),
            Duration::from_secs(1),
            7,
        )
        .await
        .expect("canary request should succeed");
        send_calibration_batch(
            &client,
            &base_url,
            &test_generation(),
            Duration::from_secs(1),
            CalibrationBatch {
                prompt_units: CALIBRATION_PROMPT_UNITS_FLOOR,
                request_count: 2,
                concurrency: 2,
            },
            &test_runtime_state(),
            None,
        )
        .await
        .expect("calibration batch should succeed");

        let request_ids = request_ids.lock().await.clone();
        assert_eq!(request_ids.len(), 3);

        let parsed = request_ids
            .iter()
            .map(|request_id| parse_pylon_generated_request_id(request_id))
            .collect::<Vec<_>>();
        assert_eq!(parsed[0].kind, "canary");
        assert!(
            parsed[1..]
                .iter()
                .all(|parsed| parsed.kind == "calibration")
        );
        let request_scope = parsed[0].uuid;
        assert!(
            parsed
                .iter()
                .all(|request_id| request_id.uuid == request_scope)
        );
        assert!(parsed.iter().all(|request_id| request_id.counter > 0));
        assert!(parsed.iter().all(|request_id| request_id.generation == 0));

        let canary_counter = parsed[0].counter;
        let mut calibration_counters = parsed[1..]
            .iter()
            .map(|parsed| parsed.counter)
            .collect::<Vec<_>>();
        calibration_counters.sort_unstable();
        calibration_counters.dedup();
        assert_eq!(calibration_counters.len(), 2);
        assert!(
            calibration_counters
                .iter()
                .all(|counter| *counter > canary_counter)
        );
    }

    #[tokio::test]
    async fn prompt_too_long_clamps_to_the_last_completed_frontier() {
        let prompt_lengths = Arc::new(Mutex::new(Vec::new()));
        let base_url = spawn_test_server(TestServerState {
            prompt_too_long_above: Some(700),
            completions_before_block: Some(Arc::new(AtomicUsize::new(20))),
            prompt_lengths: Some(prompt_lengths.clone()),
            ..TestServerState::default()
        })
        .await;
        let client = reqwest::Client::new();
        let config = CalibrationConfig {
            calibration_requests: 1,
            calibration_prompt_units: 1536,
            calibration_timeout: Duration::from_secs(1),
            ..CalibrationConfig::default()
        };
        let (runtime_state, stats) = test_stats_collector();
        let stats_control = stats.control();

        run_calibration(
            &client,
            &base_url,
            &test_generation(),
            &config,
            &stats_control,
            &runtime_state,
        )
        .await
        .expect("calibration should continue below the rejected prompt frontier");

        let prompt_lengths = prompt_lengths.lock().await;
        let rejected = prompt_lengths
            .iter()
            .rposition(|prompt_units| *prompt_units > 700)
            .expect("the ramp should probe beyond the model context");
        assert!(
            prompt_lengths[rejected + 1..]
                .iter()
                .all(|prompt_units| *prompt_units == 512),
            "after rejection the ramp must remain at the last completed prompt frontier"
        );
        stats.shutdown().await;
    }

    #[tokio::test]
    async fn repeated_prompt_rejection_steps_down_to_the_next_completed_frontier() {
        let prompt_lengths = Arc::new(Mutex::new(Vec::new()));
        let prompt_rejections = Arc::new(Mutex::new(vec![1024, 512]));
        let base_url = spawn_test_server(TestServerState {
            prompt_rejections: Some(prompt_rejections.clone()),
            completions_before_block: Some(Arc::new(AtomicUsize::new(20))),
            prompt_lengths: Some(prompt_lengths.clone()),
            ..TestServerState::default()
        })
        .await;
        let (runtime_state, stats) = test_stats_collector();

        run_calibration(
            &reqwest::Client::new(),
            &base_url,
            &test_generation(),
            &CalibrationConfig {
                calibration_requests: 1,
                calibration_prompt_units: 1024,
                calibration_max_concurrency: 1,
                calibration_timeout: Duration::from_secs(1),
                ..CalibrationConfig::default()
            },
            &stats.control(),
            &runtime_state,
        )
        .await
        .expect("calibration should step down again instead of restarting");

        assert!(prompt_rejections.lock().await.is_empty());
        let prompt_lengths = prompt_lengths.lock().await;
        let second_rejection = prompt_lengths
            .iter()
            .rposition(|prompt_units| *prompt_units == 512)
            .expect("the clamped frontier should be rejected once");
        assert!(
            prompt_lengths[second_rejection + 1..]
                .iter()
                .all(|prompt_units| *prompt_units == CALIBRATION_PROMPT_UNITS_FLOOR),
            "a repeated rejection must continue from the next lower completed prompt"
        );
        stats.shutdown().await;
    }

    #[tokio::test]
    async fn prompt_too_long_at_the_calibration_floor_is_an_error() {
        let base_url = spawn_test_server(TestServerState {
            prompt_too_long_above: Some(CALIBRATION_PROMPT_UNITS_FLOOR - 1),
            ..TestServerState::default()
        })
        .await;
        let (runtime_state, stats) = test_stats_collector();

        let error = run_calibration(
            &reqwest::Client::new(),
            &base_url,
            &test_generation(),
            &CalibrationConfig {
                calibration_requests: 1,
                calibration_prompt_units: 1024,
                calibration_timeout: Duration::from_secs(1),
                ..CalibrationConfig::default()
            },
            &stats.control(),
            &runtime_state,
        )
        .await
        .expect_err("the minimum calibration prompt rejection must fail");

        assert!(matches!(error, BringupError::PromptTooLong));
        stats.shutdown().await;
    }

    #[test]
    fn calibration_ramp_keeps_increasing_load_after_prompt_and_concurrency_caps() {
        let config = CalibrationConfig {
            calibration_requests: 2,
            calibration_prompt_units: 1024,
            calibration_max_concurrency: 3,
            ..CalibrationConfig::default()
        };
        let ramp = calibration_ramp(&config).take(5).collect::<Vec<_>>();

        assert_eq!(
            ramp.iter()
                .map(|step| (step.prompt_units, step.request_count, step.concurrency))
                .collect::<Vec<_>>(),
            vec![
                (256, 2, 1),
                (512, 4, 2),
                (1024, 8, 3),
                (1024, 16, 3),
                (1024, 32, 3),
            ]
        );
    }

    #[tokio::test]
    async fn calibration_batch_sends_requests_concurrently() {
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let base_url = spawn_test_server(TestServerState {
            calibration_barrier: Some(Arc::new(Barrier::new(3))),
            in_flight: Some(in_flight),
            max_in_flight: Some(max_in_flight.clone()),
            ..TestServerState::default()
        })
        .await;
        let client = reqwest::Client::new();

        let outcome = send_calibration_batch(
            &client,
            &base_url,
            &test_generation(),
            Duration::from_secs(1),
            CalibrationBatch {
                prompt_units: 256,
                request_count: 3,
                concurrency: 3,
            },
            &test_runtime_state(),
            None,
        )
        .await
        .expect("calibration batch should succeed");

        assert_eq!(outcome, CalibrationStepOutcome::Completed);
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn calibration_prompts_are_unique_and_keep_the_requested_length() {
        let prompt = calibration_prompt(CALIBRATION_PROMPT_UNITS_FLOOR);
        assert_eq!(prompt.len(), CALIBRATION_PROMPT_UNITS_FLOOR);
        assert_ne!(prompt, calibration_prompt(CALIBRATION_PROMPT_UNITS_FLOOR));
    }

    #[tokio::test]
    async fn calibration_top_level_usage_does_not_claim_chunk_usage_stats() {
        let base_url = spawn_test_server(TestServerState::default()).await;
        let stats_config = StatsCollectorConfig {
            duration_floor: Duration::ZERO,
            ..StatsCollectorConfig::default()
        };
        let (runtime_state, observations) = PylonRuntimeState::observed(
            InferenceServerStatus::Active,
            &["test-model".to_string()],
            stats_config.observation_channel_capacity,
            None,
        );
        let stats = start_stats_collector(stats_config, observations, runtime_state.clone());
        let generation = test_generation();

        let outcome = send_calibration_batch(
            &reqwest::Client::new(),
            &base_url,
            &generation,
            Duration::from_secs(1),
            CalibrationBatch {
                prompt_units: 256,
                request_count: 1,
                concurrency: 1,
            },
            &runtime_state,
            None,
        )
        .await
        .expect("calibration batch should succeed");

        assert_eq!(outcome, CalibrationStepOutcome::Completed);
        let stats_snapshot = stats
            .control()
            .flush_and_snapshot(&generation)
            .await
            .expect("stats collector should respond")
            .expect("generation should remain live");
        assert!(
            stats_snapshot.output_tps > 0.0,
            "terminal top-level usage should seed output throughput"
        );
        assert!(
            stats_snapshot.max_output_tps > 0.0,
            "terminal top-level usage should seed shared output throughput"
        );
        assert!(
            !stats_snapshot
                .stats_capabilities
                .contains(&"request.output.chunk_usage".to_string())
        );
        assert!(
            !stats_snapshot
                .stats_sources
                .contains(&"chunk_usage".to_string())
        );

        stats.shutdown().await;
    }

    #[tokio::test]
    async fn calibration_keeps_the_observed_frontier_when_a_later_step_times_out() {
        let request_ids = Arc::new(Mutex::new(Vec::new()));
        let calibration_blocked = Arc::new(Notify::new());
        let base_url = spawn_test_server(TestServerState {
            completions_before_block: Some(Arc::new(AtomicUsize::new(3))),
            calibration_blocked: Some(calibration_blocked.clone()),
            request_ids: Some(request_ids.clone()),
            ..TestServerState::default()
        })
        .await;
        let (runtime_state, stats) = test_stats_collector();
        let stats_control = stats.control();
        let calibration = tokio::spawn(async move {
            run_calibration(
                &reqwest::Client::new(),
                &base_url,
                &test_generation(),
                &CalibrationConfig {
                    calibration_requests: 1,
                    calibration_prompt_units: 1024,
                    calibration_max_concurrency: 1,
                    calibration_timeout: Duration::from_secs(30),
                    ..CalibrationConfig::default()
                },
                &stats_control,
                &runtime_state,
            )
            .await
        });

        wait_for_bringup_notification(
            &calibration_blocked,
            "reach the first saturated calibration step",
        )
        .await;

        let request_count = request_ids.lock().await.len();
        assert!(
            request_count >= 4,
            "the ramp must continue beyond its first finite sweep; observed {request_count} requests"
        );

        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(30)).await;
        calibration
            .await
            .expect("calibration task should not panic")
            .expect("a completed observed interval should retain the calibration frontier");
        tokio::time::resume();
        stats.shutdown().await;
    }

    /// Completes `completions` calibration requests, then answers `status`.
    async fn spawn_overloading_server(completions: usize, status: u16) -> TestHttpServer {
        let remaining = Arc::new(AtomicUsize::new(completions));
        TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let remaining = remaining.clone();
                async move {
                    if remaining
                        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |value| {
                            value.checked_sub(1)
                        })
                        .is_ok()
                    {
                        return Json(serde_json::json!({"usage": {"completion_tokens": 1}}))
                            .into_response();
                    }
                    (
                        StatusCode::from_u16(status).expect("test status is valid"),
                        Json(serde_json::json!({
                            "message": "Service temporarily overloaded",
                            "type": "Overloaded",
                            "code": status
                        })),
                    )
                        .into_response()
                }
            }),
        ))
        .await
    }

    /// Answers the first request after `first_delay`, like a cold engine, then
    /// `completions` more at once, then never answers.
    async fn spawn_cold_server(first_delay: Duration, completions: usize) -> TestHttpServer {
        let requests = Arc::new(AtomicUsize::new(0));
        TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let requests = requests.clone();
                async move {
                    let request = requests.fetch_add(1, Ordering::SeqCst);
                    if request == 0 {
                        tokio::time::sleep(first_delay).await;
                    } else if request > completions {
                        std::future::pending::<()>().await;
                    }
                    Json(
                        serde_json::json!({"usage": {"prompt_tokens": 64, "completion_tokens": 1}}),
                    )
                }
            }),
        ))
        .await
    }

    /// Returns the calibration result and the input TPS it left in the stats.
    async fn run_test_calibration(
        base_url: &str,
        fallback_input_tps: Option<f64>,
    ) -> (Result<(), BringupError>, f64) {
        run_test_calibration_with(
            base_url,
            CalibrationConfig {
                calibration_requests: 1,
                calibration_max_concurrency: 1,
                fallback_input_tps,
                ..CalibrationConfig::default()
            },
        )
        .await
    }

    /// Runs the warm-up and then the calibration, as a model's initialization does.
    async fn run_test_warmup_and_calibration(
        base_url: &str,
        config: CalibrationConfig,
    ) -> (Result<(), BringupError>, f64) {
        warm_up_for_calibration(
            &reqwest::Client::new(),
            base_url,
            &test_generation(),
            &config,
        )
        .await;
        run_test_calibration_with(base_url, config).await
    }

    /// Routes requests round-robin to `workers` simulated workers. A worker
    /// answers its first request after `first_delay`, like a cold engine, and the
    /// server stops answering after `completions` requests in total.
    async fn spawn_round_robin_server(
        workers: usize,
        first_delay: Duration,
        completions: usize,
    ) -> (TestHttpServer, Arc<Vec<AtomicBool>>) {
        let requests = Arc::new(AtomicUsize::new(0));
        let warm = Arc::new(
            (0..workers)
                .map(|_| AtomicBool::new(false))
                .collect::<Vec<_>>(),
        );
        let served = warm.clone();
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let requests = requests.clone();
                let warm = warm.clone();
                async move {
                    let request = requests.fetch_add(1, Ordering::SeqCst);
                    if request >= completions {
                        std::future::pending::<()>().await;
                    }
                    if !warm[request % workers].swap(true, Ordering::SeqCst) {
                        tokio::time::sleep(first_delay).await;
                    }
                    Json(
                        serde_json::json!({"usage": {"prompt_tokens": 64, "completion_tokens": 1}}),
                    )
                }
            }),
        ))
        .await;
        (server, served)
    }

    async fn run_test_calibration_with(
        base_url: &str,
        config: CalibrationConfig,
    ) -> (Result<(), BringupError>, f64) {
        let (runtime_state, stats) = test_stats_collector();
        let generation = test_generation();
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            run_calibration(
                &reqwest::Client::new(),
                base_url,
                &generation,
                &config,
                &stats.control(),
                &runtime_state,
            ),
        )
        .await
        .expect("a busy reply should end the calibration");
        let input_tps = stats
            .control()
            .flush_and_snapshot(&generation)
            .await
            .expect("stats collector should respond")
            .expect("generation should remain live")
            .last_mean_input_tps;
        stats.shutdown().await;
        (result, input_tps)
    }

    #[tokio::test]
    async fn overload_ends_a_fallback_calibration() {
        for (label, completions, status, is_measured) in [
            ("529 after completed requests", 3, 529, true),
            ("503 after completed requests", 3, 503, true),
            ("429 after completed requests", 3, 429, true),
            ("529 before any completed request", 0, 529, false),
        ] {
            let server = spawn_overloading_server(completions, status).await;

            let (result, input_tps) = run_test_calibration(server.as_str(), Some(100.0)).await;

            if is_measured {
                result.unwrap_or_else(|error| panic!("{label}: {error}"));
                assert!(input_tps > 0.0, "{label}");
            } else {
                assert!(
                    matches!(result, Err(BringupError::InsufficientCalibrationData)),
                    "{label}: {result:?}"
                );
            }
            server.shutdown().await;
        }
    }

    #[tokio::test]
    async fn calibration_does_not_wait_for_a_stalled_error_body() {
        for (label, status, fallback_input_tps, is_measured) in [
            (
                "500 without a seed",
                StatusCode::INTERNAL_SERVER_ERROR,
                None,
                false,
            ),
            (
                "503 with a seed",
                StatusCode::SERVICE_UNAVAILABLE,
                Some(100.0),
                true,
            ),
        ] {
            let completions = Arc::new(AtomicUsize::new(3));
            let server = TestHttpServer::spawn(Router::new().route(
                "/v1/chat/completions",
                post(move || {
                    let completions = completions.clone();
                    async move {
                        if completions
                            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |value| {
                                value.checked_sub(1)
                            })
                            .is_ok()
                        {
                            return Json(serde_json::json!({"usage": {"completion_tokens": 1}}))
                                .into_response();
                        }
                        (
                            status,
                            axum::body::Body::from_stream(futures::stream::pending::<
                                Result<bytes::Bytes, std::io::Error>,
                            >()),
                        )
                            .into_response()
                    }
                }),
            ))
            .await;

            let (result, input_tps) =
                run_test_calibration(server.as_str(), fallback_input_tps).await;

            if is_measured {
                result.unwrap_or_else(|error| panic!("{label}: {error}"));
                assert!(input_tps > 0.0, "{label}");
            } else {
                assert!(
                    matches!(result, Err(BringupError::Api { status: s, .. }) if s == status),
                    "{label}: {result:?}"
                );
            }
            server.shutdown().await;
        }
    }

    #[tokio::test]
    async fn slow_first_request_does_not_end_the_measured_ramp() {
        for (label, fallback_input_tps, warmup_timeout) in [
            ("with a seed", Some(100.0), Duration::from_secs(60)),
            ("without a seed", None, Duration::from_secs(60)),
            // The warm-up gives up first, and the ramp still runs.
            ("warm-up times out", Some(100.0), Duration::from_millis(300)),
        ] {
            let server = spawn_cold_server(Duration::from_secs(1), 3).await;

            let (result, input_tps) = run_test_warmup_and_calibration(
                server.as_str(),
                CalibrationConfig {
                    calibration_requests: 1,
                    calibration_max_concurrency: 1,
                    calibration_timeout: Duration::from_millis(300),
                    warmup_timeout,
                    fallback_input_tps,
                    ..CalibrationConfig::default()
                },
            )
            .await;

            result.unwrap_or_else(|error| panic!("{label}: {error}"));
            assert!(input_tps > 0.0, "{label}");
            server.shutdown().await;
        }
    }

    #[tokio::test]
    async fn calibration_sends_one_unobserved_warmup_request_first() {
        for (label, fallback_input_tps) in [("with a seed", Some(100.0)), ("without a seed", None)]
        {
            let request_ids = Arc::new(Mutex::new(Vec::new()));
            let base_url = spawn_test_server(TestServerState {
                completions_before_block: Some(Arc::new(AtomicUsize::new(4))),
                request_ids: Some(request_ids.clone()),
                ..TestServerState::default()
            })
            .await;
            // Observations go to a raw channel the test reads; the collector only
            // answers the snapshot at saturation.
            let (runtime_state, observations) = PylonRuntimeState::observed(
                InferenceServerStatus::Active,
                &["test-model".to_string()],
                64,
                None,
            );
            let (_, stats) = test_stats_collector();
            let config = CalibrationConfig {
                calibration_requests: 1,
                calibration_max_concurrency: 1,
                calibration_timeout: Duration::from_secs(1),
                fallback_input_tps,
                ..CalibrationConfig::default()
            };

            // Only the requests matter here, not whether the ramp measured a rate.
            warm_up_for_calibration(
                &reqwest::Client::new(),
                &base_url,
                &test_generation(),
                &config,
            )
            .await;
            let _ = run_calibration(
                &reqwest::Client::new(),
                &base_url,
                &test_generation(),
                &config,
                &stats.control(),
                &runtime_state,
            )
            .await;

            let request_ids = request_ids.lock().await.clone();
            let observed = observations
                .try_iter()
                .map(|event| event.into_observation().request_id)
                .collect::<std::collections::BTreeSet<_>>();
            let unobserved = request_ids
                .iter()
                .filter(|request_id| !observed.contains(*request_id))
                .collect::<Vec<_>>();
            assert_eq!(unobserved, [&request_ids[0]], "{label}: {request_ids:?}");
            assert_eq!(
                parse_pylon_generated_request_id(&request_ids[0]).kind,
                "calibration",
                "{label}"
            );
            assert!(request_ids.len() > 1, "{label}: the ramp should follow");
            stats.shutdown().await;
        }
    }

    #[tokio::test]
    async fn calibration_sends_its_warmup_requests_at_once() {
        // Each request waits until three are in flight. One after another, two
        // would time out at 2 s each, past the 3 s bound below.
        let request_ids = Arc::new(Mutex::new(Vec::new()));
        let base_url = spawn_test_server(TestServerState {
            calibration_barrier: Some(Arc::new(Barrier::new(3))),
            request_ids: Some(request_ids.clone()),
            ..TestServerState::default()
        })
        .await;

        let warmed_up = tokio::time::timeout(
            Duration::from_secs(3),
            warm_up_for_calibration(
                &reqwest::Client::new(),
                &base_url,
                &test_generation(),
                &CalibrationConfig {
                    calibration_max_concurrency: 3,
                    warmup_timeout: Duration::from_secs(2),
                    ..CalibrationConfig::default()
                },
            ),
        )
        .await
        .expect("a batch sent at once should pass the barrier");

        assert!(warmed_up);
        assert_eq!(request_ids.lock().await.len(), 3);
    }

    #[tokio::test]
    async fn warmup_reaches_every_worker_behind_round_robin() {
        // Each round sends 4 requests; the round that finds no cold worker ends it.
        for workers in [4, 5, 8] {
            let (server, _) = spawn_round_robin_server(workers, Duration::from_secs(1), 40).await;

            let (result, input_tps) = run_test_warmup_and_calibration(
                server.as_str(),
                CalibrationConfig {
                    calibration_requests: 1,
                    calibration_max_concurrency: 4,
                    calibration_timeout: Duration::from_millis(300),
                    warmup_timeout: Duration::from_secs(10),
                    fallback_input_tps: Some(100.0),
                    ..CalibrationConfig::default()
                },
            )
            .await;

            result.unwrap_or_else(|error| panic!("{workers} workers: {error}"));
            assert!(input_tps > 0.0, "{workers} workers");
            server.shutdown().await;
        }
    }

    #[tokio::test]
    async fn warmup_repeats_a_cold_round_that_fits_in_the_step_limit() {
        // Step 1 sends 2 requests one after another in 1 s, so an 800 ms cold
        // request would still end it although one such round fits in the limit.
        let (server, served) = spawn_round_robin_server(6, Duration::from_millis(800), 40).await;

        let warmed_up = warm_up_for_calibration(
            &reqwest::Client::new(),
            server.as_str(),
            &test_generation(),
            &CalibrationConfig {
                calibration_requests: 2,
                calibration_max_concurrency: 4,
                calibration_timeout: Duration::from_secs(1),
                warmup_timeout: Duration::from_secs(10),
                ..CalibrationConfig::default()
            },
        )
        .await;

        assert!(warmed_up);
        assert!(served.iter().all(|worker| worker.load(Ordering::SeqCst)));
        server.shutdown().await;
    }

    #[tokio::test]
    async fn warmup_stops_after_a_round_with_an_error_reply() {
        let requests = Arc::new(AtomicUsize::new(0));
        let server_requests = requests.clone();
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let requests = server_requests.clone();
                async move {
                    requests.fetch_add(1, Ordering::SeqCst);
                    StatusCode::SERVICE_UNAVAILABLE
                }
            }),
        ))
        .await;

        let warmed_up = warm_up_for_calibration(
            &reqwest::Client::new(),
            server.as_str(),
            &test_generation(),
            &CalibrationConfig {
                calibration_max_concurrency: 2,
                ..CalibrationConfig::default()
            },
        )
        .await;

        assert!(!warmed_up);
        assert_eq!(requests.load(Ordering::SeqCst), 2);
        server.shutdown().await;
    }

    #[tokio::test]
    async fn warmup_waits_for_a_hung_request_only_up_to_the_step_limit() {
        let requests = Arc::new(AtomicUsize::new(0));
        let server_requests = requests.clone();
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let requests = server_requests.clone();
                async move {
                    if requests.fetch_add(1, Ordering::SeqCst) > 0 {
                        tokio::time::sleep(Duration::from_secs(60)).await;
                    }
                    StatusCode::SERVICE_UNAVAILABLE
                }
            }),
        ))
        .await;

        let warmed_up = tokio::time::timeout(
            Duration::from_secs(3),
            warm_up_for_calibration(
                &reqwest::Client::new(),
                server.as_str(),
                &test_generation(),
                &CalibrationConfig {
                    calibration_max_concurrency: 2,
                    calibration_timeout: Duration::from_secs(1),
                    warmup_timeout: Duration::from_secs(10),
                    ..CalibrationConfig::default()
                },
            ),
        )
        .await
        .expect("an error reply should end the warm-up within the step limit");

        assert!(!warmed_up);
        assert_eq!(requests.load(Ordering::SeqCst), 2);
        server.shutdown().await;
    }

    #[tokio::test]
    async fn warmup_does_not_wait_for_a_stalled_error_body() {
        let requests = Arc::new(AtomicUsize::new(0));
        let server_requests = requests.clone();
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(move || {
                server_requests.fetch_add(1, Ordering::SeqCst);
                async {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        axum::body::Body::from_stream(futures::stream::pending::<
                            Result<bytes::Bytes, std::io::Error>,
                        >()),
                    )
                }
            }),
        ))
        .await;

        let warmed_up = tokio::time::timeout(
            Duration::from_secs(5),
            warm_up_for_calibration(
                &reqwest::Client::new(),
                server.as_str(),
                &test_generation(),
                &CalibrationConfig {
                    calibration_max_concurrency: 2,
                    calibration_timeout: Duration::from_secs(1),
                    warmup_timeout: Duration::from_secs(30),
                    ..CalibrationConfig::default()
                },
            ),
        )
        .await
        .expect("a rejection should end the warm-up before its error body arrives");

        assert!(!warmed_up);
        // One round: the late body keeps the rejection, not a timeout.
        assert_eq!(requests.load(Ordering::SeqCst), 2);
        server.shutdown().await;
    }

    #[tokio::test]
    async fn warmup_lets_admitted_requests_finish_after_an_error_reply() {
        // One slot that rejects a concurrent request instead of queueing it.
        let busy = Arc::new(AtomicBool::new(false));
        let server_busy = busy.clone();
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let busy = server_busy.clone();
                async move {
                    if busy.swap(true, Ordering::SeqCst) {
                        return StatusCode::SERVICE_UNAVAILABLE.into_response();
                    }
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    busy.store(false, Ordering::SeqCst);
                    Json(serde_json::json!({"usage": {"completion_tokens": 1}})).into_response()
                }
            }),
        ))
        .await;

        let warmed_up = warm_up_for_calibration(
            &reqwest::Client::new(),
            server.as_str(),
            &test_generation(),
            &CalibrationConfig {
                calibration_max_concurrency: 2,
                calibration_timeout: Duration::from_secs(5),
                ..CalibrationConfig::default()
            },
        )
        .await;

        assert!(!warmed_up);
        assert!(
            !busy.load(Ordering::SeqCst),
            "the ramp must not start while the engine still runs a warm-up request"
        );
        server.shutdown().await;
    }

    #[tokio::test]
    async fn warmup_stops_after_its_round_cap_on_an_engine_that_is_never_fast() {
        let requests = Arc::new(AtomicUsize::new(0));
        let server_requests = requests.clone();
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let requests = server_requests.clone();
                async move {
                    requests.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    Json(serde_json::json!({"usage": {"completion_tokens": 1}}))
                }
            }),
        ))
        .await;

        let warmed_up = warm_up_for_calibration(
            &reqwest::Client::new(),
            server.as_str(),
            &test_generation(),
            &CalibrationConfig {
                calibration_max_concurrency: 2,
                calibration_timeout: Duration::from_millis(200),
                warmup_timeout: Duration::from_secs(60),
                ..CalibrationConfig::default()
            },
        )
        .await;

        assert!(!warmed_up);
        assert_eq!(requests.load(Ordering::SeqCst), 4 * 2);
        server.shutdown().await;
    }

    #[tokio::test]
    async fn overload_still_fails_a_calibration_without_a_fallback() {
        let server = spawn_overloading_server(3, 529).await;

        let (result, _) = run_test_calibration(server.as_str(), None).await;

        assert!(matches!(result, Err(error) if error.is_overloaded()));
        server.shutdown().await;
    }

    #[tokio::test]
    async fn calibration_input_tokens_come_from_usage_only_with_a_fallback() {
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(serde_json::json!({"usage": {"prompt_tokens": 7, "completion_tokens": 1}}))
            }),
        ))
        .await;

        for (input_tokens_from_usage, expected_input_tokens) in [
            (false, CALIBRATION_PROMPT_UNITS_FLOOR as u64), // prompt characters
            (true, 7),
        ] {
            let (runtime_state, observations) = PylonRuntimeState::observed(
                InferenceServerStatus::Active,
                &["test-model".to_string()],
                32,
                None,
            );
            send_calibration_batch(
                &reqwest::Client::new(),
                server.as_str(),
                &test_generation(),
                Duration::from_secs(1),
                CalibrationBatch {
                    prompt_units: CALIBRATION_PROMPT_UNITS_FLOOR,
                    request_count: 1,
                    concurrency: 1,
                },
                &runtime_state,
                input_tokens_from_usage.then_some(&AtomicBool::new(false)),
            )
            .await
            .expect("calibration batch should succeed");

            let completed = observations
                .try_iter()
                .last()
                .expect("calibration request should be observed")
                .into_observation();
            assert_eq!(
                completed.state,
                crate::RequestObservationState::Complete,
                "input_tokens_from_usage={input_tokens_from_usage}"
            );
            assert_eq!(
                completed.input_tokens, expected_input_tokens,
                "input_tokens_from_usage={input_tokens_from_usage}"
            );
        }
        server.shutdown().await;
    }

    #[tokio::test]
    async fn calibration_without_usage_prompt_tokens_logs_and_counts_characters() {
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(|| async { Json(serde_json::json!({"usage": {"completion_tokens": 1}})) }),
        ))
        .await;
        let (runtime_state, observations) = PylonRuntimeState::observed(
            InferenceServerStatus::Active,
            &["test-model".to_string()],
            32,
            None,
        );
        // With one registered dispatcher, tracing-core caches a callsite's interest
        // from the default of the thread that hits it first, possibly another test's.
        let _second_dispatch = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let subscriber = crate::test_support::RecordingTracingSubscriber::default();
        let dispatch = tracing::Dispatch::new(subscriber.clone());
        let default_guard = tracing::dispatcher::set_default(&dispatch);

        // Two steps of one ramp share the flag, so the line is logged once.
        let prompt_tokens_missing = AtomicBool::new(false);
        for _ in 0..2 {
            send_calibration_batch(
                &reqwest::Client::new(),
                server.as_str(),
                &test_generation(),
                Duration::from_secs(1),
                CalibrationBatch {
                    prompt_units: CALIBRATION_PROMPT_UNITS_FLOOR,
                    request_count: 2,
                    concurrency: 1,
                },
                &runtime_state,
                Some(&prompt_tokens_missing),
            )
            .await
            .expect("calibration batch should succeed");
        }
        drop(default_guard);

        let completed = observations
            .try_iter()
            .last()
            .expect("calibration request should be observed")
            .into_observation();
        assert_eq!(
            completed.input_tokens,
            CALIBRATION_PROMPT_UNITS_FLOOR as u64
        );
        let message = "calibration responses have no usage.prompt_tokens; counting prompt characters as input tokens";
        assert_eq!(subscriber.event_count(message), 1);
        assert_eq!(
            crate::test_support::tracing_event_by_message(&subscriber.events(), message).level,
            tracing::Level::WARN
        );
        server.shutdown().await;
    }

    #[tokio::test]
    async fn recovery_canary_runs_after_initial_health_activation() {
        let canaries = CanarySequence::default();
        let health_requests = Arc::new(AtomicUsize::new(0));
        let base_url = spawn_test_server(TestServerState {
            canaries: Some(canaries.clone()),
            health_requests: Some(health_requests.clone()),
            ..TestServerState::default()
        })
        .await;
        let runtime_state = test_runtime_state();
        runtime_state.set_model_bringup_ready("test-model", true);
        let stop = CancellationToken::new();
        let task = tokio::spawn(run_bringup_task(
            test_task_config(
                base_url.to_string(),
                BringupConfig {
                    active_canary_interval: Duration::from_millis(10),
                    canary_timeout: Duration::from_secs(1),
                    canary_max_generation_threshold: 7,
                    ..BringupConfig::default()
                },
            ),
            runtime_state.clone(),
            stop.clone(),
        ));

        wait_for_bringup_notification(&canaries.started[0], "start the initial canary").await;
        assert_eq!(runtime_state.model_bringup_ready("test-model"), Some(true));
        canaries.release[0].notify_one();

        wait_for_bringup_notification(&canaries.started[1], "start the recovery canary").await;
        assert_eq!(
            health_requests.load(Ordering::SeqCst),
            1,
            "one recovery attempt should perform one health check"
        );
        assert_eq!(runtime_state.model_bringup_ready("test-model"), Some(false));
        canaries.release[1].notify_one();

        wait_for_bringup_ready(&runtime_state, true).await;

        stop.cancel();
        task.await.unwrap();
    }

    fn observe_backend_progress(runtime_state: &PylonRuntimeState, model_id: &str) {
        runtime_state.observe_request_for_test(crate::RequestObservation {
            endpoint: crate::RequestObservationEndpoint::ChatCompletions,
            request_id: format!("progress-{model_id}"),
            routing_key: None,
            model_id: model_id.to_string(),
            priority: 0,
            input_tokens: 1,
            embedding_items: 0,
            embedding_items_observed: false,
            upstream_status: Some(200),
            output_messages: 1,
            output_tokens: 1,
            output_tokens_explicit: false,
            output_tokens_from_chunk_usage: false,
            state: crate::RequestObservationState::Complete,
            time_to_response_headers: None,
            time_to_first_output: None,
            time_to_first_token: None,
            total_duration: Duration::ZERO,
        });
    }

    fn spawn_backend_progress(
        runtime_state: PylonRuntimeState,
        model_id: &'static str,
        stop: CancellationToken,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let mut ticks = tokio::time::interval(Duration::from_millis(5));
            while stop.run_until_cancelled(ticks.tick()).await.is_some() {
                observe_backend_progress(&runtime_state, model_id);
            }
        })
    }

    async fn assert_stays_bringup_ready(runtime_state: &PylonRuntimeState, duration: Duration) {
        let deadline = tokio::time::Instant::now() + duration;
        while tokio::time::Instant::now() < deadline {
            assert_eq!(
                runtime_state.model_bringup_ready("test-model"),
                Some(true),
                "model should stay ready while the upstream is serving requests"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    #[tokio::test]
    async fn active_canary_is_skipped_while_the_model_serves_requests() {
        let canary_requests = Arc::new(AtomicUsize::new(0));
        let base_url = spawn_test_server(TestServerState {
            canary_requests: Some(canary_requests.clone()),
            ..TestServerState::default()
        })
        .await;
        let metrics = crate::PylonMetrics::new().expect("metrics should initialize");
        let (runtime_state, _observations) = PylonRuntimeState::observed(
            InferenceServerStatus::Active,
            &["test-model".to_string()],
            4096,
            Some(metrics.clone()),
        );
        let stop = CancellationToken::new();
        let progress = spawn_backend_progress(runtime_state.clone(), "test-model", stop.clone());
        let task = tokio::spawn(run_bringup_task(
            test_task_config(
                base_url.to_string(),
                BringupConfig {
                    active_canary_interval: Duration::from_millis(250),
                    canary_timeout: Duration::from_secs(1),
                    ..BringupConfig::default()
                },
            ),
            runtime_state.clone(),
            stop.clone(),
        ));

        assert_stays_bringup_ready(&runtime_state, Duration::from_millis(800)).await;
        assert_eq!(
            canary_requests.load(Ordering::SeqCst),
            0,
            "recent request progress should replace the synthetic canary"
        );
        let body = metrics.gather_text().expect("metrics should render");
        assert!(
            body.contains(
                r#"pylon_model_canary_results_total{model="test-model",phase="active",result="passed"} 0"#
            ),
            "{body}"
        );
        assert!(
            !body.contains(
                r#"pylon_model_canary_results_total{model="test-model",phase="active",result="skipped_recent_progress"} 0"#
            ),
            "skipped canaries should be counted: {body}"
        );

        stop.cancel();
        task.await.unwrap();
        progress.await.unwrap();
    }

    #[tokio::test]
    async fn active_canary_runs_once_the_model_is_idle() {
        let canary_requests = Arc::new(AtomicUsize::new(0));
        let base_url = spawn_test_server(TestServerState {
            canary_requests: Some(canary_requests.clone()),
            ..TestServerState::default()
        })
        .await;
        let runtime_state = test_runtime_state();
        observe_backend_progress(&runtime_state, "test-model");
        let stop = CancellationToken::new();
        let task = tokio::spawn(run_bringup_task(
            test_task_config(
                base_url.to_string(),
                BringupConfig {
                    active_canary_interval: Duration::from_millis(20),
                    canary_timeout: Duration::from_secs(1),
                    ..BringupConfig::default()
                },
            ),
            runtime_state.clone(),
            stop.clone(),
        ));

        tokio::time::timeout(Duration::from_secs(2), async {
            while canary_requests.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("an idle model should still receive active canaries");
        assert_eq!(runtime_state.model_bringup_ready("test-model"), Some(true));

        stop.cancel();
        task.await.unwrap();
    }

    #[tokio::test]
    async fn active_canary_busy_result_keeps_the_model_ready_while_the_upstream_serves_requests() {
        for (label, state) in busy_canary_replies() {
            let canary_requests = Arc::new(AtomicUsize::new(0));
            let base_url = spawn_test_server(TestServerState {
                canary_requests: Some(canary_requests.clone()),
                ..state
            })
            .await;
            let runtime_state = PylonRuntimeState::new(
                InferenceServerStatus::Active,
                &["test-model".into(), "busy-model".into()],
            );
            let stop = CancellationToken::new();
            let progress =
                spawn_backend_progress(runtime_state.clone(), "busy-model", stop.clone());
            let task = tokio::spawn(run_bringup_task(
                test_task_config(
                    base_url.to_string(),
                    BringupConfig {
                        active_canary_interval: Duration::from_millis(10),
                        canary_timeout: Duration::from_millis(150),
                        ..BringupConfig::default()
                    },
                ),
                runtime_state.clone(),
                stop.clone(),
            ));

            // The second canary starts only after the first one failed.
            tokio::time::timeout(Duration::from_secs(5), async {
                while canary_requests.load(Ordering::SeqCst) < 2 {
                    assert_eq!(
                        runtime_state.model_bringup_ready("test-model"),
                        Some(true),
                        "{label}: model should stay ready while the upstream is serving requests"
                    );
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap_or_else(|_| {
                panic!("{label}: the idle model should still be probed while another model is busy")
            });
            assert_eq!(runtime_state.model_bringup_ready("test-model"), Some(true));

            stop.cancel();
            task.await.unwrap();
            progress.await.unwrap();
        }
    }

    #[tokio::test]
    async fn active_canary_demotes_when_the_upstream_is_stalled() {
        for (label, state) in busy_canary_replies() {
            let base_url = spawn_test_server(state).await;
            let runtime_state = test_runtime_state();
            let stop = CancellationToken::new();
            let task = tokio::spawn(run_bringup_task(
                test_task_config(
                    base_url.to_string(),
                    BringupConfig {
                        active_canary_interval: Duration::from_millis(10),
                        canary_timeout: Duration::from_millis(30),
                        ..BringupConfig::default()
                    },
                ),
                runtime_state.clone(),
                stop.clone(),
            ));

            tokio::time::timeout(Duration::from_secs(2), async {
                while runtime_state.model_bringup_ready("test-model") != Some(false) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{label}: a stalled canary should demote the model"));

            stop.cancel();
            task.await.unwrap();
        }
    }

    /// Canary replies from a busy upstream: a queued request and Dynamo's
    /// overload rejection.
    fn busy_canary_replies() -> [(&'static str, TestServerState); 2] {
        [
            (
                "timeout",
                TestServerState {
                    canary_hangs: true,
                    ..TestServerState::default()
                },
            ),
            (
                "overload",
                TestServerState {
                    canary_status: Arc::new(AtomicU16::new(529)),
                    ..TestServerState::default()
                },
            ),
        ]
    }

    #[tokio::test]
    async fn active_canary_error_demotes_even_while_the_upstream_serves_requests() {
        let base_url = spawn_test_server(TestServerState {
            error_body: Some("backend failed".into()),
            ..TestServerState::default()
        })
        .await;
        let runtime_state = PylonRuntimeState::new(
            InferenceServerStatus::Active,
            &["test-model".into(), "busy-model".into()],
        );
        let stop = CancellationToken::new();
        let progress = spawn_backend_progress(runtime_state.clone(), "busy-model", stop.clone());
        let task = tokio::spawn(run_bringup_task(
            test_task_config(
                base_url.to_string(),
                BringupConfig {
                    active_canary_interval: Duration::from_millis(10),
                    canary_timeout: Duration::from_secs(1),
                    ..BringupConfig::default()
                },
            ),
            runtime_state.clone(),
            stop.clone(),
        ));

        wait_for_bringup_ready(&runtime_state, false).await;

        stop.cancel();
        task.await.unwrap();
        progress.await.unwrap();
    }

    #[tokio::test]
    async fn recovery_canary_timeout_keeps_the_model_demoted_until_a_canary_passes() {
        let canaries = CanarySequence::default();
        let base_url = spawn_test_server(TestServerState {
            canaries: Some(canaries.clone()),
            ..TestServerState::default()
        })
        .await;
        let metrics = crate::PylonMetrics::new().expect("metrics should initialize");
        let (runtime_state, _observations) = PylonRuntimeState::observed(
            InferenceServerStatus::Active,
            &["test-model".to_string(), "busy-model".to_string()],
            4096,
            Some(metrics.clone()),
        );
        let stop = CancellationToken::new();
        let progress = spawn_backend_progress(runtime_state.clone(), "busy-model", stop.clone());
        let task = tokio::spawn(run_bringup_task(
            test_task_config(
                base_url.to_string(),
                BringupConfig {
                    active_canary_interval: Duration::from_millis(10),
                    canary_timeout: Duration::from_millis(100),
                    canary_max_generation_threshold: 7,
                    ..BringupConfig::default()
                },
            ),
            runtime_state.clone(),
            stop.clone(),
        ));

        wait_for_bringup_notification(&canaries.started[0], "start the active canary").await;
        canaries.release[0].notify_one();
        wait_for_bringup_notification(&canaries.started[1], "start the recovery canary").await;
        assert_eq!(runtime_state.model_bringup_ready("test-model"), Some(false));

        // The held recovery canary times out while another model makes
        // progress. That must not restore a model demoted for a real failure.
        let deadline = tokio::time::Instant::now() + Duration::from_millis(400);
        while tokio::time::Instant::now() < deadline {
            assert_eq!(
                runtime_state.model_bringup_ready("test-model"),
                Some(false),
                "a timed-out recovery canary should not restore the model"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let body = metrics.gather_text().expect("metrics should render");
        assert!(
            body.contains(
                r#"pylon_model_canary_results_total{model="test-model",phase="recovery",result="timed_out_upstream_busy"} 0"#
            ) && !body.contains(
                r#"pylon_model_canary_results_total{model="test-model",phase="recovery",result="failed"} 0"#
            ),
            "a held demotion should record its timed-out recovery canary as failed"
        );

        // The next recovery canary answers normally and restores the model.
        tokio::time::timeout(Duration::from_secs(3), async {
            while runtime_state.model_bringup_ready("test-model") != Some(true) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("a passing recovery canary should restore the model");

        stop.cancel();
        task.await.unwrap();
        progress.await.unwrap();
    }

    #[tokio::test]
    async fn recovery_overload_keeps_a_model_demoted_for_a_failure_until_a_canary_passes() {
        let canary_requests = Arc::new(AtomicUsize::new(0));
        let canary_status = Arc::new(AtomicU16::new(500));
        let base_url = spawn_test_server(TestServerState {
            canary_requests: Some(canary_requests.clone()),
            canary_status: canary_status.clone(),
            ..TestServerState::default()
        })
        .await;
        let metrics = crate::PylonMetrics::new().expect("metrics should initialize");
        let (runtime_state, _observations) = PylonRuntimeState::observed(
            InferenceServerStatus::Active,
            &["test-model".to_string(), "busy-model".to_string()],
            4096,
            Some(metrics.clone()),
        );
        let stop = CancellationToken::new();
        let progress = spawn_backend_progress(runtime_state.clone(), "busy-model", stop.clone());
        let task = tokio::spawn(run_bringup_task(
            test_task_config(
                base_url.to_string(),
                BringupConfig {
                    active_canary_interval: Duration::from_millis(10),
                    canary_timeout: Duration::from_millis(100),
                    ..BringupConfig::default()
                },
            ),
            runtime_state.clone(),
            stop.clone(),
        ));

        wait_for_bringup_ready(&runtime_state, false).await;

        // Overload replies while another model serves must not restore a
        // model demoted for a real failure, and they count as failures.
        canary_status.store(529, Ordering::SeqCst);
        let overloaded_from = canary_requests.load(Ordering::SeqCst);
        tokio::time::timeout(Duration::from_secs(3), async {
            while canary_requests.load(Ordering::SeqCst) < overloaded_from + 2 {
                assert_eq!(
                    runtime_state.model_bringup_ready("test-model"),
                    Some(false),
                    "an overloaded recovery canary should not restore the model"
                );
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("recovery canaries should keep running");
        assert_eq!(runtime_state.model_bringup_ready("test-model"), Some(false));
        let body = metrics.gather_text().expect("metrics should render");
        assert!(
            body.contains(
                r#"pylon_model_canary_results_total{model="test-model",phase="recovery",result="rejected_upstream_busy"} 0"#
            ),
            "a held demotion should not record busy recovery results"
        );

        canary_status.store(0, Ordering::SeqCst);
        tokio::time::timeout(Duration::from_secs(3), async {
            while runtime_state.model_bringup_ready("test-model") != Some(true) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("a passing recovery canary should restore the model");

        stop.cancel();
        task.await.unwrap();
        progress.await.unwrap();
    }

    #[tokio::test]
    async fn recovery_busy_result_restores_a_model_demoted_for_a_stall() {
        for (label, state) in busy_canary_replies() {
            let canary_requests = Arc::new(AtomicUsize::new(0));
            let base_url = spawn_test_server(TestServerState {
                canary_requests: Some(canary_requests.clone()),
                ..state
            })
            .await;
            let runtime_state = PylonRuntimeState::new(
                InferenceServerStatus::Active,
                &["test-model".into(), "busy-model".into()],
            );
            let stop = CancellationToken::new();
            let task = tokio::spawn(run_bringup_task(
                test_task_config(
                    base_url.to_string(),
                    BringupConfig {
                        active_canary_interval: Duration::from_millis(10),
                        canary_timeout: Duration::from_millis(50),
                        ..BringupConfig::default()
                    },
                ),
                runtime_state.clone(),
                stop.clone(),
            ));

            // No request produces output yet, so the failed canary is a stall,
            // and recovery canaries that also stall keep the model demoted.
            wait_for_bringup_ready(&runtime_state, false).await;
            let at_demotion = canary_requests.load(Ordering::SeqCst);
            tokio::time::timeout(Duration::from_secs(3), async {
                while canary_requests.load(Ordering::SeqCst) < at_demotion + 2 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{label}: recovery canaries should keep running"));
            assert_eq!(
                runtime_state.model_bringup_ready("test-model"),
                Some(false),
                "{label}: a stalled recovery canary should not restore the model"
            );
            let progress =
                spawn_backend_progress(runtime_state.clone(), "busy-model", stop.clone());
            tokio::time::timeout(Duration::from_secs(3), async {
                while runtime_state.model_bringup_ready("test-model") != Some(true) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap_or_else(|_| {
                panic!("{label}: a busy recovery canary should restore a model demoted for a stall")
            });

            stop.cancel();
            task.await.unwrap();
            progress.await.unwrap();
        }
    }

    #[tokio::test]
    async fn slow_upstream_passes_the_default_canary_without_traffic() {
        let canary_requests = Arc::new(AtomicUsize::new(0));
        // A reasoning model writes every allowed token; at this pace only a
        // short canary finishes within the timeout.
        let base_url = spawn_test_server(TestServerState {
            canary_requests: Some(canary_requests.clone()),
            canary_token_delay: Some(Duration::from_millis(10)),
            ..TestServerState::default()
        })
        .await;
        let runtime_state = test_runtime_state();
        let stop = CancellationToken::new();
        let task = tokio::spawn(run_bringup_task(
            test_task_config(
                base_url.to_string(),
                BringupConfig {
                    active_canary_interval: Duration::from_millis(10),
                    canary_timeout: Duration::from_millis(500),
                    ..BringupConfig::default()
                },
            ),
            runtime_state.clone(),
            stop.clone(),
        ));

        tokio::time::timeout(Duration::from_secs(5), async {
            while canary_requests.load(Ordering::SeqCst) < 3 {
                assert_eq!(
                    runtime_state.model_bringup_ready("test-model"),
                    Some(true),
                    "a slow upstream should pass the default canary"
                );
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("active canaries should keep running");
        assert_eq!(runtime_state.model_bringup_ready("test-model"), Some(true));

        stop.cancel();
        task.await.unwrap();
    }

    /// Character text whose estimate is one token per character.
    fn estimated_tokens(count: usize) -> String {
        "\u{e9}".repeat(count)
    }

    fn reasoning_event(text: &str) -> Value {
        serde_json::json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"reasoning_content": text}}],
        })
    }

    fn usage_event(text: &str, completion_tokens: u32) -> Value {
        serde_json::json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"reasoning_content": text}}],
            "usage": {"completion_tokens": completion_tokens},
        })
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum CanaryEnd {
        Done,
        Eof,
        Stall,
    }

    /// Serves the given canary events, then ends the stream as `end` says.
    async fn spawn_canary_event_server(events: Vec<Value>, end: CanaryEnd) -> TestHttpServer {
        use futures::StreamExt as _;

        TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(move || async move {
                let mut body = events
                    .iter()
                    .map(|event| format!("data: {event}\n\n"))
                    .collect::<String>();
                if end == CanaryEnd::Done {
                    body.push_str("data: [DONE]\n\n");
                }
                let first = futures::stream::once(async move {
                    Ok::<_, std::io::Error>(bytes::Bytes::from(body))
                });
                let body = if end == CanaryEnd::Stall {
                    axum::body::Body::from_stream(first.chain(futures::stream::pending()))
                } else {
                    axum::body::Body::from_stream(first)
                };
                ([("content-type", "text/event-stream")], body)
            }),
        ))
        .await
    }

    async fn send_test_canary(events: Vec<Value>, end: CanaryEnd) -> Result<(), BringupError> {
        let server = spawn_canary_event_server(events, end).await;
        let result = send_canary_request(
            &reqwest::Client::new(),
            server.as_str(),
            &test_generation(),
            Duration::from_millis(200),
            7,
        )
        .await;
        server.shutdown().await;
        result
    }

    #[tokio::test]
    async fn canary_ignores_regressed_exact_usage() {
        send_test_canary(
            vec![usage_event(&estimated_tokens(5), 5), usage_event("", 0)],
            CanaryEnd::Done,
        )
        .await
        .expect("regressed usage should keep the prior exact count");
    }

    #[tokio::test]
    async fn canary_failure_event_with_usage_is_an_invalid_response() {
        let error = send_test_canary(
            vec![serde_json::json!({
                "type": "error",
                "usage": {"completion_tokens": 8},
            })],
            CanaryEnd::Done,
        )
        .await
        .expect_err("a failed stream should fail");

        assert!(
            matches!(error, BringupError::InvalidResponse(_)),
            "unexpected canary error: {error}"
        );
    }

    #[tokio::test]
    async fn canary_exact_usage_above_max_tokens_passes() {
        send_test_canary(
            vec![reasoning_event(&estimated_tokens(3)), usage_event("", 8)],
            CanaryEnd::Done,
        )
        .await
        .expect("a completed reply above max_tokens should pass");
    }

    #[tokio::test]
    async fn canary_stall_after_exact_usage_above_max_tokens_is_a_timeout() {
        let error = send_test_canary(vec![usage_event("", 8)], CanaryEnd::Stall)
            .await
            .expect_err("a stalled canary should fail");

        assert!(error.is_timeout(), "unexpected canary error: {error}");
    }

    #[tokio::test]
    async fn canary_without_usage_passes_with_an_estimate_above_max_tokens() {
        send_test_canary(vec![reasoning_event(&estimated_tokens(7))], CanaryEnd::Done)
            .await
            .expect("an estimate at max_tokens should pass");

        send_test_canary(vec![reasoning_event(&estimated_tokens(8))], CanaryEnd::Done)
            .await
            .expect("an estimate above max_tokens should pass");
    }

    #[tokio::test]
    async fn canary_stall_after_estimate_overshoot_is_a_timeout() {
        let error = send_test_canary(
            vec![reasoning_event(&estimated_tokens(9))],
            CanaryEnd::Stall,
        )
        .await
        .expect_err("a stalled canary should fail");

        assert!(error.is_timeout(), "unexpected canary error: {error}");
    }

    #[tokio::test]
    async fn canary_endless_stream_above_max_tokens_ends_at_the_total_timeout() {
        // Chunks arrive faster than the idle timeout, so only the total
        // request timeout can end this stream.
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let chunks = futures::stream::unfold(8_u32, |tokens| async move {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    let event = format!("data: {}\n\n", usage_event("x", tokens));
                    Some((
                        Ok::<_, std::io::Error>(bytes::Bytes::from(event)),
                        tokens + 1,
                    ))
                });
                (
                    [("content-type", "text/event-stream")],
                    axum::body::Body::from_stream(chunks),
                )
            }),
        ))
        .await;

        let error = tokio::time::timeout(
            Duration::from_secs(5),
            send_canary_request(
                &reqwest::Client::new(),
                server.as_str(),
                &test_generation(),
                Duration::from_millis(200),
                7,
            ),
        )
        .await
        .expect("the total canary timeout should end an endless stream")
        .expect_err("an endless canary stream should fail");
        server.shutdown().await;

        assert!(error.is_timeout(), "unexpected canary error: {error}");
    }

    #[tokio::test]
    async fn canary_completed_stream_without_output_is_an_invalid_response() {
        let error = send_test_canary(vec![], CanaryEnd::Done)
            .await
            .expect_err("a canary stream must contain output");

        assert!(
            matches!(error, BringupError::InvalidResponse(_)),
            "unexpected canary error: {error}"
        );
    }

    #[tokio::test]
    async fn canary_usage_without_a_generated_delta_passes() {
        // The canary accepts the backend's usage count as output, as it did
        // before for usage at or below max_tokens.
        send_test_canary(vec![usage_event("", 8)], CanaryEnd::Done)
            .await
            .expect("positive usage without a generated delta should pass");
    }

    #[tokio::test]
    async fn canary_eof_after_estimate_overshoot_is_an_invalid_response() {
        let error = send_test_canary(vec![reasoning_event(&estimated_tokens(9))], CanaryEnd::Eof)
            .await
            .expect_err("a stream without [DONE] should fail");

        assert!(
            matches!(error, BringupError::InvalidResponse(_)),
            "unexpected canary error: {error}"
        );
    }

    #[tokio::test]
    async fn canary_completion_event_without_done_is_an_invalid_response() {
        let error = send_test_canary(
            vec![
                reasoning_event("2"),
                serde_json::json!({"type": "response.completed"}),
            ],
            CanaryEnd::Eof,
        )
        .await
        .expect_err("a canary stream must end with [DONE]");

        assert!(
            matches!(error, BringupError::InvalidResponse(_)),
            "unexpected canary error: {error}"
        );
    }

    #[tokio::test]
    async fn canary_read_error_after_output_is_an_invalid_response() {
        use futures::StreamExt as _;

        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let event = format!("data: {}\n\n", reasoning_event(&estimated_tokens(9)));
                let first = futures::stream::once(async move {
                    Ok::<_, std::io::Error>(bytes::Bytes::from(event))
                });
                let reset = futures::stream::once(async {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    Err(std::io::Error::other("connection reset"))
                });
                let body = first.chain(reset);
                (
                    [("content-type", "text/event-stream")],
                    axum::body::Body::from_stream(body),
                )
            }),
        ))
        .await;

        let error = send_canary_request(
            &reqwest::Client::new(),
            server.as_str(),
            &test_generation(),
            Duration::from_secs(1),
            7,
        )
        .await
        .expect_err("a broken canary stream should fail");

        assert!(
            matches!(error, BringupError::InvalidResponse(_)),
            "unexpected canary error: {error}"
        );
        server.shutdown().await;
    }

    #[tokio::test]
    async fn canary_stream_stall_is_classified_as_a_timeout() {
        use futures::StreamExt as _;

        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let first = futures::stream::once(async {
                    Ok::<_, std::io::Error>(bytes::Bytes::from_static(
                        b"data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"delta\":{\"content\":\"2\"}}]}\n\n",
                    ))
                });
                (
                    [("content-type", "text/event-stream")],
                    axum::body::Body::from_stream(first.chain(futures::stream::pending())),
                )
            }),
        ))
        .await;

        let error = send_canary_request(
            &reqwest::Client::new(),
            server.as_str(),
            &test_generation(),
            Duration::from_millis(50),
            7,
        )
        .await
        .expect_err("a stalled canary stream should fail");

        assert!(error.is_timeout(), "unexpected canary error: {error}");
        server.shutdown().await;
    }

    #[tokio::test]
    async fn canary_response_timeout_is_classified_as_a_timeout() {
        let base_url = spawn_test_server(TestServerState {
            canary_hangs: true,
            ..TestServerState::default()
        })
        .await;

        let error = send_canary_request(
            &reqwest::Client::new(),
            &base_url,
            &test_generation(),
            Duration::from_millis(50),
            7,
        )
        .await
        .expect_err("a canary without response headers should fail");

        assert!(error.is_timeout(), "unexpected canary error: {error}");
    }

    #[tokio::test]
    async fn canary_rejection_with_a_stalled_body_is_not_classified_as_a_timeout() {
        let server = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    axum::body::Body::from_stream(futures::stream::pending::<
                        Result<bytes::Bytes, std::io::Error>,
                    >()),
                )
            }),
        ))
        .await;

        let error = send_canary_request(
            &reqwest::Client::new(),
            server.as_str(),
            &test_generation(),
            Duration::from_millis(50),
            7,
        )
        .await
        .expect_err("a rejected canary should fail");

        assert!(
            matches!(
                error,
                BringupError::Api {
                    status: StatusCode::SERVICE_UNAVAILABLE,
                    ..
                }
            ),
            "unexpected canary error: {error}"
        );
        assert!(!error.is_timeout());
        server.shutdown().await;
    }

    #[tokio::test]
    async fn canary_api_error_is_not_classified_as_a_timeout() {
        let base_url = spawn_test_server(TestServerState {
            error_body: Some("backend failed".into()),
            ..TestServerState::default()
        })
        .await;

        let error = send_canary_request(
            &reqwest::Client::new(),
            &base_url,
            &test_generation(),
            Duration::from_secs(1),
            7,
        )
        .await
        .expect_err("a rejected canary should fail");

        assert!(
            !error.is_timeout(),
            "unexpected timeout classification: {error}"
        );
    }

    /// Sampling fields that a backend can fix or limit. Such a backend
    /// answers 400 when a request sets one of them.
    const BACKEND_RESTRICTED_FIELDS: [&str; 2] = ["top_p", "temperature"];

    #[tokio::test]
    async fn canary_passes_on_a_backend_that_rejects_a_sampling_field() {
        for rejected_field in BACKEND_RESTRICTED_FIELDS {
            let base_url = spawn_test_server(TestServerState {
                rejected_field: Some(rejected_field),
                ..TestServerState::default()
            })
            .await;

            send_canary_request(
                &reqwest::Client::new(),
                &base_url,
                &test_generation(),
                Duration::from_secs(1),
                7,
            )
            .await
            .unwrap_or_else(|error| {
                panic!("canary failed on a backend that rejects `{rejected_field}`: {error}")
            });
        }
    }

    #[tokio::test]
    async fn calibration_completes_on_a_backend_that_rejects_a_sampling_field() {
        for rejected_field in BACKEND_RESTRICTED_FIELDS {
            let base_url = spawn_test_server(TestServerState {
                rejected_field: Some(rejected_field),
                ..TestServerState::default()
            })
            .await;

            let outcome = send_calibration_batch(
                &reqwest::Client::new(),
                &base_url,
                &test_generation(),
                Duration::from_secs(1),
                CalibrationBatch {
                    prompt_units: 256,
                    request_count: 1,
                    concurrency: 1,
                },
                &test_runtime_state(),
                None,
            )
            .await
            .unwrap_or_else(|error| {
                panic!("calibration failed on a backend that rejects `{rejected_field}`: {error}")
            });

            assert_eq!(
                outcome,
                CalibrationStepOutcome::Completed,
                "backend rejects `{rejected_field}`"
            );
        }
    }

    #[tokio::test]
    async fn model_stays_ready_on_a_backend_that_rejects_a_sampling_field() {
        for rejected_field in BACKEND_RESTRICTED_FIELDS {
            let canary_requests = Arc::new(AtomicUsize::new(0));
            let base_url = spawn_test_server(TestServerState {
                rejected_field: Some(rejected_field),
                canary_requests: Some(canary_requests.clone()),
                ..TestServerState::default()
            })
            .await;
            let runtime_state = test_runtime_state();
            let stop = CancellationToken::new();
            let task = tokio::spawn(run_bringup_task(
                test_task_config(
                    base_url.to_string(),
                    BringupConfig {
                        active_canary_interval: Duration::from_millis(10),
                        canary_timeout: Duration::from_secs(1),
                        ..BringupConfig::default()
                    },
                ),
                runtime_state.clone(),
                stop.clone(),
            ));

            // The server counts a canary before Pylon has its result, so the
            // count alone can miss a demotion. Each poll checks readiness.
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    assert_eq!(
                        runtime_state.model_bringup_ready("test-model"),
                        Some(true),
                        "backend rejects `{rejected_field}`"
                    );
                    if canary_requests.load(Ordering::SeqCst) >= 3 {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap_or_else(|_| {
                panic!("a backend that rejects `{rejected_field}` should accept active canaries")
            });

            stop.cancel();
            task.await.unwrap();
        }
    }

    /// Serves canary responses over HTTP/1.1 keep-alive connections and counts
    /// accepted TCP connections.
    async fn spawn_keep_alive_canary_server()
    -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let server_accepted = accepted.clone();
        let server = tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                server_accepted.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buffer = Vec::new();
                    let mut chunk = [0_u8; 4096];
                    loop {
                        let Some(header_end) =
                            buffer.windows(4).position(|window| window == b"\r\n\r\n")
                        else {
                            match socket.read(&mut chunk).await {
                                Ok(0) | Err(_) => return,
                                Ok(read) => buffer.extend_from_slice(&chunk[..read]),
                            }
                            continue;
                        };
                        let headers =
                            String::from_utf8_lossy(&buffer[..header_end]).to_ascii_lowercase();
                        let content_length = headers
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .and_then(|value| value.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        let request_end = header_end + 4 + content_length;
                        while buffer.len() < request_end {
                            match socket.read(&mut chunk).await {
                                Ok(0) | Err(_) => return,
                                Ok(read) => buffer.extend_from_slice(&chunk[..read]),
                            }
                        }
                        buffer.drain(..request_end);
                        let body = "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"delta\":{\"content\":\"2\"}}],\"usage\":{\"completion_tokens\":1}}\n\ndata: [DONE]\n\n";
                        let response = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{body}",
                            body.len()
                        );
                        if socket.write_all(response.as_bytes()).await.is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (format!("http://{addr}"), accepted, server)
    }

    #[tokio::test]
    async fn canary_client_opens_a_fresh_connection_for_each_probe() {
        let (base_url, accepted, server) = spawn_keep_alive_canary_server().await;
        let send_canaries = |client: reqwest::Client| {
            let base_url = base_url.clone();
            async move {
                for _ in 0..3 {
                    send_canary_request(
                        &client,
                        &base_url,
                        &test_generation(),
                        Duration::from_secs(1),
                        7,
                    )
                    .await
                    .expect("canary should pass");
                }
            }
        };

        send_canaries(reqwest::Client::new()).await;
        assert!(
            accepted.load(Ordering::SeqCst) < 3,
            "a pooled client should reuse the keep-alive connection"
        );

        accepted.store(0, Ordering::SeqCst);
        send_canaries(canary_http_client(Duration::from_secs(1))).await;
        assert_eq!(
            accepted.load(Ordering::SeqCst),
            3,
            "canaries should not reuse a connection the upstream may be closing"
        );

        server.abort();
    }

    #[tokio::test]
    async fn canary_client_refuses_cross_origin_redirects() {
        let other = TestHttpServer::spawn(
            Router::new().route("/v1/chat/completions", post(|| async { "other origin" })),
        )
        .await;
        let target = format!("{}/v1/chat/completions", other.as_str());
        let upstream = TestHttpServer::spawn(Router::new().route(
            "/v1/chat/completions",
            post(move || async move { axum::response::Redirect::temporary(&target) }),
        ))
        .await;

        let result = canary_http_client(Duration::from_secs(1))
            .post(format!("{}/v1/chat/completions", upstream.as_str()))
            .body("{}")
            .send()
            .await;

        let error = result.expect_err("a cross-origin redirect must fail the canary");
        assert!(error.is_redirect(), "{error:?}");
        upstream.shutdown().await;
        other.shutdown().await;
    }

    #[tokio::test]
    async fn active_bringup_stops_when_cancelled() {
        let base_url = spawn_test_server(TestServerState::default()).await;
        let runtime_state = test_runtime_state();
        runtime_state.set_model_bringup_ready("test-model", true);
        let stop = CancellationToken::new();
        let task = tokio::spawn(run_bringup_task(
            test_task_config(
                base_url.to_string(),
                BringupConfig {
                    active_canary_interval: Duration::from_secs(60),
                    canary_timeout: Duration::from_secs(1),
                    ..BringupConfig::default()
                },
            ),
            runtime_state.clone(),
            stop.clone(),
        ));

        wait_for_bringup_ready(&runtime_state, true).await;

        stop.cancel();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .expect("bringup task should stop when cancelled")
            .expect("bringup task should not panic");
    }

    #[tokio::test]
    async fn bringup_cancellation_interrupts_blocked_health_check() {
        let health_entered = Arc::new(Barrier::new(2));
        let server_health_entered = health_entered.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let app = Router::new().route(
                "/health",
                get(move || {
                    let health_entered = server_health_entered.clone();
                    async move {
                        health_entered.wait().await;
                        std::future::pending::<&'static str>().await
                    }
                }),
            );
            axum::serve(listener, app).await.unwrap();
        });
        let runtime_state = test_runtime_state();
        runtime_state.set_model_bringup_ready("test-model", true);
        let stop = CancellationToken::new();
        let task = tokio::spawn(run_bringup_task(
            test_task_config(
                format!("http://{addr}"),
                BringupConfig {
                    active_canary_interval: Duration::from_millis(1),
                    canary_timeout: Duration::from_secs(60),
                    ..BringupConfig::default()
                },
            ),
            runtime_state,
            stop.clone(),
        ));
        health_entered.wait().await;

        stop.cancel();
        let stopped = tokio::time::timeout(Duration::from_secs(1), task).await;
        server.abort();

        stopped
            .expect("bringup cancellation should interrupt blocked health check")
            .expect("bringup task should not panic");
    }

    #[derive(Clone)]
    struct TestServerState {
        completion_tokens: u32,
        error_body: Option<String>,
        rejected_field: Option<&'static str>,
        event_stream_content_type: Option<String>,
        prompt_too_long_above: Option<usize>,
        calibration_barrier: Option<Arc<Barrier>>,
        completions_before_block: Option<Arc<AtomicUsize>>,
        calibration_blocked: Option<Arc<Notify>>,
        in_flight: Option<Arc<AtomicUsize>>,
        max_in_flight: Option<Arc<AtomicUsize>>,
        canary_failures_remaining: Option<Arc<AtomicUsize>>,
        canaries: Option<CanarySequence>,
        canary_requests: Option<Arc<AtomicUsize>>,
        canary_hangs: bool,
        /// Error status for canaries in Dynamo's error shape; 0 answers normally.
        canary_status: Arc<AtomicU16>,
        canary_token_delay: Option<Duration>,
        health_requests: Option<Arc<AtomicUsize>>,
        request_ids: Option<Arc<Mutex<Vec<String>>>>,
        prompt_lengths: Option<Arc<Mutex<Vec<usize>>>>,
        prompt_rejections: Option<Arc<Mutex<Vec<usize>>>>,
    }

    impl Default for TestServerState {
        fn default() -> Self {
            Self {
                completion_tokens: 1,
                error_body: None,
                rejected_field: None,
                event_stream_content_type: None,
                prompt_too_long_above: None,
                calibration_barrier: None,
                completions_before_block: None,
                calibration_blocked: None,
                in_flight: None,
                max_in_flight: None,
                canary_failures_remaining: None,
                canaries: None,
                canary_requests: None,
                canary_hangs: false,
                canary_status: Arc::new(AtomicU16::new(0)),
                canary_token_delay: None,
                health_requests: None,
                request_ids: None,
                prompt_lengths: None,
                prompt_rejections: None,
            }
        }
    }

    #[derive(Debug)]
    struct ParsedPylonGeneratedRequestId<'a> {
        kind: &'a str,
        uuid: Uuid,
        generation: u64,
        counter: u64,
    }

    fn parse_pylon_generated_request_id(request_id: &str) -> ParsedPylonGeneratedRequestId<'_> {
        let (kind, suffix) = request_id
            .split_once('-')
            .expect("request id should include kind prefix");
        let (scope_and_generation, counter) = suffix
            .rsplit_once('-')
            .expect("request id should end with a counter suffix");
        let (uuid, generation) = scope_and_generation
            .rsplit_once("-g")
            .expect("request id should include generation suffix");
        ParsedPylonGeneratedRequestId {
            kind,
            uuid: Uuid::parse_str(uuid).expect("request id should include a UUID"),
            generation: generation
                .parse()
                .expect("request id should include a decimal generation"),
            counter: counter
                .parse()
                .expect("request id should include a decimal counter"),
        }
    }

    #[derive(Clone, Default)]
    struct CanarySequence {
        requests: Arc<AtomicUsize>,
        started: [Arc<Notify>; 2],
        release: [Arc<Notify>; 2],
    }

    async fn spawn_test_server(state: TestServerState) -> TestHttpServer {
        let state = Arc::new(Mutex::new(state));
        let app = Router::new()
            .route("/health", get(test_health))
            .route("/v1/chat/completions", post(test_chat_completion))
            .with_state(state);
        TestHttpServer::spawn(app).await
    }

    async fn test_health(
        State(state): State<Arc<Mutex<TestServerState>>>,
    ) -> axum::response::Response {
        let state = state.lock().await.clone();
        if let Some(health_requests) = &state.health_requests {
            health_requests.fetch_add(1, Ordering::SeqCst);
        }
        "ok".into_response()
    }

    async fn test_chat_completion(
        State(state): State<Arc<Mutex<TestServerState>>>,
        headers: HeaderMap,
        Json(request): Json<Value>,
    ) -> axum::response::Response {
        let state = state.lock().await.clone();
        if let Some(request_ids) = &state.request_ids
            && let Some(request_id) = headers
                .get(HEADER_REQUEST_ID)
                .and_then(|value| value.to_str().ok())
        {
            request_ids.lock().await.push(request_id.to_string());
        }
        let prompt = request
            .get("messages")
            .and_then(|value| value.as_array())
            .and_then(|messages| messages.first())
            .and_then(|message| message.get("content"))
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        let prompt_len = prompt.len();
        if let Some(prompt_lengths) = &state.prompt_lengths {
            prompt_lengths.lock().await.push(prompt_len);
        }
        let reject_prompt = if let Some(prompt_rejections) = &state.prompt_rejections {
            let mut prompt_rejections = prompt_rejections.lock().await;
            if prompt_rejections.first() == Some(&prompt_len) {
                prompt_rejections.remove(0);
                true
            } else {
                false
            }
        } else {
            false
        };
        if let Some(in_flight) = &state.in_flight {
            let current = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            if let Some(max_in_flight) = &state.max_in_flight {
                let mut observed = max_in_flight.load(Ordering::SeqCst);
                while current > observed {
                    match max_in_flight.compare_exchange(
                        observed,
                        current,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => break,
                        Err(next_observed) => observed = next_observed,
                    }
                }
            }
        }
        if let Some(barrier) = &state.calibration_barrier {
            barrier.wait().await;
        }
        let should_block = state
            .completions_before_block
            .as_ref()
            .is_some_and(|remaining| {
                remaining
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |value| {
                        value.checked_sub(1)
                    })
                    .is_err()
            });
        if should_block {
            if let Some(calibration_blocked) = &state.calibration_blocked {
                calibration_blocked.notify_one();
            }
            std::future::pending::<()>().await;
        }
        if let Some(in_flight) = &state.in_flight {
            in_flight.fetch_sub(1, Ordering::SeqCst);
        }
        if reject_prompt
            || state
                .prompt_too_long_above
                .is_some_and(|limit| prompt_len > limit)
        {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "error": {"message": "Prompt too long"}
                })),
            )
                .into_response();
        }

        if let Some(error_body) = state.error_body {
            return (StatusCode::SERVICE_UNAVAILABLE, error_body).into_response();
        }

        if let Some(rejected_field) = state.rejected_field
            && request.get(rejected_field).is_some()
        {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "error": {"message": "invalid request parameters"}
                })),
            )
                .into_response();
        }

        if prompt == "1+1=" {
            if let Some(canary_requests) = &state.canary_requests {
                canary_requests.fetch_add(1, Ordering::SeqCst);
            }
            if state.canary_hangs {
                std::future::pending::<()>().await;
            }
            let canary_status = state.canary_status.load(Ordering::SeqCst);
            if canary_status != 0 {
                // 529 is Dynamo's reply when every worker of the model is busy.
                return (
                    StatusCode::from_u16(canary_status).expect("test status is valid"),
                    Json(serde_json::json!({
                        "message": "Service temporarily overloaded",
                        "type": "Overloaded",
                        "code": canary_status
                    })),
                )
                    .into_response();
            }
            if let Some(delay) = state.canary_token_delay {
                let max_tokens = request
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(1);
                let body = async_stream::stream! {
                    for _ in 0..max_tokens {
                        tokio::time::sleep(delay).await;
                        yield Ok::<_, std::io::Error>(bytes::Bytes::from(format!(
                            "data: {}\n\n",
                            reasoning_event("x")
                        )));
                    }
                    let usage = serde_json::json!({
                        "object": "chat.completion.chunk",
                        "choices": [],
                        "usage": {"completion_tokens": max_tokens},
                    });
                    yield Ok(bytes::Bytes::from(format!("data: {usage}\n\ndata: [DONE]\n\n")));
                };
                return (
                    [("content-type", "text/event-stream")],
                    axum::body::Body::from_stream(body),
                )
                    .into_response();
            }
        }

        let mut completion_tokens = state.completion_tokens;
        if prompt == "1+1=" {
            if let Some(canaries) = &state.canaries {
                let request = canaries.requests.fetch_add(1, Ordering::SeqCst);
                if let (Some(started), Some(release)) =
                    (canaries.started.get(request), canaries.release.get(request))
                {
                    started.notify_one();
                    release.notified().await;
                }
                if request == 0 {
                    return StatusCode::INTERNAL_SERVER_ERROR.into_response();
                }
                completion_tokens = 1;
            } else if state
                .canary_failures_remaining
                .as_ref()
                .is_some_and(|remaining| {
                    remaining
                        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |value| {
                            (value > 0).then(|| value - 1)
                        })
                        .is_ok()
                })
            {
                completion_tokens = request
                    .get("max_tokens")
                    .and_then(|value| value.as_u64())
                    .and_then(|value| u32::try_from(value).ok())
                    .unwrap_or(completion_tokens);
            }
        }

        if prompt == "1+1=" {
            if request.get("stream").and_then(Value::as_bool) != Some(true) {
                return StatusCode::BAD_REQUEST.into_response();
            }
            let content_type = state
                .event_stream_content_type
                .as_deref()
                .unwrap_or("text/event-stream");
            return (
                [("content-type", content_type)],
                format!(
                    "data: {{\"object\":\"chat.completion.chunk\",\"choices\":[{{\"delta\":{{\"content\":\"2\"}}}}],\"usage\":{{\"completion_tokens\":{completion_tokens}}}}}\n\ndata: [DONE]\n\n"
                ),
            )
                .into_response();
        }

        Json(serde_json::json!({
            "usage": {"completion_tokens": completion_tokens}
        }))
        .into_response()
    }
}
