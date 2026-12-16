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

mod mocks;

use async_nats::header::NATS_MESSAGE_ID;
use bytes::Bytes;
use futures::StreamExt;
use mocks::{nats, nats_properties};
use nvcf_invocation_service::{
    nats::{Error, NatsRetryStrategy, NatsService, PollingRequestOwner},
    nvcf_api::nvcf::{WorkerInvokeFunctionRequest, WorkerResultTracking},
    request_id::RequestId,
};
use std::time::{Duration, Instant};
use uuid::Uuid;

fn create_test_payload() -> WorkerInvokeFunctionRequest {
    WorkerInvokeFunctionRequest {
        request_body: Some(Bytes::from("test payload")),
        ..Default::default()
    }
}

/// Tests the max_messages_per_subject behavior of the NATS request function.
///
/// This test verifies that:
/// 1. The stream is configured with max_messages_per_subject = 1 and discard_new_per_subject = true
/// 2. First request with a request_id succeeds
/// 3. Second request with the same request_id succeeds: JetStream acks it as a duplicate
///    because both publishes carry the request id as Nats-Msg-Id
/// 4. Requests with different request_ids succeed (different subjects)
/// 5. The stream configuration matches expectations
#[tokio::test]
async fn test_request_max_messages_per_subject_behavior() {
    let nats_container = nats().await;
    let nats_properties = nats_properties(&nats_container, None).await.unwrap();

    let nats_service = NatsService::new(
        &nats_properties,
        "http://dummy.localhost",
        None,
        &nvcf_invocation_service::settings::GrpcClientConfig::default(),
    )
    .await
    .expect("Should create NATS service");

    // Test data
    let function_version_id = Uuid::new_v4();
    let request_id_1 = RequestId::new();
    let request_id_2 = RequestId::new();
    let payload = create_test_payload();

    // First request should succeed
    let result1 = nats_service
        .request(request_id_1, function_version_id, payload.clone())
        .await;
    assert!(
        result1.is_ok(),
        "First request should succeed: {:?}",
        result1
    );

    // A retry of a stored request is acked as a duplicate through Nats-Msg-Id.
    let result2 = nats_service
        .request(request_id_1, function_version_id, payload.clone())
        .await;
    assert!(
        result2.is_ok(),
        "Second request with same ID should be acked as a duplicate: {:?}",
        result2
    );

    // Third request with different request_id should also succeed (different subject)
    let result3 = nats_service
        .request(request_id_2, function_version_id, payload.clone())
        .await;
    assert!(
        result3.is_ok(),
        "Request with different ID should succeed: {:?}",
        result3
    );

    // Verify the stream was created with correct configuration
    let stream_name = nats_service.request_stream_name(function_version_id);
    let mut stream = nats_service
        .jetstream()
        .get_stream(&stream_name)
        .await
        .expect("Should get stream info");

    let stream_info = stream.info().await.expect("Should get stream info");
    assert_eq!(
        stream_info.config.max_messages_per_subject, 1i64,
        "Stream should be configured with max_messages_per_subject = 1"
    );
    assert!(
        stream_info.config.discard_new_per_subject,
        "Stream should be configured with discard_new_per_subject = true"
    );

    // Verify that the stream has exactly 2 messages (one per unique subject)
    assert_eq!(
        stream_info.state.messages, 2,
        "Stream should have exactly 2 messages (one per unique request_id/subject)"
    );

    println!(
        "Stream has {} messages with discard_new_per_subject=true",
        stream_info.state.messages
    );

    let stored = stream
        .get_last_raw_message_by_subject(&format!(
            "rq.{}.{}.{}",
            nats_properties.region, function_version_id, request_id_1
        ))
        .await
        .expect("Should get stored request");
    assert_eq!(
        stored.headers.get(NATS_MESSAGE_ID).map(|id| id.to_string()),
        Some(request_id_1.to_string()),
        "stored request should carry its request id as Nats-Msg-Id"
    );
}

#[tokio::test]
async fn test_request_stream_full_vs_duplicate_subject_behavior() {
    let nats_container = nats().await;
    let nats_properties = nats_properties(&nats_container, Some(2)).await.unwrap(); // Small limit to test stream full

    let nats_service = NatsService::new(
        &nats_properties,
        "http://dummy.localhost",
        None,
        &nvcf_invocation_service::settings::GrpcClientConfig::default(),
    )
    .await
    .expect("Should create NATS service");

    // Test data
    let function_version_id = Uuid::new_v4();
    let request_id_1 = RequestId::new();
    let request_id_2 = RequestId::new();
    let request_id_3 = RequestId::new();
    let payload = create_test_payload();

    // First request should succeed
    let result1 = nats_service
        .request(request_id_1, function_version_id, payload.clone())
        .await;
    assert!(
        result1.is_ok(),
        "First request should succeed: {:?}",
        result1
    );

    // Second request with different subject should succeed
    let result2 = nats_service
        .request(request_id_2, function_version_id, payload.clone())
        .await;
    assert!(
        result2.is_ok(),
        "Second request with different subject should succeed: {:?}",
        result2
    );

    // Now the stream should be at max_messages (2), so a third request with new subject should fail with stream full
    let result3 = nats_service
        .request(request_id_3, function_version_id, payload.clone())
        .await;
    println!(
        "Third request result (should fail due to stream full): {:?}",
        result3
    );
    assert!(
        result3.is_err(),
        "Third request should fail due to stream being full"
    );

    // Verify it's the correct error (stream full, not per-subject limit)
    if let Err(Error::Publish(js_err)) = &result3 {
        let error_message = js_err.to_string();
        assert!(
            error_message.contains("maximum messages exceeded")
                && !error_message.contains("per subject"),
            "Should be stream full error, not per-subject error"
        );
    }

    // A retry of a stored request is still acked as a duplicate when the stream is full
    let result4 = nats_service
        .request(request_id_1, function_version_id, payload.clone())
        .await;
    println!(
        "Fourth request result (duplicate subject, should succeed): {:?}",
        result4
    );
    assert!(
        result4.is_ok(),
        "Duplicate request should be acked as a duplicate: {:?}",
        result4
    );

    // Check stream state
    let stream_name = nats_service.request_stream_name(function_version_id);
    let mut stream = nats_service
        .jetstream()
        .get_stream(&stream_name)
        .await
        .expect("Should get stream");
    let stream_info = stream.info().await.expect("Should get stream info");
    println!(
        "Stream state - messages: {}, max_messages: {}",
        stream_info.state.messages, stream_info.config.max_messages
    );

    println!("Stream full test completed - differentiating stream full vs duplicate subject");
}

#[tokio::test]
async fn test_request_fails_fast_when_jetstream_does_not_ack() {
    let nats_container = nats().await;
    let mut nats_properties = nats_properties(&nats_container, None).await.unwrap();
    nats_properties.retry_strategy.publish_timeout_ms = 1000;
    nats_properties.retry_strategy.attempt_timeout_ms = 300;

    let nats_service = NatsService::new(
        &nats_properties,
        "http://dummy.localhost",
        None,
        &nvcf_invocation_service::settings::GrpcClientConfig::default(),
    )
    .await
    .expect("Should create NATS service");
    let function_version_id = Uuid::new_v4();
    nats_service
        .create_request_stream(function_version_id)
        .await
        .expect("Should create request stream");

    // A paused server keeps the connection open but never acks, like a stream without quorum.
    nats_container.pause().await.unwrap();
    let start = Instant::now();
    let result = nats_service
        .request(RequestId::new(), function_version_id, create_test_payload())
        .await;
    let elapsed = start.elapsed();
    nats_container.unpause().await.unwrap();

    assert!(matches!(result, Err(Error::Unavailable(_))), "{result:?}");
    assert!(
        elapsed < Duration::from_secs(3),
        "publish should stop at the 1 s deadline, took {elapsed:?}"
    );
}

#[tokio::test]
async fn test_polling_record_fails_fast_when_jetstream_does_not_ack() {
    let nats_container = nats().await;
    let mut nats_properties = nats_properties(&nats_container, None).await.unwrap();
    nats_properties.retry_strategy.attempt_timeout_ms = 300;

    // NatsService::new creates the request tracking stream.
    let nats_service = NatsService::new(
        &nats_properties,
        "http://dummy.localhost",
        None,
        &nvcf_invocation_service::settings::GrpcClientConfig::default(),
    )
    .await
    .expect("Should create NATS service");
    let owner = PollingRequestOwner {
        nca_id: "nca".into(),
        subject: "subject".into(),
    };

    nats_container.pause().await.unwrap();
    let start = Instant::now();
    let result = nats_service
        .record_polling_request(
            None,
            RequestId::new(),
            &WorkerResultTracking::default(),
            &owner,
        )
        .await;
    let elapsed = start.elapsed();
    nats_container.unpause().await.unwrap();

    assert!(matches!(result, Err(Error::Unavailable(_))), "{result:?}");
    assert!(
        elapsed < Duration::from_secs(2),
        "polling record should stop after one 300 ms ack wait, took {elapsed:?}"
    );
}

#[tokio::test]
async fn test_polling_record_recreates_missing_tracking_stream() {
    let nats_container = nats().await;
    let nats_properties = nats_properties(&nats_container, None).await.unwrap();

    let nats_service = NatsService::new(
        &nats_properties,
        "http://dummy.localhost",
        None,
        &nvcf_invocation_service::settings::GrpcClientConfig::default(),
    )
    .await
    .expect("Should create NATS service");
    let tracking_stream = format!("requestToFunctionVersion_{}", nats_properties.region);
    nats_service
        .jetstream()
        .delete_stream(&tracking_stream)
        .await
        .expect("Should delete tracking stream");
    let owner = PollingRequestOwner {
        nca_id: "nca".into(),
        subject: "subject".into(),
    };

    let result = nats_service
        .record_polling_request(
            None,
            RequestId::new(),
            &WorkerResultTracking::default(),
            &owner,
        )
        .await;

    assert!(result.is_ok(), "{result:?}");
    nats_service
        .jetstream()
        .get_stream(&tracking_stream)
        .await
        .expect("tracking stream should be recreated");
}

#[tokio::test]
async fn test_cancel_request_gives_up_when_jetstream_does_not_answer() {
    let nats_container = nats().await;
    let mut nats_properties = nats_properties(&nats_container, None).await.unwrap();
    nats_properties.retry_strategy.attempt_timeout_ms = 300;

    let nats_service = NatsService::new(
        &nats_properties,
        "http://dummy.localhost",
        None,
        &nvcf_invocation_service::settings::GrpcClientConfig::default(),
    )
    .await
    .expect("Should create NATS service");
    let function_version_id = Uuid::new_v4();
    nats_service
        .create_request_stream(function_version_id)
        .await
        .expect("Should create request stream");

    nats_container.pause().await.unwrap();
    let start = Instant::now();
    let result = nats_service
        .cancel_request(RequestId::new(), function_version_id)
        .await;
    let elapsed = start.elapsed();
    nats_container.unpause().await.unwrap();

    assert!(result.is_err(), "purge should fail while NATS is paused");
    assert!(
        elapsed < Duration::from_secs(2),
        "purge should stop after one 300 ms wait, took {elapsed:?}"
    );
}

const SUBJECT_LIMIT: &str = r#"{"error":{"code":503,"err_code":10077,"description":"maximum messages per subject exceeded"}}"#;
const MSG_ID_IN_PROCESS: &str =
    r#"{"error":{"code":409,"err_code":10158,"description":"duplicate message id is in process"}}"#;
const DUPLICATE_ACK: &str = r#"{"stream":"rq","seq":1,"duplicate":true}"#;

/// Stands in for a stream leader that lost quorum: it never acks the first publish, then
/// answers retry n with `retry_replies[n]`, repeating the last reply. With no replies it never
/// answers. Returns the Nats-Msg-Id of every publish it saw.
async fn publish_to_leader_without_quorum(
    retry_replies: &'static [&'static str],
    configure: impl FnOnce(&mut NatsRetryStrategy),
) -> (Result<(), Error>, Duration, RequestId, Vec<Option<String>>) {
    let nats_container = nats().await;
    let mut nats_properties = nats_properties(&nats_container, None).await.unwrap();
    nats_properties.retry_strategy.publish_timeout_ms = 1000;
    nats_properties.retry_strategy.attempt_timeout_ms = 200;
    configure(&mut nats_properties.retry_strategy);

    let nats_service = NatsService::new(
        &nats_properties,
        "http://dummy.localhost",
        None,
        &nvcf_invocation_service::settings::GrpcClientConfig::default(),
    )
    .await
    .expect("Should create NATS service");
    let function_version_id = Uuid::new_v4();

    // No request stream exists for this version, so this subscriber answers the publishes.
    // If it were not listening yet, the publish would get "no responders" and the service
    // would create a real stream, so wait until it answers a probe.
    let client = async_nats::connect(&nats_properties.nats_address)
        .await
        .expect("Should connect to NATS");
    let probe = format!(
        "rq.{}.{}.probe",
        nats_properties.region, function_version_id
    );
    let mut publishes = client
        .subscribe(format!(
            "rq.{}.{}.>",
            nats_properties.region, function_version_id
        ))
        .await
        .expect("Should subscribe");
    let (msg_ids_tx, mut msg_ids_rx) = tokio::sync::mpsc::unbounded_channel();
    let leader_client = client.clone();
    let leader = tokio::spawn(async move {
        let client = leader_client;
        let mut retry_reply = None;
        let mut retry_replies = retry_replies.iter();
        let mut first = true;
        while let Some(publish) = publishes.next().await {
            if publish.subject.ends_with(".probe") {
                if let Some(reply) = publish.reply {
                    let _ = client.publish(reply, Bytes::new()).await;
                }
                continue;
            }
            let msg_id = publish
                .headers
                .as_ref()
                .and_then(|headers| headers.get(NATS_MESSAGE_ID))
                .map(|id| id.to_string());
            let _ = msg_ids_tx.send(msg_id);
            if std::mem::take(&mut first) {
                continue;
            }
            retry_reply = retry_replies.next().copied().or(retry_reply);
            if let (Some(reply), Some(body)) = (publish.reply, retry_reply) {
                client
                    .publish(reply, Bytes::from_static(body.as_bytes()))
                    .await
                    .expect("Should answer the retry");
            }
        }
    });

    let prober = async_nats::connect(&nats_properties.nats_address)
        .await
        .expect("Should connect to NATS");
    tokio::time::timeout(Duration::from_secs(10), async {
        while prober.request(probe.clone(), Bytes::new()).await.is_err() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("fake leader should answer a probe");

    let request_id = RequestId::new();
    let start = Instant::now();
    let result = nats_service
        .request(request_id, function_version_id, create_test_payload())
        .await;
    let elapsed = start.elapsed();
    leader.abort();
    assert!(
        nats_service
            .jetstream()
            .get_stream(nats_service.request_stream_name(function_version_id))
            .await
            .is_err(),
        "the fake leader, not a real request stream, should have answered"
    );
    let mut msg_ids = Vec::new();
    while let Ok(msg_id) = msg_ids_rx.try_recv() {
        msg_ids.push(msg_id);
    }
    (result, elapsed, request_id, msg_ids)
}

fn assert_msg_ids(request_id: RequestId, msg_ids: &[Option<String>], min_attempts: usize) {
    assert!(
        msg_ids.len() >= min_attempts,
        "expected at least {min_attempts} attempts, saw {msg_ids:?}"
    );
    assert!(
        msg_ids
            .iter()
            .all(|msg_id| msg_id.as_deref() == Some(request_id.to_string().as_str())),
        "every attempt should carry the request id as Nats-Msg-Id: {msg_ids:?}"
    );
}

fn assert_unavailable_with_msg_id(
    result: Result<(), Error>,
    elapsed: Duration,
    request_id: RequestId,
    msg_ids: Vec<Option<String>>,
) {
    assert!(matches!(result, Err(Error::Unavailable(_))), "{result:?}");
    assert!(
        elapsed < Duration::from_secs(3),
        "publish should stop at the 1 s deadline, took {elapsed:?}"
    );
    assert_msg_ids(request_id, &msg_ids, 2);
}

/// A stream leader without quorum counts the unacked first attempt against the per-subject
/// limit, so the retry gets 10077 although nothing was stored. That is not a success: the
/// caller would wait for a result the worker never receives.
#[tokio::test]
async fn test_request_unavailable_when_retry_hits_in_flight_subject_limit() {
    let (result, elapsed, request_id, msg_ids) =
        publish_to_leader_without_quorum(&[SUBJECT_LIMIT], |_| {}).await;
    assert_unavailable_with_msg_id(result, elapsed, request_id, msg_ids);
}

/// With Nats-Msg-Id, the same leader answers the retry with 10158 instead.
#[tokio::test]
async fn test_request_unavailable_when_retry_hits_in_flight_msg_id() {
    let (result, elapsed, request_id, msg_ids) =
        publish_to_leader_without_quorum(&[MSG_ID_IN_PROCESS], |_| {}).await;
    assert_unavailable_with_msg_id(result, elapsed, request_id, msg_ids);
}

/// 10077 is retried: once the leader stores the first attempt, the next retry is acked as
/// its duplicate and the request is published.
#[tokio::test]
async fn test_request_published_when_retry_after_subject_limit_is_acked() {
    let (result, _, request_id, msg_ids) =
        publish_to_leader_without_quorum(&[SUBJECT_LIMIT, DUPLICATE_ACK], |_| {}).await;
    assert!(result.is_ok(), "{result:?}");
    assert_msg_ids(request_id, &msg_ids, 3);
}

/// 10158 is retried the same way.
#[tokio::test]
async fn test_request_published_when_retry_after_in_flight_msg_id_is_acked() {
    let (result, _, request_id, msg_ids) =
        publish_to_leader_without_quorum(&[MSG_ID_IN_PROCESS, DUPLICATE_ACK], |_| {}).await;
    assert!(result.is_ok(), "{result:?}");
    assert_msg_ids(request_id, &msg_ids, 3);
}

/// A retry after the 5 s duplicate window could store a request twice or report a stored one
/// as unavailable, so a longer configured deadline is capped at the window.
#[tokio::test]
async fn test_publish_deadline_capped_at_duplicate_window() {
    let (result, elapsed, request_id, msg_ids) = publish_to_leader_without_quorum(&[], |retry| {
        retry.publish_timeout_ms = 8000;
        retry.retries = 100;
    })
    .await;
    assert!(
        matches!(&result, Err(Error::Unavailable(msg)) if msg.contains("5000 ms")),
        "{result:?}"
    );
    assert!(
        elapsed < Duration::from_millis(6500),
        "publish should stop at the 5 s duplicate window, took {elapsed:?}"
    );
    assert_msg_ids(request_id, &msg_ids, 2);
}
