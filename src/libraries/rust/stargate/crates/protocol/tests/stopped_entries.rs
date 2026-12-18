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

use std::alloc::{GlobalAlloc, Layout, System};
use std::future::Future;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::task::{Context, Waker};
use std::time::Duration;

use stargate_protocol::stream::SendStream;

// quinn keeps its stopped() entries private, so this test binary counts live heap bytes instead.
struct CountingAllocator;

static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);

// A global allocator needs unsafe; it only forwards to System and counts sizes.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: forwards the caller's layout unchanged, so System's contract is the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: every block was allocated by System.alloc above with this same layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const STREAMS_PER_ROUND: usize = 2_000;
// One retained stopped() entry costs at least 48 bytes, so a leak exceeds this bound.
const MAX_GROWTH_PER_STREAM: usize = 8;
const HEAP_POLL_INTERVAL: Duration = Duration::from_millis(50);
const HEAP_STABLE_READS: u32 = 4;
const HEAP_SETTLE_TIMEOUT: Duration = Duration::from_secs(5);
const RESETS_TIMEOUT: Duration = Duration::from_secs(30);

fn server_config() -> quinn::ServerConfig {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let (cert_pem, key_pem) = stargate_tls::generate_self_signed_cert().unwrap();
    stargate_tls::build_quic_server_config_from_pem(&cert_pem, &key_pem, Vec::new()).unwrap()
}

// Pylon's failure path: poll stopped() while the stream is open, then drop the stream unfinished.
async fn reset_streams_after_polling_stopped(
    connection: &quinn::Connection,
    resets_seen: &mut tokio::sync::mpsc::UnboundedReceiver<()>,
) {
    for _ in 0..STREAMS_PER_ROUND {
        let (send, _recv) = connection.open_bi().await.unwrap();
        let mut send = SendStream::new(send);
        send.send_header(http::HeaderMap::new()).await.unwrap();
        let mut stopped = Box::pin(send.stopped());
        assert!(
            stopped
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        drop(stopped);
        drop(send);
    }
    // A failed peer assertion sends nothing; the timeout turns that into a failure, not a hang.
    tokio::time::timeout(RESETS_TIMEOUT, async {
        for _ in 0..STREAMS_PER_ROUND {
            resets_seen.recv().await.unwrap();
        }
    })
    .await
    .expect("peer saw every reset");
    wait_for_stable_heap().await;
}

// quinn frees a reset stream's state only after the peer acknowledges the reset, so wait until
// the live byte count stops changing; a fixed sleep can end too early on a slow CI host.
async fn wait_for_stable_heap() {
    let deadline = tokio::time::Instant::now() + HEAP_SETTLE_TIMEOUT;
    let mut last = LIVE_BYTES.load(Ordering::Relaxed);
    let mut stable_reads = 0;
    while tokio::time::Instant::now() < deadline {
        tokio::time::sleep(HEAP_POLL_INTERVAL).await;
        let now = LIVE_BYTES.load(Ordering::Relaxed);
        if now == last {
            stable_reads += 1;
            if stable_reads == HEAP_STABLE_READS {
                return;
            }
        } else {
            stable_reads = 0;
            last = now;
        }
    }
    panic!("live heap did not settle within {HEAP_SETTLE_TIMEOUT:?}");
}

#[tokio::test(flavor = "current_thread")]
async fn locally_reset_streams_do_not_retain_stopped_entries() {
    let server = quinn::Endpoint::server(server_config(), "127.0.0.1:0".parse().unwrap()).unwrap();
    let server_addr = server.local_addr().unwrap();
    let (reset_tx, mut resets_seen) = tokio::sync::mpsc::unbounded_channel();
    let peer = tokio::spawn(async move {
        let connection = server.accept().await.unwrap().await.unwrap();
        while let Ok((_send, mut recv)) = connection.accept_bi().await {
            let reset_tx = reset_tx.clone();
            tokio::spawn(async move {
                assert!(matches!(
                    recv.read_to_end(usize::MAX).await,
                    Err(quinn::ReadToEndError::Read(quinn::ReadError::Reset(_)))
                ));
                // The receiver lives until the test ends, so a send error cannot be missed.
                let _ = reset_tx.send(());
            });
        }
    });

    let mut client = quinn::Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
    client.set_default_client_config(stargate_tls::build_insecure_quic_client_config().unwrap());
    let connection = client
        .connect(server_addr, "stargate")
        .unwrap()
        .await
        .unwrap();

    // The first round grows maps and buffers to their steady size.
    reset_streams_after_polling_stopped(&connection, &mut resets_seen).await;
    let before = LIVE_BYTES.load(Ordering::Relaxed);
    reset_streams_after_polling_stopped(&connection, &mut resets_seen).await;
    let growth = LIVE_BYTES.load(Ordering::Relaxed) - before;
    eprintln!(
        "live heap growth over {STREAMS_PER_ROUND} reset streams: {growth} bytes ({} per stream)",
        growth / STREAMS_PER_ROUND as isize
    );

    assert!(
        growth < (STREAMS_PER_ROUND * MAX_GROWTH_PER_STREAM) as isize,
        "live heap grew by {growth} bytes over {STREAMS_PER_ROUND} reset streams on one connection"
    );
    connection.close(0u32.into(), b"done");
    peer.abort();
}
