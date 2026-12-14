# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
import time
from concurrent import futures
import logging
import threading
import grpc
from grpc_health.v1 import health
from grpc_health.v1 import health_pb2
from grpc_health.v1 import health_pb2_grpc
from grpc_reflection.v1alpha import reflection
import echo_pb2
import echo_pb2_grpc


def _env_limit(name, default, cast):
    """Read a non-negative limit from the environment."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    value = cast(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number")
    return value


# Request limits. Each one can be raised or lowered with its environment variable.
MAX_MESSAGE_BYTES = _env_limit("GRPC_ECHO_MAX_MESSAGE_BYTES", 4 * 1024 * 1024, int)
MAX_STREAM_MESSAGES = _env_limit("GRPC_ECHO_MAX_STREAM_MESSAGES", 100_000, int)
MAX_STREAM_SECONDS = _env_limit("GRPC_ECHO_MAX_STREAM_SECONDS", 3600.0, float)
MAX_CONCURRENT_RPCS = _env_limit("GRPC_ECHO_MAX_CONCURRENT_RPCS", 100, int)
WORKERS = _env_limit("GRPC_ECHO_WORKERS", 10, int)


def _toggle_health(health_servicer: health.HealthServicer, service: str):
    next_status = health_pb2.HealthCheckResponse.SERVING
    while True:
        if next_status == health_pb2.HealthCheckResponse.SERVING:
            next_status = health_pb2.HealthCheckResponse.NOT_SERVING
        else:
            next_status = health_pb2.HealthCheckResponse.SERVING

        health_servicer.set(service, next_status)
        time.sleep(5)


def _configure_health_server(server: grpc.Server):
    health_servicer = health.HealthServicer(
            experimental_non_blocking=True,
            experimental_thread_pool=futures.ThreadPoolExecutor(max_workers=10),
    )
    health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    health_servicer.set("Echo", health_pb2.HealthCheckResponse.SERVING)
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

    # Use a daemon thread to toggle health status
    toggle_health_status_thread = threading.Thread(
            target=_toggle_health,
            args=(health_servicer, "helloworld.Greeter"),
            daemon=True,
    )
    toggle_health_status_thread.start()


class Echo(echo_pb2_grpc.EchoServicer):
    def EchoMessage(self, request, context):
        time.sleep(0.001)
        return echo_pb2.EchoReply(message=f"{request.message}")

    def EchoMessageStreaming(self, request_iterator, context):
        # StreamTimeLimit cancels the call when it stays open too long.
        for count, request in enumerate(request_iterator, start=1):
            if count > MAX_STREAM_MESSAGES:
                context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED,
                              f"stream exceeded {MAX_STREAM_MESSAGES} messages")
            yield echo_pb2.EchoReply(message=f"{request.message}")


class StreamTimeLimit(grpc.ServerInterceptor):
    """Cancel an echo stream MAX_STREAM_SECONDS after the server accepts it.

    The server accepts a call before a worker thread is free to run it, so the
    clock starts here, at admission. Time spent queued for a worker and time
    spent waiting for the client both count.
    """

    METHOD = "/Echo/EchoMessageStreaming"

    def intercept_service(self, continuation, handler_call_details):
        handler = continuation(handler_call_details)
        if handler is None or handler_call_details.method != self.METHOD:
            return handler
        admitted = time.monotonic()
        behavior = handler.stream_stream

        def limited(request_iterator, context):
            remaining = MAX_STREAM_SECONDS - (time.monotonic() - admitted)
            timer = threading.Timer(max(remaining, 0), context.cancel)
            timer.daemon = True
            timer.start()
            try:
                yield from behavior(request_iterator, context)
            finally:
                timer.cancel()

        return grpc.stream_stream_rpc_method_handler(
            limited,
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )


def create_server(address="[::]:8001"):
    """Build the echo server and return it with the port it is bound to."""
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=WORKERS),
        options=[
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ],
        maximum_concurrent_rpcs=MAX_CONCURRENT_RPCS,
        interceptors=[StreamTimeLimit()],
    )
    echo_pb2_grpc.add_EchoServicer_to_server(Echo(), server)
    port = server.add_insecure_port(address)
    _configure_health_server(server)
    reflection.enable_server_reflection((
        echo_pb2.DESCRIPTOR.services_by_name['Echo'].full_name,
        reflection.SERVICE_NAME,
    ), server)
    return server, port


def serve():
    server, port = create_server()
    server.start()
    print(f"Server started, listening on {port}")

    server.wait_for_termination()


if __name__ == "__main__":
    logging.basicConfig()
    serve()
