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

"""Exercise the echo server limits over a real local gRPC channel."""

import importlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import grpc
from grpc_tools import protoc

HERE = Path(__file__).resolve().parent


def setUpModule():
    global echo_pb2, echo_pb2_grpc
    generated = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(generated.cleanup)
    status = protoc.main(["protoc", f"-I{HERE}", f"--python_out={generated.name}",
                          f"--grpc_python_out={generated.name}", str(HERE / "echo.proto")])
    if status != 0:
        raise RuntimeError(f"protoc failed with status {status}")
    sys.path[:0] = [generated.name, str(HERE)]
    echo_pb2 = importlib.import_module("echo_pb2")
    echo_pb2_grpc = importlib.import_module("echo_pb2_grpc")


class EchoLimitTest(unittest.TestCase):
    def start(self, **limits):
        env = {name: str(value) for name, value in limits.items()}
        with mock.patch.dict(os.environ, env):
            # Limits exported in the developer's shell must not change the defaults under test.
            for name in [name for name in os.environ
                         if name.startswith("GRPC_ECHO_") and name not in env]:
                del os.environ[name]
            sys.modules.pop("grpc_echo_server", None)
            server_module = importlib.import_module("grpc_echo_server")
        server, port = server_module.create_server("127.0.0.1:0")
        server.start()
        self.addCleanup(server.stop, None)
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        self.addCleanup(channel.close)
        return echo_pb2_grpc.EchoStub(channel)

    def test_unary_echo(self):
        stub = self.start()
        reply = stub.EchoMessage(echo_pb2.EchoRequest(message="hello"), timeout=10)
        self.assertEqual(reply.message, "hello")

    def test_rejects_message_over_size_limit(self):
        stub = self.start(GRPC_ECHO_MAX_MESSAGE_BYTES=1024)
        self.assertEqual(stub.EchoMessage(echo_pb2.EchoRequest(message="a" * 512), timeout=10).message,
                         "a" * 512)
        with self.assertRaises(grpc.RpcError) as caught:
            stub.EchoMessage(echo_pb2.EchoRequest(message="a" * 4096), timeout=10)
        self.assertEqual(caught.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)

    def test_stream_echoes_each_message(self):
        stub = self.start()
        requests = (echo_pb2.EchoRequest(message=str(i)) for i in range(3))
        replies = [reply.message for reply in stub.EchoMessageStreaming(requests, timeout=10)]
        self.assertEqual(replies, ["0", "1", "2"])

    def test_stream_stops_after_message_limit(self):
        stub = self.start(GRPC_ECHO_MAX_STREAM_MESSAGES=2)
        requests = (echo_pb2.EchoRequest(message=str(i)) for i in range(5))
        replies = []
        with self.assertRaises(grpc.RpcError) as caught:
            for reply in stub.EchoMessageStreaming(requests, timeout=10):
                replies.append(reply.message)
        self.assertEqual(caught.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)
        self.assertEqual(replies, ["0", "1"])

    def test_idle_stream_is_cancelled_after_time_limit(self):
        stub = self.start(GRPC_ECHO_MAX_STREAM_SECONDS=0.5)
        release = threading.Event()
        self.addCleanup(release.set)

        def idle_requests():
            yield echo_pb2.EchoRequest(message="first")
            release.wait(30)

        with self.assertRaises(grpc.RpcError) as caught:
            for _ in stub.EchoMessageStreaming(idle_requests(), timeout=20):
                pass
        self.assertEqual(caught.exception.code(), grpc.StatusCode.CANCELLED)

    def test_time_limit_counts_time_queued_for_a_worker(self):
        # One worker: the second stream waits until the first one is cancelled.
        stub = self.start(GRPC_ECHO_WORKERS=1, GRPC_ECHO_MAX_CONCURRENT_RPCS=2,
                          GRPC_ECHO_MAX_STREAM_SECONDS=1)
        release = threading.Event()
        self.addCleanup(release.set)

        def idle_requests():
            yield echo_pb2.EchoRequest(message="first")
            release.wait(30)

        first = stub.EchoMessageStreaming(idle_requests(), timeout=20)
        self.assertEqual(next(first).message, "first")
        started = time.monotonic()
        second = stub.EchoMessageStreaming(idle_requests(), timeout=20)
        with self.assertRaises(grpc.RpcError) as caught:
            for _ in second:
                pass
        self.assertEqual(caught.exception.code(), grpc.StatusCode.CANCELLED)
        # Without counting queue time, the second stream would stay open about two seconds.
        self.assertLess(time.monotonic() - started, 1.6)

    def test_invalid_limit_environment_fails_startup(self):
        for value in ("-1", "nan", "many"):
            with mock.patch.dict(os.environ, {"GRPC_ECHO_MAX_STREAM_SECONDS": value}):
                sys.modules.pop("grpc_echo_server", None)
                with self.assertRaises(ValueError, msg=value):
                    importlib.import_module("grpc_echo_server")
        sys.modules.pop("grpc_echo_server", None)


if __name__ == "__main__":
    unittest.main()
